from collections import deque
from collections.abc import Sequence
from functools import lru_cache
import json
import math
import statistics

from .config import ARTIFACTS_DIR, CATEGORIES, MAX_DRIFT_WINDOW_SIZE, PROJECT_ROOT


LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _two_sample_ks(reference: Sequence[float], sample: Sequence[float]) -> tuple[float, float]:
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(reference, sample)
        return float(res.statistic), float(res.pvalue)
    except ImportError:
        a = sorted(float(x) for x in reference)
        b = sorted(float(x) for x in sample)
        n1, n2 = len(a), len(b)
        i = j = 0
        d_max = 0.0
        while i < n1 and j < n2:
            if a[i] <= b[j]:
                val = a[i]
                while i < n1 and a[i] == val:
                    i += 1
                while j < n2 and b[j] == val:
                    j += 1
            else:
                val = b[j]
                while j < n2 and b[j] == val:
                    j += 1
            d_max = max(d_max, abs(i / n1 - j / n2))
        en = math.sqrt((n1 * n2) / (n1 + n2))
        lam = (en + 0.12 + 0.11 / en) * d_max
        p_val = 0.0
        for k in range(1, 101):
            term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2))
            p_val += term
            if abs(term) < 1e-12:
                break
        return d_max, max(0.0, min(1.0, p_val))


def read_prediction_events(category: str, max_events: int | None = None) -> list[dict]:
    if category not in CATEGORIES:
        raise ValueError(f"Categoria invalida: {category}")
    if not LOG_PATH.exists():
        return []

    events: deque[dict] = deque(maxlen=max_events)
    with LOG_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("category") == category:
                events.append(record)
    return list(events)


def latency_percentiles(latencies: Sequence[float]) -> dict:
    values = sorted(float(x) for x in latencies)
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "p50": round(_percentile(values, 50.0), 3),
        "p95": round(_percentile(values, 95.0), 3),
        "p99": round(_percentile(values, 99.0), 3),
    }


@lru_cache(maxsize=8)
def _cached_reference_scores(category: str, mtime_ns: int) -> tuple[float, ...]:
    import joblib

    _ = mtime_ns
    artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
    artifact = joblib.load(artifact_path)
    val_scores = artifact.get("val_scores")
    if val_scores is None:
        raise ValueError(
            f"El artefacto {category} no contiene val_scores. "
            "Reentrena la Fase 3 para generar la distribucion base."
        )
    flat = val_scores.reshape(-1).tolist() if hasattr(val_scores, "reshape") else list(val_scores)
    return tuple(float(v) for v in flat)


def load_reference_scores(category: str) -> list[float]:
    artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Falta el artefacto de referencia: {artifact_path}")
    return list(_cached_reference_scores(category, artifact_path.stat().st_mtime_ns))


def build_drift_report(
    category: str = "bottle",
    window_size: int = 30,
    reference_scores: Sequence[float] | None = None,
) -> dict:
    if window_size <= 0 or window_size > MAX_DRIFT_WINDOW_SIZE:
        raise ValueError(f"window_size debe estar entre 1 y {MAX_DRIFT_WINDOW_SIZE}")

    recent = read_prediction_events(category, max_events=window_size)
    latencies = [float(event.get("latency_ms", 0.0)) for event in recent]
    scores = [float(event["score"]) for event in recent if "score" in event]
    decisions = [
        str(event.get("zona_decision", ""))
        for event in recent
        if event.get("zona_decision")
    ]
    total = len(recent)

    def decision_pct(decision: str) -> float:
        if total == 0:
            return 0.0
        return round(decisions.count(decision) / total * 100.0, 2)

    reference = [float(v) for v in reference_scores] if reference_scores is not None else load_reference_scores(category)
    if not reference:
        raise ValueError(f"La distribucion de referencia para {category} esta vacia")

    if len(scores) < 10:
        drift_status = "INSUFICIENTES_DATOS"
        ks_statistic = None
        p_value = None
    else:
        raw_stat, raw_pval = _two_sample_ks(reference, scores)
        ks_statistic = round(raw_stat, 6)
        p_value = round(raw_pval, 6)
        drift_status = "OK" if raw_pval >= 0.05 else "ALERTA_DRIFT"

    latency_values = latency_percentiles(latencies)
    return {
        "category": category,
        "window_size": window_size,
        "operational": {
            "total_requests": total,
            "success_rate_pct": 100.0 if total > 0 else 0.0,
            "p50_latency_ms": latency_values["p50"],
            "p95_latency_ms": latency_values["p95"],
            "p99_latency_ms": latency_values["p99"],
        },
        "ml": {
            "approved_pct": decision_pct("APROBADA"),
            "human_review_pct": decision_pct("REVISION_HUMANA"),
            "rejected_pct": decision_pct("RECHAZADA"),
            "recent_mean_score": (
                round(statistics.fmean(scores), 6) if scores else 0.0
            ),
            "recent_median_score": (
                round(float(statistics.median(scores)), 6) if scores else 0.0
            ),
            "reference_mean_score": round(statistics.fmean(reference), 6),
            "reference_median_score": round(float(statistics.median(reference)), 6),
        },
        "drift": {
            "drift_status": drift_status,
            "ks_statistic": ks_statistic,
            "p_value": p_value,
            "recent_samples": len(scores),
            "reference_samples": len(reference),
        },
        "timeseries": {
            "timestamp": [
                event.get("timestamp")
                for event in recent
                if "timestamp" in event
            ],
            "anomaly_score": scores,
            "latency_ms": [
                float(event["latency_ms"])
                for event in recent
                if "latency_ms" in event
            ],
        },
        "reference_scores": reference,
    }
