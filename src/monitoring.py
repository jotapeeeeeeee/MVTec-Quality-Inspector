import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from scipy.stats import ks_2samp

from .config import ARTIFACTS_DIR, CATEGORIES, PROJECT_ROOT


LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"


def read_prediction_events(category: str) -> list[dict]:
    if category not in CATEGORIES:
        raise ValueError(f"Categoria invalida: {category}")
    if not LOG_PATH.exists():
        return []

    events = []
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
    return events


def latency_percentiles(latencies: np.ndarray) -> dict:
    if latencies.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "p50": round(float(np.percentile(latencies, 50)), 3),
        "p95": round(float(np.percentile(latencies, 95)), 3),
        "p99": round(float(np.percentile(latencies, 99)), 3),
    }


def load_reference_scores(category: str) -> np.ndarray:
    artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Falta el artefacto de referencia: {artifact_path}")
    artifact = joblib.load(artifact_path)
    val_scores = artifact.get("val_scores")
    if val_scores is None:
        raise ValueError(
            f"El artefacto {category} no contiene val_scores. "
            "Reentrena la Fase 3 para generar la distribucion base."
        )
    return np.asarray(val_scores, dtype=np.float32).reshape(-1)


def build_drift_report(
    category: str = "bottle",
    window_size: int = 30,
) -> dict:
    if window_size <= 0:
        raise ValueError("window_size debe ser mayor que 0")

    events = read_prediction_events(category)
    recent = events[-window_size:]
    latencies = np.asarray(
        [float(event.get("latency_ms", 0.0)) for event in recent],
        dtype=np.float32,
    )
    scores = np.asarray(
        [float(event["score"]) for event in recent if "score" in event],
        dtype=np.float32,
    )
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

    reference = load_reference_scores(category)
    if scores.size < 10:
        drift_status = "INSUFICIENTES_DATOS"
        ks_statistic = None
        p_value = None
    else:
        ks_result = ks_2samp(reference, scores)
        ks_statistic = round(float(ks_result.statistic), 6)
        p_value = round(float(ks_result.pvalue), 6)
        drift_status = "OK" if ks_result.pvalue >= 0.05 else "ALERTA_DRIFT"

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
                round(float(scores.mean()), 6) if scores.size else 0.0
            ),
            "recent_median_score": (
                round(float(np.median(scores)), 6) if scores.size else 0.0
            ),
            "reference_mean_score": round(float(reference.mean()), 6),
            "reference_median_score": round(float(np.median(reference)), 6),
        },
        "drift": {
            "drift_status": drift_status,
            "ks_statistic": ks_statistic,
            "p_value": p_value,
            "recent_samples": int(scores.size),
            "reference_samples": int(reference.size),
        },
        "timeseries": {
            "timestamp": [
                event.get("timestamp")
                for event in recent
                if "timestamp" in event
            ],
            "anomaly_score": [
                float(event["score"])
                for event in recent
                if "score" in event
            ],
            "latency_ms": [
                float(event["latency_ms"])
                for event in recent
                if "latency_ms" in event
            ],
        },
        "reference_scores": reference.tolist(),
    }
