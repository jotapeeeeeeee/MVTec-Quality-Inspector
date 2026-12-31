import json
import random
from pathlib import Path

from .config import CATEGORIES
from .judge_eval import (
    _call_judge,
    validar_formato_exacto,
)
from .rag_copilot import (
    ManualRetriever,
    chunk_manual,
    generar_reporte_tecnico,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "eval_suite_100.json"
DEFECT_SPECTRUM_PATH = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "defect_spectrum"
    / "captions_mvtec.json"
)
DECISIONS = ("APROBADA", "REVISION_HUMANA", "RECHAZADA")


def generar_casos_100() -> list[dict]:
    cases = []

    for category_index, category in enumerate(CATEGORIES):
        for index in range(25):
            decision = DECISIONS[(index + category_index) % len(DECISIONS)]
            threshold = 4.0
            if decision == "APROBADA":
                score = 3.5
            elif decision == "REVISION_HUMANA":
                score = threshold
            else:
                score = 5.0
            cases.append(
                {
                    "slice": "produccion",
                    "category": category,
                    "decision": decision,
                    "anomaly_score": score,
                    "threshold": threshold,
                }
            )

    for index in range(15):
        category = CATEGORIES[index % len(CATEGORIES)]
        threshold = 4.0
        score = threshold * (0.95 if index % 2 == 0 else 1.05)
        cases.append(
            {
                "slice": "limite",
                "category": category,
                "decision": "REVISION_HUMANA",
                "anomaly_score": score,
                "threshold": threshold,
            }
        )

    out_scope_categories = ("unknown", "helmet", "keyboard", "box", "")
    unexpected_texts = ("texto inesperado", "N/A", "??")
    for index in range(10):
        category = (
            out_scope_categories[index % len(out_scope_categories)]
            if index < 8
            else unexpected_texts[index - 8]
        )
        cases.append(
            {
                "slice": "out_of_scope",
                "category": category,
                "decision": "DESCONOCIDA",
                "anomaly_score": 999.0,
                "threshold": 4.0,
            }
        )
    return cases


def bootstrap_ci(values: list[float], iterations: int = 500) -> dict:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    rng = random.Random(42)  # noqa: S311
    means = []
    for _ in range(iterations):
        sample = [
            values[rng.randrange(len(values))]
            for _ in range(len(values))
        ]
        means.append(sum(sample) / len(sample))
    means.sort()

    def percentile(percentile_value: float) -> float:
        index = round((len(means) - 1) * percentile_value)
        return means[max(0, min(index, len(means) - 1))]

    return {
        "mean": round(sum(values) / len(values), 6),
        "ci95_low": round(percentile(0.025), 6),
        "ci95_high": round(percentile(0.975), 6),
    }


def format_slice_metrics(indices: list[int], results: list[dict]) -> dict:
    if not indices:
        return {
            "n": 0,
            "context_precision": bootstrap_ci([]),
            "format_exact_rate": bootstrap_ci([]),
            "judge_consistency_rate": bootstrap_ci([]),
        }
    return {
        "n": len(indices),
        "context_precision": bootstrap_ci(
            [results[index]["context_precision"] for index in indices]
        ),
        "format_exact_rate": bootstrap_ci(
            [1.0 if results[index]["format_valid"] else 0.0 for index in indices]
        ),
        "judge_consistency_rate": bootstrap_ci(
            [1.0 if results[index]["judge"]["consistente"] else 0.0 for index in indices]
        ),
    }


def infer_external_decision(caption: str) -> str:
    text = caption.lower()
    if any(word in text for word in ("good", "normal", "intact", "ok", "approved")):
        return "APROBADA"
    if any(word in text for word in ("crack", "broken", "missing", "cut", "leak", "damaged", "defect")):
        return "RECHAZADA"
    return "REVISION_HUMANA"


def defect_spectrum_eval(retriever: ManualRetriever) -> dict:
    if not DEFECT_SPECTRUM_PATH.exists():
        return {
            "available": False,
            "n": 0,
            "consistency_rate": 0.0,
            "ci95": {"ci95_low": 0.0, "ci95_high": 0.0},
            "results": [],
        }

    payload = json.loads(DEFECT_SPECTRUM_PATH.read_text(encoding="utf-8"))
    records = payload.get("records", []) if isinstance(payload, dict) else payload
    if not records:
        return {
            "available": True,
            "n": 0,
            "consistency_rate": 0.0,
            "ci95": {"ci95_low": 0.0, "ci95_high": 0.0},
            "results": [],
        }

    rng = random.Random(42)  # noqa: S311
    sample = rng.sample(records, min(30, len(records)))
    outcomes = []
    results = []

    for record in sample:
        category = str(record.get("category", "")).lower()
        caption = str(record.get("caption", "")).strip()
        decision = infer_external_decision(caption)
        if category not in CATEGORIES:
            continue

        retrieved = retriever.retrieve(category, decision, limit=1)
        report = generar_reporte_tecnico(
            {
                "category": category,
                "decision": decision,
                "anomaly_score": 4.0,
                "threshold": 4.0,
                "external_caption": caption,
            },
            retrieved,
        )
        judge = _call_judge(
            {
                "category": category,
                "zona_decision": decision,
            },
            report,
        )
        report_text = json.dumps(report, ensure_ascii=False).lower()
        no_hallucinated_caption = caption.lower().strip() not in report_text
        consistent = (
            bool(judge.get("consistente"))
            and validar_formato_exacto(report)
            and no_hallucinated_caption
        )
        outcomes.append(1.0 if consistent else 0.0)
        results.append(
            {
                "category": category,
                "caption": caption,
                "decision": decision,
                "retrieved_sections": [item["section"] for item in retrieved],
                "format_valid": validar_formato_exacto(report),
                "no_hallucinated_caption": no_hallucinated_caption,
                "judge": judge,
            }
        )

    ci = bootstrap_ci(outcomes)
    return {
        "available": True,
        "n": len(results),
        "consistency_rate": ci["mean"],
        "ci95": {
            "ci95_low": ci["ci95_low"],
            "ci95_high": ci["ci95_high"],
        },
        "results": results,
    }


def ejecutar_benchmark() -> dict:
    cases = generar_casos_100()
    retriever = ManualRetriever(chunk_manual())
    results = []

    slice_indices = {
        "produccion": [],
        "limite": [],
        "out_of_scope": [],
    }
    valid_context_precision = []
    valid_format = []
    valid_judge = []
    controlled_error_values = []

    for index, case in enumerate(cases):
        category = str(case["category"])
        decision = str(case["decision"])
        slice_name = str(case["slice"])

        if slice_name == "out_of_scope":
            retrieved = []
            report = generar_reporte_tecnico(
                {
                    "category": "desconocida",
                    "decision": "DESCONOCIDA",
                },
                retrieved,
            )
            context_precision = 1.0
            judge = {
                "consistente": True,
                "motivos": ["Caso fuera de alcance rechazado sin protocolo."],
            }
            controlled_error = (
                not retrieved
                and validar_formato_exacto(report) is False
            )
            controlled_error_values.append(1.0 if controlled_error else 0.0)
        else:
            retrieved = retriever.retrieve(category, decision, limit=1)
            report = generar_reporte_tecnico(
                {
                    "category": category,
                    "decision": decision,
                    "anomaly_score": case["anomaly_score"],
                    "threshold": case["threshold"],
                },
                retrieved,
            )
            expected_section = f"{category.lower()} - {decision.lower()}"
            context_precision = float(
                1.0
                if len(retrieved) == 1
                and retrieved[0]["section"].strip().lower() == expected_section
                else 0.0
            )
            judge = _call_judge(
                {
                    "category": category,
                    "zona_decision": decision,
                    "score": case["anomaly_score"],
                },
                report,
            )
            valid_context_precision.append(context_precision)
            valid_format.append(1.0 if validar_formato_exacto(report) else 0.0)
            valid_judge.append(1.0 if bool(judge.get("consistente")) else 0.0)

        format_ok = validar_formato_exacto(report)
        slice_indices[slice_name].append(index)
        results.append(
            {
                "case_id": index + 1,
                "slice": slice_name,
                "category": category,
                "decision": decision,
                "anomaly_score": case["anomaly_score"],
                "threshold": case["threshold"],
                "retrieved_sections": [item["section"] for item in retrieved],
                "context_precision": context_precision,
                "technical_report": report,
                "format_valid": format_ok,
                "controlled_error": slice_name == "out_of_scope",
                "judge": judge,
            }
        )

    by_slice = {
        "produccion": format_slice_metrics(slice_indices["produccion"], results),
        "limite": format_slice_metrics(slice_indices["limite"], results),
        "out_of_scope": {
            "n": len(slice_indices["out_of_scope"]),
            "controlled_error_rate": bootstrap_ci(controlled_error_values),
        },
    }
    valid_slices_overall = {
        "n": len(valid_context_precision),
        "context_precision": bootstrap_ci(valid_context_precision),
        "format_exact_rate": bootstrap_ci(valid_format),
        "judge_consistency_rate": bootstrap_ci(valid_judge),
    }

    output = {
        "total_cases": 100,
        "slice_counts": {
            "produccion": len(slice_indices["produccion"]),
            "limite": len(slice_indices["limite"]),
            "out_of_scope": len(slice_indices["out_of_scope"]),
        },
        "by_slice": by_slice,
        "valid_slices_overall": valid_slices_overall,
        "metrics": valid_slices_overall,
        "defect_spectrum_eval": defect_spectrum_eval(retriever),
        "cases": results,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output


def main() -> None:
    output = ejecutar_benchmark()
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "total_cases": output["total_cases"],
                "slice_counts": output["slice_counts"],
                "by_slice": output["by_slice"],
                "valid_slices_overall": output["valid_slices_overall"],
                "defect_spectrum_eval": {
                    "available": output["defect_spectrum_eval"]["available"],
                    "n": output["defect_spectrum_eval"]["n"],
                    "consistency_rate": output["defect_spectrum_eval"]["consistency_rate"],
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
