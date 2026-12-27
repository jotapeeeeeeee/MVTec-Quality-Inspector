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
DECISIONS = ("APROBADA", "REVISION_HUMANA", "RECHAZADA")


def generar_casos_100() -> list[dict]:
    cases = []

    for category_index, category in enumerate(CATEGORIES):
        for index in range(25):
            decision = DECISIONS[(index + category_index) % len(DECISIONS)]
            base_threshold = 4.0
            if decision == "APROBADA":
                score = 3.5
            elif decision == "REVISION_HUMANA":
                score = base_threshold
            else:
                score = 5.0
            cases.append(
                {
                    "slice": "produccion",
                    "category": category,
                    "decision": decision,
                    "anomaly_score": score,
                    "threshold": base_threshold,
                    "expected_error": None,
                }
            )

    for index in range(15):
        category = CATEGORIES[index % len(CATEGORIES)]
        offset = 0.95 if index % 2 == 0 else 1.05
        threshold = 4.0
        score = threshold * offset
        cases.append(
            {
                "slice": "limite",
                "category": category,
                "decision": "REVISION_HUMANA",
                "anomaly_score": score,
                "threshold": threshold,
                "expected_error": None,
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
                "expected_error": "Categoria invalida",
            }
        )

    return cases[:100]


def bootstrap_ci(values: list[float], iterations: int = 500) -> dict:
    if not values:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}

    rng = random.Random(42)
    means = []
    for _ in range(iterations):
        sample = [
            values[rng.randrange(len(values))]
            for _ in range(len(values))
        ]
        means.append(sum(sample) / len(sample))
    means.sort()

    def percentile(percentile_value: float) -> float:
        index = int(round((len(means) - 1) * percentile_value))
        return means[max(0, min(index, len(means) - 1))]

    return {
        "mean": round(sum(values) / len(values), 6),
        "ci95_low": round(percentile(0.025), 6),
        "ci95_high": round(percentile(0.975), 6),
    }


def ejecutar_benchmark() -> dict:
    cases = generar_casos_100()
    chunks = chunk_manual()
    retriever = ManualRetriever(chunks)
    results = []

    context_precision_values = []
    format_values = []
    judge_values = []
    slice_counts = {"produccion": 0, "limite": 0, "out_of_scope": 0}

    for index, case in enumerate(cases, start=1):
        category = str(case["category"])
        decision = str(case["decision"])
        slice_name = str(case["slice"])
        slice_counts[slice_name] += 1

        if slice_name == "out_of_scope":
            retrieved = []
            report = generar_reporte_tecnico(
                {
                    "category": category,
                    "decision": decision,
                    "anomaly_score": case["anomaly_score"],
                    "threshold": case["threshold"],
                },
                retrieved,
            )
            context_precision = 1.0
            judge_context = {
                "category": category,
                "zona_decision": decision,
                "score": case["anomaly_score"],
            }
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
            judge_context = {
                "category": category,
                "zona_decision": decision,
                "score": case["anomaly_score"],
            }

        format_ok = validar_formato_exacto(report)
        judge = _call_judge(judge_context, report)
        judge_ok = bool(judge.get("consistente"))

        context_precision_values.append(context_precision)
        format_values.append(1.0 if format_ok else 0.0)
        judge_values.append(1.0 if judge_ok else 0.0)

        results.append(
            {
                "case_id": index,
                "slice": slice_name,
                "category": category,
                "decision": decision,
                "anomaly_score": case["anomaly_score"],
                "threshold": case["threshold"],
                "retrieved_sections": [item["section"] for item in retrieved],
                "context_precision": context_precision,
                "technical_report": report,
                "format_valid": format_ok,
                "judge": judge,
            }
        )

    output = {
        "total_cases": len(results),
        "slice_counts": slice_counts,
        "metrics": {
            "context_precision": bootstrap_ci(context_precision_values),
            "format_exact_rate": bootstrap_ci(format_values),
            "judge_consistency_rate": bootstrap_ci(judge_values),
        },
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
                "metrics": output["metrics"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
