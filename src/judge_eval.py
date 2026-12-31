import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import random
import re

from .rag_copilot import (
    ManualRetriever,
    chunk_manual,
    generar_reporte_tecnico,
    openai_json_chat,
)


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
REPORT_PATH = PROJECT_ROOT / "reports" / "judge_audit.json"


def validar_formato_exacto(reporte: dict) -> bool:
    if not isinstance(reporte, dict):
        return False

    actions = reporte.get("actions")
    if isinstance(actions, list):
        if len(actions) != 3:
            return False
        if any(not isinstance(action, str) or not action.strip() for action in actions):
            return False
    elif isinstance(actions, str):
        bullet_lines = [
            line.strip()
            for line in actions.splitlines()
            if line.strip().startswith(("-", "*"))
        ]
        if len(bullet_lines) != 3:
            return False
    else:
        return False

    safety = reporte.get("safety")
    if not isinstance(safety, str) or not safety.strip():
        return False

    rendered = json.dumps(reporte, ensure_ascii=False).lower()
    redundant_patterns = (
        r"(puntaje|umbral|score|threshold)[^\n,}]*\d",
        r"\d+\.\d{4,}",
    )
    return not any(re.search(pattern, rendered) for pattern in redundant_patterns)


def _call_judge(contexto: dict, reporte: dict) -> dict:
    if not os.getenv("OPENAI_API_KEY"):
        return evaluar_consistencia_factual(contexto, reporte)

    prompt = (
        "Evalúa consistencia factual local. Responde únicamente JSON con "
        "consistente, score, motivos, categoria_coincide, decision_coincide, "
        "cifras_coinciden.\n"
        f"CONTEXTO={json.dumps(contexto, ensure_ascii=False)}\n"
        f"REPORTE={json.dumps(reporte, ensure_ascii=False)}"
    )
    try:
        return openai_json_chat(
            system_prompt=(
                "Eres un juez factual local. No infieras datos ausentes "
                "y verifica categoría, decisión y cifras."
            ),
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=180,
        )
    except Exception as exc:
        logger.warning("Fallo consulta LLM en juez factual; usando juez determinista: %s", exc)
        return evaluar_consistencia_factual(contexto, reporte)


def evaluar_consistencia_factual(contexto: dict, reporte: dict) -> dict:
    category = str(contexto.get("category", "")).lower()
    decision = str(contexto.get("zona_decision", contexto.get("decision", "")))
    score = contexto.get("score", contexto.get("anomaly_score"))
    text = json.dumps(reporte, ensure_ascii=False).lower()

    category_matches = bool(category) and category in text
    decision_matches = bool(decision) and decision.lower() in text
    score_matches = True
    if score is not None:
        rendered_score = f"{float(score):.6f}"
        numeric_claims_in_report = bool(re.search(r"-?\d+(?:\.\d+)?", text))
        score_matches = rendered_score in text or not numeric_claims_in_report

    consistent = category_matches and decision_matches and score_matches
    motivos = []
    if not category_matches:
        motivos.append("La categoría no coincide.")
    if not decision_matches:
        motivos.append("La decisión no coincide.")
    if not score_matches:
        motivos.append("La cifra del puntaje no coincide.")
    if consistent:
        motivos.append("La categoría, decisión y cifras coinciden con el contexto.")

    return {
        "consistente": consistent,
        "score": 1.0 if consistent else 0.0,
        "motivos": motivos,
        "categoria_coincide": category_matches,
        "decision_coincide": decision_matches,
        "cifras_coinciden": score_matches,
        "mode": "offline",
    }


def spot_check(sample_rate: float = 0.25) -> dict:
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError("sample-rate debe estar entre 0 y 1")
    if not LOG_PATH.exists():
        return {"sample_rate": sample_rate, "total_records": 0, "audited": 0, "results": []}

    records = []
    with LOG_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    rng = random.Random(42)  # noqa: S311
    sample = [
        record
        for record in records
        if rng.random() <= sample_rate
    ]
    chunks = chunk_manual()
    retriever = ManualRetriever(chunks)
    audited = []

    for record in sample:
        category = str(record.get("category", ""))
        decision = str(record.get("zona_decision", ""))
        inspection = {
            "category": category,
            "decision": decision,
            "anomaly_score": record.get("score", 0.0),
            "threshold": record.get("threshold", 0.0),
        }
        retrieved = retriever.retrieve(category, decision, limit=1)
        report = generar_reporte_tecnico(inspection, retrieved)
        evaluation = _call_judge(record, report)
        audited.append(
            {
                "timestamp": record.get("timestamp"),
                "category": category,
                "decision": decision,
                "report": report,
                "evaluation": evaluation,
            }
        )

    output = {
        "sample_rate": sample_rate,
        "total_records": len(records),
        "audited": len(audited),
        "consistent": sum(
            1
            for item in audited
            if item["evaluation"].get("consistente") is True
        ),
        "results": audited,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output


async def ejecutar_spot_check_async(sample_rate: float = 0.25) -> dict:
    return await asyncio.to_thread(spot_check, sample_rate)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audita spot-checking de reportes del copiloto"
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=0.25,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(ejecutar_spot_check_async(args.sample_rate))
    print(
        json.dumps(
            {
                "report": str(REPORT_PATH),
                "total_records": result["total_records"],
                "audited": result["audited"],
                "consistent": result["consistent"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
