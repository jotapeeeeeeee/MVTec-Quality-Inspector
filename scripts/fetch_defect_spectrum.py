import json
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "external"
    / "defect_spectrum"
    / "captions_mvtec.json"
)
TARGET_CATEGORIES = ("bottle", "cable", "metal_nut")
MAX_EXAMPLES = 150
DEFECT_SPECTRUM_REVISION = "a00e814"


def extract_text(record: dict) -> str | None:
    for key in ("caption", "description", "text", "defect", "defect_type"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for value in record.values():
        if isinstance(value, dict):
            nested = extract_text(value)
            if nested:
                return nested
    return None


def identify_category(record: dict) -> str | None:
    serialized = json.dumps(record, ensure_ascii=False).lower()
    matches = [
        category
        for category in TARGET_CATEGORIES
        if category in serialized
    ]
    return matches[0] if len(matches) == 1 else None


def main() -> int:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        print(
            "No se pudo ejecutar la ingesta: instale el paquete opcional "
            "`pip install datasets`."
        )
        print(f"Detalle: {exc}")
        return 2

    revision = os.getenv("DEFECT_SPECTRUM_REVISION", DEFECT_SPECTRUM_REVISION)
    try:
        dataset = load_dataset(
            "DefectSpectrum/Defect_Spectrum",
            revision=revision,
            split="train",
            streaming=True,
        )
    except Exception as exc:
        print("No se pudo descargar Defect Spectrum.")
        print(f"Detalle: {exc}")
        return 3

    records = []
    try:
        for record in dataset:
            category = identify_category(record)
            caption = extract_text(record)
            if category and caption:
                metadata = {}
                for key, value in record.items():
                    if key in {"caption", "description", "text", "defect", "defect_type"}:
                        continue
                    if value is None or isinstance(value, (str, int, float, bool)):
                        metadata[key] = value
                records.append(
                    {
                        "category": category,
                        "caption": caption,
                        "metadata": metadata,
                    }
                )
            if len(records) >= MAX_EXAMPLES:
                break
    except Exception as exc:
        print("No se pudo procesar el flujo de Defect Spectrum.")
        print(f"Detalle: {exc}")
        return 4

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "source": "DefectSpectrum/Defect_Spectrum",
                "count": len(records),
                "categories": list(TARGET_CATEGORIES),
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(OUTPUT_PATH),
                "count": len(records),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
