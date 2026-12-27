from pathlib import Path

from fastapi.testclient import TestClient

from src.api import app
from src.judge_eval import validar_formato_exacto


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def first_bottle_good_image() -> Path:
    good_dir = PROJECT_ROOT / "data" / "raw" / "bottle" / "test" / "good"
    images = sorted(
        path
        for path in good_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not images:
        raise AssertionError("No existe una imagen buena de botella para la prueba E2E.")
    return images[0]


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["backend"] == "onnx_fp32"


def test_inspect_good_bottle_with_rag_report():
    image_path = first_bottle_good_image()
    with TestClient(app) as client:
        with image_path.open("rb") as image:
            response = client.post(
                "/inspect",
                files={"file": (image_path.name, image, "image/png")},
                data={
                    "category": "bottle",
                    "review_band_pct": "0.05",
                    "include_report": "true",
                },
            )

    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "APROBADA"
    assert "technical_report" in body
    assert validar_formato_exacto(body["technical_report"]) is True
    assert len(body["retrieved_manual_sections"]) == 1
    assert body["retrieved_manual_sections"][0]["section"] == "bottle - APROBADA"


def test_invalid_category_is_controlled():
    image_path = first_bottle_good_image()
    with TestClient(app) as client:
        with image_path.open("rb") as image:
            response = client.post(
                "/inspect",
                files={"file": (image_path.name, image, "image/png")},
                data={
                    "category": "categoria_inexistente",
                    "review_band_pct": "0.05",
                    "include_report": "true",
                },
            )

    assert response.status_code in {400, 422}


def test_monitoring_drift_structure():
    with TestClient(app) as client:
        response = client.get(
            "/monitoring/drift",
            params={"category": "bottle", "window_size": 30},
        )

    assert response.status_code == 200
    body = response.json()
    assert set(("drift", "operational", "ml", "timeseries", "reference_scores")).issubset(body)
    assert "drift_status" in body["drift"]
