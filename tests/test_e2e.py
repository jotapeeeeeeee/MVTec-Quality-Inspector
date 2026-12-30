import io
from pathlib import Path
import pytest
from PIL import Image

from src.api import app, loaded_models
from src.judge_eval import validar_formato_exacto


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_test_client():
    try:
        from fastapi.testclient import TestClient
    except RuntimeError as exc:
        pytest.skip(f"TestClient requiere httpx instalado: {exc}")
    return TestClient(app)


def bottle_image_payload() -> tuple[str, bytes, bool]:
    """Return (filename, png_bytes, is_real_good_sample)."""
    good_dir = PROJECT_ROOT / "data" / "raw" / "bottle" / "test" / "good"
    images = sorted(
        path
        for path in good_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ) if good_dir.exists() else []
    if images:
        return images[0].name, images[0].read_bytes(), True

    synthetic = Image.new("RGB", (256, 256), color=(180, 185, 190))
    buf = io.BytesIO()
    synthetic.save(buf, format="PNG")
    return "synthetic_bottle.png", buf.getvalue(), False


def test_health():
    with _get_test_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "DENY"
    body = response.json()
    assert body["status"] == "ok"
    assert body["backend"] in {"onnx_fp32", "onnx_int8", "pytorch"}


def test_inspect_bottle_with_rag_report():
    name, payload, is_real = bottle_image_payload()
    with _get_test_client() as client:
        if "bottle" not in loaded_models:
            pytest.skip("Artefactos ML no cargados en este entorno")
        response = client.post(
            "/inspect",
            files={"file": (name, io.BytesIO(payload), "image/png")},
            data={
                "category": "bottle",
                "review_band_pct": "0.05",
                "include_report": "true",
            },
        )

    assert response.status_code == 200
    body = response.json()
    if is_real:
        assert body["decision"] == "APROBADA"
    else:
        assert body["decision"] in {"APROBADA", "REVISION_HUMANA", "RECHAZADA"}
    assert "technical_report" in body
    assert validar_formato_exacto(body["technical_report"]) is True
    assert len(body["retrieved_manual_sections"]) == 1
    assert body["retrieved_manual_sections"][0]["section"].startswith("bottle - ")


def test_invalid_category_is_controlled():
    name, payload, _ = bottle_image_payload()
    with _get_test_client() as client:
        response = client.post(
            "/inspect",
            files={"file": (name, io.BytesIO(payload), "image/png")},
            data={
                "category": "categoria_inexistente",
                "review_band_pct": "0.05",
                "include_report": "true",
            },
        )

    assert response.status_code in {400, 422}


def test_monitoring_drift_structure():
    with _get_test_client() as client:
        if "bottle" not in loaded_models:
            pytest.skip("Artefacto de referencia no cargado en este entorno")
        response = client.get(
            "/monitoring/drift",
            params={"category": "bottle", "window_size": 30},
        )

    assert response.status_code == 200
    body = response.json()
    assert {"drift", "operational", "ml", "timeseries", "reference_scores"}.issubset(body)
    assert "drift_status" in body["drift"]
