import base64
import io
import json
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import joblib
import matplotlib.cm as cm
import numpy as np
import torch
import os
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from .config import ARTIFACTS_DIR, CATEGORIES, PROJECT_ROOT
from .train_features import FeatureExtractor, pil_to_feature_tensor, select_device
from .train_features import add_spatial_coordinates
from .monitoring import build_drift_report
from .rag_copilot import (
    ManualRetriever,
    chunk_manual,
    generar_reporte_tecnico,
)


LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
log_lock = threading.Lock()
loaded_models: dict[str, dict] = {}
loaded_device: torch.device | None = None
loaded_extractors: dict[str, FeatureExtractor] = {}
loaded_sessions: dict[str, object] = {}
active_backend = os.getenv("INSPECTOR_BACKEND", "onnx_fp32")
manual_chunks = chunk_manual()
manual_retriever = ManualRetriever(manual_chunks)


def _load_models() -> None:
    global loaded_device, active_backend
    loaded_device = select_device()
    loaded_models.clear()
    loaded_extractors.clear()
    loaded_sessions.clear()

    for category in CATEGORIES:
        artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
        if not artifact_path.exists():
            continue
        artifact = joblib.load(artifact_path)
        loaded_models[category] = artifact
        if active_backend in {"onnx_fp32", "onnx_int8"}:
            try:
                import onnxruntime as ort
                model_name = (
                    "resnet18_extractor_int8.onnx"
                    if active_backend == "onnx_int8"
                    else "resnet18_extractor.onnx"
                )
                model_path = ARTIFACTS_DIR / model_name
                if not model_path.exists():
                    raise FileNotFoundError(model_path)
                loaded_sessions[category] = ort.InferenceSession(
                    str(model_path),
                    providers=["CPUExecutionProvider"],
                )
            except (ImportError, FileNotFoundError):
                active_backend = "pytorch"
        if active_backend == "pytorch" or not loaded_sessions:
            extractor = FeatureExtractor().to(loaded_device)
            extractor.eval()
            loaded_extractors[category] = extractor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _load_models()
    yield


app = FastAPI(
    title="MVtec Quality Inspector",
    description="ResNet18 feature-memory anomaly inspection API",
    lifespan=lifespan,
)


def _png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _read_and_validate_upload(upload: UploadFile) -> tuple[bytes, str]:
    filename = (upload.filename or "").strip()
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Formato no permitido. Use PNG, JPG o JPEG.",
        )
    content = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="La imagen excede 20 MB")
    if not content:
        raise HTTPException(status_code=400, detail="La imagen esta vacia")
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="La imagen no es valida") from exc
    return content, suffix


def _create_heatmap(
    original: Image.Image,
    patch_distances: np.ndarray,
) -> tuple[Image.Image, Image.Image]:
    grid = Image.fromarray(
        np.clip(patch_distances, 0, np.percentile(patch_distances, 99)).astype(np.float32)
    )
    grid_resized = grid.resize(original.size, Image.Resampling.BILINEAR)
    grid_array = np.asarray(grid_resized, dtype=np.float32)
    low = float(grid_array.min())
    span = float(grid_array.max() - low)
    if span <= 1e-12:
        normalized = np.zeros_like(grid_array)
    else:
        normalized = (grid_array - low) / span
    heatmap_rgba = cm.hot(normalized)
    heatmap = Image.fromarray(
        np.clip(heatmap_rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8),
        "RGB",
    )
    overlay = Image.blend(original.convert("RGB"), heatmap, alpha=0.55)
    return heatmap, overlay


def _append_log(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with log_lock:
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "models_loaded": sorted(loaded_models.keys()),
        "device": str(loaded_device) if loaded_device is not None else "not_loaded",
        "backend": active_backend,
    }


@app.post("/inspect")
async def inspect(
    file: UploadFile = File(...),
    category: str = Form(...),
    review_band_pct: float = Form(0.05),
    include_report: bool = Form(False),
) -> dict:
    started = time.perf_counter()
    category = category.lower().strip()
    if category not in CATEGORIES:
        raise HTTPException(status_code=400, detail="Categoria invalida")
    if category not in loaded_models:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no disponible para la categoria {category}",
        )
    if not 0.01 <= review_band_pct <= 0.15:
        raise HTTPException(
            status_code=400,
            detail="review_band_pct debe estar entre 0.01 y 0.15",
        )

    content, _ = _read_and_validate_upload(file)
    try:
        with Image.open(io.BytesIO(content)) as image:
            original = image.convert("RGB").resize(
                (256, 256), Image.Resampling.BILINEAR
            )
            tensor = pil_to_feature_tensor(image, 256).to(loaded_device)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="No se pudo procesar la imagen") from exc

    artifact = loaded_models[category]
    if active_backend in {"onnx_fp32", "onnx_int8"} and category in loaded_sessions:
        session = loaded_sessions[category]
        input_name = session.get_inputs()[0].name
        features = session.run(None, {input_name: tensor.cpu().numpy()})[0]
        embeddings = np.asarray(features).squeeze(0).transpose(1, 2, 0)
    else:
        extractor = loaded_extractors[category]
        with torch.no_grad():
            features, _ = extractor(tensor)
        embeddings = features.squeeze(0).permute(1, 2, 0).cpu().numpy()
    spatial_weight = float(artifact.get("spatial_weight", 0.0))
    embeddings = add_spatial_coordinates(embeddings, spatial_weight)
    grid_shape = (embeddings.shape[0], embeddings.shape[1])
    embeddings = embeddings.reshape(-1, embeddings.shape[-1]).astype(np.float32)
    distances, _ = artifact["neighbors"].kneighbors(embeddings, return_distance=True)
    patch_distances = distances[:, 0].reshape(grid_shape)
    anomaly_score = float(patch_distances.max())
    threshold = float(artifact["threshold"])

    lower = threshold * (1.0 - review_band_pct)
    upper = threshold * (1.0 + review_band_pct)
    if anomaly_score < lower:
        decision = "APROBADA"
    elif anomaly_score <= upper:
        decision = "REVISION_HUMANA"
    else:
        decision = "RECHAZADA"

    heatmap, overlay = _create_heatmap(original, patch_distances)
    original_base64 = _png_base64(original)
    heatmap_base64 = _png_base64(overlay)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    _append_log({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "score": anomaly_score,
        "zona_decision": decision,
        "latency_ms": latency_ms,
    })

    response_payload = {
        "category": category,
        "decision": decision,
        "anomaly_score": anomaly_score,
        "threshold": threshold,
        "latency_ms": latency_ms,
        "original_base64": original_base64,
        "heatmap_base64": heatmap_base64,
    }
    if include_report:
        retrieved_sections = manual_retriever.retrieve(
            category=category,
            decision=decision,
            limit=1,
        )
        response_payload["technical_report"] = generar_reporte_tecnico(
            {
                "category": category,
                "decision": decision,
                "anomaly_score": anomaly_score,
                "threshold": threshold,
                "latency_ms": latency_ms,
            },
            retrieved_sections,
        )
        response_payload["retrieved_manual_sections"] = retrieved_sections
    return response_payload


@app.get("/monitoring/drift")
async def monitoring_drift(
    category: str = "bottle",
    window_size: int = 30,
) -> dict:
    category = category.lower().strip()
    if category not in CATEGORIES:
        raise HTTPException(status_code=400, detail="Categoria invalida")
    try:
        return build_drift_report(category=category, window_size=window_size)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/metrics")
async def metrics() -> dict:
    if not LOG_PATH.exists():
        return {
            "total_inspections": 0,
            "approved_pct": 0.0,
            "human_review_pct": 0.0,
            "rejected_pct": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
        }

    records = []
    with log_lock:
        with LOG_PATH.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    total = len(records)
    if total == 0:
        return {
            "total_inspections": 0,
            "approved_pct": 0.0,
            "human_review_pct": 0.0,
            "rejected_pct": 0.0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "p99_latency_ms": 0.0,
        }

    decisions = [record.get("zona_decision") for record in records]
    latencies = np.asarray(
        [float(record.get("latency_ms", 0.0)) for record in records],
        dtype=np.float32,
    )
    return {
        "total_inspections": total,
        "approved_pct": round(decisions.count("APROBADA") / total * 100.0, 2),
        "human_review_pct": round(decisions.count("REVISION_HUMANA") / total * 100.0, 2),
        "rejected_pct": round(decisions.count("RECHAZADA") / total * 100.0, 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "p99_latency_ms": round(float(np.percentile(latencies, 99)), 3),
    }
