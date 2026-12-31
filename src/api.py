from __future__ import annotations

import base64
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
import io
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image
from starlette.concurrency import run_in_threadpool

from .config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    MAX_METRICS_RECORDS,
    MAX_UPLOAD_BYTES,
    PROJECT_ROOT,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from .monitoring import build_drift_report, latency_percentiles
from .preprocessing import validate_image_bytes
from .rag_copilot import (
    ManualRetriever,
    chunk_manual,
    generar_reporte_tecnico,
)


logger = logging.getLogger(__name__)
LOG_PATH = PROJECT_ROOT / "logs" / "predictions.jsonl"
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS
log_lock = threading.Lock()
loaded_models: dict[str, dict[str, Any]] = {}
loaded_device: Any = None
loaded_extractors: dict[str, Any] = {}
loaded_sessions: dict[str, Any] = {}
active_backend = os.getenv("INSPECTOR_BACKEND", "onnx_fp32")
manual_chunks = chunk_manual()
manual_retriever = ManualRetriever(manual_chunks)


def _load_models() -> None:
    global loaded_device, active_backend
    loaded_models.clear()
    loaded_extractors.clear()
    loaded_sessions.clear()

    try:
        import joblib
    except ImportError:
        logger.warning("joblib no instalado; omitiendo carga de artefactos.")
        loaded_device = "cpu"
        return

    try:
        from .train_features import select_device

        loaded_device = select_device()
    except ImportError:
        loaded_device = "cpu"

    for category in CATEGORIES:
        artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
        if not artifact_path.exists():
            continue
        try:
            loaded_models[category] = joblib.load(artifact_path)
        except Exception as exc:
            logger.warning("No se pudo cargar %s (%s); omitiendo.", artifact_path.name, exc)

    if not loaded_models:
        return

    shared_session = None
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
            shared_session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            logger.warning("Backend ONNX no disponible (%s); usando PyTorch.", exc)
            active_backend = "pytorch"

    if shared_session is not None:
        for category in loaded_models:
            loaded_sessions[category] = shared_session
    else:
        try:
            from .train_features import FeatureExtractor

            shared_extractor = FeatureExtractor().to(loaded_device)
            shared_extractor.eval()
            for category in loaded_models:
                loaded_extractors[category] = shared_extractor
        except Exception as exc:
            logger.warning("Extractor PyTorch no disponible (%s); deshabilitando modelos.", exc)
            loaded_models.clear()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _ = app
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    await run_in_threadpool(_load_models)
    yield


app = FastAPI(
    title="MVtec Quality Inspector",
    description="ResNet18 feature-memory anomaly inspection API",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response: Response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Cache-Control", "no-store")
    return response


def _png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _read_and_validate_upload(upload: UploadFile) -> tuple[bytes, str]:
    safe_name = Path((upload.filename or "").strip()).name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Formato no permitido. Use PNG, JPG o JPEG.",
        )
    content = upload.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="La imagen excede 20 MB")
    if not content:
        raise HTTPException(status_code=400, detail="La imagen esta vacia")
    try:
        validate_image_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return content, suffix


def _create_heatmap_overlay(
    original: Image.Image,
    patch_distances: Any,
) -> Image.Image:
    import matplotlib
    import numpy as np

    clipped = np.clip(
        patch_distances, 0, np.percentile(patch_distances, 99)
    ).astype(np.float32)
    grid = Image.fromarray(clipped)
    grid_resized = grid.resize(original.size, Image.Resampling.BILINEAR)
    grid_array = np.asarray(grid_resized, dtype=np.float32)
    low = float(grid_array.min())
    span = float(grid_array.max() - low)
    normalized = np.zeros_like(grid_array) if span <= 1e-12 else (grid_array - low) / span
    heatmap_rgba = matplotlib.colormaps["hot"](normalized)
    heatmap = Image.fromarray(
        np.clip(heatmap_rgba[:, :, :3] * 255.0, 0, 255).astype(np.uint8)
    )
    return Image.blend(original.convert("RGB"), heatmap.convert("RGB"), alpha=0.55)


def _append_log(record: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with log_lock, LOG_PATH.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _run_inspection_sync(
    content: bytes,
    category: str,
    review_band_pct: float,
    include_report: bool,
    started: float,
) -> dict:
    import numpy as np
    import torch

    from .train_features import add_spatial_coordinates, pil_to_feature_tensor

    try:
        with Image.open(io.BytesIO(content)) as image:
            original = image.convert("RGB").resize(
                (256, 256), Image.Resampling.BILINEAR
            )
        tensor = pil_to_feature_tensor(original, 256)
        if isinstance(loaded_device, torch.device):
            tensor = tensor.to(loaded_device)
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

    overlay = _create_heatmap_overlay(original, patch_distances)
    original_base64 = _png_base64(original)
    heatmap_base64 = _png_base64(overlay)
    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    _append_log({
        "timestamp": datetime.now(UTC).isoformat(),
        "category": category,
        "score": anomaly_score,
        "zona_decision": decision,
        "latency_ms": latency_ms,
    })

    response_payload: dict[str, Any] = {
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
    file: Annotated[UploadFile, File(...)],
    category: Annotated[str, Form(...)],
    review_band_pct: Annotated[float, Form()] = 0.05,
    include_report: Annotated[bool, Form()] = False,
) -> dict:
    started = time.perf_counter()
    category = category.lower().strip()
    if category not in CATEGORIES:
        raise HTTPException(status_code=400, detail="Categoria invalida")
    if not 0.01 <= review_band_pct <= 0.15:
        raise HTTPException(
            status_code=400,
            detail="review_band_pct debe estar entre 0.01 y 0.15",
        )
    content, _ = await run_in_threadpool(_read_and_validate_upload, file)
    if category not in loaded_models:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo no disponible para la categoria {category}",
        )
    return await run_in_threadpool(
        _run_inspection_sync,
        content,
        category,
        review_band_pct,
        include_report,
        started,
    )


@app.get("/monitoring/drift")
async def monitoring_drift(
    category: str = "bottle",
    window_size: int = 30,
) -> dict:
    category = category.lower().strip()
    if category not in CATEGORIES:
        raise HTTPException(status_code=400, detail="Categoria invalida")
    preloaded_ref = None
    if category in loaded_models:
        val_scores = loaded_models[category].get("val_scores")
        if val_scores is not None:
            preloaded_ref = (
                val_scores.reshape(-1).tolist()
                if hasattr(val_scores, "reshape")
                else list(val_scores)
            )
    try:
        return await run_in_threadpool(
            build_drift_report,
            category,
            window_size,
            preloaded_ref,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _compute_metrics_sync() -> dict:
    empty_metrics = {
        "total_inspections": 0,
        "approved_pct": 0.0,
        "human_review_pct": 0.0,
        "rejected_pct": 0.0,
        "p50_latency_ms": 0.0,
        "p95_latency_ms": 0.0,
        "p99_latency_ms": 0.0,
    }
    if not LOG_PATH.exists():
        return empty_metrics

    records: deque[dict] = deque(maxlen=MAX_METRICS_RECORDS)
    with log_lock, LOG_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    total = len(records)
    if total == 0:
        return empty_metrics

    decisions = [record.get("zona_decision") for record in records]
    pcts = latency_percentiles([float(record.get("latency_ms", 0.0)) for record in records])
    return {
        "total_inspections": total,
        "approved_pct": round(decisions.count("APROBADA") / total * 100.0, 2),
        "human_review_pct": round(decisions.count("REVISION_HUMANA") / total * 100.0, 2),
        "rejected_pct": round(decisions.count("RECHAZADA") / total * 100.0, 2),
        "p50_latency_ms": pcts["p50"],
        "p95_latency_ms": pcts["p95"],
        "p99_latency_ms": pcts["p99"],
    }


@app.get("/metrics")
async def metrics() -> dict:
    return await run_in_threadpool(_compute_metrics_sync)
