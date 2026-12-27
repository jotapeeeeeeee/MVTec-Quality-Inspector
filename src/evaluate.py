import argparse
from pathlib import Path
from typing import Sequence

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from .config import ARTIFACTS_DIR, CATEGORIES, RAW_DATA_DIR, REPORTS_DIR
from .preprocessing import (
    load_and_transform,
    load_original_for_diagnostics,
    load_rgb_tensor,
    load_rgb_for_diagnostics,
)


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def mse_scores(paths: Sequence[Path], artifact: dict) -> np.ndarray:
    model = artifact["model"]
    mean = artifact["mean"]
    std = artifact["std"]
    img_size = artifact["img_size"]
    scores = []
    for path in paths:
        vector = load_and_transform(path, img_size, mean, std).reshape(1, -1)
        reconstructed = model.inverse_transform(model.transform(vector))
        scores.append(float(np.mean((vector - reconstructed) ** 2)))
    return np.asarray(scores, dtype=np.float32)


def cae_scores(
    paths: Sequence[Path],
    artifact: dict,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    import torch
    import torch.nn.functional as F

    from .train_cae import ConvAutoencoder, select_device

    device = select_device()
    model = ConvAutoencoder().to(device)
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    img_size = artifact["img_size"]
    scores = []
    reconstructions = []
    heatmaps = []

    with torch.no_grad():
        for path in paths:
            tensor = torch.from_numpy(load_rgb_tensor(path, img_size)).unsqueeze(0).to(device)
            reconstructed = model(tensor)
            pixel_error = torch.mean((tensor - reconstructed) ** 2, dim=1, keepdim=True)
            pooled = F.avg_pool2d(pixel_error, kernel_size=16, stride=8)
            scores.append(float(torch.amax(pooled).cpu()))
            reconstructions.append(
                reconstructed.squeeze(0).detach().cpu().permute(1, 2, 0).numpy()
            )
            heatmaps.append(
                pixel_error.squeeze(0).squeeze(0).detach().cpu().numpy()
            )
    return np.asarray(scores, dtype=np.float32), reconstructions, heatmaps


def feature_scores(
    paths: Sequence[Path],
    artifact: dict,
    backend: str = "pytorch",
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    from PIL import Image
    from .train_features import (
        FeatureExtractor,
        add_spatial_coordinates,
        extract_patch_embeddings,
        pil_to_feature_tensor,
        select_device,
    )

    device = select_device()
    extractor = None
    session = None
    if backend in {"onnx_fp32", "onnx_int8"}:
        import onnxruntime as ort
        model_name = (
            "resnet18_extractor_int8.onnx"
            if backend == "onnx_int8"
            else "resnet18_extractor.onnx"
        )
        model_path = ARTIFACTS_DIR / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Falta el extractor ONNX: {model_path}")
        session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
    else:
        extractor = FeatureExtractor().to(device)
        extractor.eval()
    neighbors = artifact["neighbors"]
    scores = []
    reconstructions = []
    heatmaps = []
    spatial_weight = float(artifact.get("spatial_weight", 0.0))

    for path in paths:
        if session is not None:
            with Image.open(path) as image:
                tensor = pil_to_feature_tensor(
                    image,
                    artifact["img_size"],
                )
            features = session.run(
                None,
                {input_name: tensor.numpy().astype(np.float32)},
            )[0]
            embeddings = np.asarray(features).squeeze(0).transpose(1, 2, 0)
            grid_shape = (embeddings.shape[0], embeddings.shape[1])
            embeddings = add_spatial_coordinates(embeddings, spatial_weight)
            embeddings = embeddings.reshape(-1, embeddings.shape[-1]).astype(np.float32)
        else:
            embeddings, grid_shape = extract_patch_embeddings(
                path,
                extractor,
                device,
                spatial_weight,
            )
        distances, _ = neighbors.kneighbors(embeddings, return_distance=True)
        patch_distances = distances[:, 0].reshape(grid_shape)
        scores.append(float(patch_distances.max()))
        reconstructions.append(load_rgb_for_diagnostics(path, artifact["img_size"]))
        heatmaps.append(patch_distances.astype(np.float32))
    return np.asarray(scores, dtype=np.float32), reconstructions, heatmaps


def classify_three_zones(scores: np.ndarray, threshold: float) -> np.ndarray:
    zones = np.empty(scores.shape[0], dtype=object)
    zones[scores < threshold * 0.85] = "APROBADA"
    zones[(scores >= threshold * 0.85) & (scores <= threshold * 1.15)] = "REVISION_HUMANA"
    zones[scores > threshold * 1.15] = "RECHAZADA"
    return zones


def evaluate_category(
    category: str,
    model_type: str = "pca",
    backend: str = "pytorch",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    artifact_path = {
        "pca": ARTIFACTS_DIR / f"{category}_pca.joblib",
        "cae": ARTIFACTS_DIR / f"{category}_cae.pt",
        "features": ARTIFACTS_DIR / f"{category}_features.joblib",
    }[model_type]
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Falta el artefacto {artifact_path}. Ejecuta primero train_pca."
        )
    if model_type == "pca":
        artifact = joblib.load(artifact_path)
    elif model_type == "features":
        artifact = joblib.load(artifact_path)
    else:
        import torch

        artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    threshold = float(artifact["threshold"])
    test_dir = RAW_DATA_DIR / category / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de prueba: {test_dir}")

    paths = []
    labels = []
    defect_types = []
    for folder in sorted(test_dir.iterdir()):
        if not folder.is_dir():
            continue
        defect_name = folder.name
        files = image_files(folder)
        for path in files:
            paths.append(path)
            labels.append(0 if defect_name == "good" else 1)
            defect_types.append(defect_name)

    if not paths:
        raise ValueError(f"No hay imagenes de prueba para {category}")

    if model_type == "pca":
        scores = mse_scores(paths, artifact)
        reconstructions = []
        heatmaps = []
    elif model_type == "cae":
        scores, reconstructions, heatmaps = cae_scores(paths, artifact)
    else:
        scores, reconstructions, heatmaps = feature_scores(
            paths,
            artifact,
            backend,
        )
    labels_array = np.asarray(labels, dtype=np.int32)
    binary_predictions = (scores > threshold).astype(np.int32)
    zones = classify_three_zones(scores, threshold)

    roc_auc = (
        float(roc_auc_score(labels_array, scores))
        if len(np.unique(labels_array)) == 2
        else float("nan")
    )
    global_metrics = {
        "scope": "global",
        "category": category,
        "defect_type": "ALL",
        "num_samples": len(paths),
        "mse_mean": float(scores.mean()),
        "mse_max": float(scores.max()),
        "detection_recall": float(recall_score(labels_array, binary_predictions, zero_division=0)),
        "roc_auc": roc_auc,
        "f1": float(f1_score(labels_array, binary_predictions, zero_division=0)),
        "precision": float(precision_score(labels_array, binary_predictions, zero_division=0)),
        "human_review_pct": float(np.mean(zones == "REVISION_HUMANA") * 100),
    }
    rows = [global_metrics]

    for defect in sorted(set(defect_types) - {"good"}):
        mask = np.asarray([value == defect for value in defect_types])
        defect_scores = scores[mask]
        defect_predictions = binary_predictions[mask]
        rows.append({
            "scope": "defect",
            "category": category,
            "defect_type": defect,
            "num_samples": int(mask.sum()),
            "mse_mean": float(defect_scores.mean()),
            "mse_max": float(defect_scores.max()),
            "detection_recall": float(recall_score(
                np.ones(mask.sum(), dtype=np.int32),
                defect_predictions,
                zero_division=0,
            )),
            "roc_auc": float("nan"),
            "f1": float("nan"),
            "precision": float("nan"),
            "human_review_pct": float(np.mean(zones[mask] == "REVISION_HUMANA") * 100),
        })

    return pd.DataFrame(rows), scores, labels_array, {
        "threshold": threshold,
        "paths": paths,
        "defect_types": defect_types,
        "zones": zones,
        "artifact": artifact,
        "reconstructions": reconstructions,
        "heatmaps": heatmaps,
        "model_type": model_type,
    }


def plot_phase2_diagnostics(category_results: dict, output_path: Path) -> None:
    difficult_defects = {"scratch", "cable_swap", "poke_insulation"}
    examples = []
    for category, result in category_results.items():
        paths = result["details"]["paths"]
        defect_types = result["details"]["defect_types"]
        reconstructions = result["details"]["reconstructions"]
        heatmaps = result["details"]["heatmaps"]
        scores = result["scores"]
        matching = [
            index
            for index, defect_type in enumerate(defect_types)
            if defect_type in difficult_defects
        ]
        if matching:
            index = max(matching, key=lambda item: float(scores[item]))
        else:
            index = int(np.argmax(scores))
        examples.append((
            category,
            defect_types[index],
            load_rgb_for_diagnostics(paths[index], result["details"]["artifact"]["img_size"]),
            reconstructions[index],
            heatmaps[index],
        ))

    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 4 * len(examples)))
    if len(examples) == 1:
        axes = np.asarray([axes])
    for row, (category, defect_type, original, reconstructed, heatmap) in enumerate(examples):
        panels = (
            (original, "Original"),
            (reconstructed, "Reconstruccion"),
            (heatmap, "Mapa de calor"),
        )
        for column, (image, title) in enumerate(panels):
            ax = axes[row, column]
            if column == 2:
                ax.imshow(image, cmap="hot")
            else:
                ax.imshow(np.clip(image, 0, 1))
            ax.set_title(f"{category} - {defect_type} - {title}")
            ax.axis("off")

    fig.suptitle("Fase 2 - Defectos dificiles", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_diagnostics(category_results: dict, output_path: Path) -> None:
    fig = plt.figure(figsize=(16, 11))
    gs = fig.add_gridspec(4, 3)

    for column, (category, result) in enumerate(category_results.items()):
        if column >= 3:
            break
        ax = fig.add_subplot(gs[0, column])
        scores = result["scores"]
        labels = result["labels"]
        threshold = result["details"]["threshold"]
        ax.hist(scores[labels == 0], bins=20, alpha=0.65, label="good", color="tab:blue")
        ax.hist(scores[labels == 1], bins=20, alpha=0.65, label="defecto", color="tab:red")
        ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label="umbral")
        ax.set_title(category)
        ax.set_xlabel("MSE")
        ax.set_ylabel("Frecuencia")
        ax.legend(fontsize=8)

    examples = []
    for category, result in category_results.items():
        paths = result["details"]["paths"]
        labels = result["labels"]
        scores = result["scores"]
        defect_indices = np.flatnonzero(labels == 1)
        index = int(defect_indices[np.argmax(scores[defect_indices])]) if defect_indices.size else int(np.argmax(scores))
        examples.append((category, paths[index], result["details"]["artifact"]))

    for row, (category, path, artifact) in enumerate(examples[:3], start=1):
        img_size = artifact["img_size"]
        original = load_original_for_diagnostics(path, img_size)
        standardized = load_and_transform(
            path, img_size, artifact["mean"], artifact["std"]
        ).reshape(1, -1)
        model = artifact["model"]
        reconstructed_standardized = model.inverse_transform(model.transform(standardized))
        reconstructed = (
            reconstructed_standardized.reshape(img_size, img_size)
            * artifact["std"].reshape(img_size, img_size)
            + artifact["mean"].reshape(img_size, img_size)
        )
        reconstructed = np.clip(reconstructed, 0, 1)
        difference = np.abs(original - reconstructed)

        panels = (
            (original, "Original"),
            (reconstructed, "Reconstruida PCA"),
            (difference, "Diferencia absoluta"),
        )
        for column, (image, title) in enumerate(panels):
            ax = fig.add_subplot(gs[row, column])
            ax.imshow(image, cmap="gray" if column < 2 else "hot")
            ax.set_title(f"{category} - {title}")
            ax.axis("off")

    fig.suptitle("Fase 1 - Diagnostico PCA MVTec AD", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_phase3_diagnostics(category_results: dict, output_path: Path) -> None:
    difficult_defects = {"cable_swap", "poke_insulation", "scratch"}
    examples = []
    for category, result in category_results.items():
        paths = result["details"]["paths"]
        defect_types = result["details"]["defect_types"]
        heatmaps = result["details"]["heatmaps"]
        scores = result["scores"]
        matching = [
            index
            for index, defect_type in enumerate(defect_types)
            if defect_type in difficult_defects
        ]
        if matching:
            index = max(matching, key=lambda item: float(scores[item]))
        else:
            index = int(np.argmax(scores))
        examples.append((
            category,
            defect_types[index],
            load_rgb_for_diagnostics(paths[index], result["details"]["artifact"]["img_size"]),
            heatmaps[index],
        ))

    fig, axes = plt.subplots(len(examples), 2, figsize=(10, 4 * len(examples)))
    if len(examples) == 1:
        axes = np.asarray([axes])
    for row, (category, defect_type, original, heatmap) in enumerate(examples):
        panels = (
            (np.clip(original, 0, 1), "Original"),
            (heatmap, "Distancia de embeddings"),
        )
        for column, (image, title) in enumerate(panels):
            ax = axes[row, column]
            ax.imshow(image, cmap="hot" if column == 1 else None)
            ax.set_title(f"{category} - {defect_type} - {title}")
            ax.axis("off")

    fig.suptitle("Fase 3 - Transfer Learning con ResNet18", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalua modelos PCA, CAE o features MVTec AD")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--model-type", choices=("pca", "cae", "features"), default="pca")
    parser.add_argument(
        "--backend",
        choices=("pytorch", "onnx_fp32", "onnx_int8"),
        default="pytorch",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    frames = []
    category_results = {}
    print("Metricas globales y por defecto:")
    for category in args.categories:
        try:
            frame, scores, labels, details = evaluate_category(
                category,
                args.model_type,
                args.backend,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] {category}: {exc}")
            continue
        frames.append(frame)
        category_results[category] = {
            "scores": scores,
            "labels": labels,
            "details": details,
        }
        print(frame.to_string(index=False))

    if not frames:
        raise SystemExit("No se pudo evaluar ninguna categoria")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = {
        "pca": REPORTS_DIR / "slice_metrics.csv",
        "cae": REPORTS_DIR / "slice_metrics_cae.csv",
        "features": (
            REPORTS_DIR / "slice_metrics_features_opt.csv"
            if args.backend != "pytorch"
            else REPORTS_DIR / "slice_metrics_features.csv"
        ),
    }[args.model_type]
    pd.concat(frames, ignore_index=True).to_csv(metrics_path, index=False)

    diagnostic_path = {
        "pca": REPORTS_DIR / "fase1_diagnostico.png",
        "cae": REPORTS_DIR / "fase2_diagnostico.png",
        "features": REPORTS_DIR / "fase3_diagnostico.png",
    }[args.model_type]
    if args.model_type == "pca":
        plot_diagnostics(category_results, diagnostic_path)
    elif args.model_type == "cae":
        plot_phase2_diagnostics(category_results, diagnostic_path)
    else:
        plot_phase3_diagnostics(category_results, diagnostic_path)
    print(f"\nMetricas guardadas en: {metrics_path}")
    print(f"Diagnostico guardado en: {diagnostic_path}")


if __name__ == "__main__":
    main()
