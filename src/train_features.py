import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights

from .config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    RANDOM_STATE,
    SPLITS_DIR,
    resolve_project_path,
)
from .preprocessing import validate_image_path


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class FeatureExtractor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        backbone.eval()
        for parameter in backbone.parameters():
            parameter.requires_grad = False

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.conv1(images)
        features = self.bn1(features)
        features = self.relu(features)
        features = self.maxpool(features)
        features = self.layer1(features)
        layer2 = self.layer2(features)
        layer3 = self.layer3(layer2)
        layer3 = F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        combined = torch.cat((layer2, layer3), dim=1)
        return combined, layer2


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_feature_tensor(path: Path, img_size: int = 256) -> torch.Tensor:
    validate_image_path(path)
    with Image.open(path) as image:
        return pil_to_feature_tensor(image, img_size)


def pil_to_feature_tensor(image: Image.Image, img_size: int = 256) -> torch.Tensor:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.size != (img_size, img_size):
        rgb = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def add_spatial_coordinates(
    embeddings: np.ndarray,
    spatial_weight: float,
) -> np.ndarray:
    height, width, _ = embeddings.shape
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    y_grid = np.broadcast_to(ys, (height, width))[..., None]
    x_grid = np.broadcast_to(xs, (height, width))[..., None]
    coordinates = np.concatenate((y_grid, x_grid), axis=2) * spatial_weight
    return np.concatenate((embeddings, coordinates), axis=2).astype(np.float32)


def extract_patch_embeddings(
    path: Path,
    extractor: FeatureExtractor,
    device: torch.device,
    spatial_weight: float = 0.0,
) -> tuple[np.ndarray, tuple[int, int]]:
    tensor = load_feature_tensor(path).to(device)
    with torch.no_grad():
        features, _ = extractor(tensor)
    embeddings = features.squeeze(0).permute(1, 2, 0).cpu().numpy()
    embeddings = add_spatial_coordinates(embeddings, spatial_weight)
    grid_shape = (embeddings.shape[0], embeddings.shape[1])
    return embeddings.reshape(-1, embeddings.shape[-1]).astype(np.float32), grid_shape


def uniform_subsample(vectors: np.ndarray, max_vectors: int, seed: int) -> np.ndarray:
    if len(vectors) <= max_vectors:
        return vectors
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(vectors), size=max_vectors, replace=False))
    return vectors[indices]


def train_category(
    category: str,
    max_vectors: int = 15000,
    percentile: float = 95.0,
    spatial_weight: float = 0.5,
) -> dict:
    split_path = SPLITS_DIR / f"{category}_splits.json"
    if not split_path.exists():
        raise FileNotFoundError(
            f"Falta el split {split_path}. Ejecuta train_pca primero."
        )
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_paths = [resolve_project_path(path) for path in split["train"]]
    val_paths = [resolve_project_path(path) for path in split["val_good"]]
    if not train_paths or not val_paths:
        raise ValueError(f"El split de {category} no contiene train y val_good")

    device = select_device()
    extractor = FeatureExtractor().to(device)
    extractor.eval()
    memory_chunks = []
    for path in train_paths:
        embeddings, _ = extract_patch_embeddings(
            path, extractor, device, spatial_weight
        )
        memory_chunks.append(embeddings)
    memory = np.vstack(memory_chunks).astype(np.float32)
    memory = uniform_subsample(memory, max_vectors, RANDOM_STATE)

    neighbors = NearestNeighbors(n_neighbors=1, algorithm="auto", metric="euclidean")
    neighbors.fit(memory)

    val_scores = []
    for path in val_paths:
        embeddings, _ = extract_patch_embeddings(
            path, extractor, device, spatial_weight
        )
        distances, _ = neighbors.kneighbors(embeddings, return_distance=True)
        val_scores.append(float(np.max(distances)))
    threshold = float(np.percentile(np.asarray(val_scores, dtype=np.float32), percentile))

    artifact = {
        "memory": memory,
        "neighbors": neighbors,
        "threshold": threshold,
        "val_scores": np.asarray(val_scores, dtype=np.float32),
        "img_size": 256,
        "category": category,
        "percentile": percentile,
        "spatial_weight": spatial_weight,
        "backbone": "resnet18",
        "weights": "IMAGENET1K_V1",
        "feature_layers": ("layer2", "layer3"),
        "grid_size": 32,
        "embedding_dim": int(memory.shape[1]),
        "device": str(device),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / f"{category}_features.joblib"
    joblib.dump(artifact, artifact_path, compress=3)
    return {
        "category": category,
        "train": len(train_paths),
        "val_good": len(val_paths),
        "test": len(split["test"]),
        "memory_vectors": len(memory),
        "embedding_dim": int(memory.shape[1]),
        "threshold": threshold,
        "artifact": str(artifact_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena bancos de memoria con features transfer learning")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--max-vectors", type=int, default=15000)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--spatial-weight", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.max_vectors <= 0:
        parser.error("--max-vectors debe ser mayor que 0")
    if not 0 < args.percentile <= 100:
        parser.error("--percentile debe estar en (0, 100]")
    if args.spatial_weight < 0:
        parser.error("--spatial-weight debe ser mayor o igual que 0")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    print(f"Dispositivo: {select_device()}")
    for category in args.categories:
        try:
            result = train_category(
                category,
                args.max_vectors,
                args.percentile,
                args.spatial_weight,
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] {category}: {exc}")
            continue
        print(
            f"- {category}: train={result['train']}, val_good={result['val_good']}, "
            f"test={result['test']} (solo lectura), vectores={result['memory_vectors']}, "
            f"embedding={result['embedding_dim']}, umbral={result['threshold']:.8f}"
        )


if __name__ == "__main__":
    main()
