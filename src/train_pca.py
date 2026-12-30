import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from .config import (
    ARTIFACTS_DIR,
    CATEGORIES,
    DEFAULT_IMG_SIZE,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_DATA_DIR,
    SPLITS_DIR,
)
from .preprocessing import load_many


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _to_portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def image_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def test_image_files(test_dir: Path) -> list[Path]:
    if not test_dir.exists():
        return []
    return sorted(
        path
        for path in test_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def train_category(
    category: str,
    img_size: int,
    n_components: float,
    percentile: float,
) -> dict:
    good_dir = RAW_DATA_DIR / category / "train" / "good"
    if not good_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta requerida: {good_dir}")

    good_files = image_files(good_dir)
    if len(good_files) < 2:
        raise ValueError(f"Se necesitan al menos 2 imagenes buenas en {good_dir}")

    train_paths, val_paths = train_test_split(
        good_files,
        test_size=0.15,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_doc = {
        "category": category,
        "random_state": RANDOM_STATE,
        "train": [_to_portable_path(path) for path in train_paths],
        "val_good": [_to_portable_path(path) for path in val_paths],
        "test": [
            _to_portable_path(path)
            for path in test_image_files(RAW_DATA_DIR / category / "test")
        ],
    }
    split_path = SPLITS_DIR / f"{category}_splits.json"
    split_path.write_text(json.dumps(split_doc, indent=2) + "\n", encoding="utf-8")

    train_matrix, _ = load_many(train_paths, img_size)
    mean = train_matrix.mean(axis=0).astype(np.float32)
    std = train_matrix.std(axis=0).astype(np.float32)
    # Constant or numerically dead pixels must not receive an enormous
    # standardized value because of division by a near-zero variance.
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    train_standardized = (train_matrix - mean) / std
    val_matrix, _ = load_many(val_paths, img_size, mean, std)

    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(train_standardized)
    val_reconstructed = pca.inverse_transform(pca.transform(val_matrix))
    val_mse = np.mean((val_matrix - val_reconstructed) ** 2, axis=1)
    threshold = float(np.percentile(val_mse, percentile))

    artifact = {
        "model": pca,
        "mean": mean,
        "std": std,
        "threshold": threshold,
        "img_size": img_size,
        "n_components": pca.n_components_,
        "explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
        "category": category,
        "percentile": percentile,
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = ARTIFACTS_DIR / f"{category}_pca.joblib"
    joblib.dump(artifact, artifact_path)

    return {
        "category": category,
        "train": len(train_paths),
        "val_good": len(val_paths),
        "test": len(split_doc["test"]),
        "n_components": pca.n_components_,
        "explained_variance": float(pca.explained_variance_ratio_.sum()),
        "threshold": threshold,
        "artifact": str(artifact_path),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena PCA por categoria MVTec AD")
    parser.add_argument("--categories", nargs="+", default=list(CATEGORIES), choices=CATEGORIES)
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE)
    parser.add_argument("--n-components", type=float, default=0.95)
    parser.add_argument("--percentile", type=float, default=99.0)
    args = parser.parse_args(argv)
    if args.img_size <= 0:
        parser.error("--img-size debe ser mayor que 0")
    if not 0 < args.n_components <= 1:
        parser.error("--n-components debe estar en (0, 1]")
    if not 0 < args.percentile <= 100:
        parser.error("--percentile debe estar en (0, 100]")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    print("Entrenamiento por categoria:")
    for category in args.categories:
        try:
            result = train_category(
                category, args.img_size, args.n_components, args.percentile
            )
        except (FileNotFoundError, ValueError, OSError) as exc:
            print(f"[ERROR] {category}: {exc}")
            continue
        print(
            f"- {category}: train={result['train']}, val_good={result['val_good']}, "
            f"test={result['test']} (solo lectura), componentes={result['n_components']}, "
            f"varianza={result['explained_variance']:.4%}, "
            f"umbral={result['threshold']:.8f}"
        )


if __name__ == "__main__":
    main()
