from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import SUPPORTED_IMAGE_EXTENSIONS


def validate_image_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"La imagen no existe: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Formato no permitido: {path.suffix}. Ruta: {path}")
    try:
        with Image.open(path) as image:
            image.verify()
            if image.width <= 0 or image.height <= 0:
                raise ValueError(f"Dimensiones invalidas en: {path}")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"La imagen esta corrupta o no se puede leer: {path}") from exc
    return path


def load_and_transform(
    path: Path,
    img_size: int,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> np.ndarray:
    path = validate_image_path(path)
    try:
        with Image.open(path) as image:
            gray = image.convert("L")
            gray = gray.resize((img_size, img_size), Image.Resampling.BILINEAR)
            vector = (np.asarray(gray, dtype=np.float32) / 255.0).reshape(-1)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"No se pudo procesar la imagen: {path}") from exc

    expected_size = img_size * img_size
    if vector.size != expected_size:
        raise ValueError(
            f"La imagen {path} produjo {vector.size} valores; se esperaban {expected_size}"
        )

    if mean is not None and std is not None:
        if mean.shape != vector.shape or std.shape != vector.shape:
            raise ValueError("mean y std no coinciden con el vector de imagen")
        vector = (vector - mean) / std
    return vector


def load_many(
    paths: Iterable[Path],
    img_size: int,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, list[str]]:
    vectors = []
    processed = []
    for path in paths:
        vectors.append(load_and_transform(path, img_size, mean, std))
        processed.append(str(Path(path)))
    if not vectors:
        raise ValueError("No se encontraron imagenes para procesar")
    return np.vstack(vectors).astype(np.float32), processed


def load_original_for_diagnostics(path: Path, img_size: int) -> np.ndarray:
    path = validate_image_path(path)
    with Image.open(path) as image:
        gray = image.convert("L").resize(
            (img_size, img_size), Image.Resampling.BILINEAR
        )
    return np.asarray(gray, dtype=np.float32) / 255.0


def load_rgb_tensor(path: Path, img_size: int) -> np.ndarray:
    """Load an RGB image as a float32 C x H x W tensor in [0, 1]."""
    path = validate_image_path(path)
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            rgb = rgb.resize((img_size, img_size), Image.Resampling.BILINEAR)
            tensor = np.asarray(rgb, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"No se pudo procesar la imagen: {path}") from exc

    if tensor.shape != (img_size, img_size, 3):
        raise ValueError(
            f"La imagen {path} produjo forma {tensor.shape}; "
            f"se esperaba {(img_size, img_size, 3)}"
        )
    return np.transpose(tensor, (2, 0, 1))


def load_rgb_for_diagnostics(path: Path, img_size: int) -> np.ndarray:
    tensor = load_rgb_tensor(path, img_size)
    return np.transpose(tensor, (1, 2, 0))
