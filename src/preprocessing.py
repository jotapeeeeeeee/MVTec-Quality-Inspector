from __future__ import annotations

from collections.abc import Iterable
import io
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError

from .config import (
    ALLOWED_PIL_FORMATS,
    MAX_IMAGE_DIMENSION,
    MAX_IMAGE_PIXELS,
    SUPPORTED_IMAGE_EXTENSIONS,
)

if TYPE_CHECKING:
    import numpy as np


def validate_image_bytes(content: bytes) -> tuple[int, int, str]:
    """Validate raw image bytes against empty payloads, spoofing, and decompression bombs."""
    if not content:
        raise ValueError("La imagen esta vacia")
    previous_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(content)) as image:
            img_format = (image.format or "").upper()
            width, height = image.size
            if img_format not in ALLOWED_PIL_FORMATS:
                raise ValueError(f"Formato binario no permitido: {img_format or 'desconocido'}")
            if width <= 0 or height <= 0:
                raise ValueError("Dimensiones invalidas en la imagen")
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise ValueError(
                    f"Dimensiones excesivas ({width}x{height}); maximo {MAX_IMAGE_DIMENSION}px"
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError("La imagen excede el limite seguro de pixeles")
            image.verify()
    except Image.DecompressionBombError as exc:
        raise ValueError("Imagen rechazada por proteccion anti-decompression-bomb") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("La imagen no es valida o esta corrupta") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max
    return width, height, img_format


def validate_image_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"La imagen no existe: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Formato no permitido: {path.suffix}. Ruta: {path}")
    try:
        validate_image_bytes(path.read_bytes())
    except ValueError as exc:
        raise ValueError(f"{exc}: {path}") from exc
    return path


def load_and_transform(
    path: Path,
    img_size: int,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    import numpy as np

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
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    import numpy as np

    vectors = []
    processed = []
    for path in paths:
        vectors.append(load_and_transform(path, img_size, mean, std))
        processed.append(str(Path(path)))
    if not vectors:
        raise ValueError("No se encontraron imagenes para procesar")
    return np.vstack(vectors).astype(np.float32), processed


def load_original_for_diagnostics(path: Path, img_size: int) -> np.ndarray:
    import numpy as np

    path = validate_image_path(path)
    with Image.open(path) as image:
        gray = image.convert("L").resize(
            (img_size, img_size), Image.Resampling.BILINEAR
        )
    return np.asarray(gray, dtype=np.float32) / 255.0


def load_rgb_tensor(path: Path, img_size: int) -> np.ndarray:
    """Load an RGB image as a float32 C x H x W tensor in [0, 1]."""
    import numpy as np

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
    import numpy as np

    tensor = load_rgb_tensor(path, img_size)
    return np.transpose(tensor, (1, 2, 0))
