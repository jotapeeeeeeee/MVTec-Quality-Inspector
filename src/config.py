from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

CATEGORIES = ("bottle", "cable", "metal_nut")
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
ALLOWED_PIL_FORMATS = frozenset({"PNG", "JPEG"})

# Security and operational bounds
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
MAX_IMAGE_PIXELS = 16_000_000
MAX_DRIFT_WINDOW_SIZE = 1000
MAX_METRICS_RECORDS = 10_000

RANDOM_STATE = 42
DEFAULT_IMG_SIZE = 128
CAE_IMG_SIZE = 256
CAE_BATCH_SIZE = 16
CAE_EPOCHS = 60
CAE_LEARNING_RATE = 1e-3


def resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve project-relative or legacy Windows split paths safely under PROJECT_ROOT."""
    normalized = str(raw_path).replace("\\", "/").strip()
    marker_idx = normalized.find("data/raw/")
    if marker_idx != -1:
        return PROJECT_ROOT / normalized[marker_idx:]
    candidate = Path(normalized)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate

