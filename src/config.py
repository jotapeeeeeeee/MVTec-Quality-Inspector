from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

CATEGORIES = ("bottle", "cable", "metal_nut")
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
RANDOM_STATE = 42
DEFAULT_IMG_SIZE = 128
CAE_IMG_SIZE = 256
CAE_BATCH_SIZE = 16
CAE_EPOCHS = 60
CAE_LEARNING_RATE = 1e-3
