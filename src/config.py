from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "classification"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
CLASS_NAMES = ["bird", "drone"]
