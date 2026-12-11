from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "pha_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
RANDOM_STATE = 42
CLASSIFICATION_SAMPLE = 250_000
REGRESSION_SAMPLE = 150_000
