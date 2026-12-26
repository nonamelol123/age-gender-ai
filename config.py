from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "UTKFace"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_DIR = ROOT / "models"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"
IMAGE_SIZE = 224
AGE_MIN = 0.0
AGE_MAX = 116.0
NUM_GENDERS = 2
GENDER_NAMES = {0: "Male (nhãn dataset)", 1: "Female (nhãn dataset)"}
SEED = 42
AGE_LOSS_WEIGHT = 1.0
GENDER_LOSS_WEIGHT = 1.0
MIN_FACE_SIZE = 40
FACE_PADDING = 0.18
