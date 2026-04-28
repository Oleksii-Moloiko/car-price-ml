
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'

MODELS_DIR = BASE_DIR / 'models'
MODEL_DIR = MODELS_DIR / 'model_v1.pkl'

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = 'price'
