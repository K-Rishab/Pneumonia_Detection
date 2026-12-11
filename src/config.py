from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "chest_xray"
MODEL_PATH = ROOT / "models" / "pneumonia_cnn.keras"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.2
EPOCHS = 15
CLASS_NAMES = ["NORMAL", "PNEUMONIA"] 
THRESHOLD = 0.5