from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "color"          # folder with one sub-folder per class
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

CHECKPOINT = MODELS_DIR / "plant_disease_effnet_b0.pt"
SPLITS_FILE = MODELS_DIR / "splits.json"

IMG_SIZE = 224
# ImageNet statistics, because the backbone was pre-trained on ImageNet
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

SEED = 42
