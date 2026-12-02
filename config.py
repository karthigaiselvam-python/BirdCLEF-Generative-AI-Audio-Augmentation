from pathlib import Path

# Project root
ROOT_DIR = Path(__file__).resolve().parents[1]

# Data folders
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

# Output folders
OUTPUT_DIR = ROOT_DIR / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Random seed
SEED = 42

# Audio settings
SAMPLE_RATE = 32000
CLIP_DURATION = 5
N_MELS = 128

# Split settings
TRAIN_RATIO = 0.8
VAL_RATIO = 0.2

# Create folders if missing
for folder in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SYNTHETIC_DATA_DIR,
    EMBEDDINGS_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
]:
    folder.mkdir(parents=True, exist_ok=True)