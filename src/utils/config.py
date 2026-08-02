from pathlib import Path

# Racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dossiers principaux
DATASET_DIR = PROJECT_ROOT / "dataset" / "UTKFace"
METADATA_DIR = PROJECT_ROOT / "dataset" / "metadata"

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULT_DIR = OUTPUT_DIR / "results"
PREDICTION_DIR = OUTPUT_DIR / "predictions"