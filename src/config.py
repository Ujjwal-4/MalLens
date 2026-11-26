"""Project-wide paths and constants.

All paths are derived from the repository root so that every module can be
invoked with ``python -m src.<module>`` from the project directory.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SYNTHETIC_DIR: Path = RAW_DIR / "synthetic"
CUCKOO_DIR: Path = SYNTHETIC_DIR / "cuckoo_reports"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
APP_DIR: Path = PROJECT_ROOT / "app"

SAMPLES_PATH: Path = PROCESSED_DIR / "samples.jsonl"
MANIFEST_PATH: Path = PROCESSED_DIR / "manifest.json"
SYNTHETIC_CSV_PATH: Path = SYNTHETIC_DIR / "api_sequences.csv"

# Phase 2 artefacts
FEATURE_ARTIFACTS_DIR: Path = MODELS_DIR / "feature_artifacts"
FEATURES_MATRIX_PATH: Path = PROCESSED_DIR / "features_all.npz"
FEATURES_FULL_CSV_PATH: Path = PROCESSED_DIR / "features_all.csv.gz"
FEATURES_META_PATH: Path = PROCESSED_DIR / "features_meta.csv"
FEATURES_DENSE_PATH: Path = PROCESSED_DIR / "features_dense.csv"
FEATURE_NAMES_PATH: Path = PROCESSED_DIR / "feature_names.json"
FEATURE_DICTIONARY_PATH: Path = PROCESSED_DIR / "feature_dictionary.csv"
CLASS_WEIGHTS_PATH: Path = PROCESSED_DIR / "class_weights.json"
FEATURE_CONFIG_PATH: Path = PROCESSED_DIR / "feature_config.json"
LEAKAGE_REPORT_PATH: Path = PROCESSED_DIR / "leakage_report.json"
SPLIT_PATH: Path = PROCESSED_DIR / "train_test_split.csv"

# --------------------------------------------------------------------------
# Experiment settings
# --------------------------------------------------------------------------
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
FIGURE_DPI: int = 160

# Phase 2 feature engineering
NEAR_DUP_THRESHOLD: float = 0.80
MAX_TOP_APIS: int = 120
MAX_BIGRAMS: int = 300
MAX_TRIGRAMS: int = 500
NGRAM_MIN_DF: int = 2

# Scope: six families keeps the study interpretable and laptop-friendly.
FAMILIES: tuple[str, ...] = (
    "benign",
    "ransomware",
    "trojan",
    "backdoor",
    "worm",
    "spyware",
)

# Display order used in every figure/table.
FAMILY_ORDER: tuple[str, ...] = (
    "benign",
    "ransomware",
    "trojan",
    "backdoor",
    "worm",
    "spyware",
)

FAMILY_COLORS: dict[str, str] = {
    "benign": "#4C78A8",
    "ransomware": "#E45756",
    "trojan": "#F58518",
    "backdoor": "#B279A2",
    "worm": "#54A24B",
    "spyware": "#72B7B2",
}

# Accepted aliases in user-supplied label columns.
FAMILY_ALIASES: dict[str, str] = {
    "benign": "benign",
    "goodware": "benign",
    "clean": "benign",
    "normal": "benign",
    "ransom": "ransomware",
    "ransomware": "ransomware",
    "ransomware_family": "ransomware",
    "trojan": "trojan",
    "trojanhorse": "trojan",
    "backdoor": "backdoor",
    "back_door": "backdoor",
    "worm": "worm",
    "spyware": "spyware",
    "spy": "spyware",
}

# Dataset format identifiers stored in the canonical table.
SOURCE_FORMATS: tuple[str, ...] = (
    "sequence_csv",
    "long_csv",
    "wide_counts_csv",
    "cuckoo_json",
    "synthetic",
)
