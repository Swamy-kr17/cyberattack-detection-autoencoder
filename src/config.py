"""Project-wide configuration, paths, schema definitions, and split parameters."""

from pathlib import Path

# Root and directory paths
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"

# Raw UNSW-NB15 dataset files (read-only)
TRAIN_CSV_PATH: Path = RAW_DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_CSV_PATH: Path = RAW_DATA_DIR / "UNSW_NB15_testing-set.csv"

# Artifact output paths (used in later training, evaluation, and app phases)
PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
MODEL_PATH: Path = MODELS_DIR / "autoencoder.keras"
THRESHOLD_CONFIG_PATH: Path = MODELS_DIR / "threshold_config.json"

# Reproducibility and split ratios (strictly within the training CSV)
RANDOM_SEED: int = 42
VAL_NORMAL_RATIO: float = 0.20
VAL_ATTACK_RATIO: float = 0.20

# UNSW-NB15 schema specification (45 total columns)
ID_COL: str = "id"
ATTACK_CAT_COL: str = "attack_cat"
TARGET_COL: str = "label"
EXCLUDED_COLS: list[str] = [ID_COL, ATTACK_CAT_COL, TARGET_COL]

CATEGORICAL_COLS: list[str] = ["proto", "service", "state"]

NUMERIC_COLS: list[str] = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]

FEATURE_COLS: list[str] = CATEGORICAL_COLS + NUMERIC_COLS

ALL_EXPECTED_COLUMNS: list[str] = [
    "id",
    "dur",
    "proto",
    "service",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
    "attack_cat",
    "label",
]
