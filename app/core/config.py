from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = PROJECT_DIR / "data" / "samples"
DEMO_DOCUMENT_PATH = SAMPLE_DATA_DIR / "travel_policy.txt"

DEMO_DOCUMENT_ID = "travel-policy"
DEMO_DOCUMENT_VERSION = "v1"
SPLIT_STRATEGY_VERSION = "paragraph-v1"
