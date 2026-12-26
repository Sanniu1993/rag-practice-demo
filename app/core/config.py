from pathlib import Path
import os

PROJECT_DIR = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = PROJECT_DIR / "data" / "samples"
DEMO_DOCUMENT_PATH = SAMPLE_DATA_DIR / "travel_policy.txt"

DEMO_DOCUMENT_ID = "travel-policy"
DEMO_DOCUMENT_VERSION = "v1"
SPLIT_STRATEGY_VERSION = "paragraph-v1"

WORD_DEMO_DOCUMENT_PATH = SAMPLE_DATA_DIR / "travel_policy_word.docx"
WORD_DEMO_DOCUMENT_ID = "travel-policy-word"
WORD_DEMO_DOCUMENT_VERSION = "v1"
WORD_SPLIT_STRATEGY_VERSION = "word-blocks-v1"

PDF_DEMO_DOCUMENT_PATH = SAMPLE_DATA_DIR / "travel_policy_pdf.pdf"
PDF_DEMO_DOCUMENT_ID = "travel-policy-pdf"
PDF_DEMO_DOCUMENT_VERSION = "v1"
PDF_SPLIT_STRATEGY_VERSION = "pdf-pages-v1"

SCAN_DEMO_DOCUMENT_PATH = SAMPLE_DATA_DIR / "travel_policy_scan.png"
SCAN_DEMO_DOCUMENT_ID = "travel-policy-scan"
SCAN_DEMO_DOCUMENT_VERSION = "v1"
SCAN_SPLIT_STRATEGY_VERSION = "scan-image-v1"

def _load_embedding_settings() -> dict[str, str]:
    path = PROJECT_DIR / ".env"
    if not path.is_file():
        return {}

    settings: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.partition("=")
        name = name.strip()
        if separator and name in {
            "EMBEDDING_BASE_URL", "EMBEDDING_API_KEY",
            "EMBEDDING_MODEL", "EMBEDDING_CA_FILE",
        }:
            settings[name] = value.strip().strip('"').strip("'")
    return settings


_embedding_settings = _load_embedding_settings()
EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL", _embedding_settings.get("EMBEDDING_BASE_URL", "")
).rstrip("/")
EMBEDDING_API_KEY = os.getenv(
    "EMBEDDING_API_KEY", _embedding_settings.get("EMBEDDING_API_KEY", "")
)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", _embedding_settings.get("EMBEDDING_MODEL", "text-embedding-v4")
)
EMBEDDING_CA_FILE = os.getenv(
    "EMBEDDING_CA_FILE", _embedding_settings.get("EMBEDDING_CA_FILE", "")
)


VECTOR_DB_PATH = PROJECT_DIR / "data" / "vectors.sqlite3"