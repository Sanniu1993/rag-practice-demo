from pathlib import Path


def read_text_document(path: Path) -> str:
    return path.read_text(encoding="utf-8")
