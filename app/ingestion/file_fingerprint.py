import hashlib
from pathlib import Path


def read_file_with_fingerprint(path: Path) -> tuple[bytes, str]:
    raw = path.read_bytes()
    file_hash = hashlib.sha256(raw).hexdigest()
    return raw, file_hash