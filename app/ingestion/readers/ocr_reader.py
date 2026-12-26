import subprocess
from pathlib import Path

class OcrUnavailableError(RuntimeError):
    """运行环境找不到 OCR 命令。"""


class OcrReadError(RuntimeError):
    """OCR 未能完成图片识别。"""

def read_scan_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)

    try:
        result = subprocess.run(
            ["tesseract", str(path), "stdout", "-l", "chi_sim", "--psm", "6"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise OcrUnavailableError("找不到 tesseract 命令") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise OcrReadError("扫描图片识别失败或超时") from exc

    return result.stdout.strip()