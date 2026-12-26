import json
import os
import ssl
from urllib.request import Request, urlopen

from app.core.config import PROJECT_DIR
from app.core.failures import ServiceFailure, classify_model_call


class DeepSeekConfigError(ServiceFailure):
    """DeepSeek 本地配置缺失。"""

    def __init__(self, message: str) -> None:
        super().__init__(
            "model_not_configured",
            message,
            status_code=503,
        )


class DeepSeekCallError(ServiceFailure):
    """DeepSeek 未返回完整、可使用的回答。"""

    def __init__(self, message: str) -> None:
        super().__init__(
            "generation_failed",
            message,
            status_code=502,
        )

def _load_local_settings() -> dict[str, str]:
    """Read the two DeepSeek settings from the project-local dotenv file."""
    try:
        lines = (PROJECT_DIR / ".env").read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}

    settings: dict[str, str] = {}
    for line in lines:
        name, separator, value = line.partition("=")
        name = name.strip()
        if separator and name in {"DEEPSEEK_API_KEY", "DEEPSEEK_CA_FILE"}:
            settings[name] = value.strip().strip('"').strip("'")
    return settings


def generate_answer(messages: list[dict[str, str]]) -> str:
    """调用 DeepSeek 并区分配置、超时和生成异常。"""
    try:
        settings = _load_local_settings()
    except (OSError, UnicodeDecodeError) as exc:
        raise DeepSeekConfigError("无法读取问答服务配置") from exc

    api_key = os.environ.get(
        "DEEPSEEK_API_KEY", settings.get("DEEPSEEK_API_KEY", "")
    ).strip()
    ca_file = os.environ.get(
        "DEEPSEEK_CA_FILE", settings.get("DEEPSEEK_CA_FILE", "")
    ).strip()

    if not api_key:
        raise DeepSeekConfigError("问答服务尚未配置")

    payload = {
        "model": "deepseek-flash",
        "messages": messages,
        "stream": False,
        "thinking": {"type": "disabled"},
    }

    with classify_model_call("generation", "DeepSeek"):
        request = Request(
            url="https://api.deepseek.com/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        context = ssl.create_default_context(cafile=ca_file or None)
        with urlopen(request, timeout=30, context=context) as response:
            result = json.loads(response.read())

        choice = result["choices"][0]
        finish_reason = choice["finish_reason"]
        answer = choice["message"]["content"]

    if finish_reason != "stop":
        raise DeepSeekCallError("DeepSeek 未正常完成回答")

    if not isinstance(answer, str) or not answer.strip():
        raise DeepSeekCallError("DeepSeek 未返回有效的回答文本")

    return answer.strip()