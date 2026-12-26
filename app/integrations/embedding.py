import json
import math
import ssl
from urllib.request import Request, urlopen

from app.core.config import (
    EMBEDDING_API_KEY,
    EMBEDDING_BASE_URL,
    EMBEDDING_CA_FILE,
    EMBEDDING_MODEL,
)

from app.core.failures import ServiceFailure, classify_model_call


def embed_text(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("待向量化的文字不能为空")

    if (
            not EMBEDDING_BASE_URL
            or not EMBEDDING_API_KEY
            or not EMBEDDING_BASE_URL.startswith("https://")
    ):
        raise ServiceFailure(
            "model_not_configured",
            "Embedding 服务配置不完整或地址无效",
            status_code=503,
        )

    payload = {
        "model": EMBEDDING_MODEL,
        "input": [text],
        "encoding_format": "float",
        "dimensions": 1024,
    }

    with classify_model_call("embedding", "Embedding"):
        request = Request(
            url=f"{EMBEDDING_BASE_URL}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {EMBEDDING_API_KEY}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        context = ssl.create_default_context(
            cafile=EMBEDDING_CA_FILE or None
        )
        with urlopen(request, timeout=20, context=context) as response:
            result = json.loads(response.read().decode("utf-8"))

        vector = result["data"][0]["embedding"]

        if not isinstance(vector, list) or len(vector) != 1024:
            raise ValueError("Embedding 返回的向量结构或维度异常")

        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            for value in vector
        ):
            raise ValueError("Embedding 返回了无效的向量数值")

        if not any(value != 0 for value in vector):
            raise ValueError("Embedding 返回了零向量")

        return [float(value) for value in vector]

