from contextlib import contextmanager
from typing import Iterator
from urllib.error import URLError

class ServiceFailure(RuntimeError):
    """保存可以安全返回给调用方的故障分类。"""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code

class IndexInvalidError(ServiceFailure):
    """索引已存在，但内容无法用于检索。"""

    def __init__(self) -> None:
        super().__init__(
            "index_invalid",
            "索引数据异常，请联系管理员检查索引",
            status_code=500,
        )

@contextmanager
def classify_model_call(
    stage: str,
    label: str,
) -> Iterator[None]:
    """将模型调用中的超时、网络及响应解析异常转换为业务故障。"""
    try:
        yield
    except TimeoutError as exc:
        raise ServiceFailure(
            f"{stage}_timeout",
            f"{label}服务响应超时，请稍后重试",
            status_code=504,
        ) from exc
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ServiceFailure(
                f"{stage}_timeout",
                f"{label}服务响应超时，请稍后重试",
                status_code=504,
            ) from exc

        raise ServiceFailure(
            f"{stage}_failed",
            f"{label}服务请求失败",
            status_code=502,
        ) from exc
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise ServiceFailure(
            f"{stage}_failed",
            f"{label}服务请求失败或响应格式异常",
            status_code=502,
        ) from exc