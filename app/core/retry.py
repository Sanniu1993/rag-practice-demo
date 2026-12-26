from collections.abc import Callable
from random import uniform
from time import sleep
from typing import TypeVar

from app.core.failures import ServiceFailure
from app.core.observability import log_event, measure_stage


T = TypeVar("T")

def retry_service_call(
    operation: Callable[[], T],
    *,
    retryable_codes: frozenset[str],
    stage: str,
    max_attempts: int = 2,
    initial_delay: float = 0.25,
    max_delay: float = 2.0,
) -> T:
    """只重试明确允许的服务故障，超过次数上限时保留原异常。"""
    if max_attempts < 1:
        raise ValueError("最大尝试次数必须至少为 1")

    if initial_delay <= 0 or max_delay < initial_delay:
        raise ValueError("重试等待时间配置无效")

    delay = initial_delay

    for attempt in range(1, max_attempts + 1):
        try:
            with measure_stage(
                "model_attempt",
                stage=stage,
                attempt=attempt,
            ):
                return operation()
        except ServiceFailure as exc:
            if exc.code not in retryable_codes:
                raise

            if attempt == max_attempts:
                raise

            # 加入随机等待时间，降低多个请求同时重试的概率。
            wait_seconds = uniform(delay, min(delay * 2, max_delay))
            log_event(
                "retry_scheduled",
                stage=stage,
                error_code=exc.code,
                next_attempt=attempt + 1,
                wait_ms=round(wait_seconds * 1000, 2),
            )
            sleep(wait_seconds)
            delay = min(delay * 2, max_delay)

    raise RuntimeError("重试流程未产生结果")