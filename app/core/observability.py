import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from typing import Iterator

from app.core.failures import ServiceFailure

request_id_context: ContextVar[str | None] = ContextVar(
    "request_id",
    default=None,
)

_logger = logging.getLogger("app.rag")
_logger.setLevel(logging.INFO)
_logger.propagate = False

if not _logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)


def elapsed_ms(started: float) -> float:
    """计算从指定时刻开始经过的毫秒数。"""
    return round((perf_counter() - started) * 1000, 2)


def log_event(event: str, **fields: object) -> None:
    """输出一条 JSON 日志，自动附带当前请求 ID。"""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id_context.get(),
        "event": event,
        **fields,
    }
    _logger.info(json.dumps(record, ensure_ascii=False))


@contextmanager
def measure_stage(
    event: str,
    **fields: object,
) -> Iterator[dict[str, object]]:
    """记录阶段耗时和执行结果，异常继续交给上层处理。"""
    started = perf_counter()
    details: dict[str, object] = dict(fields)

    try:
        yield details
    except Exception as exc:
        details["outcome"] = "error"
        details["error_type"] = type(exc).__name__

        if isinstance(exc, ServiceFailure):
            details["error_code"] = exc.code

        raise
    else:
        details["outcome"] = "ok"
    finally:
        log_event(
            event,
            duration_ms=elapsed_ms(started),
            **details,
        )