import sqlite3

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.failures import ServiceFailure
from app.repositories.vector_repository import VectorIndexNotReadyError
from app.core.observability import log_event


def register_error_handlers(app: FastAPI) -> None:
    """将服务异常和权限错误转换为统一的 HTTP 响应。"""

    def error_response(
            status_code: int,
            error_code: str,
            detail: object,
            *,
            headers: dict[str, str] | None = None,
    ) -> JSONResponse:
        log_event(
            "http_error",
            status_code=status_code,
            error_code=error_code,
        )
        return JSONResponse(
            status_code=status_code,
            headers=headers,
            content={
                "error_code": error_code,
                "detail": detail,
            },
        )

    @app.exception_handler(ServiceFailure)
    async def handle_service_failure(
        request: Request,
        exc: ServiceFailure,
    ) -> JSONResponse:
        return error_response(
            exc.status_code,
            exc.code,
            str(exc),
        )

    @app.exception_handler(VectorIndexNotReadyError)
    async def handle_index_not_ready(
        request: Request,
        exc: VectorIndexNotReadyError,
    ) -> JSONResponse:
        return error_response(
            503,
            "index_not_ready",
            "当前文档索引尚未准备或发布",
        )

    @app.exception_handler(sqlite3.Error)
    async def handle_storage_error(
        request: Request,
        exc: sqlite3.Error,
    ) -> JSONResponse:
        return error_response(
            503,
            "storage_unavailable",
            "索引存储暂时不可用，请稍后重试",
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        codes = {
            401: "authentication_required",
            403: "access_denied",
            404: "not_found",
            422: "invalid_request",
        }

        return error_response(
            exc.status_code,
            codes.get(exc.status_code, "http_error"),
            exc.detail,
            headers=exc.headers,
        )