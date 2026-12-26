from pathlib import Path

from fastapi.responses import FileResponse
from fastapi import FastAPI, Request

from app.api.router import api_router
from app.api.error_handlers import register_error_handlers

from time import perf_counter
from uuid import uuid4

from app.core.observability import (
    elapsed_ms,
    log_event,
    request_id_context,
)

app = FastAPI(title="企业制度知识库")
register_error_handlers(app)
app.include_router(api_router)



@app.middleware("http")
async def prevent_private_response_caching(request: Request, call_next):
    """为请求分配 ID，记录耗时，并保留受保护接口的缓存策略。"""
    request_id = uuid4().hex
    context_token = request_id_context.set(request_id)
    request.state.request_id = request_id
    started = perf_counter()

    try:
        log_event("request_started", method=request.method)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        path = request.url.path
        if (
                path == "/qa"
                or path.startswith("/search/")
                or path.startswith("/documents/")
        ):
            response.headers["Cache-Control"] = "no-store"

        route = request.scope.get("route")
        log_event(
            "request_finished",
            method=request.method,
            route=getattr(route, "path", None),
            status_code=response.status_code,
            duration_ms=elapsed_ms(started),
        )
        return response

    except Exception as exc:
        log_event(
            "request_failed",
            method=request.method,
            error_type=type(exc).__name__,
            duration_ms=elapsed_ms(started),
        )
        raise

    finally:
        request_id_context.reset(context_token)



@app.get("/playground", response_class=FileResponse, include_in_schema=False)
def playground() -> FileResponse:
    return FileResponse(
        Path(__file__).resolve().parent / "app" / "static" / "playground.html"
    )
