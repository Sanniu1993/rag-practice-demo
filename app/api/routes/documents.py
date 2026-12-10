from fastapi import APIRouter, HTTPException

from app.schemas.document import DocumentPreview
from app.services.document_service import preview_demo_document

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("/demo", response_model=DocumentPreview)
def read_demo_document() -> DocumentPreview:
    try:
        return preview_demo_document()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="演示资料文件不存在",
        ) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=500,
            detail="演示资料编码错误，请使用UTF-8保存",
        ) from exc
