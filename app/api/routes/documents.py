from fastapi import APIRouter, HTTPException, Query

from app.api.access_dependencies import (
    DemoIdentity,
    require_document_access,
)
from app.core.config import (
    DEMO_DOCUMENT_ID,
    EMBEDDING_MODEL,
    PDF_DEMO_DOCUMENT_ID,
    SCAN_DEMO_DOCUMENT_ID,
    WORD_DEMO_DOCUMENT_ID,
)
from app.ingestion.readers.ocr_reader import (
    OcrReadError,
    OcrUnavailableError,
)
from app.repositories.vector_repository import load_active_demo_snapshot
from app.schemas.document import (
    DocumentChunk,
    DocumentPreview,
    PdfDocumentPreview,
)
from app.services.document_service import (
    preview_demo_document,
    preview_demo_pdf_document,
    preview_demo_scan_document,
    preview_demo_word_document,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("/demo", response_model=DocumentPreview)
def read_demo_document(identity: DemoIdentity) -> DocumentPreview:
    require_document_access(identity, DEMO_DOCUMENT_ID, action="preview_text")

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


@router.get("/demo/word", response_model=DocumentPreview)
def read_demo_word_document(identity: DemoIdentity) -> DocumentPreview:
    require_document_access(
        identity, WORD_DEMO_DOCUMENT_ID, action="preview_word"
    )

    try:
        return preview_demo_word_document()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Word 演示资料文件不存在",
        ) from exc


@router.get("/demo/pdf", response_model=PdfDocumentPreview)
def read_demo_pdf_document(identity: DemoIdentity) -> PdfDocumentPreview:
    require_document_access(
        identity, PDF_DEMO_DOCUMENT_ID, action="preview_pdf"
    )

    try:
        return preview_demo_pdf_document()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="PDF 演示资料文件不存在",
        ) from exc


@router.get("/demo/scan", response_model=DocumentPreview)
def read_demo_scan_document(identity: DemoIdentity) -> DocumentPreview:
    require_document_access(
        identity, SCAN_DEMO_DOCUMENT_ID, action="preview_scan"
    )

    try:
        return preview_demo_scan_document()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="扫描演示资料文件不存在",
        ) from exc
    except OcrUnavailableError as exc:
        raise HTTPException(
            status_code=503,
            detail="OCR 引擎不可用",
        ) from exc
    except OcrReadError as exc:
        raise HTTPException(
            status_code=500,
            detail="扫描资料识别失败",
        ) from exc


@router.get("/citation", response_model=DocumentChunk)
def read_citation(
    identity: DemoIdentity,
    document_id: str = Query(..., min_length=1, max_length=100),
    version: str = Query(..., min_length=1, max_length=100),
    chunk_id: str = Query(..., min_length=1, max_length=500),
) -> DocumentChunk:
    """按本次请求的身份读取当前生效版本中的指定引用。"""
    require_document_access(
        identity, document_id, action="read_citation"
    )

    snapshot = load_active_demo_snapshot(
        document_id,
        EMBEDDING_MODEL,
    )