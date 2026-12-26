from app.core.config import (
    DEMO_DOCUMENT_ID,
    DEMO_DOCUMENT_PATH,
    DEMO_DOCUMENT_VERSION,
    SPLIT_STRATEGY_VERSION,
    WORD_DEMO_DOCUMENT_ID,
    WORD_DEMO_DOCUMENT_PATH,
    WORD_DEMO_DOCUMENT_VERSION,
    WORD_SPLIT_STRATEGY_VERSION,
    PDF_DEMO_DOCUMENT_ID,
    PDF_DEMO_DOCUMENT_PATH,
    PDF_DEMO_DOCUMENT_VERSION,
    PDF_SPLIT_STRATEGY_VERSION,
    SCAN_DEMO_DOCUMENT_ID,
    SCAN_DEMO_DOCUMENT_PATH,
    SCAN_DEMO_DOCUMENT_VERSION,
    SCAN_SPLIT_STRATEGY_VERSION,
)
from app.ingestion.readers.text_reader import read_text_document
from app.ingestion.readers.word_reader import read_word_blocks
from app.ingestion.readers.pdf_reader import read_pdf_pages
from app.ingestion.readers.ocr_reader import read_scan_text

from app.ingestion.splitters.paragraph import split_into_paragraphs
from app.schemas.document import DocumentChunk, DocumentPreview, PdfDocumentPreview


def build_document_chunks(
    paragraphs: list[str],
    document_id: str,
    version: str,
    filename: str,
    split_strategy_version: str,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []

    for index, paragraph in enumerate(paragraphs, start=1):
        chunk = DocumentChunk(
            chunk_id=(
                f"{document_id}:{version}:"
                f"{split_strategy_version}:{index}"
            ),
            chunk_index=index,
            document_id=document_id,
            version=version,
            filename=filename,
            content=paragraph,
        )
        chunks.append(chunk)

    return chunks

def preview_demo_document() -> DocumentPreview:
    content = read_text_document(DEMO_DOCUMENT_PATH)
    paragraphs = split_into_paragraphs(content)

    chunks = build_document_chunks(
        paragraphs=paragraphs,
        document_id=DEMO_DOCUMENT_ID,
        version=DEMO_DOCUMENT_VERSION,
        filename=DEMO_DOCUMENT_PATH.name,
        split_strategy_version=SPLIT_STRATEGY_VERSION,
    )

    return DocumentPreview(
        document_id=DEMO_DOCUMENT_ID,
        version=DEMO_DOCUMENT_VERSION,
        filename=DEMO_DOCUMENT_PATH.name,
        content=content,
        chunk_count=len(chunks),
        chunks=chunks,
    )

def preview_demo_word_document() -> DocumentPreview:
    blocks = read_word_blocks(WORD_DEMO_DOCUMENT_PATH)

    chunks = build_document_chunks(
        paragraphs=blocks,
        document_id=WORD_DEMO_DOCUMENT_ID,
        version=WORD_DEMO_DOCUMENT_VERSION,
        filename=WORD_DEMO_DOCUMENT_PATH.name,
        split_strategy_version=WORD_SPLIT_STRATEGY_VERSION,
    )

    return DocumentPreview(
        document_id=WORD_DEMO_DOCUMENT_ID,
        version=WORD_DEMO_DOCUMENT_VERSION,
        filename=WORD_DEMO_DOCUMENT_PATH.name,
        content="\n\n".join(blocks),
        chunk_count=len(chunks),
        chunks=chunks,
    )


def preview_demo_pdf_document() -> PdfDocumentPreview:
    pages = read_pdf_pages(PDF_DEMO_DOCUMENT_PATH)
    filename = PDF_DEMO_DOCUMENT_PATH.name
    chunks: list[DocumentChunk] = []
    empty_pages: list[int] = []

    for page_number, text in pages:
        if not text:
            empty_pages.append(page_number)
            continue

        chunks.append(
            DocumentChunk(
                chunk_id=(
                    f"{PDF_DEMO_DOCUMENT_ID}:{PDF_DEMO_DOCUMENT_VERSION}:"
                    f"{PDF_SPLIT_STRATEGY_VERSION}:{page_number}"
                ),
                chunk_index=len(chunks) + 1,
                document_id=PDF_DEMO_DOCUMENT_ID,
                version=PDF_DEMO_DOCUMENT_VERSION,
                filename=filename,
                content=text,
                page_number=page_number,
            )
        )

    return PdfDocumentPreview(
        document_id=PDF_DEMO_DOCUMENT_ID,
        version=PDF_DEMO_DOCUMENT_VERSION,
        filename=filename,
        content="\n\n".join(chunk.content for chunk in chunks),
        chunk_count=len(chunks),
        chunks=chunks,
        empty_pages=empty_pages,
    )

def preview_demo_scan_document() -> DocumentPreview:
    text = read_scan_text(SCAN_DEMO_DOCUMENT_PATH)
    filename = SCAN_DEMO_DOCUMENT_PATH.name

    chunks = build_document_chunks(
        paragraphs=[text] if text else [],
        document_id=SCAN_DEMO_DOCUMENT_ID,
        version=SCAN_DEMO_DOCUMENT_VERSION,
        filename=filename,
        split_strategy_version=SCAN_SPLIT_STRATEGY_VERSION,
    )

    return DocumentPreview(
        document_id=SCAN_DEMO_DOCUMENT_ID,
        version=SCAN_DEMO_DOCUMENT_VERSION,
        filename=filename,
        content=text,
        chunk_count=len(chunks),
        chunks=chunks,
    )