from app.core.config import (
    DEMO_DOCUMENT_ID,
    DEMO_DOCUMENT_PATH,
    DEMO_DOCUMENT_VERSION,
    SPLIT_STRATEGY_VERSION,
)
from app.ingestion.readers.text_reader import read_text_document
from app.ingestion.splitters.paragraph import split_into_paragraphs
from app.schemas.document import DocumentChunk, DocumentPreview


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
