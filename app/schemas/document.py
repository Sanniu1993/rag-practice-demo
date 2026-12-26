from pydantic import BaseModel


class DocumentChunk(BaseModel):
    chunk_id: str
    chunk_index: int
    document_id: str
    version: str
    filename: str
    content: str
    page_number: int | None = None

class DocumentPreview(BaseModel):
    document_id: str
    version: str
    filename: str
    content: str
    chunk_count: int
    chunks: list[DocumentChunk]

class PdfDocumentPreview(DocumentPreview):
    empty_pages: list[int]