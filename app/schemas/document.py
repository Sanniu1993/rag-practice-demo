from pydantic import BaseModel


class DocumentChunk(BaseModel):
    chunk_id: str
    chunk_index: int
    document_id: str
    version: str
    filename: str
    content: str


class DocumentPreview(BaseModel):
    document_id: str
    version: str
    filename: str
    content: str
    chunk_count: int
    chunks: list[DocumentChunk]