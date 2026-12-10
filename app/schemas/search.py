from pydantic import BaseModel

from app.schemas.document import DocumentChunk


class KeywordSearchResponse(BaseModel):
    keyword: str
    matched_count: int
    chunks: list[DocumentChunk]