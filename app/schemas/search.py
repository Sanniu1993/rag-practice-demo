from pydantic import BaseModel

from app.schemas.document import DocumentChunk


class KeywordSearchResponse(BaseModel):
    keyword: str
    keywords: list[str]
    matched_count: int
    chunks: list[DocumentChunk]

class SemanticSearchHit(BaseModel):
    score: float
    chunk: DocumentChunk

class SemanticSearchResponse(BaseModel):
    query: str
    returned_count: int
    hits: list[SemanticSearchHit]