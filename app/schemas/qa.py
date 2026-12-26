from pydantic import BaseModel, Field
from typing import Literal
from app.schemas.document import DocumentChunk


class QARequest(BaseModel):
    question: str = Field(min_length=1, max_length=100)

class QAResponse(BaseModel):
    answer: str
    candidate_sources: dict[str, DocumentChunk]
    citations: dict[str, DocumentChunk]
    citation_status: Literal[
        "valid",
        "no_candidates",
        "missing_citations",
        "unknown_citation",
        "not_checked",
    ]
    safety_status: Literal["passed", "blocked"] = "passed"
    answer_status: Literal[
        "answered",
        "insufficient_evidence",
        "no_candidates",
        "blocked",
        "unverified",
        "retrieval_only",
    ]

    degradation_reason: Literal["generation_timeout"] | None = None