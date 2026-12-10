from app.schemas.document import DocumentChunk
from app.schemas.search import KeywordSearchResponse
from app.services.document_service import preview_demo_document
from app.core.exceptions import InvalidSearchKeywordError



def match_chunks_by_keyword(
    chunks: list[DocumentChunk],
    keyword: str,
) -> list[DocumentChunk]:
    matched_chunks: list[DocumentChunk] = []

    for chunk in chunks:
        if keyword in chunk.content:
            matched_chunks.append(chunk)

    return matched_chunks


def search_demo_documents(keyword: str) -> KeywordSearchResponse:
    normalized_keyword = keyword.strip()

    if not normalized_keyword:
        raise InvalidSearchKeywordError(
            "关键词不能只包含空白字符"
        )

    document = preview_demo_document()

    matched_chunks = match_chunks_by_keyword(
        chunks=document.chunks,
        keyword=normalized_keyword,
    )

    return KeywordSearchResponse(
        keyword=normalized_keyword,
        matched_count=len(matched_chunks),
        chunks=matched_chunks,
    )