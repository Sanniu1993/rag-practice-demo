from app.schemas.document import DocumentChunk
from app.schemas.search import KeywordSearchResponse
from app.services.document_service import preview_demo_document
from app.core.exceptions import InvalidSearchKeywordError



def parse_keywords(text: str) -> list[str]:
    keywords: list[str] = []

    for word in text.split():
        if word not in keywords:
            keywords.append(word)

    if not keywords:
        raise InvalidSearchKeywordError(
            "关键词不能只包含空白字符"
        )

    return keywords

def match_chunks_by_keywords(
    chunks: list[DocumentChunk],
    keywords: list[str],
) -> list[DocumentChunk]:
    matched_chunks: list[DocumentChunk] = []

    for chunk in chunks:
        if all(word in chunk.content for word in keywords):
            matched_chunks.append(chunk)

    return matched_chunks


def search_demo_documents(keyword: str) -> KeywordSearchResponse:
    normalized_keyword = keyword.strip()
    keywords = parse_keywords(normalized_keyword)

    document = preview_demo_document()

    matched_chunks = match_chunks_by_keywords(
        chunks=document.chunks,
        keywords=keywords,
    )

    return KeywordSearchResponse(
        keyword=normalized_keyword,
        keywords=keywords,
        matched_count=len(matched_chunks),
        chunks=matched_chunks,
    )