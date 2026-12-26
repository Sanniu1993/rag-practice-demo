from fastapi import APIRouter, HTTPException, Query

from app.schemas.search import KeywordSearchResponse, SemanticSearchResponse, SemanticSearchHit
from app.services.search_service import search_demo_documents
from app.core.exceptions import InvalidSearchKeywordError
from app.services.semantic_search_service import search_demo_semantically
from app.api.access_dependencies import DemoIdentity
from app.core.config import DEMO_DOCUMENT_ID
from app.services.access_service import can_read_document


router = APIRouter(prefix="/search", tags=["search"])


@router.get("/keyword", response_model=KeywordSearchResponse)
def search_by_keyword(
    identity: DemoIdentity,
    q: str = Query(..., min_length=1, max_length=100),
) -> KeywordSearchResponse:
    if not can_read_document(
        identity,
        DEMO_DOCUMENT_ID,
        action="keyword_search",
    ):
        raise HTTPException(status_code=403, detail="无权读取该文档")

    try:
        return search_demo_documents(q)
    except InvalidSearchKeywordError as exc:
        raise HTTPException(
            status_code=422,
            detail="关键词无效，请输入非空白关键词",
        ) from exc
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


@router.get("/semantic", response_model=SemanticSearchResponse)
def search_by_semantics(
    identity: DemoIdentity,
    q: str = Query(..., min_length=1, max_length=100),
    top_k: int = Query(2, ge=1, le=10),
) -> SemanticSearchResponse:
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="查询问题不能为空")

    ranked_chunks = search_demo_semantically(
        query,
        top_k,
        identity=identity,
    )

    hits = [
        SemanticSearchHit(score=score, chunk=chunk)
        for chunk, score in ranked_chunks
    ]

    return SemanticSearchResponse(
        query=query,
        returned_count=len(hits),
        hits=hits,
    )