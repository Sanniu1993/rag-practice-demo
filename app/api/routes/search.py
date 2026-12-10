from fastapi import APIRouter, HTTPException, Query

from app.schemas.search import KeywordSearchResponse
from app.services.search_service import search_demo_documents
from app.core.exceptions import InvalidSearchKeywordError


router = APIRouter(prefix="/search", tags=["search"])


@router.get("/keyword", response_model=KeywordSearchResponse)
def search_by_keyword(
    q: str = Query(..., min_length=1, max_length=100),
) -> KeywordSearchResponse:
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