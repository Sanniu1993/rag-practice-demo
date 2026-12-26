import math

from app.core.config import (
    DEMO_DOCUMENT_ID,
    EMBEDDING_MODEL,
)
from app.integrations.embedding import embed_text
from app.core.failures import IndexInvalidError
from app.core.retry import retry_service_call
from app.repositories.vector_repository import (
    NoActiveVersionError,
    load_active_demo_snapshot,
)
from app.schemas.access import UserIdentity
from app.schemas.document import DocumentChunk
from app.services.access_service import (
    FINANCE_DOCUMENT_ID,
    can_read_document,
)
from app.core.observability import measure_stage


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        raise ValueError("向量必须非空且维度一致")

    if not all(math.isfinite(value) for value in left + right):
        raise ValueError("向量必须包含有限数值")

    left_norm = math.hypot(*left)
    right_norm = math.hypot(*right)
    if left_norm == 0 or right_norm == 0:
        raise ValueError("零向量无法计算余弦相似度")

    score = sum(
        (left_value / left_norm) * (right_value / right_norm)
        for left_value, right_value in zip(left, right)
    )

    # 修正浮点舍入在理论边界附近产生的微小误差。
    return max(-1.0, min(1.0, score))

def rank_chunks(
    query_vector: list[float],
    chunk_vectors: list[tuple[DocumentChunk, list[float]]],
    top_k: int,
) -> list[tuple[DocumentChunk, float]]:
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    scored_chunks: list[tuple[DocumentChunk, float]] = []
    for chunk, vector in chunk_vectors:
        score = cosine_similarity(query_vector, vector)
        scored_chunks.append((chunk, score))

    scored_chunks.sort(key=lambda item: item[1], reverse=True)
    return scored_chunks[:top_k]



def search_demo_semantically(
    query: str,
    top_k: int = 2,
    *,
    identity: UserIdentity,
) -> list[tuple[DocumentChunk, float]]:
    """检索当前身份可读的资料，并记录各阶段耗时。"""
    query = query.strip()
    if not query:
        raise ValueError("查询问题不能为空")
    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    with measure_stage("retrieval", top_k=top_k) as retrieval:
        searchable_document_ids = (
            DEMO_DOCUMENT_ID,
            FINANCE_DOCUMENT_ID,
        )
        readable_document_ids = [
            document_id
            for document_id in searchable_document_ids
            if can_read_document(
                identity,
                document_id,
                action="semantic_search",
            )
        ]

        retrieval["readable_document_count"] = len(readable_document_ids)
        records: list[tuple[DocumentChunk, list[float]]] = []

        for document_id in readable_document_ids:
            with measure_stage(
                "index_load",
                document_id=document_id,
            ) as load:
                try:
                    snapshot = load_active_demo_snapshot(
                        document_id,
                        EMBEDDING_MODEL,
                    )
                except NoActiveVersionError:
                    if document_id == DEMO_DOCUMENT_ID:
                        raise
                    load["skipped_reason"] = "no_active_version"
                    continue

                load["version"] = snapshot.version
                load["chunk_count"] = len(snapshot.records)
                records.extend(snapshot.records)

        retrieval["indexed_chunk_count"] = len(records)

        if not records:
            retrieval["candidate_count"] = 0
            return []

        query_vector = retry_service_call(
            lambda: embed_text(query),
            stage="embedding",
            retryable_codes=frozenset({"embedding_timeout"}),
            max_attempts=2,
            initial_delay=0.25,
            max_delay=2.0,
        )

        if any(
            len(vector) != len(query_vector)
            for _chunk, vector in records
        ):
            raise IndexInvalidError()

        with measure_stage("ranking", chunk_count=len(records)):
            ranked_chunks = rank_chunks(
                query_vector,
                records,
                top_k,
            )

        retrieval["candidate_count"] = len(ranked_chunks)
        return ranked_chunks