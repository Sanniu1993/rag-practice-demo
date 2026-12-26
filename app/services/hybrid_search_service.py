import re

from app.schemas.document import DocumentChunk


_RRF_CONSTANT = 60
_TOKEN_RUNS = re.compile(r"[^\W_]+")


def _character_bigrams(text: str) -> set[str]:
    """提取连续文字或数字中的相邻字符对。"""
    pairs: set[str] = set()

    for run in _TOKEN_RUNS.findall(text.casefold()):
        for index in range(len(run) - 1):
            pairs.add(run[index:index + 2])

    return pairs


def fuse_semantic_and_lexical_ranking(
    query: str,
    semantic_ranking: list[tuple[DocumentChunk, float]],
) -> list[tuple[DocumentChunk, float]]:
    """在完整语义榜单上计算词面排名，再融合两路名次。"""
    query_pairs = _character_bigrams(query)
    lexical_counts: dict[str, int] = {}

    for chunk, _score in semantic_ranking:
        shared_count = len(
            query_pairs & _character_bigrams(chunk.content)
        )
        if shared_count > 0:
            lexical_counts[chunk.chunk_id] = shared_count

    # 从高到低排列命中数。相同命中数共享首次出现的名次。
    lexical_rank_by_count: dict[int, int] = {}
    sorted_counts = sorted(lexical_counts.values(), reverse=True)

    for rank, count in enumerate(sorted_counts, start=1):
        lexical_rank_by_count.setdefault(count, rank)

    fused_ranking: list[tuple[DocumentChunk, float]] = []

    for semantic_rank, (chunk, _score) in enumerate(
        semantic_ranking,
        start=1,
    ):
        fused_score = 1.0 / (_RRF_CONSTANT + semantic_rank)

        shared_count = lexical_counts.get(chunk.chunk_id)
        if shared_count is not None:
            lexical_rank = lexical_rank_by_count[shared_count]
            fused_score += 1.0 / (_RRF_CONSTANT + lexical_rank)

        fused_ranking.append((chunk, fused_score))

    # Python 的稳定排序会在融合分数相同时保留原语义顺序。
    fused_ranking.sort(key=lambda item: item[1], reverse=True)
    return fused_ranking