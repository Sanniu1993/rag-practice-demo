from dataclasses import dataclass
from statistics import mean

from app.evaluation.schemas import EvaluationCase



@dataclass(frozen=True)
class RetrievalMetrics:
    """保存一道可回答题在固定K下的检索指标。"""

    case_id: str
    k: int

    returned_count: int
    relevant_chunk_count: int
    hit_chunk_count: int

    required_evidence_count: int
    hit_evidence_count: int

    recall_at_k: float
    precision_at_k: float
    evidence_recall_at_k: float
    all_evidence_found: bool



def calculate_retrieval_metrics(
    case: EvaluationCase,
    ranked_chunk_ids: list[str],
    chunk_evidence_map: dict[str, set[str]],
    *,
    k: int,
) -> RetrievalMetrics | None:
    """根据固定语料的完整证据映射计算单题指标。

       资料不足题返回None，不参与普通召回率和精确率统计。
       映射必须包含该评估语料中的全部片段，无关片段映射为空集合。
    """
    if k <= 0:
        raise ValueError("k必须大于零")

    if (
            case.expected_behavior
            == "insufficient_evidence"
    ):
        return None

    if len(ranked_chunk_ids) != len(
            set(ranked_chunk_ids)
    ):
        raise ValueError(
            "检索结果包含重复片段ID，不能重复计分"
        )

    unknown_chunks = (
            set(ranked_chunk_ids)
            - set(chunk_evidence_map)
    )

    if unknown_chunks:
        raise ValueError(
            "检索结果包含未标注的片段："
            f"{sorted(unknown_chunks)}"
        )

    required_evidence = set(
        case.required_evidence_ids
    )

    if not required_evidence:
        raise ValueError(
            "可回答题必须标注必需证据"
        )

    available_evidence: set[str] = set()
    for evidence_ids in chunk_evidence_map.values():
        available_evidence.update(evidence_ids)

    missing_annotations = (
            required_evidence - available_evidence
    )

    if missing_annotations:
        raise ValueError(
            "当前语料映射没有承载以下必需证据："
            f"{sorted(missing_annotations)}"
        )

    relevant_chunk_ids = {
        chunk_id
        for chunk_id, evidence_ids
        in chunk_evidence_map.items()
        if evidence_ids & required_evidence
    }

    top_chunk_ids = ranked_chunk_ids[:k]

    hit_chunk_ids = (
            set(top_chunk_ids) & relevant_chunk_ids
    )

    retrieved_evidence: set[str] = set()

    for chunk_id in top_chunk_ids:
        retrieved_evidence.update(
            chunk_evidence_map[chunk_id]
        )

    hit_evidence = (
            retrieved_evidence & required_evidence
    )

    return RetrievalMetrics(
        case_id=case.case_id,
        k=k,
        returned_count=len(top_chunk_ids),
        relevant_chunk_count=len(
            relevant_chunk_ids
        ),
        hit_chunk_count=len(hit_chunk_ids),
        required_evidence_count=len(
            required_evidence
        ),
        hit_evidence_count=len(hit_evidence),
        recall_at_k=(
                len(hit_chunk_ids)
                / len(relevant_chunk_ids)
        ),
        precision_at_k=(
                len(hit_chunk_ids) / k
        ),
        evidence_recall_at_k=(
                len(hit_evidence)
                / len(required_evidence)
        ),
        all_evidence_found=(
                hit_evidence == required_evidence
        ),
    )


def summarize_retrieval_metrics(
    results: list[RetrievalMetrics | None],
) -> dict[str, int | float | None]:
    """按题目等权计算宏平均，资料不足题单独统计。"""
    scored = [
        item
        for item in results
        if item is not None
    ]

    skipped_count = (
        len(results) - len(scored)
    )

    k_values = {
        item.k
        for item in scored
    }

    if len(k_values) > 1:
        raise ValueError(
            "不同K的结果不能放在同一组中汇总"
        )

    if not scored:
        return {
            "k": None,
            "scored_case_count": 0,
            "skipped_case_count": skipped_count,
            "mean_recall_at_k": None,
            "mean_precision_at_k": None,
            "mean_evidence_recall_at_k": None,
            "all_evidence_found_rate": None,
        }

    return {
        "k": scored[0].k,
        "scored_case_count": len(scored),
        "skipped_case_count": skipped_count,
        "mean_recall_at_k": mean(
            item.recall_at_k
            for item in scored
        ),
        "mean_precision_at_k": mean(
            item.precision_at_k
            for item in scored
        ),
        "mean_evidence_recall_at_k": mean(
            item.evidence_recall_at_k
            for item in scored
        ),
        "all_evidence_found_rate": mean(
            float(item.all_evidence_found)
            for item in scored
        ),
    }