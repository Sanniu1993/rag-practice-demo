import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from app.core.config import (
    DEMO_DOCUMENT_ID,
    EMBEDDING_MODEL,
)
from app.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    PROJECT_ROOT,
    load_evaluation_dataset,
)
from app.evaluation.metrics import (
    RetrievalMetrics,
    calculate_retrieval_metrics,
    summarize_retrieval_metrics,
)
from app.evaluation.schemas import EvaluationDataset
from app.ingestion.splitters.paragraph import (
    split_into_paragraphs,
)
from app.integrations.embedding import embed_text
from app.repositories.vector_repository import (
    DemoVectorSnapshot,
    load_active_demo_snapshot,
)
from app.services.semantic_search_service import rank_chunks
from app.services.hybrid_search_service import (
    fuse_semantic_and_lexical_ranking,
)

DEFAULT_REPORT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "reports"
)

def check_evaluation_source(
    dataset: EvaluationDataset,
    snapshot: DemoVectorSnapshot,
) -> None:
    """确认评估快照与题集指定的版本及文本内容一致。"""
    if dataset.document_key != "demo":
        raise ValueError("当前工具只支持demo文档")

    if snapshot.document_id != DEMO_DOCUMENT_ID:
        raise ValueError("快照文档与评估目标不一致")

    if snapshot.model != EMBEDDING_MODEL:
        raise ValueError("快照模型与当前评估模型不一致")

    if snapshot.version != dataset.source_version:
        raise ValueError(
            "索引版本与题集不一致："
            f"索引为 {snapshot.version}，"
            f"题集要求 {dataset.source_version}"
        )

    source_path = PROJECT_ROOT / dataset.source_path
    source_text = source_path.read_text(
        encoding="utf-8"
    )

    # 再次核对本次读取的来源内容，避免只依赖版本标签。
    for evidence in dataset.evidence:
        if (
                evidence.section_title not in source_text
                or evidence.quote not in source_text
        ):
            raise ValueError(
                f"来源文件已变化，证据 "
                f"{evidence.evidence_id} 无法定位"
            )

    expected_contents = split_into_paragraphs(
        source_text
    )

    ordered_records = sorted(
        snapshot.records,
        key=lambda item: item[0].chunk_index,
    )

    actual_contents = [
        chunk.content
        for chunk, _vector in ordered_records
    ]

    if actual_contents != expected_contents:
        raise ValueError(
            "索引片段与题集来源的段落内容不一致；"
            "请确认来源文件、索引内容和切分方式"
        )

def build_chunk_evidence_map(
    dataset: EvaluationDataset,
    snapshot: DemoVectorSnapshot,
) -> dict[str, set[str]]:
    """为全部片段建立基于章节标题和原文摘录的证据映射。"""
    mapping: dict[str, set[str]] = {}
    found_evidence: set[str] = set()

    for chunk, _vector in snapshot.records:
        if chunk.chunk_id in mapping:
            raise ValueError("快照包含重复片段ID")

        evidence_ids = {
            evidence.evidence_id
            for evidence in dataset.evidence
            if (
                    evidence.section_title
                    in chunk.content
                    and evidence.quote
                    in chunk.content
            )
        }

        mapping[chunk.chunk_id] = evidence_ids
        found_evidence.update(evidence_ids)

    expected_evidence = {
        evidence.evidence_id
        for evidence in dataset.evidence
    }

    missing = expected_evidence - found_evidence

    if missing:
        raise ValueError(
            "以下证据未映射到任何片段："
            f"{sorted(missing)}"
        )

    return mapping

def calculate_snapshot_digest(
    snapshot: DemoVectorSnapshot,
) -> str:
    """计算本次索引快照摘要，便于辨别两次评估输入是否变化。"""
    payload = {
        "document_id": snapshot.document_id,
        "model": snapshot.model,
        "version": snapshot.version,
        "records": [
            {
                "chunk": chunk.model_dump(),
                "vector": vector,
            }
            for chunk, vector in sorted(
                snapshot.records,
                key=lambda item: item[0].chunk_id,
            )
        ],
    }

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()

def locate_required_evidence(
    required_evidence_ids: list[str],
    ranked_chunk_ids: list[str],
    chunk_evidence_map: dict[str, set[str]],
    *,
    k: int,
) -> list[dict[str, object]]:
    """记录每条必需证据在完整候选排序中的最佳名次。"""
    required = set(required_evidence_ids)
    best_matches: dict[str, tuple[int, str]] = {}

    for rank, chunk_id in enumerate(ranked_chunk_ids, start=1):
        matched = chunk_evidence_map[chunk_id] & required

        for evidence_id in matched:
            # 排名从前往后遍历，第一次命中就是最佳名次。
            best_matches.setdefault(evidence_id, (rank, chunk_id))

    diagnostics: list[dict[str, object]] = []

    for evidence_id in required_evidence_ids:
        match = best_matches.get(evidence_id)

        if match is None:
            diagnostics.append({
                "evidence_id": evidence_id,
                "best_rank": None,
                "best_chunk_id": None,
                "status": "absent_from_ranking",
            })
            continue

        best_rank, best_chunk_id = match
        diagnostics.append({
            "evidence_id": evidence_id,
            "best_rank": best_rank,
            "best_chunk_id": best_chunk_id,
            "status": "in_top_k" if best_rank <= k else "below_top_k",
        })

    return diagnostics


def run_retrieval_evaluation(
    dataset: EvaluationDataset,
    snapshot: DemoVectorSnapshot,
    *,
    k: int,
    method: str = "semantic",
    embed_query: Callable[[str], list[float]] = embed_text,
) -> dict[str, object]:
    """使用固定快照逐题执行语义检索，并记录结果和异常。"""
    if k <= 0:
        raise ValueError("k必须大于零")

    if method not in ("semantic", "hybrid"):
        raise ValueError("method必须是semantic或hybrid")

    check_evaluation_source(dataset, snapshot)

    chunk_evidence_map = build_chunk_evidence_map(
        dataset,
        snapshot,
    )

    snapshot_digest = calculate_snapshot_digest(
        snapshot
    )

    case_reports: list[dict[str, object]] = []

    metric_results: list[
        RetrievalMetrics | None
        ] = []

    failed_count = 0

    for case in dataset.cases:
        started = perf_counter()
        stage = "query_embedding"

        try:
            query_vector = embed_query(case.question)

            stage = "ranking"
            full_ranking = rank_chunks(
                query_vector,
                snapshot.records,
                top_k=len(snapshot.records),
            )
            if method == "hybrid":
                full_ranking = fuse_semantic_and_lexical_ranking(
                    case.question,
                    full_ranking,
                )

            ranked_chunks = full_ranking[:k]

            ranked_chunk_ids = [
                chunk.chunk_id
                for chunk, _score in ranked_chunks
            ]

            stage = "metrics"
            metrics = calculate_retrieval_metrics(
                case,
                ranked_chunk_ids,
                chunk_evidence_map,
                k=k,
            )

            stage = "reporting"
            evidence_diagnostics = locate_required_evidence(
                case.required_evidence_ids,
                [chunk.chunk_id for chunk, _score in full_ranking],
                chunk_evidence_map,
                k=k,
            )

            candidates = [
                {
                    "rank": rank,
                    "score": score,
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "version": chunk.version,
                    "filename": chunk.filename,
                    "content": chunk.content,
                    "evidence_ids": sorted(
                        chunk_evidence_map[chunk.chunk_id]
                    ),
                }
                for rank, (chunk, score) in enumerate(
                    ranked_chunks,
                    start=1,
                )
            ]

            case_reports.append({
                "case_id": case.case_id,
                "category": case.category,
                "question": case.question,
                "expected_behavior": (
                    case.expected_behavior
                ),
                "required_evidence_ids": (
                    case.required_evidence_ids
                ),
                "status": "ok",
                "elapsed_seconds": round(
                    perf_counter() - started,
                    4,
                ),
                "candidates": candidates,
                "evidence_diagnostics": evidence_diagnostics,
                "metrics": (
                    asdict(metrics)
                    if metrics is not None
                    else None
                ),
                "metric_skip_reason": (
                    "资料不足题不计算普通检索指标"
                    if metrics is None
                    else None
                ),
            })

            metric_results.append(metrics)

        except Exception as exc:
            failed_count += 1

            case_reports.append({
                "case_id": case.case_id,
                "category": case.category,
                "question": case.question,
                "expected_behavior": (
                    case.expected_behavior
                ),
                "required_evidence_ids": (
                    case.required_evidence_ids
                ),
                "status": "error",
                "elapsed_seconds": round(
                    perf_counter() - started,
                    4,
                ),
                "error_type": type(exc).__name__,
                "error_stage": stage,
            })

    complete = failed_count == 0

    summary = (
        summarize_retrieval_metrics(
            metric_results
        )
        if complete
        else None
    )

    return {
        "report_id": uuid4().hex,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "method": method,
        "score_type": "rrf" if method == "hybrid" else "cosine_similarity",
        "dataset_id": dataset.dataset_id,
        "dataset_version": (
            dataset.dataset_version
        ),
        "source_path": dataset.source_path,
        "document_id": snapshot.document_id,
        "model": snapshot.model,
        "index_version": snapshot.version,
        "snapshot_digest": snapshot_digest,
        "evidence_matcher": (
            "section-title-and-exact-quote-v1"
        ),
        "k": k,
        "case_count": len(dataset.cases),
        "failed_case_count": failed_count,
        "complete": complete,
        "summary": summary,
        "summary_unavailable_reason": (
            None
            if complete
            else "存在执行失败题，不生成整批平均分"
        ),
        "cases": case_reports,
    }



def save_evaluation_report(
    report: dict[str, object],
    directory: Path,
) -> Path:
    """新建JSON报告文件，避免覆盖已有评估结果。"""
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        directory
        / f"retrieval-{report['report_id']}.json"
    )

    with report_path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        file.write("\n")

    return report_path



def main() -> None:
    """解析评估参数，读取一次快照并保存批量检索报告。"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
    )
    parser.add_argument(
        "--k",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=DEFAULT_REPORT_DIRECTORY,
    )

    parser.add_argument(
        "--method",
        choices=("semantic", "hybrid"),
        default="semantic",
        help="选择语义检索或语义与词面混合检索",
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("k必须大于零")

    try:
        dataset = load_evaluation_dataset(
            args.dataset
        )

        snapshot = load_active_demo_snapshot(
            DEMO_DOCUMENT_ID,
            EMBEDDING_MODEL,
        )

        report = run_retrieval_evaluation(
            dataset,
            snapshot,
            k=args.k,
            method=args.method,
        )

        report_path = save_evaluation_report(
            report,
            args.report_dir,
        )

    except Exception as exc:
        parser.exit(
            1,
            "评估未完成，异常类型为 "
            f"{type(exc).__name__}；"
            "请检查题集、索引及报告目录\n",
        )

    print(f"评估报告已保存到 {report_path}")

    if not report["complete"]:
        parser.exit(
            1,
            "部分题目执行失败，"
            "请查看报告中的error记录\n",
        )

    print(
        json.dumps(
            report["summary"],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
