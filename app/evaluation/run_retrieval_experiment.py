import argparse
import json
from pathlib import Path
from uuid import uuid4

from app.core.config import DEMO_DOCUMENT_ID, EMBEDDING_MODEL
from app.evaluation.dataset import DEFAULT_DATASET_PATH, load_evaluation_dataset
from app.evaluation.run_retrieval import (
    DEFAULT_REPORT_DIRECTORY,
    run_retrieval_evaluation,
    save_evaluation_report,
)
from app.integrations.embedding import embed_text
from app.repositories.vector_repository import load_active_demo_snapshot


SUMMARY_FIELDS = (
    "mean_recall_at_k",
    "mean_precision_at_k",
    "mean_evidence_recall_at_k",
    "all_evidence_found_rate",
)


def score_delta(before: float | None, after: float | None) -> float | None:
    """计算实验组减基线组的差值。"""
    if before is None or after is None:
        return None
    return round(after - before, 6)


def compare_reports(baseline: dict, experiment: dict) -> dict[str, object]:
    """按题目和证据编号对齐两组结果。"""
    if not baseline["complete"] or not experiment["complete"]:
        raise ValueError("两组报告都完整时才能比较指标")

    summary_changes = {}
    for field in SUMMARY_FIELDS:
        before = baseline["summary"][field]
        after = experiment["summary"][field]
        summary_changes[field] = {
            "baseline": before,
            "experiment": after,
            "delta": score_delta(before, after),
        }

    experiment_cases = {case["case_id"]: case for case in experiment["cases"]}
    cases = []
    for before_case in baseline["cases"]:
        after_case = experiment_cases[before_case["case_id"]]
        after_evidence = {
            item["evidence_id"]: item
            for item in after_case["evidence_diagnostics"]
        }
        evidence = []
        for before in before_case["evidence_diagnostics"]:
            after = after_evidence[before["evidence_id"]]
            evidence.append({
                "evidence_id": before["evidence_id"],
                "baseline_rank": before["best_rank"],
                "experiment_rank": after["best_rank"],
                "baseline_status": before["status"],
                "experiment_status": after["status"],
            })

        before_metrics = before_case["metrics"]
        after_metrics = after_case["metrics"]
        cases.append({
            "case_id": before_case["case_id"],
            "question": before_case["question"],
            "recall_delta": score_delta(
                before_metrics["recall_at_k"] if before_metrics else None,
                after_metrics["recall_at_k"] if after_metrics else None,
            ),
            "evidence": evidence,
        })

    return {"summary_changes": summary_changes, "cases": cases}


def main() -> None:
    """用同一份索引快照和问题向量比较两种排序方式。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIRECTORY)
    args = parser.parse_args()
    if args.k <= 0:
        parser.error("k必须大于零")

    vectors: dict[str, list[float]] = {}

    def embed_baseline_query(question: str) -> list[float]:
        """缓存基线组成功生成的问题向量。"""
        if question not in vectors:
            vectors[question] = embed_text(question)
        return vectors[question]

    def embed_experiment_query(question: str) -> list[float]:
        """读取基线组已生成的向量。"""
        if question not in vectors:
            raise ValueError("基线组未能生成该问题的向量")
        return vectors[question]

    try:
        dataset = load_evaluation_dataset(args.dataset)
        snapshot = load_active_demo_snapshot(DEMO_DOCUMENT_ID, EMBEDDING_MODEL)
        baseline = run_retrieval_evaluation(
            dataset, snapshot, k=args.k, method="semantic",
            embed_query=embed_baseline_query,
        )
        experiment = run_retrieval_evaluation(
            dataset, snapshot, k=args.k, method="hybrid",
            embed_query=embed_experiment_query,
        )
        complete = baseline["complete"] and experiment["complete"]
        comparison = compare_reports(baseline, experiment) if complete else None
        report_path = save_evaluation_report({
            "report_id": f"experiment-{uuid4().hex}",
            "changed_variable": "ranking_method",
            "k": args.k,
            "complete": complete,
            "baseline": baseline,
            "experiment": experiment,
            "comparison": comparison,
        }, args.report_dir)
    except Exception as exc:
        parser.exit(1, f"实验未完成，异常类型为 {type(exc).__name__}\n")

    print(f"实验报告已保存到 {report_path}")
    if comparison is None:
        parser.exit(1, "存在执行失败的题目，请查看两组的单题报告\n")
    print(json.dumps(comparison["summary_changes"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
