from pathlib import Path

from app.evaluation.schemas import EvaluationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "travel_policy_v2.json"
)


def load_evaluation_dataset(
    path: Path = DEFAULT_DATASET_PATH,
) -> EvaluationDataset:
    """加载评估题集，并核对标注证据仍存在于指定来源文件中。"""
    raw = path.read_text(encoding="utf-8")

    dataset = EvaluationDataset.model_validate_json(raw)

    source_path = PROJECT_ROOT / dataset.source_path
    source_text = source_path.read_text(
        encoding="utf-8"
    )

    for evidence in dataset.evidence:
        if evidence.section_title not in source_text:
            raise ValueError(
                f"{evidence.evidence_id} 的章节标题"
                "不存在于来源文件"
            )

        if evidence.quote not in source_text:
            raise ValueError(
                f"{evidence.evidence_id} 的原文摘录"
                "不存在于来源文件"
            )

    return dataset