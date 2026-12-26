from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EvidenceAnnotation(BaseModel):
    """标注原文中的一条业务证据。"""

    evidence_id: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class EvaluationCase(BaseModel):
    """描述一道评估题的证据要求和回答要求。"""

    case_id: str = Field(min_length=1)
    category: Literal[
        "direct",
        "paraphrase",
        "condition",
        "multi_evidence",
        "missing_scope",
        "missing_information",
    ]
    question: str = Field(min_length=1, max_length=100)

    expected_behavior: Literal[
        "answer",
        "insufficient_evidence",
    ]

    required_evidence_ids: list[str]

    answer_requirements: list[str] = Field(min_length=1)
    forbidden_conclusions: list[str] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def check_evidence_requirement(self) -> "EvaluationCase":
        """可回答题必须指定证据，证据编号不得重复。"""
        if (
            self.expected_behavior == "answer"
            and not self.required_evidence_ids
        ):
            raise ValueError(
                "可回答题必须至少标注一条必需证据"
            )

        if len(self.required_evidence_ids) != len(
            set(self.required_evidence_ids)
        ):
            raise ValueError("题目中的证据编号不能重复")

        return self


class EvaluationDataset(BaseModel):
    """描述固定来源版本上的一组业务评估题。"""

    dataset_id: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)

    document_key: Literal["demo"]
    source_path: str = Field(min_length=1)
    source_version: str = Field(min_length=1)

    evidence: list[EvidenceAnnotation] = Field(min_length=1)
    cases: list[EvaluationCase] = Field(min_length=1)

    @model_validator(mode="after")
    def check_identifiers(self) -> "EvaluationDataset":
        """检查题目及证据编号唯一，并检查证据引用有效。"""
        evidence_ids = [
            item.evidence_id
            for item in self.evidence
        ]
        case_ids = [
            item.case_id
            for item in self.cases
        ]

        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("证据编号不能重复")

        if len(case_ids) != len(set(case_ids)):
            raise ValueError("题目编号不能重复")

        known_evidence = set(evidence_ids)

        for case in self.cases:
            unknown = (
                set(case.required_evidence_ids)
                - known_evidence
            )

            if unknown:
                raise ValueError(
                    f"{case.case_id} 引用了未知证据："
                    f"{sorted(unknown)}"
                )

        return self