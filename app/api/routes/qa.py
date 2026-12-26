from fastapi import APIRouter, HTTPException

from app.api.access_dependencies import DemoIdentity
from app.schemas.qa import QARequest, QAResponse
from app.services.qa_service import answer_demo_question


router = APIRouter(tags=["qa"])


@router.post("/qa", response_model=QAResponse)
def ask_question(
    body: QARequest,
    identity: DemoIdentity,
) -> QAResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="问题不能为空")

    return answer_demo_question(question, identity=identity)