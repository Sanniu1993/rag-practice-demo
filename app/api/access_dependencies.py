import os
from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.schemas.access import Role, UserIdentity

from app.services.access_service import can_read_document


_bearer = HTTPBearer(auto_error=False)


def require_demo_identity(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(_bearer),
    ],
) -> UserIdentity:
    """验证本地演示凭证并返回服务端定义的身份。"""
    employee_token = os.environ.get("RAG_DEMO_EMPLOYEE_TOKEN")
    finance_token = os.environ.get("RAG_DEMO_FINANCE_TOKEN")

    if not employee_token or not finance_token or employee_token == finance_token:
        raise HTTPException(
            status_code=503,
            detail="演示身份凭证尚未正确配置",
        )

    if credentials is not None:
        supplied = credentials.credentials.encode("utf-8")

        if compare_digest(supplied, employee_token.encode("utf-8")):
            return UserIdentity(
                user_id="demo-employee",
                role=Role.EMPLOYEE,
                department="business",
            )

        if compare_digest(supplied, finance_token.encode("utf-8")):
            return UserIdentity(
                user_id="demo-finance",
                role=Role.FINANCE,
                department="finance",
            )

    raise HTTPException(
        status_code=401,
        detail="请提供有效的访问凭证",
        headers={"WWW-Authenticate": "Bearer"},
    )

DemoIdentity = Annotated[UserIdentity, Depends(require_demo_identity)]


def require_document_access(
    identity: UserIdentity,
    document_id: str,
    *,
    action: str,
) -> None:
    """检查当前用户的文档权限，拒绝时返回 HTTP 403。"""
    if not can_read_document(
        identity,
        document_id,
        action=action,
    ):
        raise HTTPException(
            status_code=403,
            detail="无权读取该文档",
        )
