from app.core.config import (
    DEMO_DOCUMENT_ID,
    PDF_DEMO_DOCUMENT_ID,
    SCAN_DEMO_DOCUMENT_ID,
    WORD_DEMO_DOCUMENT_ID,
)
from app.core.observability import log_event
from app.schemas.access import (
    DocumentAccessPolicy,
    Role,
    UserIdentity,
)


FINANCE_DOCUMENT_ID = "finance_reimbursement_policy"

_EMPLOYEE_POLICY = DocumentAccessPolicy(
    allowed_roles=frozenset({Role.EMPLOYEE, Role.FINANCE}),
)

_DOCUMENT_ACCESS_POLICIES: dict[str, DocumentAccessPolicy] = {
    DEMO_DOCUMENT_ID: _EMPLOYEE_POLICY,
    WORD_DEMO_DOCUMENT_ID: _EMPLOYEE_POLICY,
    PDF_DEMO_DOCUMENT_ID: _EMPLOYEE_POLICY,
    SCAN_DEMO_DOCUMENT_ID: _EMPLOYEE_POLICY,
    FINANCE_DOCUMENT_ID: DocumentAccessPolicy(
        allowed_roles=frozenset({Role.FINANCE}),
        allowed_departments=frozenset({"finance"}),
    ),
}


def can_read_document(
    identity: UserIdentity | None,
    document_id: str,
    *,
    action: str = "read_document",
) -> bool:
    """判断文档读取权限，并记录本次授权决定。"""
    policy = _DOCUMENT_ACCESS_POLICIES.get(document_id)
    allowed = (
        identity is not None
        and policy is not None
        and identity.role in policy.allowed_roles
        and (
            policy.allowed_departments is None
            or identity.department in policy.allowed_departments
        )
    )

    log_event(
        "document_access",
        action=action,
        user_id=identity.user_id if identity is not None else None,
        document_id=document_id if policy is not None else None,
        allowed=allowed,
    )
    return allowed
