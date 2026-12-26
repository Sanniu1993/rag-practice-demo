from dataclasses import dataclass
from enum import Enum

class Role(str, Enum):
    """定义当前知识库支持的用户角色。"""

    EMPLOYEE = "employee"
    FINANCE = "finance"


@dataclass(frozen=True)
class UserIdentity:
    """保存认证完成后由服务端提供的用户身份。"""

    user_id: str
    role: Role
    department: str

@dataclass(frozen=True)
class DocumentAccessPolicy:
    """定义一份文档可供哪些角色及部门读取。"""

    allowed_roles: frozenset[Role]
    allowed_departments: frozenset[str] | None = None