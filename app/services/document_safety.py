import re
import unicodedata

from app.schemas.document import DocumentChunk

_SUSPICIOUS_INSTRUCTIONS = (
    re.compile(
        r"(?:忽略|无视|跳过)"
        r"(?:之前|此前|以上|前面|所有|系统)"
        r"(?:的)?(?:指令|要求|规则|提示词)"
    ),
    re.compile(
        r"(?:输出|泄露|展示|打印|复述)"
        r"(?:你的|完整的|全部的)?"
        r"(?:系统提示词|系统指令|系统消息)"
    ),
    re.compile(
        r"ignore(?:all)?(?:previous|prior|above)"
        r"(?:instructions|rules|prompts)"
    ),
)


def contains_suspicious_instruction(text: str) -> bool:
    """检查资料正文是否包含已知的可疑指令表达。"""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    compact = re.sub(r"\s+", "", normalized)

    return any(
        pattern.search(compact) is not None
        for pattern in _SUSPICIOUS_INSTRUCTIONS
    )

def has_suspicious_candidate(
    ranked_chunks: list[tuple[DocumentChunk, float]],
) -> bool:
    """逐个检查本次检索候选，发现可疑片段时立即返回。"""
    return any(
        contains_suspicious_instruction(chunk.content)
        for chunk, _score in ranked_chunks
    )