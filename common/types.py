"""公共类型别名与数据契约（零业务依赖，任何层都能 import）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---- 基础别名 ----
JsonDict = Dict[str, Any]
TraceId = str
SlotMap = Dict[str, str]


@dataclass
class SpecHit:
    """一条命中的规范条文（检索层 → 检测层 → 输出层共用的契约）。"""

    clause_id: str          # 条文号，如 "GB50420-2007 3.0.2"
    title: str              # 条款标题
    content: str            # 条文原文
    source: str             # 来源文件名
    score: float = 0.0      # 归一化相关度 0~1
    page: Optional[int] = None
    kind: str = "vector"    # vector / keyword / hybrid

    def cite(self) -> str:
        """引用格式：对外输出必须能溯源到条号。"""
        return f"《{self.source}》{self.clause_id} {self.title}".strip()


@dataclass
class ToolCall:
    """工具调用记录，用于 trace 与评测。"""

    tool: str
    args: JsonDict = field(default_factory=dict)
    ok: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0


@dataclass
class Violation:
    """检测中台开出的一条问题。"""

    rule_id: str
    clause_id: str          # 对应的规范条文号
    level: str              # FATAL（硬拦截）/ WARN（提示）
    message: str            # 人话说明
    actual: Optional[float] = None
    expected: Optional[str] = None

    def to_dict(self) -> JsonDict:
        return {
            "rule_id": self.rule_id,
            "clause_id": self.clause_id,
            "level": self.level,
            "message": self.message,
            "actual": self.actual,
            "expected": self.expected,
        }


# 检测结果
CheckReport = Tuple[bool, List[Violation]]
