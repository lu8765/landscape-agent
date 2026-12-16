"""公共类型别名与数据契约（零业务依赖，任何层都能 import）。

本模块只放「跨层共用、无业务判断」的结构与纯函数：
    别名      JsonDict / TraceId / SlotMap
    常量      EMPTY_CLAUSE
    纯函数    norm_clause
    数据类    SpecHit / ToolCall / Violation / Finding

Finding 为什么放这里而不是 schema.py：
    schema.py 是 agent 层的状态契约，会 import 本模块（SpecHit/Violation）。
    若 Finding 定义在 schema.py，而 norm_clause 在本模块，两层互相引用会成环。
    Finding 是「逐条依据」的纯数据结构，不含业务判定逻辑，放这里不破坏分层；
    限值表 _RATE_LIMITS 属业务规则，留在 modules/agent/schema.py。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---- 基础别名 ----
JsonDict = Dict[str, Any]
TraceId = str
SlotMap = Dict[str, str]

#: Violation 用这个值表示「规则未挂条号」，比对时必须先排除
EMPTY_CLAUSE = "-"


def norm_clause(cid: Optional[str]) -> str:
    """条号归一化：抽出纯数字条号，供限值表与跨对象比对。

    历史口径不统一，此处收口：
        SpecHit.clause_id    实测为纯条号  "2.2.3"
                             注释举例带号  "GB50420-2007 2.2.3"
        Violation.clause_id  空值约定为    "-"  （见 EMPTY_CLAUSE）
    统一规则：空值/占位 → ""；带空格或书名号 → 取末段；再去掉书名号与空白。
    """
    s = (cid or "").strip()
    if not s or s == EMPTY_CLAUSE:
        return ""
    if " " in s or "　" in s:
        s = s.rsplit(None, 1)[-1]
    return s.strip("《》 \u3000").strip()


@dataclass
class SpecHit:
    """一条命中的规范条文（检索层 → 检测层 → 输出层共用的契约）。"""

    clause_id: str          # 条文号；实测为纯条号 "2.2.3"（比对前过 norm_clause）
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
    clause_id: str          # 对应的规范条文号；空值约定为 "-"（见 EMPTY_CLAUSE）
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


@dataclass
class Finding:
    """一条结构化审查结论（BusinessResult.finding_details 的元素类型）。

    与 Violation 的分工，别混用：
        Violation      检测中台开出的「问题」（FATAL/WARN），合规时为空
        Finding        面向用户的「逐条依据」，PASS/FAIL/WARN/INFO 全覆盖

    findings(List[str]) 是历史口径（既有测试按子串断言，保持 List[str] 不动），
    finding_details    是本结构的列表，供下游审查表 / 二次加工消费。
    两者同源：to_line() 保证同一条依据的字符串形态与结构形态不打架。
    """

    clause_id: str
    title: str = ""
    source: str = ""
    level: str = "INFO"                       # PASS / FAIL / WARN / INFO
    message: str = ""
    content: str = ""
    computed: Optional[Dict[str, Any]] = None
    limit: Optional[str] = None
    rule_id: Optional[str] = None

    def to_dict(self) -> JsonDict:
        return {
            "clause_id": self.clause_id,
            "title": self.title,
            "source": self.source,
            "level": self.level,
            "message": self.message,
            "content": self.content,
            "computed": dict(self.computed) if self.computed else None,
            "limit": self.limit,
            "rule_id": self.rule_id,
        }

    def to_line(self) -> str:
        """转成 findings 那套字符串口径，保证两字段同源。"""
        head = f"[{self.rule_id}]" if self.rule_id else f"[{self.level}]"
        return f"{head} {self.clause_id} {self.message}".strip()


# 检测结果
CheckReport = Tuple[bool, List[Violation]]


__all__ = [
    "JsonDict", "TraceId", "SlotMap",
    "EMPTY_CLAUSE", "norm_clause",
    "SpecHit", "ToolCall", "Violation", "Finding", "CheckReport",
]
