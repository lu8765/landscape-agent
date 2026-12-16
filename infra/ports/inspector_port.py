"""检测中台端口（Port）：执行核只认这个接口，不认实现。

对齐架构图「检测中台 / 层间契约·微子规则·全程监控」：
输入侧校验、输出侧溯源、缺料反问都归它；换规则引擎或接外部审查服务，上层零改动。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from common.types import Violation


@runtime_checkable
class InspectorPort(Protocol):
    """校验与溯源能力。实现方：inspector.validator.Inspector。"""

    def inspect(self, facts: Dict[str, Any]) -> Tuple[bool, List[Violation]]:
        """输入侧：事实是否合规。"""
        ...

    def validate_output(self, draft: str,
                        hits: Optional[List[Any]] = None) -> Tuple[bool, List[Violation]]:
        """输出侧：结论能否溯源到条文。"""
        ...

    def missing_required(self, facts: Dict[str, Any],
                         required: Optional[List[str]] = None) -> List[str]:
        """缺料判定：缺数据 ≠ 不合规。"""
        ...

    def ask_for(self, missing: List[str], limit: int = 1) -> str:
        """把缺失槽位翻译成人话反问。"""
        ...

    def explain(self, violations: List[Violation]) -> str:
        """把违规翻译成可对照条文的说明。"""
        ...
