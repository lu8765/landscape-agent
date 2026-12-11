"""执行核契约：工序计划、风险闸门、输出 schema。

把「能调什么工具、什么条件下能调、输出长什么样」集中在一处，
service 层只按计划走，规则变更不改流程代码。
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from common.exceptions import ToolGateError

from .tools import TOOL_RISK, TOOLS

# 工序计划：合规检查的标准流水线（步骤 6 的 LangGraph 节点即按此拆）
PIPELINE: Sequence[str] = ("spec_search", "calculator")

# 输出契约：最终答复必须带这些字段，缺一即 ContractError
REQUIRED_OUTPUT_KEYS: Sequence[str] = ("type",)


def gate(name: str, mode: str = "auto", user_approved: bool = False) -> None:
    """权限闸门。write 类工具必须拿到用户确认，否则抛 ToolGateError。"""
    if name not in TOOLS:
        raise ToolGateError(f"工具未登记：{name}")
    risk = TOOL_RISK.get(name, "read")
    if risk == "write" and not user_approved:
        raise ToolGateError(f"「{name}」有副作用，需你确认后执行")
    if mode == "readonly" and risk == "write":
        raise ToolGateError(f"只读模式下不能调用「{name}」")


def plan_for(facts: Dict[str, object]) -> List[Dict[str, object]]:
    """按当前已知信息组装工序。

    规则：能算出绿地率就先算（确定性优先），再去检索对应条文，
    这样检索词里能带上真实数值，召回更准。
    """
    steps: List[Dict[str, object]] = []
    if facts.get("green_area") and facts.get("total_area"):
        steps.append({"tool": "calculator", "args": {
            "op": "green_rate",
            "green_area": facts["green_area"],
            "total_area": facts["total_area"],
        }})
    steps.append({"tool": "spec_search", "args": {
        "query": facts.get("query") or _default_query(facts),
        "top_k": int(facts.get("top_k") or 5),
    }})
    return steps


def _default_query(facts: Dict[str, object]) -> str:
    ptype = str(facts.get("project_type") or "")
    city = str(facts.get("city") or "")
    return f"{city}{ptype}绿地率 绿化用地 规范条文要求".strip()


def validate_output(out: Dict[str, object]) -> None:
    if not isinstance(out, dict):
        raise ToolGateError("输出契约失败：必须是 dict")
    for k in REQUIRED_OUTPUT_KEYS:
        if k not in out:
            raise ToolGateError(f"输出契约失败：缺字段 {k}")
