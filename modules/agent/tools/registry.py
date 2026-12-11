"""工具注册表 + 权限闸门（contracts）。

架构上这是「执行核」唯一的工具出口：
    service 层 → gate() 判权限 → registry.call() 执行
任何工具绕过这里直接被调用，都视为架构违规（测试里可以断言这一点）。

风险分级
    read  : 无副作用，任何 mode 都可调用
    write : 有副作用（提交审批、写库），需要用户显式确认
"""
from __future__ import annotations

import time
from typing import Any, Awaitable, Callable, Dict, List, Optional

from common.exceptions import ToolGateError
from common.logger import warning
from common.types import ToolCall

from .base import BaseTool, ToolResult
from .calculator import TOOL as CALC
from .spec_search import TOOL as SPEC_SEARCH

# ---------------------------------------------------------------- 登记

TOOLS: Dict[str, BaseTool] = {
    SPEC_SEARCH.name: SPEC_SEARCH,
    CALC.name: CALC,
}

# 工具风险等级（与 BaseTool.risk 一致，集中列一份便于审计）
TOOL_RISK: Dict[str, str] = {n: t.risk for n, t in TOOLS.items()}


def gate(name: str, mode: str = "auto", user_approved: bool = False) -> None:
    """权限闸门。不通过抛 ToolGateError，由 service 层转成 NEED_CONFIRM。"""
    if name not in TOOLS:
        raise ToolGateError(f"工具未登记：{name}")
    if TOOL_RISK.get(name) == "write" and not user_approved:
        raise ToolGateError(
            f"「{name}」会产生外部影响，需要你确认后再执行",
            detail="工具被权限闸门拦截",
        )
    if mode == "readonly" and TOOL_RISK.get(name) == "write":
        raise ToolGateError(f"当前为只读模式，不能调用「{name}」")


# ---------------------------------------------------------------- 注册表


class ToolRegistry:
    """按名调用工具，统一计时与 trace。

    步骤 5-6 补 rule_check / llm_draft / detect_check 时，
    只需实现 BaseTool 子类并登记到 TOOLS，本类与 service 层都不用改。
    """

    def __init__(self, tools: Optional[Dict[str, BaseTool]] = None,
                 tracer: Optional[Callable[[ToolCall], Awaitable[None] | None]] = None) -> None:
        self.tools = dict(tools or TOOLS)
        self.tracer = tracer
        self.calls: List[ToolCall] = []

    # ---- 查询
    def list_tools(self) -> List[Dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def names(self) -> List[str]:
        return list(self.tools.keys())

    def has(self, name: str) -> bool:
        return name in self.tools

    # ---- 调用
    async def call(self, name: str, args: Dict[str, Any], ctx: Any = None) -> Dict[str, Any]:
        """返回工具 data；失败抛异常（含工具内部错误），由 service 决定转 CLARIFY 还是重试。"""
        if name not in self.tools:
            raise KeyError(f"工具未登记：{name}")
        tool = self.tools[name]
        t0 = time.perf_counter()
        result = await tool.run(args, ctx)
        call = ToolCall(tool=name, args=dict(args), ok=result.ok,
                        error=result.error,
                        latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        self.calls.append(call)
        if self.tracer:
            try:
                maybe = self.tracer(call)
                if hasattr(maybe, "__await__"):
                    await maybe
            except Exception as exc:
                warning("tracer_failed", error=str(exc))
        if not result.ok:
            raise RuntimeError(f"工具 {name} 执行失败：{result.error}")
        return result.data

    async def call_safe(self, name: str, args: Dict[str, Any],
                        ctx: Any = None) -> ToolResult:
        """不抛异常版本：返回 ToolResult，由调用方自行判断。"""
        try:
            data = await self.call(name, args, ctx)
            return ToolResult(ok=True, data=data)
        except Exception as exc:
            return ToolResult(ok=False, error=str(exc))

    def reset_calls(self) -> None:
        self.calls = []


__all__ = ["ToolRegistry", "TOOLS", "TOOL_RISK", "gate", "ToolCall"]
