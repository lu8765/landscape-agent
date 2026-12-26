"""工具注册表 + 权限闸门（唯一出口）。

架构上这是「执行核」唯一的工具出口与唯一闸门实现：
    service 层 → ToolRegistry.call() → 闸门 → 输入契约 → 调用池 → 工具

任何工具绕过这里直接被调用，都视为架构违规；contracts.gate 只是这里的转出，
不再保留第二份判定逻辑。
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Awaitable, Callable, Optional

from common.exceptions import ContractError, ToolGateError
from common.logger import warning
from common.types import RegisteredCalculation, ToolCall
from kernel.bus import Stage
from kernel import pool

from .base import BaseTool, ToolResult
from .calculator import TOOL as CALC
from .spec_search import TOOL as SPEC_SEARCH

# ---------------------------------------------------------------- 登记

TOOLS: Mapping[str, BaseTool] = {
    SPEC_SEARCH.name: SPEC_SEARCH,
    CALC.name: CALC,
}

# 工具风险等级（与 BaseTool.risk 一致，集中列一份便于审计）
TOOL_RISK: Mapping[str, str] = {n: t.risk for n, t in TOOLS.items()}


def _gate_tool(name: str, tool: BaseTool, mode: str = "auto",
               user_approved: bool = False) -> None:
    """权限闸门唯一判定：未登记 / 写工具未确认 / 只读模式写工具。"""
    if tool.risk == "write" and not user_approved:
        raise ToolGateError(
            f"「{name}」会产生外部影响，需要你确认后再执行",
            detail="工具被权限闸门拦截",
        )
    if mode == "readonly" and tool.risk == "write":
        raise ToolGateError(f"当前为只读模式，不能调用「{name}」")


def gate(name: str, mode: str = "auto", user_approved: bool = False) -> None:
    """按全局登记表执行权限闸门；不通过抛 ToolGateError。"""
    tool = TOOLS.get(name)
    if tool is None:
        raise ToolGateError(f"工具未登记：{name}")
    _gate_tool(name, tool, mode, user_approved)


# ---------------------------------------------------------------- 注册表

class ToolRegistry:
    """按名调用工具，统一闸门、输入校验、调用池计时与 trace。"""

    def __init__(self, tools: Optional[Mapping[str, BaseTool]] = None,
                 tracer: Optional[Callable[[ToolCall], Awaitable[None] | None]] = None) -> None:
        self.tools: Mapping[str, BaseTool] = dict(tools or TOOLS)
        self.tracer = tracer
        self.calls: list[ToolCall] = []
        if tools is None:
            self._bind_skill_catalog()

    def _bind_skill_catalog(self) -> None:
        """把执行核登记的工具能力传给技能库，用于能力报告一致性比对。"""
        from kernel.registry import get_skills
        skills = get_skills()
        binder = getattr(skills, "bind_implementations", None)
        if not callable(binder):
            return
        specs: list[Mapping[str, object]] = []
        for tool in self.tools.values():
            calcs: list[Mapping[str, object]] = []
            for item in tool.calculations:
                calcs.append({
                    "metric": item.metric, "op": item.op,
                    "inputs": list(item.inputs),
                    "arg_names": list(item.arg_names or item.inputs),
                })
            specs.append({
                "name": tool.name, "description": tool.description,
                "risk": tool.risk, "required": list(tool.required),
                "parameters": dict(tool.parameters), "calculations": calcs,
            })
        binder(specs)

    # ---- 查询
    def list_tools(self) -> list[Mapping[str, object]]:
        return [t.schema() for t in self.tools.values()]

    def names(self) -> list[str]:
        return list(self.tools.keys())

    def has(self, name: str) -> bool:
        return name in self.tools

    def registered_calculations(self) -> tuple[RegisteredCalculation, ...]:
        """汇总本注册表内所有工具声明的计算能力，供工序计划组装。"""
        items: list[RegisteredCalculation] = []
        for tool in self.tools.values():
            for spec in tool.calculations:
                items.append(RegisteredCalculation(
                    tool=tool.name,
                    metric=spec.metric,
                    op=spec.op,
                    inputs=spec.inputs,
                    arg_names=spec.arg_names or spec.inputs,
                ))
        return tuple(items)

    # ---- 调用
    async def call(self, name: str, args: Mapping[str, object], ctx: object = None,
                   *, mode: str = "auto", user_approved: bool = False,
                   session_id: str = "default", trace_id: str = "") -> ToolResult:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolGateError(f"工具未登记：{name}")
        _gate_tool(name, tool, mode, user_approved)
        tool.validate(args)

        t0 = time.perf_counter()

        async def _invoke() -> ToolResult:
            return await tool.run(args, ctx)

        fallback = ToolResult(ok=False, error=f"调用池未完成工具调用：{name}")
        raw_result = await pool.invoke(
            name, _invoke, stage=Stage.PRE_TOOL,
            session_id=session_id, trace_id=trace_id,
            payload=dict(args), fallback=fallback,
        )
        if isinstance(raw_result, ToolResult):
            result = raw_result
        else:
            result = fallback
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        result = ToolResult(ok=result.ok, data=result.data,
                            error=result.error, latency_ms=latency_ms)

        call = ToolCall(
            tool=name,
            args=dict(args),
            ok=result.ok,
            error=result.error,
            latency_ms=latency_ms,
        )
        self.calls.append(call)

        if self.tracer:
            try:
                maybe = self.tracer(call)
                if hasattr(maybe, "__await__"):
                    await maybe
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                warning("tracer_failed", error=str(exc))

        return result

    async def call_safe(self, name: str, args: Mapping[str, object],
                        ctx: object = None) -> ToolResult:
        """不抛异常版本：返回 ToolResult（不二次包装）。"""
        try:
            return await self.call(name, args, ctx)
        except (ToolGateError, ContractError, KeyError) as exc:
            return ToolResult(ok=False, error=str(exc))

    def reset_calls(self) -> None:
        self.calls = []


__all__ = ["ToolRegistry", "TOOLS", "TOOL_RISK", "gate", "ToolCall"]