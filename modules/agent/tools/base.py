"""技能库契约：所有工具实现同一个输入/输出形状，MCP 协议兼容。

三个稳定点：
    1. 执行核只认 BaseTool，换实现（本地函数 → MCP Server → HTTP）不动业务代码；
    2. 输入校验（validate）+ 输出结构（ToolResult）集中在工具内；
    3. 每个工具自带 risk 与 calculations 能力声明，闸门与计划都从登记信息读取。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Optional

from common.exceptions import ContractError, ToolGateError
from common.types import CalculationSpec


@dataclass
class ToolResult:
    ok: bool = True
    data: Mapping[str, object] = field(default_factory=dict)
    error: Optional[str] = None
    latency_ms: float = 0.0

    @property
    def payload(self) -> Mapping[str, object]:
        return self.data if self.ok else {}


class BaseTool(ABC):
    """工具契约。子类实现 _run；run() 负责异常包装与结果归一。"""

    name: str = "base"
    description: str = ""
    # read（无副作用）/ write（有副作用，需确认）
    risk: str = "read"
    # 输入必填字段，缺失直接拒调，不让错误流到工具内部
    required: Sequence[str] = ()
    # 参数描述，供 LLM tool-calling 与 MCP list_tools 使用
    parameters: Mapping[str, object] = {}
    # 计算能力声明：工具登记自己能算哪些指标（工序计划据此组装）
    calculations: tuple[CalculationSpec, ...] = ()

    def schema(self) -> Mapping[str, object]:
        """MCP tools/list 返回结构。"""
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk,
            "inputSchema": {
                "type": "object",
                "properties": dict(self.parameters),
                "required": list(self.required),
            },
        }

    def validate(self, args: Mapping[str, object]) -> None:
        missing: list[str] = []
        for key in self.required:
            value = args.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(key)
        if missing:
            raise ContractError(
                f"工具 {self.name} 缺少必填参数：{', '.join(missing)}",
                detail="请补齐后重试",
            )

    async def run(self, args: Mapping[str, object], ctx: object) -> ToolResult:
        try:
            res = await self._run(args, ctx)
            if isinstance(res, ToolResult):
                return res                      # 已经是，不再包
            if isinstance(res, Mapping) and res.get("ok") is False:
                return ToolResult(ok=False, data=res,
                                  error=str(res.get("error") or "工具执行失败"))
            return ToolResult(ok=True, data=res)
        except (ContractError, ToolGateError, ValueError, TypeError, KeyError,
                ZeroDivisionError, OSError, TimeoutError) as exc:
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}")

    @abstractmethod
    async def _run(self, args: Mapping[str, object], ctx: object) -> Mapping[str, object] | ToolResult:
        ...