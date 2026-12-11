"""技能库基类：所有工具实现同一个契约，MCP 协议兼容。

为什么值得抽象一层：
    1. 执行核只认 BaseTool，换实现（本地函数 → MCP Server → HTTP）不动业务代码；
    2. 契约（输入校验 + 输出结构）集中在工具内，检测中台才能统一体检；
    3. 每个工具自带 risk 等级，权限闸门（contracts.gate）据此判断是否放行。

步骤 4 只实现两个真工具：规范检索、数值计算。
步骤 5-6 再补 rule_check / llm_draft / detect_check。
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from common.exceptions import ContractError
from common.logger import timed


@dataclass
class ToolResult:
    ok: bool = True
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    latency_ms: float = 0.0

    @property
    def payload(self) -> Dict[str, Any]:
        return self.data if self.ok else {}


class BaseTool(ABC):
    """工具契约。子类实现 _run；run() 负责计时、异常包装、输出校验。"""

    name: str = "base"
    description: str = ""
    # read（无副作用）/ write（有副作用，需确认）
    risk: str = "read"
    # 输入必填字段，缺失直接拒调，不让错误流到工具内部
    required: Sequence[str] = ()
    # JSON Schema 风格的参数描述，供 LLM tool-calling 与 MCP list_tools 使用
    parameters: Dict[str, Any] = field(default_factory=dict) if False else {}

    def schema(self) -> Dict[str, Any]:
        """MCP tools/list 返回结构。"""
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk,
            "inputSchema": {
                "type": "object",
                "properties": self.parameters,
                "required": list(self.required),
            },
        }

    def validate(self, args: Dict[str, Any]) -> None:
        missing = [k for k in self.required
                   if args.get(k) is None or args.get(k) == ""]
        if missing:
            raise ContractError(
                f"工具 {self.name} 缺少必填参数：{', '.join(missing)}",
                detail="请补齐后重试",
            )

    async def run(self, args: Dict[str, Any], ctx: Any = None) -> ToolResult:
        t0 = time.perf_counter()
        try:
            self.validate(args)
            data = await self._run(args, ctx)
            return ToolResult(ok=True, data=data or {},
                              latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        except ContractError:
            raise
        except Exception as exc:
            return ToolResult(ok=False, error=f"{type(exc).__name__}: {exc}",
                              latency_ms=round((time.perf_counter() - t0) * 1000, 2))

    @abstractmethod
    async def _run(self, args: Dict[str, Any], ctx: Any) -> Dict[str, Any]:
        ...
