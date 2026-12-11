"""技能库（MCP 协议）：执行核能调用的全部能力集中在此。

步骤 4 已实现：
    spec_search —— 景观规范条文检索（混合检索 + 条号引用）
    calculator  —— 确定性数值计算（绿地率等）

新增工具 = 新建一个文件 + 在 registry.TOOLS 里登记 + 写测试，
service / router 都不用改。
"""
from .base import BaseTool, ToolResult
from .calculator import CalculatorTool, TOOL as CALC, calc
from .registry import TOOL_RISK, TOOLS, ToolRegistry, gate
from .spec_search import (SpecSearchTool, TOOL as SPEC_SEARCH, cite, format_hits,
                          get_store, search, set_store)

__all__ = [
    "BaseTool", "ToolResult", "ToolRegistry",
    "TOOLS", "TOOL_RISK", "gate",
    "SpecSearchTool", "SPEC_SEARCH", "search", "format_hits", "cite",
    "get_store", "set_store",
    "CalculatorTool", "CALC", "calc",
]
