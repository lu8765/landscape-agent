"""分层异常：每层一类，路由/API 层按类型做差异化兜底。

层次对应架构图：
    RouterError     —— 意图路由（core/router）
    AgentError      —— 执行核（modules/agent）
    InspectorError  —— 检测中台（infra/inspector）
    DataError       —— 数据中台（infra/data_center）
    ToolGateError   —— 工具权限闸门
    ContractError   —— 工具输入输出契约校验
"""
from __future__ import annotations


class AppError(Exception):
    """所有业务异常的基类，便于 API 层一次捕获。"""

    code: str = "APP_ERROR"
    http_status: int = 500

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "detail": self.detail}


class RouterError(AppError):
    """路由层内部错误：分类器解析失败、行业未注册等。"""

    code = "ROUTER_ERROR"
    http_status = 400


class AgentError(AppError):
    """执行核错误：计划组装失败、工具循环异常。"""

    code = "AGENT_ERROR"


class InspectorError(AppError):
    """检测中台错误：规则表损坏、条文号引用不存在。"""

    code = "INSPECTOR_ERROR"


class DataError(AppError):
    """数据中台错误：库连不上、集合不存在、切片落库失败。"""

    code = "DATA_ERROR"
    http_status = 503


class ToolGateError(AppError):
    """权限闸门拦截：当前 mode / 未确认，不允许调用该工具。"""

    code = "TOOL_GATE_DENIED"
    http_status = 403


class ContractError(AppError):
    """契约校验失败：工具输出不符合 schema 或业务约束。"""

    code = "CONTRACT_ERROR"
