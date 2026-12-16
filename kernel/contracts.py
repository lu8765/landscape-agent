"""层间契约（Layer Contracts）：架构图「层间控制 / 层间契约」的落地。

架构图把「层间控制」和「层内控制」分开画，意思是：
    层与层之间交换的东西，形状必须固定；层内怎么实现随便换。
原先各层互相传 dict、各自取 key，取错 key 要到运行时才炸。

这里只定义「形状」，不含任何业务逻辑：
    Layer      层标识（挂点/日志/契约校验共用）
    Envelope   层间信封：任何跨层调用都装在这个壳里
    check       契约校验：形状不对立刻抛，不等线上 None

依赖方向：本模块只依赖 common，不依赖任何中台实现。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from common.exceptions import RouterError


class Layer(str, Enum):
    """架构图上的层。与 kernel.hooks.Stage 的挂点一一对应。"""

    INPUT = "input"                # 输入
    ROUTER = "router"             # 意图路由
    AGENT = "agent"               # 执行核（调用池）
    DATA = "data"                 # 数据中台
    INSPECTOR = "inspector"       # 检测中台
    OUTPUT = "output"             # 输出


@dataclass
class Envelope:
    """层间信封：跨层传递的统一容器。

    layer      来源层
    session    会话标识（全程串联，对应架构图"全程监测"）
    trace      请求级 trace id
    payload    业务载荷（形状由各层契约约定）
    meta       非业务附加（耗时、backend、降级标记）
    """

    layer: str
    session_id: str = "default"
    trace_id: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)

    def derive(self, layer: Layer, **payload: Any) -> "Envelope":
        """派生下一层信封：会话/trace 自动延续，不丢链路。"""
        return Envelope(layer=layer.value, session_id=self.session_id,
                        trace_id=self.trace_id, payload=dict(payload),
                        meta=dict(self.meta))


def check(obj: Any, required: Sequence[str], where: str = "") -> None:
    """契约校验：dict 必须含 required 全部 key 且值非空。

    形状不对立刻抛，避免"线上输出一个 None 让用户看不懂"。
    """
    if not isinstance(obj, dict):
        raise RouterError(f"层间契约失败{('@' + where) if where else ''}：需 dict，实为 {type(obj).__name__}")
    missing = [k for k in required if not str(obj.get(k) or "").strip()]
    if missing:
        raise RouterError(
            f"层间契约失败{('@' + where) if where else ''}：缺字段 {missing}")


def pick(d: Any, keys: Sequence[str]) -> Dict[str, Any]:
    """按契约取字段：只留约定 key 且值非空的，多余的一律丢掉。

    各层出口统一过一遍，杜绝"上游多塞一个 key、下游被带偏"。
    """
    if not isinstance(d, dict):
        return {}
    return {k: d[k] for k in keys if k in d and d[k] not in (None, "")}


__all__ = ["Layer", "Envelope", "check", "pick"]
