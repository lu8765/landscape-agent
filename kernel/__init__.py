"""平台层（platform）：架构图骨架的代码映射。

本层只提供「骨架」，不含任何业务规则：
    hooks      钩子总线      —— 钩子制裁 / 全程监测的挂点
    contracts  层间契约      —— 层间控制：跨层信封与形状校验
    pool       调用池        —— 执行 AGENT 调用池：超时/熔断/降级
    registry   中台注册表    —— 三中台可解耦切换（换实现不改业务）
    bus        双闭环总线    —— 执行核⇄数据中台、执行核⇄检测中台
    bootstrap  唯一装配点    —— 中台实现与钩子都在这里装

依赖方向（严格单向，不可倒挂）：
    api / core / modules  ──>  platform  ──>  infra.ports
                                 └──> infra.facade（默认实现懒加载）
kernel 不依赖 modules（业务），modules 不得 import infra 的具体实现。
"""
from __future__ import annotations

from kernel.bus import (ask_for, data_backend, ensure_data, explain,
                          inspect, missing_required, retrieve, slots_get,
                          slots_merge, slots_reset, to_hits, validate)
from kernel.contracts import Envelope, Layer, check, pick
from kernel.hooks import (HookCtx, HookRejected, Stage, clear, emit, guard,
                            events as hook_events, on as on_hook, on_either)
from kernel.pool import PoolError, invoke, stats
from kernel.registry import (get_data, get_inspector, get_session, register,
                               set_data, set_inspector, set_session)

__all__ = [
    "Stage", "HookCtx", "HookRejected", "emit", "guard", "clear", "on_hook", "on_either", "hook_events",
    "Layer", "Envelope", "check", "pick",
    "invoke", "stats", "PoolError",
    "register", "get_data", "get_inspector", "get_session",
    "set_data", "set_inspector", "set_session",
    "retrieve", "ensure_data", "data_backend", "to_hits", "inspect",
    "validate", "missing_required", "ask_for", "explain",
    "slots_get", "slots_merge", "slots_reset",
]
