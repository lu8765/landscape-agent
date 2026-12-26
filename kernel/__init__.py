"""平台层（platform）：架构图骨架的代码映射。

    hooks      已迁入 infra.inspector.hooks（实例级 HookBus，随检测中台可插拔）
    contracts  已迁入 infra.inspector.contracts（Violation / CheckResult / RuleOutcome）
    pool       执行 AGENT 调用池：超时/熔断/降级/挂点
    registry   中台注册表：可解耦切换（换实现不改业务）
    bus        双闭环总线：执行核⇄数据中台、执行核⇄检测中台
    bootstrap  唯一装配点：中台实现与钩子都在这里装

依赖方向（严格单向，不可倒挂）：
    api / core / modules  ──>  kernel / infra.ports  ──>  infra.facade
kernel 不依赖 modules；检测中台 infra.inspector 反过来不依赖 kernel/common/modules。
"""
from __future__ import annotations

from infra.inspector.hooks import HookBus, HookCtx, HookRejected, Stage
from kernel.bus import (ask_for, capability_report, check, data_backend,
                        data_stage, emit_hook, ensure_data, explain, inspect,
                        missing_required, retrieve, slots_get, slots_merge,
                        slots_reset, to_hits, validate)
from kernel.pool import PoolError, invoke, stats
from kernel.registry import (get_business, get_center, get_data, get_inspector,
                             get_knowledge, get_session, get_sessions, get_skills,
                             register, set_center, set_data, set_inspector,
                             set_session)

__all__ = [
    "HookBus", "HookCtx", "HookRejected", "Stage", "emit_hook",
    "invoke", "stats", "PoolError",
    "register", "get_center", "get_knowledge", "get_business", "get_skills",
    "get_sessions", "get_data", "get_inspector", "get_session",
    "set_center", "set_data", "set_inspector", "set_session",
    "retrieve", "ensure_data", "data_backend", "capability_report",
    "data_stage", "to_hits", "check", "inspect", "validate",
    "missing_required", "ask_for", "explain",
    "slots_get", "slots_merge", "slots_reset",
]