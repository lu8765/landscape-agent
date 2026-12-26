"""步骤 6：闭环编排层（LangGraph StateGraph 实现）。

架构定位：
- 图结构稳定：compute → retrieve → check → opinion →(条件) → END | opinion_retry → opinion；
- 节点可插拔：每个节点是「工位」，通过 GraphCtx.handlers 注入替身/升级实现，
  默认实现复用 service.py 的确定性节点，图拓扑不变（为 L4 多 Agent 留接口）；
- 生产路径必须走官方 LangGraph：run_graph 显式带 GraphCtx 编译，不再静默降级；
  只有 langgraph 未安装时才走 SimpleStateGraph 兜底。

闭环口径：
    计算 → 检索 → 输入规则校验 → 意见(LLM/模板) → 输出体检
    只有输出体检 OUT-* 不过且未超重试 → 回到意见节点重出；
    输入规则 FATAL 不触发意见重试（数据没变，重试没有意义）。
"""
from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import MutableMapping, Optional

from common.logger import info
from infra.llm.client import LLMClient
from infra.ports.inspector_port import InspectorPort

from .schema import AgentState
from .tools import ToolRegistry

# ---------------------------------------------------------------- langgraph 可用性

try:  # pragma: no cover - 依赖存在性分支
    from langgraph.graph import END, START, StateGraph as _LGStateGraph
    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    HAS_LANGGRAPH = False
    END = "__end__"
    START = "__start__"

# 节点函数类型：(state, ctx) -> Awaitable[state]
NodeFn = Callable[[AgentState, "GraphCtx"], Awaitable[AgentState]]


async def _builtin_compute(state: AgentState, ctx: "GraphCtx") -> AgentState:
    from .service import node_compute as _impl
    return await _impl(state, ctx.tools)


async def _builtin_retrieve(state: AgentState, ctx: "GraphCtx") -> AgentState:
    from .service import node_retrieve as _impl
    return await _impl(state)


async def _builtin_check(state: AgentState, ctx: "GraphCtx") -> AgentState:
    from .service import node_check as _impl
    return await _impl(state, ctx.inspector)


async def _builtin_opinion(state: AgentState, ctx: "GraphCtx") -> AgentState:
    """意见节点：LLM 优先（带幻觉拦截），失败/未配置 → 确定性模板，然后输出体检。

    重试轮只喂上一次的输出体检 OUT-* 意见，不喂输入规则结论（避免把数据不合规
    当成“改写措辞”的问题）。顺序不能变：先写 answer，再 check_output。
    """
    from .service import _compose, check_output, metric_label_for
    from infra.llm.draft import llm_opinion

    check = state.check
    feedback = [v.message for v in check.output_violations()] if check else []
    llm_text: Optional[str] = None
    if ctx.llm is not None:
        metric = str(state.computed.get("metric") or "")
        metric_label = metric_label_for(state.industry, metric)
        raw_hits = list(getattr(state, "raw_hits", None) or state.hits)
        llm_text = await llm_opinion(
            state.query or "",
            raw_hits,
            dict(state.computed) or None,
            feedback,
            ctx.llm,
            assumptions=list(state.assumptions),
            metric_label=metric_label,
        )
    state.answer = llm_text or _compose(state, retry=state.retry > 0)
    state.step_trace.append("opinion:" + ("llm" if llm_text else "template"))
    if llm_text is None and ctx.llm is not None:
        info("llm_fallback_to_template", reason="graph_opinion_none")
    await check_output(state, ctx.inspector)
    return state


async def _builtin_opinion_retry(state: AgentState, ctx: "GraphCtx") -> AgentState:
    """输出体检不过的回退：记一次重试，回到意见节点重出。"""
    _ = ctx
    state.retry += 1
    state.step_trace.append(f"retry:{state.retry}")
    return state


#: 默认节点实现（内置“工位标准件”）；GraphCtx.handlers 可覆盖任意角色
_BUILTIN_HANDLERS: Mapping[str, NodeFn] = {
    "compute": _builtin_compute,
    "retrieve": _builtin_retrieve,
    "check": _builtin_check,
    "opinion": _builtin_opinion,
    "opinion_retry": _builtin_opinion_retry,
}


class GraphCtx:
    """节点共享上下文：依赖只从这里进节点，节点不直接摸全局。

    handlers 是 L4 预留接口：未来把手写节点换成独立 Agent 适配器时，
    只需注入新的 (state, ctx) 处理器，图结构和其它层不动。
    """

    def __init__(self, *, tools: ToolRegistry, inspector: InspectorPort | None,
                 llm: LLMClient | None = None,
                 handlers: Optional[Mapping[str, NodeFn]] = None) -> None:
        self.tools = tools
        self.inspector = inspector
        self.llm = llm
        self.handlers: Mapping[str, NodeFn] = dict(handlers or {})

    def handler(self, role: str) -> NodeFn:
        """取节点处理器：显式注入优先，否则用默认实现。"""
        custom = self.handlers.get(role)
        if custom is not None:
            return custom
        return _BUILTIN_HANDLERS[role]


# ---------------------------------------------------------------- 可插拔节点外壳（固定拓扑）


async def node_compute(state: AgentState, ctx: GraphCtx) -> AgentState:
    return await ctx.handler("compute")(state, ctx)


async def node_retrieve(state: AgentState, ctx: GraphCtx) -> AgentState:
    return await ctx.handler("retrieve")(state, ctx)


async def node_check(state: AgentState, ctx: GraphCtx) -> AgentState:
    return await ctx.handler("check")(state, ctx)


async def node_opinion(state: AgentState, ctx: GraphCtx) -> AgentState:
    return await ctx.handler("opinion")(state, ctx)


async def _opinion_retry(state: AgentState, ctx: GraphCtx) -> AgentState:
    return await ctx.handler("opinion_retry")(state, ctx)


# ---------------------------------------------------------------- 路由判定


def _has_output_violations(check: object) -> bool:
    """只认输出溯源体检 OUT-*；兼容测试里的简易 Check 对象。"""
    method = getattr(check, "output_violations", None)
    if callable(method):
        return bool(method())
    violations = getattr(check, "violations", ()) or ()
    return any(str(getattr(v, "rule_id", "")).startswith("OUT-") for v in violations)


def route_after_opinion(state: AgentState) -> str:
    """意见产出后判定：通过→结束；仅输出体检 OUT-* 不过且未超重试→重出。"""
    check = state.check
    if check is None or bool(check.passed):
        return END
    if not _has_output_violations(check):
        return END
    if state.retry < state.max_retry:
        return "opinion_retry"
    return END


def route_after_check(state: AgentState) -> str:
    """历史别名：实际语义仍是意见产出后的体检判定。"""
    return route_after_opinion(state)


# ---------------------------------------------------------------- 官方 LangGraph 装配


def _bind(nodes: Mapping[str, NodeFn],
          ctx: GraphCtx) -> list[tuple[str, Callable[[AgentState], Awaitable[AgentState]]]]:
    """把 (state, ctx) 形式的节点绑成 langgraph 需要的 (state) -> state。"""
    bound: list[tuple[str, Callable[[AgentState], Awaitable[AgentState]]]] = []
    for name, fn in nodes.items():
        async def _run(state: AgentState, _fn: NodeFn = fn) -> AgentState:
            return await _fn(state, ctx)
        bound.append((name, _run))
    return bound


def build_langgraph_pipeline() -> object | None:
    """用官方 langgraph 装配步骤 6 闭环，返回延迟绑定 ctx 的编译器。"""
    if not HAS_LANGGRAPH:  # pragma: no cover
        return None
    return _LazyCompiled(_GRAPH_NODES)


class _LazyCompiled:
    """延迟绑定 ctx 的编译器：每次 compile(ctx) 新建 builder，避免跨请求污染。"""

    def __init__(self, nodes: Mapping[str, NodeFn]) -> None:
        self._nodes = nodes

    def compile(self, ctx: GraphCtx) -> object:
        builder = _LGStateGraph(AgentState)
        for name, fn in _bind(self._nodes, ctx):
            builder.add_node(name, fn)
        builder.set_entry_point("compute")
        builder.add_edge("compute", "retrieve")
        builder.add_edge("retrieve", "check")
        builder.add_edge("check", "opinion")
        builder.add_conditional_edges("opinion", route_after_opinion,
                                      {"opinion_retry": "opinion_retry", END: END})
        builder.add_edge("opinion_retry", "opinion")
        from modules.conversation.checkpointer import get_checkpointer
        saver = get_checkpointer().lg
        runnable = builder.compile(checkpointer=saver) if saver is not None else builder.compile()
        return _RunnableWrapper(runnable, ctx)


class _RunnableWrapper:
    """langgraph Runnable 的兼容外壳：项目统一用 arun(state, ctx)。"""

    def __init__(self, runnable: object, ctx: GraphCtx) -> None:
        self._runnable = runnable
        self._ctx = ctx

    async def arun(self, state: AgentState, ctx: Optional[GraphCtx] = None) -> AgentState:
        used_ctx = ctx or self._ctx
        # ctx 与编译期不同（按请求注入）→ 重新编译执行
        if ctx is not None and ctx is not self._ctx:
            return await run_graph(state, used_ctx)
        result = await self._runnable.ainvoke(state)  # type: ignore[attr-defined]
        if isinstance(result, Mapping):
            for key, value in result.items():
                if key == "step_trace":
                    state.step_trace = list(value or [])
                else:
                    setattr(state, key, value)
            return state
        return result if isinstance(result, AgentState) else state

    def __getattr__(self, name: str) -> object:
        return getattr(self._runnable, name)


# ---------------------------------------------------------------- 降级兜底（langgraph 未安装）


class SimpleStateGraph:
    """LangGraph StateGraph 的最小子集，仅用于无 langgraph 环境的降级运行。"""

    def __init__(self) -> None:
        self.nodes: MutableMapping[str, NodeFn] = {}
        self.edges: MutableMapping[str, str] = {}
        self.conditional: MutableMapping[str, Callable[[AgentState], str]] = {}
        self.entry: str = ""

    def add_node(self, name: str, fn: NodeFn) -> "SimpleStateGraph":
        self.nodes[name] = fn
        return self

    def add_edge(self, src: str, dst: str) -> "SimpleStateGraph":
        self.edges[src] = dst
        return self

    def set_entry(self, name: str) -> "SimpleStateGraph":
        self.entry = name
        return self

    def add_conditional_edges(self, src: str,
                              router: Callable[[AgentState], str]) -> "SimpleStateGraph":
        self.conditional[src] = router
        return self

    def compile(self) -> "SimpleCompiled":
        if self.entry not in self.nodes:
            raise ValueError(f"entry 未注册：{self.entry}")
        return SimpleCompiled(self)


class SimpleCompiled:
    def __init__(self, g: SimpleStateGraph) -> None:
        self.g = g

    async def arun(self, state: AgentState, ctx: GraphCtx) -> AgentState:
        cur = self.g.entry
        seen = 0
        while cur and cur not in (END, "__end__") and seen < 50:
            seen += 1
            node = self.g.nodes.get(cur)
            if node is None:
                raise ValueError(f"未注册节点：{cur}")
            state = await node(state, ctx) or state
            if cur in self.g.conditional:
                cur = self.g.conditional[cur](state)
            else:
                cur = self.g.edges.get(cur, END)
        return state


# 闭环拓扑（langgraph 与降级实现共用同一份描述，保证行为一致）
_TOPOLOGY_NODES: Mapping[str, NodeFn] = {
    "compute": node_compute,
    "retrieve": node_retrieve,
    "check": node_check,
    "opinion": node_opinion,
    "opinion_retry": _opinion_retry,
}
_TOPOLOGY_EDGES = {"compute": "retrieve", "retrieve": "check",
                   "check": "opinion", "opinion_retry": "opinion"}
_TOPOLOGY_CONDITIONAL = {"opinion": route_after_opinion}
_TOPOLOGY_ENTRY = "compute"
_GRAPH_NODES: Mapping[str, NodeFn] = _TOPOLOGY_NODES


class GraphFacade:
    """步骤 6 闭环的统一门面；生产路径必须用 compile(ctx) 走官方实现。"""

    def __init__(self) -> None:
        self._lazy = build_langgraph_pipeline()
        self.nodes: Mapping[str, NodeFn] = dict(_TOPOLOGY_NODES)
        self.edges: Mapping[str, str] = dict(_TOPOLOGY_EDGES)
        self.conditional: Mapping[str, Callable[[AgentState], str]] = dict(_TOPOLOGY_CONDITIONAL)
        self.entry: str = _TOPOLOGY_ENTRY

    @property
    def backend(self) -> str:
        return "langgraph" if (HAS_LANGGRAPH and self._lazy is not None) else "simple"

    def compile(self, ctx: GraphCtx) -> object:
        """编译闭环：有官方 LangGraph 时必须显式注入 ctx，拒绝静默降级。"""
        if ctx is None:
            raise ValueError("compile(ctx) 需要 GraphCtx：禁止无上下文静默降级")
        if self._lazy is not None:
            return self._lazy.compile(ctx)
        g = SimpleStateGraph()
        for name, fn in self.nodes.items():
            g.add_node(name, fn)
        g.set_entry(self.entry)
        for src, dst in self.edges.items():
            g.add_edge(src, dst)
        for src, router in self.conditional.items():
            g.add_conditional_edges(src, router)
        return g.compile()


def build_pipeline() -> GraphFacade:
    """步骤 6 标准闭环。返回 GraphFacade（统一入口，屏蔽引擎差异）。"""
    return GraphFacade()


# ---------------------------------------------------------------- 统一入口


async def run_graph(state: AgentState, ctx: GraphCtx) -> AgentState:
    """跑闭环：统一通过 compile(ctx) 执行（langgraph 可用即走官方实现）。"""
    pipe = build_pipeline()
    compiled = pipe.compile(ctx)
    return await compiled.arun(state, ctx)  # type: ignore[attr-defined]


__all__ = ["GraphCtx", "HAS_LANGGRAPH", "GraphFacade",
           "SimpleStateGraph", "SimpleCompiled", "NodeFn",
           "build_pipeline", "build_langgraph_pipeline", "run_graph",
           "route_after_opinion", "route_after_check",
           "node_compute", "node_retrieve", "node_check", "node_opinion",
           "END", "START"]