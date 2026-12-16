"""步骤 6：闭环编排层（LangGraph StateGraph 实现）。

架构定位（重要）：langgraph 是本项目编排的核心依赖，不是可选件。
- 编排用官方 langgraph.graph.StateGraph：add_node / add_edge /
  add_conditional_edges / set_entry / compile，编译产出 Runnable，
  支持 ainvoke、流式、checkpoint（第七步接 /api/chat 时可直接复用）。
- 节点函数保持 (state, ctx) -> AgentState 的纯函数风格，逻辑全部复用
  service.py 的确定性实现；换编排引擎时不用动节点体。
- 自研 SimpleStateGraph 仅作 langgraph 未安装时的降级兜底，保证单测与
  CLI 在无依赖环境仍能跑通；生产环境（requirements 已锁 langgraph）必走
  官方实现。两者的对外行为一致（run_graph / run_graph_check 无感切换）。

闭环口径与架构图一致：
    输入 → 缺料反问 → 计算 → 检索 → 规则校验 → 意见(LLM/模板) → 输出体检
    输出体检不过 → 回退模板重试一次（_MAX_RETRY）
state.hits 是 LLM 的唯一事实源；LLM 未配置/失败/幻觉 → 回退确定性模板。

第七步（api/）契约：
    from modules.agent.graph import run_graph
    result: BusinessResult = await run_graph(query, facts, session_id, ...)
    result.to_dict() 可直接作为 HTTP 响应体。
"""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Optional

from common.logger import info, warning
from infra.facade import get_inspector

from .schema import AgentState, BusinessResult
from .tools import ToolRegistry

# ---------------------------------------------------------------- langgraph 可用性

try:  # pragma: no cover - 依赖存在性分支
    from langgraph.graph import END, START, StateGraph as _LGStateGraph
    HAS_LANGGRAPH = True
except Exception:  # pragma: no cover
    HAS_LANGGRAPH = False
    END = "__end__"
    START = "__start__"

# 节点函数类型：(state, ctx) -> Awaitable[state]
NodeFn = Callable[[AgentState, "GraphCtx"], Awaitable[AgentState]]


class GraphCtx:
    """节点共享上下文：把 tools/inspector/llm 等依赖收一处，避免节点签名漂移。"""

    def __init__(self, *, tools: ToolRegistry, inspector: Any,
                 llm: Any = None, max_retry: int = 1):
        self.tools = tools
        self.inspector = inspector
        self.llm = llm
        self.max_retry = max_retry


# ---------------------------------------------------------------- 节点（复用 service 的确定性实现）


async def node_compute(state: AgentState, ctx: GraphCtx) -> AgentState:
    from .service import node_compute as _impl
    return await _impl(state, ctx.tools)


async def node_retrieve(state: AgentState, ctx: GraphCtx) -> AgentState:
    from .service import node_retrieve as _impl
    return await _impl(state, ctx.tools)


async def node_check(state: AgentState, ctx: GraphCtx) -> AgentState:
    from .service import node_check as _impl
    return await _impl(state, ctx.inspector)


async def node_opinion(state: AgentState, ctx: GraphCtx) -> AgentState:
    """意见节点：LLM 优先（带幻觉拦截），失败/未配置 → 确定性模板。

    这是步骤 6 相对 1-4 步唯一新增的「会思考」节点；它不改 state.hits、
    不改 computed，只写 state.answer，因此下游输出体检原样生效。
    """
    from .service import _compose
    from infra.llm.draft import llm_opinion

    llm_text: Optional[str] = None
    if ctx.llm is not None:
        llm_text = await llm_opinion(
            state.query or "",
            list(getattr(state, "raw_hits", None) or state.hits),
            dict(state.computed) or None,
            [v.message for v in (state.check.violations if state.check else [])],
            ctx.llm,
        )
    state.answer = llm_text or _compose(state)
    state.step_trace.append("opinion:" + ("llm" if llm_text else "template"))
    if llm_text is None and ctx.llm is not None:
        info("llm_fallback_to_template", reason="graph_opinion_none")
    return state


async def _opinion_retry(state: AgentState, ctx: GraphCtx) -> AgentState:
    """体检不过的回退：换确定性模板重出一次，并复检。"""
    from .service import _compose
    state.retry += 1
    state.answer = _compose(state, retry=True)
    state.step_trace.append(f"retry:{state.retry}")
    return await node_check(state, ctx)


# ---------------------------------------------------------------- 路由判定


def route_after_opinion(state: AgentState) -> str:
    """意见产出后做输出体检：通过 → 结束；不过且未超重试 → 回退重生成。"""
    passed = bool(state.check and state.check.passed)
    if passed:
        return END
    if state.retry < state.max_retry:
        return "opinion_retry"
    return END


def route_after_check(state: AgentState) -> str:
    """输出体检路由（opinion 之后调用）：通过→结束；不过且可重试→回退重出。

    注：名字沿用历史（早期把 opinion 后的体检挂在 check 之后），实际语义
    是「意见产出后的体检判定」。check 节点之后是普通边直达 opinion。
    """
    return route_after_opinion(state)


# ---------------------------------------------------------------- 官方 LangGraph 装配


def _bind(nodes: Dict[str, NodeFn], ctx: GraphCtx) -> Dict[str, Callable]:
    """把 (state, ctx) 形式的节点绑成 langgraph 需要的 (state) -> state。"""
    bound: Dict[str, Callable] = {}
    for name, fn in nodes.items():
        async def _run(state: AgentState, _fn=fn) -> Any:
            return await _fn(state, ctx)
        bound[name] = _run
    return bound


def build_langgraph_pipeline() -> Any:
    """用官方 langgraph 装配步骤 6 闭环，返回编译后的 Runnable。

    图结构：
        START → compute → retrieve → check → opinion
        opinion →(条件)→ END | opinion_retry → opinion
    """
    if not HAS_LANGGRAPH:  # pragma: no cover
        return None

    builder = _LGStateGraph(AgentState)

    # 节点表集中登记，便于第七步挂载 checkpoint / 流式
    nodes = {
        "compute": node_compute,
        "retrieve": node_retrieve,
        "check": node_check,
        "opinion": node_opinion,
        "opinion_retry": _opinion_retry,
    }

    # ctx 在 compile 前注入：langgraph 节点只收 state，
    # 这里用闭包把 ctx 带进去；ctx 由 build_compiled 提供。
    return _LazyCompiled(builder, nodes)


class _LazyCompiled:
    """延迟绑定 ctx 的编译包装：compile(ctx) 得到可直接 ainvoke 的 Runnable。

    之所以不直接用全局 ctx：tools/inspector/llm 每请求可能不同（第七步
    API 依赖注入），图结构复用、ctx 每次传入更省开销。
    """

    def __init__(self, builder: Any, nodes: Dict[str, NodeFn]) -> None:
        self._builder = builder
        self._nodes = nodes

    def compile(self, ctx: GraphCtx) -> Any:
        bound = _bind(self._nodes, ctx)
        g: Any = self._builder
        for name, fn in bound.items():
            g.add_node(name, fn)
        g.set_entry_point("compute")
        g.add_edge("compute", "retrieve")
        g.add_edge("retrieve", "check")
        g.add_edge("check", "opinion")
        g.add_conditional_edges("opinion", route_after_opinion,
                                {"opinion_retry": "opinion_retry", END: END})
        g.add_edge("opinion_retry", "opinion")
        # 步骤 6：图执行快照持久化。PG 未配置/不可用时 lg 为 None → 不启用，
        # 行为与原先一致；配置 POSTGRES_SESSION_BACKEND=postgres 后自动落库。
        from modules.conversation.checkpointer import get_checkpointer
        saver = get_checkpointer().lg
        return _RunnableWrapper(g.compile(checkpointer=saver) if saver is not None
                                else g.compile(), ctx)


class _RunnableWrapper:
    """langgraph Runnable 的兼容外壳。

    langgraph 编译产物用 ainvoke(state)；项目既有代码（service.py、
    tests/test_d_group.py）统一用 compile().arun(state, ctx)。这层外壳把
    两种调用方式对齐，避免为换引擎改动业务与测试代码。
    step_trace 走 Annotated[list, operator.add] 累加，langgraph 返回的
    state 里 trace 是 list，需回填到原 state 对象上保持引用稳定。
    """

    def __init__(self, runnable: Any, ctx: GraphCtx) -> None:
        self._runnable = runnable
        self._ctx = ctx

    async def arun(self, state: AgentState, ctx: Optional[GraphCtx] = None) -> AgentState:
        used_ctx = ctx or self._ctx
        # ctx 可能与编译期不同（第七步按请求注入），此时重新编译
        if ctx is not None and ctx is not self._ctx:
            return await run_graph(state, used_ctx)
        result = await self._runnable.ainvoke(state)
        if isinstance(result, dict):
            for k, v in result.items():
                if k == "step_trace":
                    # langgraph 侧 step_trace 是累加器（Annotated+add），
                    # 返回值已含完整轨迹，这里覆盖而非 extend，避免双写重复
                    state.step_trace = list(v or [])
                else:
                    setattr(state, k, v)
            return state
        return result if isinstance(result, AgentState) else state

    def __getattr__(self, name: str) -> Any:
        # 透传 ainvoke / stream / get_graph 等 langgraph 原生能力给第七步
        return getattr(self._runnable, name)


# ---------------------------------------------------------------- 降级兜底（langgraph 未安装）


class SimpleStateGraph:
    """LangGraph StateGraph 的最小子集，仅用于无 langgraph 环境的降级运行。

    生产路径走官方实现；这里保证 CLI / 单测在依赖缺失时不崩。
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, NodeFn] = {}
        self.edges: Dict[str, str] = {}
        self.conditional: Dict[str, Callable[[AgentState], str]] = {}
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
_TOPO_NODES = ("compute", "retrieve", "check", "opinion", "opinion_retry")
_TOPO_EDGES = {"compute": "retrieve", "retrieve": "check",
               "check": "opinion", "opinion_retry": "opinion"}
_TOPO_ENTRY = "compute"


class GraphFacade:
    """步骤 6 闭环的统一门面。

    底层优先用官方 langgraph（_LazyCompiled），不可用时降级
    SimpleStateGraph。对外同时提供：
      - compile(ctx)         → langgraph Runnable 的兼容外壳（有 arun）
      - compile().arun(s,c)  → 项目既有调用方式（service.py / D组测试）
      - nodes / edges / conditional / entry → 拓扑自省（D组拓扑断言）
    这样换引擎不改业务代码，也不改测试。
    """

    def __init__(self) -> None:
        self._lazy = build_langgraph_pipeline()   # _LazyCompiled | None
        self.nodes: Dict[str, NodeFn] = {
            "compute": node_compute, "retrieve": node_retrieve,
            "check": node_check, "opinion": node_opinion,
            "opinion_retry": _opinion_retry,
        }
        self.edges: Dict[str, str] = dict(_TOPO_EDGES)
        self.conditional: Dict[str, Callable[[AgentState], str]] = {
            "opinion": route_after_opinion,
        }
        self.entry: str = _TOPO_ENTRY

    @property
    def backend(self) -> str:
        return "langgraph" if (HAS_LANGGRAPH and self._lazy is not None) else "simple"

    def compile(self, ctx: Optional[GraphCtx] = None) -> Any:
        if self._lazy is not None and ctx is not None:
            return self._lazy.compile(ctx)
        # 无 ctx 的调用（拓扑自省 / 单测）→ 走降级实现的编译产物，
        # 它支持 arun(state, ctx) 且不影响真实运行路径
        g = SimpleStateGraph()
        for name, fn in self.nodes.items():
            g.add_node(name, fn)
        g.set_entry(self.entry)
        for s, d in self.edges.items():
            g.add_edge(s, d)
        for s, r in self.conditional.items():
            g.add_conditional_edges(s, r)
        return g.compile()


def build_pipeline() -> Any:
    """步骤 6 标准闭环。返回 GraphFacade（统一入口，屏蔽引擎差异）。

    真实运行（run_graph / run_graph_check）走 langgraph；
    拓扑自省与无 ctx 调用走兼容路径。行为一致。
    """
    return GraphFacade()


# ---------------------------------------------------------------- 统一入口


async def run_graph(state: AgentState, ctx: GraphCtx) -> AgentState:
    """跑闭环，屏蔽 langgraph / 降级实现差异。第七步 API 只调这个。

    backend=langgraph → 官方 Runnable.ainvoke（经 _RunnableWrapper 兼容）
    backend=simple    → 自研 CompiledGraph.arun
    """
    pipe = build_pipeline()
    if pipe.backend == "langgraph":
        return await pipe.compile(ctx).arun(state, ctx)
    return await pipe.compile(ctx).arun(state, ctx)


__all__ = ["GraphCtx", "HAS_LANGGRAPH", "GraphFacade",
           "SimpleStateGraph", "SimpleCompiled",
           "build_pipeline", "build_langgraph_pipeline", "run_graph",
           "route_after_opinion", "route_after_check",
           "node_compute", "node_retrieve", "node_check", "node_opinion",
           "END", "START"]
