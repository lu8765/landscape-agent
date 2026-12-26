"""应用装配点：把路由、执行核、会话库、模型池装到一起，CLI 与 API 共用 handle()。

依赖方向（只准向下，不准倒挂）：
    modules.chat.main ──> core.router（只认识 RouteDecision / TurnState / TurnResult）
                      ──> modules.agent（执行核）、modules.chat.service（闲聊）
                      ──> modules.conversation（会话库门面）
                      ──> infra.*（模型 / 工具）
    api 层只调 handle()，不再自己拼一套分发（历史上一次请求跑两遍就是这么来的）。

一轮对话的职责划分：
    core.router.dispatch   读会话态（只读）→ 分流 → 产出 TurnResult，不写库
    handle()              收口：追问轮数、会话快照写回（唯一写入口 conv.save_turn）

会话快照写回策略：
    BUSINESS / CLARIFY  槽位 = 会话旧槽位 ∪ 本句抽到的槽位（CLARIFY 轮也要落，
                        否则用户分轮给的面积下一轮就丢）
    CHAT / COMMAND      不碰槽位
    所有路线            工作记忆记下「上一句原话 + 当前话题」
"""
from __future__ import annotations

import asyncio
from typing import Mapping, Optional

from common.config import get_settings
from common.logger import info
from core.router import (BusinessResultPort, DispatchContext, Route,
                         RouteDecision, TurnKind, TurnResult, TurnState,
                         WorkingMemory, dispatch)
from common.types import SlotState
from infra.llm.draft import llm_clarify
from modules.agent.contracts import build_retrieval_query
from modules.agent.service import run_graph_check
from modules.agent.schema import catalog_for, catalogs
from modules.agent.tools import ToolRegistry
from modules.chat.service import chat_reply
from modules.conversation import service as conv

#: 工具注册表按进程一份；测试会整体替换它，所以处理器必须在调用时才取，不能提前绑定
_REGISTRY = ToolRegistry()


# ---------------------------------------------------------------- 执行核结果 → 路由结果


def _to_turn(result: BusinessResultPort) -> TurnResult:
    """BusinessResult（执行核）→ TurnResult（路由层契约）。字段一一对应，不另造口径。"""
    kind = {"RESULT": TurnKind.RESULT, "REJECTED": TurnKind.REJECTED,
            "CLARIFY": TurnKind.CLARIFY}.get(str(result.type), TurnKind.RESULT)
    return TurnResult(
        kind=kind,
        draft=str(result.draft or ""),
        ask=str(result.ask or ""),
        sources=tuple(result.sources or ()),
        citations=tuple(result.citations or ()),
        slots=SlotState.from_mapping(result.slots or {}),
        findings=tuple(result.findings or ()),
        finding_details=tuple(result.finding_details or ()),
        violations=tuple(result.violations or ()),
        raw_hits=tuple(result.raw_hits or ()),
        trace=dict(result.trace or {}),
    )


# ---------------------------------------------------------------- 业务处理器


async def _spec_search(dec: RouteDecision, industry: str) -> TurnResult:
    """命令通道 /规范查 <内容>：只检索、只格式化条文，不碰会话槽位。"""
    if not dec.command_args:
        return TurnResult(kind=TurnKind.CLARIFY,
                          ask="想查哪条规范？例如：/规范查 居住区绿地率")
    from kernel.registry import get_data
    from modules.agent.tools.spec_search import format_hits

    knowledge = get_data()
    if knowledge is not None and int(getattr(knowledge, "size", 1) or 0) == 0:
        ready = knowledge.ensure_ready()
        if hasattr(ready, "__await__"):
            await ready

    catalog = catalog_for(industry)
    topic = catalog.topic_of(dec.command_args)
    plan = build_retrieval_query(dec.command_args, {}, topic, catalog)
    res = await _REGISTRY.call("spec_search", {"query": plan.text, "top_k": 5})
    data = _payload(res)
    raw_hits = [h for h in (data.get("hits") or []) if isinstance(h, Mapping)]
    sources = []
    for hit in raw_hits:
        sources.append(str(hit.get("source") or hit.get("standard") or ""))
    return TurnResult(
        kind=TurnKind.RESULT,
        draft=format_hits(raw_hits) if raw_hits else "未检索到相关条文。",
        sources=tuple(sources),
        citations=[str(c) for c in (data.get("citations") or [])],
        raw_hits=tuple(raw_hits),
        trace={"query_used": plan.text, "backend": data.get("backend"),
               "latency_ms": data.get("latency_ms")},
    )


async def _business(dec: RouteDecision, state: TurnState,
                    ctx: DispatchContext) -> TurnResult:
    """业务路线：合并后的槽位交给执行核跑闭环（计算 → 检索 → 规则 → 意见 → 体检）。"""
    if dec.command:
        return await _spec_search(dec, state.industry)

    result = await run_graph_check(
        query=dec.intent,
        facts=dict(dec.merged_slots.as_mapping()),
        session_id=state.session_id,
        topic=dec.topic,
        industry=state.industry,
        tools=_REGISTRY,
        inspector=ctx.inspector,
        llm=ctx.business_llm if ctx.business_llm is not None else ctx.llm_client,
    )
    info("biz_done", type=result.type, topic=dec.topic,
         missing=list(dec.missing_slots))
    return _to_turn(result)


async def _clarify(dec: RouteDecision, _state: TurnState,
                   ctx: DispatchContext) -> str:
    """反问路线：先按检测中台给的缺失项生成话术；模型不可用就用规则句。"""
    base = dec.clarify_questions[0] if dec.clarify_questions else "能再说具体点吗？"
    if ctx.llm_client is None or not dec.missing_slots:
        return base
    missing = list(dec.missing_slots)
    reply = await llm_clarify(missing, dec.intent, ctx.llm_client)
    return reply or base


def _payload(res: object) -> Mapping[str, object]:
    """工具返回值统一剥成 data 字典（兼容 ToolResult / dict / 嵌套包装）。"""
    cur = res
    for _ in range(5):
        if isinstance(cur, Mapping):
            return cur
        cur = getattr(cur, "data", None)
        if cur is None:
            return {}
    return cur if isinstance(cur, Mapping) else {}


# ---------------------------------------------------------------- 装配


def build_context(llm_client: Optional[object] = None,
                  **kwargs: object) -> DispatchContext:
    """装配路由上下文。不传 llm_client 就是「无模型」模式，测试默认走这条，保证确定性。"""
    if "inspector" not in kwargs:
        from kernel.registry import get_inspector
        kwargs["inspector"] = get_inspector()
    return DispatchContext(
        catalogs=catalogs(),
        tools=kwargs.pop("tools", None) or _REGISTRY,
        llm_client=llm_client,
        route_model=kwargs.pop("route_model", None),
        business_handler=_business,
        chat_handler=chat_reply,
        clarify_handler=_clarify,
        **kwargs,
    )


def build_app_context() -> DispatchContext:
    """真实运行（CLI / API）：带模型池里的聊天模型与路由提议器。

    路由提议器包的是模型池的 route 角色：模型只提议，路线仍由 decide() 定。
    """
    from infra.llm.client import get_pool
    from modules.chat.service import RouteProposer
    pool = get_pool()
    chat_model = pool.for_role("chat")
    draft_model = pool.for_role("draft")
    route_llm = pool.for_role("route")
    route_model = RouteProposer(route_llm)
    ctx = build_context(llm_client=chat_model, route_model=route_model)
    ctx.business_llm = draft_model
    return ctx


# ---------------------------------------------------------------- 一轮对话的收口


def _clean_facts(facts: Optional[Mapping[str, object]]) -> Mapping[str, str]:
    """显式事实归一：丢掉空值，其余统一转成去掉首尾空白的字符串。"""
    given = {}
    for name, value in (facts or {}).items():
        if value in (None, ""):
            continue
        given[name] = str(value).strip()
    return given


async def handle(session_id: str, text: str, industry: str = "landscape",
                 ctx: Optional[DispatchContext] = None,
                 facts: Optional[Mapping[str, object]] = None) -> Mapping[str, object]:
    """唯一入口：读快照 → 分流 → 收口（追问轮数、快照写回）→ 返回结果。

    调用方显式给的 facts 算本轮输入：参与路由决策，并在收尾时随快照一次写入。
    """
    ctx = ctx or build_context()
    given = _clean_facts(facts)
    state = conv.load_turn(session_id, industry)

    result = await dispatch(text, state, ctx, facts=given)
    limit = get_settings().app.clarify_max_round
    kind, ask, round_now = _settle_round(session_id, result, limit)

    _save_turn(session_id, state, result, text, round_now, given)
    saved = conv.load_turn(session_id)  # 回读刚写入的快照：对外报的槽位以会话库为准
    out = TurnResult(kind=kind, draft=result.draft, ask=ask,
                     sources=result.sources, citations=result.citations,
                     slots=saved.kept_slots,
                     findings=result.findings, finding_details=result.finding_details,
                     violations=result.violations, raw_hits=result.raw_hits,
                     trace=result.trace)
    slot_names = out.slots.names()
    info("request_done", session=session_id, type=kind.value,
         slots=sorted(slot_names))
    return out.to_payload()


def _settle_round(session_id: str, result: TurnResult,
                  limit: int) -> tuple[TurnKind, str, int]:
    """反问轮数：CLARIFY 计数累加，超过上限改口为「先按现有信息给一版」；其他路线清零。"""
    if result.kind is not TurnKind.CLARIFY:
        return result.kind, result.ask, 0
    round_now = conv.bump_clarify(session_id)
    if round_now < limit:
        return result.kind, result.ask, round_now
    ask = f"已连续追问 {round_now} 轮，先按现有信息给你一版，可随时补充：{result.ask}"
    return TurnKind.CLARIFY_LIMIT, ask, round_now


def _save_turn(session_id: str, state: TurnState, result: TurnResult,
               text: str, round_now: int, given: Mapping[str, str]) -> None:
    """会话快照唯一写入口：本轮显式给的 + 本轮确认的 + 历史保留的，一次写入。"""
    kept = _kept_after_turn(state, result)
    given_state = SlotState.from_mapping(given)
    kept = kept.merged(given_state)
    topic = _topic_after_turn(state, result, text)
    reply = str(result.draft or result.ask or "")
    turn = {
        "user_text": text,
        "assistant_text": reply,
        "meta": {"type": result.kind.value, "ask": str(result.ask or "")},
    }
    conv.save_turn(session_id, kept,
                   WorkingMemory(last_text=text, topic=topic,
                                 history_summary=conv.summarize(session_id)),
                   round_now, turn=turn)


def _kept_after_turn(state: TurnState, result: TurnResult) -> SlotState:
    """业务/反问路线：会话槽位 ∪ 本句槽位；闲聊与命令：原样不动。"""
    route = str(result.trace.get("route", ""))
    if result.kind is TurnKind.CHAT or route == Route.COMMAND.value:
        return state.kept_slots
    return result.slots if len(result.slots) else state.kept_slots


def _topic_after_turn(state: TurnState, result: TurnResult, text: str) -> str:
    topic = str(result.trace.get("topic", ""))
    if topic:
        return topic
    # 闲聊或没认出话题：沿用上一轮话题，但别把闲聊那句话带成业务话题
    return state.working_memory.topic if result.kind is TurnKind.CHAT else topic


# ---------------------------------------------------------------- demo


DEMO_CASES = (
    "你好呀",
    "/规范查 居住区绿地率最低要求",
    "苏州某居住区，绿地面积1800㎡，用地面积6000㎡，帮我查合规",
    "那绿地面积改成 2200㎡ 呢",
    "综合公园绿化用地占比有没有要求",
    "做个景观方案",
)


async def _demo() -> None:
    ctx = build_app_context()
    for text in DEMO_CASES:
        r = await handle("demo-session", text, "landscape", ctx)
        body = r.get("draft") or r.get("ask") or ""
        print("\n" + "=" * 78)
        print(f"输入: {text}")
        print(f"路由: {r.get('type')}   trace={r.get('trace', {})}")
        print("-" * 78)
        print(str(body)[:900])


if __name__ == "__main__":
    asyncio.run(_demo())
