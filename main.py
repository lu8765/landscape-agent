"""应用入口：组装依赖、注入业务处理器、串起全链路。

依赖方向：main -> core/router（只认识 RouteDecision）
                 -> modules/*（业务实现）
                 -> infra/*（双中台）
core 与 infra 都不 import modules，全部由这里注入。

用法：
    python main.py                 # 跑内置 demo
    python -m pytest tests -q      # 跑评测

--------------------------------------------------------------------------
会话槽位（kept_slots）生命周期 —— 本文件的唯一职责边界
--------------------------------------------------------------------------
一次 handle() 调用内，槽位只允许按下面顺序流动，任何地方不得另起一套：

    load_slots(state)            从会话态取出历史槽位（只读）
        ↓
    merge_slots(old, new, intent)  历史打底 + 本轮覆盖 + 话题切换作废
        ↓
    run_check(facts=facts)       业务执行，产出权威结果
        ↓
    commit_slots(old, facts, out)  用「执行核确认过的事实」更新，写回 state
        ↓
    conv.save_state()

三条铁律：
  1. state["kept_slots"] 在一次请求里**只写一次**（commit 时），中途不清不写
  2. 话题切换 → 旧槽位整体作废，但"参数化追问"（绿地率多少→那面积5000呢）保留
  3. 只有 RESULT / REJECTED 才落槽位；CLARIFY 轮不落未确认的猜测值
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Mapping, Optional, Tuple

from common.config import get_settings
from common.logger import info
from core.router import DispatchContext, RouteDecision, dispatch
from modules.agent.service import run_check
from modules.agent.tools import ToolRegistry
from modules.chat.service import chat_reply
from modules.conversation import service as conv

_REGISTRY = ToolRegistry()

# 指标类槽位：这些键才参与"话题判定"和"跨轮复用"
_SLOT_KEYS: Tuple[str, ...] = (
    "city", "project_type", "green_area", "total_area",
    "green_rate", "park_area", "land_area", "person_count",
)

# 话题词典：识别用户问的是哪个指标，用于判断是否换了话题
_TOPICS: Dict[str, Tuple[str, ...]] = {
    "绿地率": ("绿地率", "绿地面积", "用地面积", "绿化率"),
    "公园绿化占比": ("绿化用地", "占比", "综合公园", "公园用地"),
    "人均公园绿地": ("人均", "公园绿地面积"),
    "种植结构": ("乔灌木", "种植结构", "草坪"),
    "覆土荷载": ("覆土", "荷载", "顶板"),
    "无障碍": ("坡道", "无障碍", "栏杆", "扶手"),
    "海绵设施": ("海绵", "下凹绿地", "雨水花园"),
}


# ---------------------------------------------------------------- 工具返回值适配


def _payload(res: Any) -> Dict[str, Any]:
    """工具返回值统一剥成 data 字典。

    必须经此函数取工具结果，禁止直接 res["hits"]。
    兼容 dict / ToolResult / ToolResult 套 ToolResult（历史 bug 遗留）。
    """
    cur = res
    for _ in range(5):
        if isinstance(cur, Mapping):
            return dict(cur)
        cur = getattr(cur, "data", None)
        if cur is None:
            return {}
    return dict(cur) if isinstance(cur, Mapping) else {}


def _as_dict(item: Any) -> Dict[str, Any]:
    """hits 元素可能是 dict / SpecHit / pydantic 模型，统一成 dict。"""
    if isinstance(item, Mapping):
        return dict(item)
    for name in ("model_dump", "to_dict"):
        method = getattr(item, name, None)
        if callable(method):
            try:
                value = method()
            except (TypeError, ValueError):
                continue
            if isinstance(value, Mapping):
                return dict(value)
    return {k: getattr(item, k, None)
            for k in ("clause_id", "title", "content", "source", "score", "page")}


# ---------------------------------------------------------------- 槽位生命周期


def _topic_of(text: str) -> str:
    """识别文本涉及的指标话题；识别不出返回空串（不参与切换判定）。"""
    for name, kws in _TOPICS.items():
        if any(k in (text or "") for k in kws):
            return name
    return ""


def _clean(d: Any) -> Dict[str, Any]:
    """只保留指标类槽位，且丢掉空值。"""
    if not isinstance(d, Mapping):
        return {}
    return {k: v for k, v in dict(d).items()
            if k in _SLOT_KEYS and v not in (None, "")}


def load_slots(state: Mapping[str, Any]) -> Dict[str, Any]:
    """① 取出会话历史槽位（只读副本）。"""
    return _clean(state.get("kept_slots"))


def merge_slots(old: Mapping[str, Any],
                dec: RouteDecision,
                text: str) -> Dict[str, Any]:
    """② 历史槽位 + 本轮抽取 → 本轮要用的 facts。

    规则：
      - 历史打底，本轮抽到的同名字段覆盖（本轮更可信）
      - query 永远指向本轮输入，保证上下文连贯
      - 换话题（绿地率 → 公园占比）：旧指标槽位整体作废
      - 参数化追问（"那面积 5000 呢"）：识别不出话题 → 保留历史
    """
    facts: Dict[str, Any] = dict(old)

    topic_now = _topic_of(text) or _topic_of(str(dec.intent or ""))
    topic_old = _topic_of(str(facts.get("query") or ""))
    if topic_now and topic_old and topic_now != topic_old:
        facts = {}                      # 换话题：旧指标结论全部失效
        info("slots_reset", reason="topic_switch",
             frm=topic_old, to=topic_now)

    facts.update(_clean(getattr(dec, "kept_slots", None)))
    if text:
        facts["query"] = text
    return facts


def commit_slots(old: Mapping[str, Any],
                 facts: Mapping[str, Any],
                 out: Mapping[str, Any]) -> Dict[str, Any]:
    """③ 执行完成后，用确认过的事实写回会话槽位。

    只有 RESULT / REJECTED 才固化；CLARIFY / CHAT 轮不落未确认值，
    避免把用户还没确认的猜测当成既有事实带到下一轮。
    """
    if str(out.get("type")) not in ("RESULT", "REJECTED"):
        return _clean(old)

    merged: Dict[str, Any] = _clean(old)
    merged.update(_clean(facts))
    merged.update(_clean(out.get("slots")))
    return merged


# ---------------------------------------------------------------- 节点


async def _command_spec_search(dec: RouteDecision) -> Dict[str, Any]:
    """命令通道：/规范查 <query> —— 只检索，不碰会话槽位、不做反问。"""
    if not dec.intent:
        return {"type": "CLARIFY", "ask": "想查哪条规范？例如：/规范查 居住区绿地率"}

    from modules.agent.tools.spec_search import format_hits, get_store

    if get_store().size == 0:
        get_store().ingest_dir()

    data = _payload(await _REGISTRY.call(
        "spec_search", {"query": dec.intent, "top_k": 5}))
    hits = [_as_dict(h) for h in (data.get("hits") or [])]

    return {"type": "RESULT",
            "draft": format_hits(hits) if hits else "未检索到相关条文。",
            "sources": [h.get("source") or "" for h in hits],
            "citations": list(data.get("citations") or []),
            "slots": {},
            "trace": {"backend": data.get("backend"),
                      "latency_ms": data.get("latency_ms")}}


async def _business(dec: RouteDecision, state: dict,
                    _ctx: DispatchContext) -> Dict[str, Any]:
    """BUSINESS / COMMAND 路线的唯一实现。"""
    # 命令通道提前返回，完全不参与槽位生命周期
    if dec.command == "spec_search":
        return await _command_spec_search(dec)

    # ① 取历史 → ② 合并本轮 → 跑业务
    old_slots = load_slots(state)
    facts = merge_slots(old_slots, dec, str(getattr(dec, "raw_text", "") or ""))

    result = await run_check(
        query=str(facts.get("query") or ""),
        facts=facts,
        session_id=str(state.get("session_id") or "default"),
        tools=_REGISTRY,
    )
    out: Dict[str, Any] = dict(result.to_dict())

    # ③ 用执行核确认的事实更新槽位，挂到 out 上由 handle 统一落盘
    out["_slots_to_commit"] = commit_slots(old_slots, facts, out)
    return out


async def _clarify(dec: RouteDecision, text: str, ctx: DispatchContext) -> str:
    """反问生成：规则版取路由预生成的问题；步骤 6 接 LLM 改写更自然的话术。"""
    _ = (text, ctx)
    questions: List[str] = list(getattr(dec, "clarify_questions", None) or [])
    return questions[0] if questions else "能再说具体点吗？比如项目类型和用地面积。"


def build_context(llm_client: Any = None, **kwargs) -> DispatchContext:
    return DispatchContext(
        llm_client=llm_client,
        business_handler=_business,
        chat_handler=chat_reply,
        clarify_handler=_clarify,
        **kwargs,
    )


# ---------------------------------------------------------------- 入口


async def handle(session_id: str, text: str, industry: str = "landscape",
                 ctx: Optional[DispatchContext] = None) -> Dict[str, Any]:
    """一次请求的完整生命周期。槽位在这里单点写回。"""
    ctx = ctx or build_context()
    state = conv.get_state(session_id)
    state["session_id"] = session_id
    state["history_summary"] = conv.summarize(session_id)

    out: Dict[str, Any] = dict(
        await dispatch(text, session_state=state, industry=industry, ctx=ctx)
    )

    # 槽位写回：唯一一处。业务节点算好的新槽位通过 _slots_to_commit 传递
    pending = out.pop("_slots_to_commit", None)
    state["kept_slots"] = _clean(pending) if pending is not None else load_slots(state)

    # 反问计数 / 成功即清零
    if out.get("type") == "CLARIFY":
        n = conv.bump_clarify(session_id)
        limit = get_settings().app.clarify_max_round
        if n >= limit:
            out = {**out, "type": "CLARIFY_LIMIT",
                   "ask": f"已连续追问 {n} 轮，先按现有信息给你一版，可随时补充："
                          + (out.get("ask") or "")}
    else:
        conv.reset_clarify(session_id)

    conv.save_state(session_id, state)
    info("request_done", session=session_id, type=out.get("type"),
         slots=sorted((state["kept_slots"] or {}).keys()))
    return out


# ---------------------------------------------------------------- demo


DEMO_CASES = [
    ("你好呀", "landscape"),
    ("/规范查 居住区绿地率最低要求", "landscape"),
    ("苏州某居住区，绿地面积1800㎡，用地面积6000㎡，帮我查合规", "landscape"),
    ("那绿地面积改成 2200㎡ 呢", "landscape"),
    ("综合公园绿化用地占比有没有要求", "landscape"),
    ("做个景观方案", "landscape"),
]


async def _demo() -> None:
    c = build_context()
    for text, ind in DEMO_CASES:
        r = await handle("demo-session", text, ind, c)
        body = r.get("draft") or r.get("reply") or r.get("ask") or r.get("note", "")
        print("\n" + "=" * 78)
        print(f"输入: {text}   [{ind}]")
        print(f"路由: {r.get('type')}   trace={r.get('trace', {})}")
        print("-" * 78)
        print(str(body)[:900])


if __name__ == "__main__":
    asyncio.run(_demo())
