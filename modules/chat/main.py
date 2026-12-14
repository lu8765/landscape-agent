"""应用入口：组装依赖、注入业务处理器、串起全链路。

依赖方向：main -> core/router（只认识 RouteDecision）
                 -> modules/*（业务实现）
                 -> infra/*（双中台）

会话槽位生命周期：load_slots -> merge_slots -> run_check -> commit_slots -> conv.save_state()
  1. state["kept_slots"] 一次请求只写一次（commit 时）
  2. 话题切换 -> 旧槽位作废；参数化追问（"那改成2200呢"）保留历史
  3. 只有 RESULT / REJECTED 落槽位
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from common.config import get_settings
from common.logger import info
from core.router import DispatchContext, RouteDecision, dispatch, extract_slots
from modules.agent.service import run_check
from modules.agent.tools import ToolRegistry
from modules.chat.service import chat_reply
from modules.conversation import service as conv

from infra.llm.client import build_llm
from infra.llm.draft import llm_opinion, llm_clarify

_LLM = build_llm()
_REGISTRY = ToolRegistry()

# 指标类槽位
_SLOT_KEYS: Tuple[str, ...] = (
    "city", "project_type", "green_area", "total_area",
    "green_rate", "park_area", "land_area", "person_count",
)

# 话题词典
_TOPICS: Dict[str, Tuple[str, ...]] = {
    "绿地率": ("绿地率", "绿地面积", "用地面积", "绿化率"),
    "公园绿化占比": ("绿化用地", "占比", "综合公园", "公园用地"),
    "人均公园绿地": ("人均", "公园绿地面积"),
    "种植结构": ("乔灌木", "种植结构", "草坪"),
    "覆土荷载": ("覆土", "荷载", "顶板"),
    "无障碍": ("坡道", "无障碍", "栏杆", "扶手"),
    "海绵设施": ("海绵", "下凹绿地", "雨水花园"),
}

# 本轮数值兜底抽取（"那绿地面积改成 2200㎡ 呢" 这类追问）
_TURN_NUM = re.compile(
    r"(绿地面积|绿化面积|用地面积|总面积|绿地率)\D{0,6}(\d+(?:\.\d+)?)")
_NUM_KEY = {
    "绿地面积": "green_area", "绿化面积": "green_area",
    "用地面积": "total_area", "总面积": "total_area",
    "绿地率": "green_rate",
}


# ---------------------------------------------------------------- 工具返回值适配

def _safe_to_dict(result: Any) -> dict:
    if isinstance(result, Mapping):
        return dict(result)
    try:
        v = result.to_dict()
        return dict(v) if isinstance(v, Mapping) else {}
    except Exception:
        return {}


def _payload(res: Any) -> Dict[str, Any]:
    """工具返回值统一剥成 data 字典。"""
    cur = res
    for _ in range(5):
        if isinstance(cur, Mapping):
            return dict(cur)
        cur = getattr(cur, "data", None)
        if cur is None:
            return {}
    return dict(cur) if isinstance(cur, Mapping) else {}


def _fmt_src(src: str) -> str:
    """标准名只包一层书名号，避免《《...》》。"""
    s = (src or "").strip()
    return s if s.startswith("《") else f"《{s}》"


def _result_hits(result: Any) -> List[Dict[str, Any]]:
    """条文 hits 唯一出口：result.raw_hits -> to_dict -> trace，三级兜底。"""
    d = _safe_to_dict(result)
    raw = (getattr(result, "raw_hits", None) or d.get("raw_hits")
           or (d.get("trace") or {}).get("raw_hits") or [])
    return [h for h in raw if isinstance(h, Mapping)]


# ---------------------------------------------------------------- 槽位生命周期

def _clean(d: Any) -> Dict[str, Any]:
    if not isinstance(d, Mapping):
        return {}
    return {k: v for k, v in dict(d).items()
            if k in _SLOT_KEYS and v not in (None, "")}


def _topic_of(text: str) -> str:
    for name, kws in _TOPICS.items():
        if any(k in (text or "") for k in kws):
            return name
    return ""


def load_slots(state: Mapping[str, Any]) -> Dict[str, Any]:
    return _clean(state.get("kept_slots"))


def merge_slots(old: Mapping[str, Any],
                dec: RouteDecision,
                text: str) -> Dict[str, Any]:
    facts: Dict[str, Any] = dict(old)
    topic_now = _topic_of(text) or _topic_of(str(dec.intent or ""))
    topic_old = _topic_of(str(facts.get("query") or ""))
    if topic_now and topic_old and topic_now != topic_old:
        facts = {}
        info("slots_reset", reason="topic_switch", frm=topic_old, to=topic_now)
    facts.update(_clean(getattr(dec, "kept_slots", None)))
    if text:
        facts["query"] = text
    return facts


def commit_slots(old: Mapping[str, Any],
                 facts: Mapping[str, Any],
                 out: Mapping[str, Any]) -> Dict[str, Any]:
    if str(out.get("type")) not in ("RESULT", "REJECTED"):
        return _clean(old)
    merged: Dict[str, Any] = _clean(old)
    merged.update(_clean(facts))
    merged.update(_clean(out.get("slots")))
    return merged


# ---------------------------------------------------------------- 节点

async def _command_spec_search(dec: RouteDecision) -> Dict[str, Any]:
    """命令通道：/规范查 <query> —— 只检索，不碰会话槽位。"""
    if not dec.intent:
        return {"type": "CLARIFY", "ask": "想查哪条规范？例如：/规范查 居住区绿地率"}

    from modules.agent.tools.spec_search import format_hits, get_store

    if get_store().size == 0:
        get_store().ingest_dir()

    data = _payload(await _REGISTRY.call(
        "spec_search", {"query": dec.intent, "top_k": 5}))
    raw_hits = list(data.get("hits") or [])

    return {"type": "RESULT",
            "draft": format_hits(raw_hits) if raw_hits else "未检索到相关条文。",
            "sources": [(h.get("source") or h.get("standard") or "")
                        for h in raw_hits if isinstance(h, Mapping)],
            "citations": list(data.get("citations") or []),
            "slots": {},
            "trace": {"backend": data.get("backend"),
                      "latency_ms": data.get("latency_ms")}}


async def _business(dec: RouteDecision, state: dict,
                    _ctx: DispatchContext) -> Dict[str, Any]:
    if dec.command == "spec_search":
        return await _command_spec_search(dec)

    # 原句就在 dec.intent（RouteDecision 没有 raw_text 字段）
    text = str(getattr(dec, "intent", "") or "").strip()

    old_slots = load_slots(state)
    facts = merge_slots(old_slots, dec, text)

    # 本轮提到的数值覆盖历史；没提到的（如追问轮的总面积）保留历史值
    for name, val in _TURN_NUM.findall(text):
        facts[_NUM_KEY[name]] = val
    if not facts.get("project_type"):
        m = re.search(r"(居住区|住宅|小区|公园|广场)", text)
        if m:
            facts["project_type"] = m.group(1)

    q = text
    info("dbg_facts", q=q[:36],
         ga=facts.get("green_area"), ta=facts.get("total_area"))

    result = await run_check(
        query=q,
        facts=facts,
        session_id=str(state.get("session_id") or "default"),
        tools=_REGISTRY,
    )
    out = dict(result.to_dict())

    if out.get("type") in ("RESULT", "REJECTED"):
        hits = _result_hits(result)
        computed = (out.get("trace") or {}).get("computed")
        draft = await llm_opinion(q, hits, computed,
                                  out.get("violations") or [], _LLM)
        if draft:
            out["draft"] = draft
            out["llm_used"] = True

    out["_slots_to_commit"] = commit_slots(old_slots, facts, out)
    return out


async def _clarify(dec: RouteDecision, text: str, ctx: DispatchContext) -> str:
    _ = ctx
    base = (list(getattr(dec, "clarify_questions", None) or []) or
            ["能再说具体点吗？比如项目类型和用地面积。"])[0]
    return (await llm_clarify(
        list(getattr(dec, "missing_slots", None) or []),
        text,
        _LLM,
    )) or base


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
    ctx = ctx or build_context()
    state = conv.get_state(session_id)
    state["session_id"] = session_id
    state["history_summary"] = conv.summarize(session_id)

    out: Dict[str, Any] = dict(
        await dispatch(text, session_state=state, industry=industry, ctx=ctx)
    )

    pending = out.pop("_slots_to_commit", None)
    state["kept_slots"] = _clean(pending) if pending is not None else load_slots(state)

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
