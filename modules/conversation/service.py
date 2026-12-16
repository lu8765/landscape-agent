"""会话态读写：路由层与业务层共享的唯一状态入口。

步骤 1-4 用进程内 dict + JSON 落盘（infra.data_base.session_store）；
步骤 6 换成同一套 PostgreSQL 上的 LangGraph checkpointer，
本模块的四个函数签名保持不变 —— 上层无感。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from common.config import SLOT_QUESTIONS
from infra.data_base import session_store as store

_DEFAULT: Dict[str, Any] = {"history_summary": "", "kept_slots": {}, "clarify_round": 0}


def get_state(session_id: str) -> dict:
    st = store.get_state(session_id)
    for k, v in _DEFAULT.items():
        st.setdefault(k, v if not isinstance(v, dict) else {})
    return st


def save_state(session_id: str, state: dict) -> None:
    store.save_state(session_id, state)


def merge_slots(session_id: str, new_slots: Optional[Dict[str, str]]) -> dict:
    """业务执行后回写新确认的槽位，供下一轮复用。"""
    st = get_state(session_id)
    st.setdefault("kept_slots", {}).update({k: str(v) for k, v in (new_slots or {}).items()})
    save_state(session_id, st)
    return st


def merge_facts(session_id: str, facts: Optional[Dict[str, Any]]) -> dict:
    """合并调用方显式给定的结构化事实（API req.facts）。

    与 merge_slots 的区别，别混用：
        merge_slots —— 业务执行后回写「新确认」的槽位（执行核/模型产出）
        merge_facts —— 调用方「显式给定」的事实（强类型来源，优先于文本猜测）

    两者都落 kept_slots；router 只读 kept_slots，不感知 facts 形参。
    值统一 str() 归一化，与 kept_slots 全 string 的口径一致。
    """
    if not facts:
        return get_state(session_id)
    clean = {k: str(v).strip() for k, v in dict(facts).items()
             if v not in (None, "") and str(v).strip()}
    if not clean:
        return get_state(session_id)
    return merge_slots(session_id, clean)


def bump_clarify(session_id: str) -> int:
    from common.config import get_settings
    st = get_state(session_id)
    st["clarify_round"] = st.get("clarify_round", 0) + 1
    if st["clarify_round"] > get_settings().app.clarify_max_round:
        st["clarify_round"] = get_settings().app.clarify_max_round
    save_state(session_id, st)
    return st["clarify_round"]

def accumulate_slots(session_id: str, slots: Optional[Dict[str, Any]]) -> dict:
    """把本轮确认的槽位累积进会话态（只增不删），返回最新 kept_slots。

    CLARIFY 轮也要落：用户分轮给出的信息（先绿地面积、后用地面积）
    必须在后续轮次可见，否则会重复反问已给出的内容。
    """
    st = get_state(session_id)
    kept = st.setdefault("kept_slots", {})
    q = (slots or {}).get("query")
    if q:
        # 话题切换判断依赖 query 历史，query 一并保留（覆盖式更新）
        kept["query"] = str(q)
    for k, v in (slots or {}).items():
        if v not in (None, ""):
            kept[k] = str(v)
    save_state(session_id, st)
    return dict(kept)


def reset_clarify(session_id: str) -> None:
    st = get_state(session_id)
    st["clarify_round"] = 0
    save_state(session_id, st)


def missing_slots(state: dict, required: Optional[List[str]] = None) -> List[str]:
    """按会话态判断还缺哪些槽位（路由 CLARIFY 的依据）。"""
    from common.config import LANDSCAPE_SLOTS
    kept = state.get("kept_slots", {})
    # 只有「项目类型」是必填；面积类按需触发（有绿地率诉求时才问），否则会过度反问
    want = list(required or ["project_type"])
    if kept.get("green_area") or kept.get("total_area") or kept.get("green_rate"):
        want = ["project_type", "total_area"]
    missing = [s for s in want if not str(kept.get(s) or '').strip()]
    if "green_rate" in missing and kept.get("green_area") and kept.get("total_area"):
        missing = [s for s in missing if s != "green_rate"]
    return missing


def ask_for(missing: List[str]) -> str:
    if not missing:
        return ""
    return " ".join(SLOT_QUESTIONS.get(s, f"请补充「{s}」。") for s in missing[:1])


def summarize(session_id: str, llm_client: Any = None) -> str:
    """历史摘要：MVP 直接拼已确认槽位；步骤 5 用轻量模型滚动压缩。"""
    st = get_state(session_id)
    slots = st.get("kept_slots", {})
    if not slots:
        return st.get("history_summary", "")
    return "已确认：" + "；".join(f"{k}={v}" for k, v in slots.items())


def reset(session_id: str) -> None:
    store.reset(session_id)
