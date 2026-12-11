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


def bump_clarify(session_id: str) -> int:
    from common.config import get_settings
    st = get_state(session_id)
    st["clarify_round"] = st.get("clarify_round", 0) + 1
    if st["clarify_round"] > get_settings().app.clarify_max_round:
        st["clarify_round"] = get_settings().app.clarify_max_round
    save_state(session_id, st)
    return st["clarify_round"]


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
