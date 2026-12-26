"""会话库读写门面：路由层与业务层共享的唯一状态入口。

只通过 kernel.registry 的 SessionPort 读写会话库，不直接 import 具体存储实现：
    merge_slots / accumulate_slots   合并写，适合「用户又补了一条信息」
    save_turn                        整轮快照，话题切换时丢弃旧话题槽位
"""
from __future__ import annotations

from typing import Mapping, MutableMapping, Optional

from common.types import SlotState
from core.router import TurnState, WorkingMemory
from kernel.registry import get_business, get_session

#: 工作记忆只存这三个字段，多出来的键不落盘
_MEMORY_KEYS = ("last_text", "topic", "history_summary")


def _blank() -> MutableMapping[str, object]:
    return {"history_summary": "", "kept_slots": {}, "clarify_round": 0,
            "working_memory": {}}


def _sessions():
    sessions = get_session()
    if sessions is None:
        raise RuntimeError("会话库未装配")
    return sessions


def get_state(session_id: str) -> MutableMapping[str, object]:
    st = dict(_sessions().get(session_id) or {})
    for key, value in _blank().items():
        st.setdefault(key, {} if isinstance(value, dict) else value)
    if not isinstance(st.get("working_memory"), dict):
        st["working_memory"] = {}
    if not isinstance(st.get("kept_slots"), dict):
        st["kept_slots"] = {}
    return st


def save_state(session_id: str, state: Mapping[str, object]) -> None:
    _sessions().save(session_id, dict(state))


# ---------------------------------------------------------------- 整轮读写（新口径）


def load_turn(session_id: str, industry: str = "landscape") -> TurnState:
    """把会话库里的快照装成路由层用的只读 TurnState。"""
    st = get_state(session_id)
    memory = st.get("working_memory") or {}
    kept = st.get("kept_slots") or {}
    return TurnState(
        session_id=session_id,
        industry=industry,
        kept_slots=SlotState.from_mapping(kept),
        working_memory=WorkingMemory(
            last_text=str(memory.get("last_text") or ""),
            topic=str(memory.get("topic") or ""),
            history_summary=str(memory.get("history_summary") or ""),
        ),
        clarify_round=int(st.get("clarify_round") or 0),
    )


def save_turn(session_id: str, kept_slots: SlotState,
              working_memory: WorkingMemory, clarify_round: int,
              turn: Optional[Mapping[str, object]] = None) -> None:
    """整轮快照写回：槽位、工作记忆、追问轮数一次落齐。

    turn 非空时交给会话库追加到热缓存：PG 实现会按阈值归档原话与摘要，
    本地实现仅用于离线测试，会忽略该字段。
    """
    _sessions().save_turn(session_id, kept_slots.as_mapping(), {
        "last_text": working_memory.last_text,
        "topic": working_memory.topic,
        "history_summary": working_memory.history_summary,
    }, clarify_round, turn=turn)


# ---------------------------------------------------------------- 槽位合并（旧口径，API 显式 facts 仍用）


def merge_slots(session_id: str, new_slots: Optional[Mapping[str, str]]) -> MutableMapping[str, str]:
    """业务执行后回写新确认的槽位，供下一轮复用。"""
    st = get_state(session_id)
    kept = st.setdefault("kept_slots", {})
    kept.update({k: str(v) for k, v in (new_slots or {}).items()})
    save_state(session_id, st)
    return kept


# ---------------------------------------------------------------- 追问轮数


def bump_clarify(session_id: str) -> int:
    from common.config import get_settings
    st = get_state(session_id)
    st["clarify_round"] = int(st.get("clarify_round") or 0) + 1
    if st["clarify_round"] > get_settings().app.clarify_max_round:
        st["clarify_round"] = get_settings().app.clarify_max_round
    save_state(session_id, st)
    return int(st["clarify_round"])


def reset_clarify(session_id: str) -> None:
    st = get_state(session_id)
    working = st.get("working_memory") or {}
    save_turn(session_id, SlotState.from_mapping(st.get("kept_slots") or {}),
              WorkingMemory(
                  last_text=str(working.get("last_text") or ""),
                  topic=str(working.get("topic") or ""),
                  history_summary=str(working.get("history_summary") or ""),
              ), 0)


def accumulate_slots(session_id: str, slots: Optional[Mapping[str, object]]) -> MutableMapping[str, str]:
    """把本轮确认的槽位累积进会话态（只增不删），返回最新 kept_slots。"""
    st = get_state(session_id)
    kept = st.setdefault("kept_slots", {})
    for key, value in (slots or {}).items():
        if value not in (None, ""):
            kept[key] = str(value)
    save_state(session_id, st)
    return dict(kept)


# ---------------------------------------------------------------- 反问话术


def ask_for(missing: list[str]) -> str:
    """与检测中台 Inspector.ask_for 同口径：一次只问一项，话术来自业务库。"""
    if not missing:
        return ""
    business = get_business()
    questions = business.slot_questions() if business is not None else {}
    return questions.get(missing[0], f"请补充「{missing[0]}」。")


def summarize(session_id: str, llm_client: object = None) -> str:
    """历史摘要：优先取长期库滚动摘要；没有时退回已确认槽位的确定性拼接。"""
    _ = llm_client
    sessions = _sessions()
    getter = getattr(sessions, "latest_summary", None)
    if callable(getter):
        try:
            latest = str(getter(session_id) or "")
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError):
            latest = ""
        if latest:
            return latest
    st = get_state(session_id)
    memory = st.get("working_memory") or {}
    if isinstance(memory, Mapping):
        stored = str(memory.get("history_summary") or "")
        if stored:
            return stored
    slots = st.get("kept_slots") or {}
    if not slots:
        return str(st.get("history_summary") or "")
    return "已确认：" + "；".join(f"{k}={v}" for k, v in slots.items())


def flush_session(session_id: str, summary: str | None = None) -> Mapping[str, object]:
    """把热缓存归档到长期库；本地测试后端为无操作。"""
    sessions = _sessions()
    flusher = getattr(sessions, "flush", None)
    if not callable(flusher):
        return {"archived_turns": 0, "summary_updated": False}
    return flusher(session_id, summary=summary)


def history(session_id: str, limit: int = 100) -> list[dict[str, object]]:
    """读长期原话（若当前后端支持）；用于查看会话事实源。"""
    sessions = _sessions()
    reader = getattr(sessions, "list_turns", None)
    if not callable(reader):
        return []
    return list(reader(session_id, limit=limit))


def reset(session_id: str) -> None:
    _sessions().reset(session_id)


__all__ = ["get_state", "save_state", "load_turn", "save_turn",
           "merge_slots", "bump_clarify", "reset_clarify",
           "accumulate_slots", "ask_for", "summarize", "flush_session",
           "history", "reset"]
