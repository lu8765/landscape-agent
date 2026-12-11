"""会话态数据结构。"""
from dataclasses import dataclass, field
from typing import Dict


@dataclass
class SessionState:
    session_id: str
    history_summary: str = ""
    kept_slots: Dict[str, str] = field(default_factory=dict)
    clarify_round: int = 0

    def to_dict(self) -> dict:
        return {
            "history_summary": self.history_summary,
            "kept_slots": dict(self.kept_slots),
            "clarify_round": self.clarify_round,
        }
