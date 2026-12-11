"""闲聊域数据结构。"""
from dataclasses import dataclass


@dataclass
class ChatReply:
    reply: str
    model: str
    token_cost: int = 0
