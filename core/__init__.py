"""意图路由：架构第一层。三路分发（COMMAND / BUSINESS / CHAT + CLARIFY）。

core 只认识 RouteDecision 与 DispatchContext，
不 import modules/* —— 依赖由 main.py 注入，保证本层可独立单测。
"""
from .router import (DispatchContext, RouteDecision, dispatch,
                     extract_slots, route)

__all__ = ["RouteDecision", "DispatchContext", "route", "dispatch", "extract_slots"]
