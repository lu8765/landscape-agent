"""数据中台端口：四库统一能力契约 + 能力报告查询。

执行核只认这些接口，不 import 任何具体库实现；换存储/换数据文件只改装配层。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from common.types import CapabilityReport, LibraryCapability, RateLimit


@runtime_checkable
class LibraryPort(Protocol):
    """四库共同的最小契约：名称、能力报告、自检。"""

    name: str

    def capability(self) -> LibraryCapability:
        ...

    def validate(self) -> list[str]:
        ...


@runtime_checkable
class KnowledgePort(LibraryPort, Protocol):
    """知识库（条文检索/同步）。"""

    async def search(self, query: str, top_k: int = 5, *,
                     source: str | None = None,
                     strict: bool = False) -> list[dict[str, object]]:
        ...

    async def ensure_ready(self) -> None:
        ...

    def sync(self, dir_path: object = None) -> Mapping[str, object]:
        ...

    def rebuild(self, dir_path: object = None, *, confirm: bool = False,
                allow_hash: bool = False) -> Mapping[str, object]:
        ...

    @property
    def size(self) -> int:
        ...

    @property
    def backend(self) -> str:
        ...

    def embedding_health(self) -> Mapping[str, object]:
        ...


@runtime_checkable
class BusinessPort(LibraryPort, Protocol):
    """业务库（限值、目录、话术、废止清单）。"""

    def limits(self) -> Mapping[str, RateLimit]:
        ...

    def limit_for(self, clause_id: str, project_type: str = "",
                  metric: str = "") -> RateLimit | None:
        ...

    def limit_clause_for(self, metric: str) -> str:
        ...

    def catalog_for(self, industry: str) -> object:
        ...

    def catalogs(self) -> object:
        ...

    def slot_questions(self) -> Mapping[str, str]:
        ...

    def is_deprecated(self, source: str) -> bool:
        ...


@runtime_checkable
class SkillPort(LibraryPort, Protocol):
    """技能库（可调用能力的目录声明，不含工具执行代码）。"""

    def list_skills(self) -> tuple[Mapping[str, object], ...]:
        ...

    def get(self, name: str) -> Mapping[str, object] | None:
        ...


@runtime_checkable
class SessionPort(LibraryPort, Protocol):
    """会话库（槽位与轮次快照）。"""

    def get(self, session_id: str) -> dict[str, object]:
        ...

    def save(self, session_id: str, state: Mapping[str, object]) -> None:
        ...

    def save_turn(self, session_id: str, kept_slots: Mapping[str, object],
                  working_memory: Mapping[str, object],
                  clarify_round: int) -> None:
        ...

    def reset(self, session_id: str) -> None:
        ...

    def all_sessions(self) -> dict[str, dict[str, object]]:
        ...


@runtime_checkable
class DataCenterPort(Protocol):
    """数据中台总入口：四库 + 总体能力报告。"""

    knowledge: KnowledgePort
    business: BusinessPort
    skills: SkillPort
    sessions: SessionPort

    def capability_report(self) -> CapabilityReport:
        ...

    def supports(self, code: str) -> bool:
        ...

    def issues(self) -> list[str]:
        ...

    def data_health(self) -> list[str]:
        ...

    def embedding_health(self) -> Mapping[str, object]:
        ...


@runtime_checkable
class DataPort(Protocol):
    """旧兼容检索端口（内部测试/插件只关心 sync 检索时用）。"""

    async def search(self, query: str, top_k: int = 5,
                     source: str | None = None) -> list[object]:
        ...

    async def ensure_ready(self) -> None:
        ...
