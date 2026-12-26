"""基础设施构造器：只负责把中台默认实现造出来，不再保存全局单例。

唯一装配与缓存位置在 kernel.registry + kernel.bootstrap：
    bootstrap.bind_middleware() 注册各库工厂；
    kernel.registry 按需构造并缓存，运行期可整体替换。

本模块不 import any modules.* 业务代码；检测中台需要的槽位话术由这里从业务库取出注入。
"""
from __future__ import annotations

from collections.abc import Mapping


def build_business():
    from infra.data_center.business_store import PgBusinessLibrary
    return PgBusinessLibrary()


def build_skills():
    from infra.data_center.skill_store import PgSkillLibrary
    return PgSkillLibrary()


def build_sessions():
    from infra.data_base.session_store import PgSessionLibrary
    return PgSessionLibrary()


def build_knowledge():
    from infra.data_center.center import KnowledgeLibrary
    from infra.data_center.vector_store import VectorStore

    # 运行期只装配 PostgreSQL 后端；失败直接抛错由 /readyz 与启动日志暴露，
    # 不再静默降级到本地 JSON/会话文件。
    store = VectorStore(backend="pg")
    return KnowledgeLibrary(store)


def build_center(knowledge=None, business=None, skills=None, sessions=None):
    from infra.data_center.center import DataCenter

    if knowledge is None:
        knowledge = build_knowledge()
    if business is None:
        business = build_business()
    if skills is None:
        skills = build_skills()
    if sessions is None:
        sessions = build_sessions()
    return DataCenter(knowledge=knowledge, business=business,
                      skills=skills, sessions=sessions)


def build_inspector(slot_questions: Mapping[str, str] | None = None):
    """装配检测中台：策略文件 + 业务槽位话术 + 生产默认审计 sink。"""
    from common.config import get_settings
    from infra.inspector.audit import AuditPlane
    from infra.inspector.rules import DEFAULT_POLICY_PATH
    from infra.inspector.validator import Inspector

    if slot_questions is None:
        from kernel.registry import get_business
        business = get_business()
        if business is None:
            business = build_business()
        slot_questions = business.slot_questions()
    audit = AuditPlane.from_env(dsn=get_settings().postgres.psycopg_dsn)
    return Inspector(slot_questions=slot_questions, policy_path=DEFAULT_POLICY_PATH,
                     audit=audit)


__all__ = ["build_business", "build_skills", "build_sessions",
           "build_knowledge", "build_center", "build_inspector"]
