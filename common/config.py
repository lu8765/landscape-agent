"""步骤 1：全局配置。

读取顺序：环境变量 > .env 文件 > 类内默认值。
真实密钥只放 .env（已 gitignore），仓库里只有 .env.example。

用法：
    from common.config import get_settings
    settings = get_settings()
    settings.postgres.dsn
"""
#from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Mapping

from pydantic import Field, BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（本文件 = 根目录/common/config.py）
ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path,override: bool = True) -> None:
    """极简 .env 解析：默认覆盖，确保 .env 是当前进程唯一事实源。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if override or key not in os.environ:  # ← 关键
            os.environ[key] = value


_load_dotenv(ROOT_DIR / ".env")


class PostgresSettings(BaseSettings):
    """PostgreSQL 连接配置。env_prefix 避免和其它组件撞名。"""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_", extra="ignore")

    host: str = "127.0.0.1"
    port: int = 5432
    db: str = "LandscapeAgent"
    user: str = "postgres"
    password: str = ""
    # 向量表 / 集合名
    collection: str = "landscape_specs"

    #: 数据中台统一使用 PostgreSQL + pgvector；local 仅保留给离线测试与迁移工具
    vector_backend: str = "pgvector"

    #: 限流：窗口秒数 / 单进程窗口内最大请求数。健康检查与文档不计入。
    rate_limit_window: int = 60
    rate_limit_max: int = 120

    #: 会话/图快照后端：memory（默认，零依赖）| postgres（LangGraph checkpointer）
    #: 与 vector_backend 解耦——向量检索可本地、快照可落库，互不绑定。
    session_backend: str = "memory"

    @property
    def use_pgvector(self) -> bool:
        """是否走 pgvector；False 时用本地降级后端。"""
        return self.vector_backend.lower() in ("pg", "pgvector")

    @property
    def use_pg_session(self) -> bool:
        """是否把 LangGraph 图快照落到 PostgreSQL。"""
        return self.session_backend.lower() == "postgres"

    @property
    def dsn(self) -> str:
        return (
            f"postgresql+psycopg://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.db}"
        )

    @property
    def psycopg_dsn(self) -> str:
        """psycopg 原生 DSN（vector_store 直连用）。"""
        return (
            f"host={self.host} port={self.port} dbname={self.db} "
            f"user={self.user} password={self.password}"
        )

    def masked(self) -> str:
        """日志安全输出：密码打码。"""
        return (
            f"postgresql://{self.user}:***@{self.host}:{self.port}/{self.db}"
        )


class RetrievalSettings(BaseSettings):
    """检索与检测阈值：评测时可调，不写死在代码里。"""

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", extra="ignore")

    top_k: int = 5
    # 低于该相似度视为「库里没有」，宁可承认不知道也不硬凑
    # 低于该相似度视为「库里没有」（弱命中只打 retrieval_weak，不参与判定）
    rerank_min_score: float = 0.40
    # 混合检索权重：向量 + 关键词（BM25 近似）
    vector_weight: float = 0.7
    keyword_weight: float = 0.3



class GeoSettings(BaseSettings):
    """地名词表：从 env 读，避免硬编码在代码里。"""

    model_config = SettingsConfigDict(env_prefix="GEO_", extra="ignore")

    # 城市白名单，逗号分隔；缺省只留本项目的主战场
    cities: str = "上海,北京,天津,南京,无锡,徐州,常州,苏州,南通,连云港,淮安,盐城,扬州,镇江,泰州,宿迁,昆山,江阴,常熟,张家港,太仓"
    # 省级单位
    provinces: str = "江苏,浙江,安徽,山东,福建,广东"
    # 带行政后缀但非地名的业务词，防误匹配
    stopwords: str = "居住,住宅,小区,公园,绿地,绿化,用地,商业,广场,道路,园区,项目,建设,规划,标准,规范,随机,分区,地区,城区,市区,本区,该区,范围"

    @property
    def city_set(self) -> set[str]:
        return {x.strip() for x in self.cities.split(",") if x.strip()}

    @property
    def province_set(self) -> set[str]:
        return {x.strip() for x in self.provinces.split(",") if x.strip()}

    @property
    def stopword_set(self) -> set[str]:
        return {x.strip() for x in self.stopwords.split(",") if x.strip()}


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", extra="ignore")

    env: str = "dev"
    log_level: str = "INFO"
    # 规范 PDF / 切片缓存目录
    specs_dir: Path = ROOT_DIR / "data" / "specs"
    # 路由提议用的小模型（模型池 route 角色）；规则判不了时才问它
    router_model: str = Field(default="", alias="ROUTER_MODEL")
    # 路由提议的最低置信度，低于它视为「模型也没把握」，按反问处理
    route_confidence_threshold: float = 0.6
    # 连续反问上限，超过先按现有信息给一版
    clarify_max_round: int = 3
    # 输出体检不过时 opinion 节点最多重试次数（执行核唯一配置来源）
    opinion_max_retry: int = 1

class EmbeddingSettings(BaseSettings):
    """百炼 text-embedding-v4。独立读取 EMBEDDING_*，缺省回退 DASHSCOPE_*。"""
    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", extra="ignore")
    provider: str = "bailian"
    api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    model: str = Field(default="", alias="EMBEDDING_MODEL")
    dim: int = 1024
    batch_size: int = 10

class RerankSettings(BaseSettings):
    """百炼 qwen3-rerank。独立读取 RERANK_*，缺省回退 DASHSCOPE_*。"""
    model_config = SettingsConfigDict(env_prefix="RERANK_", extra="ignore")
    enabled: bool = True
    provider: str = "bailian"
    api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    base_url: str = Field(default="", alias="RERANK_BASE_URL")
    model: str =  Field(default="", alias="RERANK_MODEL")
    top_n: int = 5

class LLMSettings(BaseSettings):
    """LLM 连接配置：env_prefix=LLM_，读取 .env / 环境变量。"""

    model_config = SettingsConfigDict(env_prefix="LLM_", extra="ignore")

    api_key: str = Field(default="", alias="LLM_API_KEY")
    base_url: str = Field(default="", alias="LLM_BASE_URL")
    model: str = Field(default="", alias="LLM_MODEL")
    timeout: float = 30.0


class SessionSettings(BaseSettings):
    """会话热缓存与长期归档策略。env_prefix=SESSION_。"""

    model_config = SettingsConfigDict(env_prefix="SESSION_", extra="ignore")

    #: working_cache 空闲多久视为过期（秒），过期先归档再清缓存
    cache_ttl_seconds: int = 1800
    #: 缓存里累计多少轮必须先归档到 turns/summaries
    flush_turns: int = 6
    #: 长期原话保存天数（0 表示不自动清理）
    retention_days: int = 180
    #: 每个会话最多保留多少版摘要
    keep_summaries: int = 5


@dataclass(frozen=True)
class Settings:
    app: AppSettings = field(default_factory=AppSettings)
    postgres: PostgresSettings = field(default_factory=PostgresSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    geo: GeoSettings = field(default_factory=GeoSettings)
    embedding: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    rerank: RerankSettings = field(default_factory=RerankSettings)
    llm: LLMSettings = field(default_factory=LLMSettings)
    session: SessionSettings = field(default_factory=SessionSettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_nested_delimiter="__",  # ← 必须有，否则嵌套读不到
        extra="ignore",  # 防止 .env 里多余变量报错
    )

    def summary(self) -> Mapping[str, str]:
        return {
            "env": self.app.env,
            "db": self.postgres.masked(),
            "collection": self.postgres.collection,
            "vector_backend": self.postgres.vector_backend,
            "top_k": str(self.retrieval.top_k),
            "rerank_min_score": str(self.retrieval.rerank_min_score),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
