"""本地 JSON 兜底存储：PostgreSQL/pgvector 未就绪时使用，接口与 VectorStore 一致。"""
from infra.data_center.vector_store import VectorStore  # noqa: F401 兼容导入
