"""数据中台：规范数据的「切 → 存 → 检」。

    spec_loader   PDF/TXT → 条文级 Chunk
    vector_store  pgvector（主）/ 本地 numpy（降级）+ 混合检索
    session_store 会话态落盘（已移至 infra/data_base，与图中结构一致）（步骤 6 换 LangGraph checkpointer）

本层不认识「用户」「意图」，只提供数据与检索能力。
"""
from .spec_loader import Chunk, build_sample_corpus, load_dir, load_file
from .vector_store import (LocalVectorStore, VectorStore,
                           PgVectorStore, KeywordIndex)

__all__ = [
    "Chunk", "load_file", "load_dir", "build_sample_corpus",
    "VectorStore", "LocalVectorStore", "PgVectorStore", "KeywordIndex",
]
