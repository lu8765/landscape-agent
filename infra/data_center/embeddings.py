"""Embedding 客户端：真实向量服务 + 离线确定性 hash 兜底。

两种向量空间靠 space_id 区分：
    hash:{dim}        离线伪向量（仅保证流程可用，不保证召回质量）
    {model}:{dim}     真实嵌入模型
向量库同步/入库前比对 space_id，禁止不同空间的向量混在一起。
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Sequence

import requests

from common.config import get_settings
from common.logger import warning

DEFAULT_TIMEOUT = 30


class EmbeddingError(RuntimeError):
    """嵌入请求失败或返回结构不符合契约。"""


class Embeddings:
    def __init__(self, *, api_key=None, base_url=None, model=None,
                 dim=None, batch_size=None, provider=None) -> None:
        cfg = get_settings().embedding
        # 顺序：构造参数 > EMBEDDING_* > DASHSCOPE_* > 代码兜底
        self.provider = provider or cfg.provider or "bailian"
        self.api_key = (api_key or cfg.api_key
                        or os.getenv("DASHSCOPE_API_KEY")
                        or os.getenv("EMBEDDING_API_KEY", ""))
        self.base_url = (base_url or cfg.base_url
                         or os.getenv("EMBEDDING_BASE_URL")
                         or os.getenv("DASHSCOPE_BASE_URL", "")).rstrip("/")
        self.model = model or cfg.model or "text-embedding-v4"
        self.dim = int(dim or cfg.dim or 1024)
        self.batch_size = int(batch_size or cfg.batch_size or 10)
        self.timeout = DEFAULT_TIMEOUT

        if self.provider == "bailian" and not self.api_key:
            warning("embedding_no_api_key", note="降级为 hash 向量")
            self.provider = "hash"
        if self.provider == "bailian" and not self.base_url:
            raise ValueError("EMBEDDING_BASE_URL / DASHSCOPE_BASE_URL 未配置")
        self.real = self.provider != "hash"

    @property
    def space_id(self) -> str:
        """当前向量空间标识：同步清单与向量库元数据都用它做一致性门禁。"""
        if not self.real:
            return f"hash:{self.dim}"
        return f"{self.model}:{self.dim}"

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "hash":
            return [self._hash_embed(t) for t in texts]
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):   # v4 单次上限 10 条
            batch = list(texts[i:i + self.batch_size])
            out.extend(self._request(batch, query=query))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text], query=True)[0]

    def _request(self, batch: Sequence[str], *, query: bool = False) -> list[list[float]]:
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": list(batch), "dimensions": self.dim}
        if self.provider == "bailian":
            payload["text_type"] = "query" if query else "document"
        try:
            response = requests.post(url, headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise EmbeddingError(f"embedding 请求失败：{exc}") from exc

        try:
            body = response.json()
            data = body.get("data") or []
            vecs = [item["embedding"] for item in data]
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise EmbeddingError(f"embedding 返回结构异常：{exc}") from exc
        if len(vecs) != len(batch):
            raise EmbeddingError(
                f"embedding 返回条数不符：请求 {len(batch)}，返回 {len(vecs)}")
        for vec in vecs:
            if len(vec) != self.dim:
                raise EmbeddingError(f"维度不符：返回 {len(vec)}，期望 {self.dim}")
        return vecs

    def _hash_embed(self, text: str) -> list[float]:
        """离线兜底：确定性伪向量，不联网、可复现，仅保证流程可用。"""
        vec = [0.0] * self.dim
        if not text:
            return vec
        tokens = [t for t in re.split(r"[\s,.;:()\[\]{}'\"，。；：（）]+", text) if t]
        for tok in tokens:
            for gram in ([tok] if len(tok) == 1 else
                         [tok[i:i + 2] for i in range(len(tok) - 1)]):
                h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            h2 = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            vec[h2 % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


__all__ = ["Embeddings", "EmbeddingError"]
