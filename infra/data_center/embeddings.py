import os
from typing import Sequence
import requests
from common.config import get_settings
from common.logger import warning

import hashlib
import math
import re as _re
from typing import List, Sequence

DEFAULT_TIMEOUT = 30

class Embeddings:
    def __init__(self, *, api_key=None, base_url=None, model=None,
                 dim=None, batch_size=None, provider=None) -> None:
        cfg = get_settings().embedding
        # 顺序：构造参数 > EMBEDDING_* > DASHSCOPE_* > 代码兜底
        # 注意必须用 or 串两级，os.getenv("X","") 拿到空串不会继续回退
        self.provider  = provider or cfg.provider or "bailian"
        self.api_key   = api_key or cfg.api_key \
                         or os.getenv("EMBEDDING_API_KEY") \
                         or os.getenv("DASHSCOPE_API_KEY", "")
        self.base_url  = (base_url or cfg.base_url
                         or os.getenv("EMBEDDING_BASE_URL")
                         or os.getenv("DASHSCOPE_BASE_URL", "")).rstrip("/")
        self.model     = model or cfg.model or "text-embedding-v4"
        self.dim       = int(dim or cfg.dim or 1024)
        self.batch_size = int(batch_size or cfg.batch_size or 10)
        self.timeout   = DEFAULT_TIMEOUT

        if self.provider == "bailian" and not self.api_key:
            warning("embedding_no_api_key", note="降级为 hash 向量")
            self.provider = "hash"
        if self.provider == "bailian" and not self.base_url:
            raise ValueError("EMBEDDING_BASE_URL / DASHSCOPE_BASE_URL 未配置")
        self.real = (self.provider != "hash")

    def embed(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        if self.provider == "hash":
            return [self._hash_embed(t) for t in texts]
        out = []
        for i in range(0, len(texts), self.batch_size):   # v4 单次上限 10 条
            batch = list(texts[i:i + self.batch_size])
            out.extend(self._request(batch, query=query))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text], query=True)[0]

    def _request(self, batch, *, query=False):
        url = f"{self.base_url}/embeddings"
        payload = {"model": self.model, "input": batch, "dimensions": self.dim}
        if self.provider == "bailian":
            payload["text_type"] = "query" if query else "document"
        try:
            r = requests.post(url, headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }, json=payload, timeout=self.timeout)
            r.raise_for_status()
        except Exception as exc:
            warning("embedding_request_failed", error=str(exc), url=url,
                    note="降级为 hash 向量")
            return [self._hash_embed(t) for t in batch]

        data = r.json().get("data") or []
        vecs = [d["embedding"] for d in data]
        for v in vecs:
            if len(v) != self.dim:
                raise ValueError(f"维度不符：返回 {len(v)}，期望 {self.dim}")
        return vecs


    def _hash_embed(self, text: str) -> List[float]:
        """离线/失败兜底：确定性伪向量，不联网、可复现。
        仅用于保证主流程不中断，召回质量显著低于真实向量。"""
        vec = [0.0] * self.dim
        if not text:
            return vec
        # 按词元散列到各维度，兼顾中文（逐字）与英文（按词）
        tokens = [t for t in _re.split(r"[\s,.;:()\[\]{}'\"，。；：（）]+", text) if t]
        for tok in tokens:
            for gram in ([tok] if len(tok) == 1 else
            [tok[i:i + 2] for i in range(len(tok) - 1)]):
                h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
                vec[h % self.dim] += 1.0
            h2 = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
            vec[h2 % self.dim] += 1.0
        # L2 归一化，保证余弦可比
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]