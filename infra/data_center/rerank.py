import os
import requests
from common.config import get_settings
from common.logger import warning, timed

class Reranker:
    def __init__(self, *, api_key=None, base_url=None, model=None, top_n=None):
        cfg = get_settings().rerank
        self.enabled   = cfg.enabled
        self.provider  = cfg.provider or "bailian"
        self.api_key   = api_key or cfg.api_key \
                         or os.getenv("DASHSCOPE_API_KEY") \
                         or os.getenv("RERANK_API_KEY", "")
        self.base_url  = (base_url or cfg.base_url
                         or os.getenv("RERANK_BASE_URL")
                         or "").rstrip("/")
        self.model     = model or cfg.model or "qwen3-rerank"
        self.top_n     = int(top_n or cfg.top_n or 5)
        self.timeout   = 30

    def rerank(self, query: str, docs: list[str],
               top_n: int | None = None) -> list[tuple[int, float]]:
        """返回 [(原下标, 相关度)]，已按分数降序。失败返回 [] 让调用方退回粗排。"""
        if not self.enabled or not docs:
            return []
        # 未配置可用地址时直接退回粗排，不打无效请求、不刷告警
        if not self.base_url or self.base_url.startswith("/"):
            return []
        n = top_n or self.top_n
        url = f"{self.base_url}/reranks"
        try:
            with timed("rerank", query=query, docs=len(docs)):
                r = requests.post(url, headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                }, json={"model": self.model, "query": query,
                         "documents": docs, "top_n": n}, timeout=self.timeout)
                r.raise_for_status()
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            warning("rerank_failed", error=str(exc), note="退回向量粗排结果")
            return []

        results = (r.json() or {}).get("results") or []
        out = [(int(x["index"]), float(x.get("relevance_score", 0.0)))
               for x in results if "index" in x]
        return out[:n] or []