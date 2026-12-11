"""步骤 3：向量库封装 + 条文级混合检索。

设计取舍（面试可讲）
--------------------
1. **双后端**：装了 psycopg + PostgreSQL 就走 pgvector（项目主路径）；
   没装则自动降级到本地 JSON + numpy 余弦，保证 Windows 上没编译好 C++
   也能把 1-4 步完整跑通。接口完全一致，切换不改业务代码。
2. **混合检索**：向量召回（语义）+ BM25 式关键词召回（条号、专有名词，
   如 "3.0.2"、"覆土厚度" 这类向量容易漏的）。 dense 与 sparse 分数各自
   归一化后加权，条号命中给强加成 —— 用户问条号时必须是精确优先。
3. **幂等落库**：doc_id = md5(source+clause_id+content)，重复导入不会膨胀。
4. **拒答阈值**：最高分低于 min_score 时返回空，宁可承认不知道也不硬凑，
   这是合规场景与 ChatGPT 式问答的根本区别。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from common.config import get_settings
from common.logger import info, timed, warning
from common.types import SpecHit

from .spec_loader import Chunk, load_dir, build_sample_corpus

# ---------------------------------------------------------------- 嵌入


class Embeddings:
    """嵌入接口。优先 OpenAI 兼容 API；没有 key 时用确定性哈希向量兜底。

    哈希向量当然不语义 —— 它的唯一使命是让 pipeline 在没有网络和 key 的
    机器上也能端到端跑通并被测试。真实评测必须配 EMBEDDING_API_KEY。
    """

    def __init__(self, dim: int = 256) -> None:
        import os
        self.dim = dim
        self.api_key = os.getenv("EMBEDDING_API_KEY", "").strip()
        self.base_url = os.getenv("EMBEDDING_BASE_URL",
                                  "https://api.openai.com/v1").rstrip("/")
        self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self._client = None
        if self.api_key:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            except ImportError:
                warning("openai_sdk_missing", hint="pip install openai")

    @property
    def real(self) -> bool:
        return self._client is not None

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if self._client is not None:
            try:
                resp = self._client.embeddings.create(model=self.model, input=list(texts))
                return [d.embedding for d in resp.data]
            except Exception as exc:
                warning("embedding_api_failed", error=str(exc),
                        hint="降级到本地哈希向量")
        return [self._hash_vec(t) for t in texts]

    def _hash_vec(self, text: str) -> List[float]:
        import hashlib
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\u4e00-\u9fa5]{1,3}|[a-z0-9]+", text.lower())
        for tok in tokens:
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "big") % self.dim
            sign = 1.0 if h[2] % 2 == 0 else -1.0
            vec[idx] += sign
        # 中文按字切太碎，补一个整串签名，保证不同文本向量不等
        h = hashlib.sha256(text.encode("utf-8")).digest()
        for i in range(8):
            vec[(int.from_bytes(h[i * 2:i * 2 + 2], "big")) % self.dim] += 0.5
        return _normalize(vec)


def _normalize(v: Sequence[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else list(v)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------- 关键词分


_RE_TOKEN = re.compile(r"[\u4e00-\u9fa5]{2,}|[a-z0-9/]+")


def _tokens(text: str) -> List[str]:
    text = text.lower()
    toks = _RE_TOKEN.findall(text)
    # 中文 2-gram：提升"覆土厚度""绿地率"这类词的召回
    grams: List[str] = []
    for t in toks:
        if re.fullmatch(r"[\u4e00-\u9fa5]+", t):
            grams.extend(t[i:i + 2] for i in range(len(t) - 1))
            grams.append(t)
        else:
            grams.append(t)
    return grams


class KeywordIndex:
    """轻量 BM25 近似。规范库规模在万条以内，纯 Python 完全够用，
    不值得为它引入 jieba + 倒排索引的工程复杂度。"""

    def __init__(self, docs: Sequence[str]) -> None:
        self.n = len(docs)
        self.tf: List[Dict[str, int]] = []
        self.df: Dict[str, int] = {}
        self.len: List[int] = []
        for d in docs:
            toks = _tokens(d)
            counter: Dict[str, int] = {}
            for t in toks:
                counter[t] = counter.get(t, 0) + 1
            self.tf.append(counter)
            self.len.append(max(len(toks), 1))
            for t in counter:
                self.df[t] = self.df.get(t, 0) + 1
        self.avg_len = (sum(self.len) / self.n) if self.n else 1.0

    def score(self, query: str, k1: float = 1.5, b: float = 0.75) -> List[float]:
        q_toks = set(_tokens(query))
        out: List[float] = []
        for i, counter in enumerate(self.tf):
            s = 0.0
            for t in q_toks:
                f = counter.get(t)
                if not f:
                    continue
                df = self.df.get(t, 0)
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                denom = f + k1 * (1 - b + b * self.len[i] / self.avg_len)
                s += idf * f * (k1 + 1) / denom
            out.append(s)
        return out


# ---------------------------------------------------------------- 条号加成

_RE_Q_CLAUSE = re.compile(r"\b(\d+(?:\.\d+){1,4})\b")
_RE_Q_STD = re.compile(r"\b((?:GB|JGJ|CJJ|DB)\s?/?\s?[A-Z]{0,4}\s?\d{3,5}\s?[-—]?\s?\d{0,4})\b", re.I)


def _clause_bonus(query: str, chunk: Chunk) -> float:
    """用户问了条号/标准号时，精确匹配必须压过一切语义相似度。"""
    bonus = 0.0
    q_nums = set(_RE_Q_CLAUSE.findall(query))
    if q_nums and chunk.clause_id in q_nums:
        bonus += 1.0
    q_std = {re.sub(r"\s+", "", s).upper() for s in _RE_Q_STD.findall(query)}
    if q_std and chunk.standard:
        if any(s in re.sub(r"\s+", "", chunk.standard).upper() for s in q_std):
            bonus += 0.5
    return bonus


# ---------------------------------------------------------------- 本地后端


class LocalVectorStore:
    """numpy + JSON 落盘的极简向量库（无服务依赖，Windows 免编译）。"""

    def __init__(self, persist_dir: Optional[Path] = None) -> None:
        cfg = get_settings()
        self.path = Path(persist_dir or (cfg.app.specs_dir.parent / "vector_store.json"))
        self.docs: List[Dict[str, object]] = []
        self.vecs: List[List[float]] = []
        self._load()

    # ---- 持久化
    def _load(self) -> None:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.docs, self.vecs = data["docs"], data["vecs"]
            except Exception as exc:
                warning("vector_store_load_failed", error=str(exc))

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"docs": self.docs, "vecs": self.vecs}, ensure_ascii=False),
            encoding="utf-8",
        )

    # ---- 写入
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        existing = {d["doc_id"] for d in self.docs}
        added = 0
        for c, v in zip(chunks, vectors):
            if c.doc_id in existing:
                continue
            self.docs.append(c.to_dict())
            self.vecs.append(list(v))
            added += 1
        self._save()
        return added

    # ---- 查询
    def search(self, qvec: Sequence[float], top_k: int) -> List[Tuple[int, float]]:
        scored = [(i, cosine(qvec, v)) for i, v in enumerate(self.vecs)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def all_docs(self) -> List[Dict[str, object]]:
        return list(self.docs)

    def clear(self) -> None:
        self.docs, self.vecs = [], []
        self._save()

    @property
    def size(self) -> int:
        return len(self.docs)


# ---------------------------------------------------------------- pgvector 后端


class PgVectorStore:
    """PostgreSQL + pgvector 后端（项目主路径，步骤 3 的建库目标）。

    表结构见 scripts/init_vector_db.sql。用 psycopg 直连而非 SQLAlchemy，
    少一层抽象，向量算子（<=>）也不必绕 type_decorator。
    连接失败时抛 DataError，由上层决定是否降级到本地后端。
    """

    def __init__(self, dsn: str, collection: str) -> None:
        self._docs_cache: List[Dict[str, object]] = []
        import psycopg                                     # 延迟导入：没装不影响本地后端
        self._pg = psycopg
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.collection = collection
        with self.conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            row = cur.fetchone()
            if not row:
                raise RuntimeError(
                    "PostgreSQL 已连接，但未安装 pgvector 扩展。"
                    "在库上执行一次：CREATE EXTENSION vector;"
                )
            self.pgvector_version = row[0]
            self._ensure_table()

    def _ensure_table(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS landscape_spec_chunks (
                    doc_id     text PRIMARY KEY,
                    collection text NOT NULL DEFAULT 'landscape_specs',
                    clause_id  text NOT NULL,
                    title      text NOT NULL DEFAULT '',
                    content    text NOT NULL,
                    source     text NOT NULL,
                    standard   text NOT NULL DEFAULT '',
                    chapter    text NOT NULL DEFAULT '',
                    page       integer,
                    embedding  vector(256) NOT NULL,
                    created_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_spec_chunks_coll "
                "ON landscape_spec_chunks (collection)"
            )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        added = 0
        with self.conn.cursor() as cur:
            for c, v in zip(chunks, vectors):
                cur.execute(
                    """
                    INSERT INTO landscape_spec_chunks
                        (doc_id, collection, clause_id, title, content,
                         source, standard, chapter, page, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
                    ON CONFLICT (doc_id) DO NOTHING
                    """,
                    (c.doc_id, self.collection, c.clause_id, c.title, c.content,
                     c.source, c.standard, c.chapter, c.page,
                     "[" + ",".join(str(x) for x in v) + "]"),
                )
                added += cur.rowcount
        return added

    def search(self, qvec: Sequence[float], top_k: int) -> List[Tuple[int, float]]:
        lit = "[" + ",".join(str(x) for x in qvec) + "]::vector"
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT doc_id, 1 - (embedding <=> {lit}) AS sim
                FROM landscape_spec_chunks
                WHERE collection = %s
                ORDER BY embedding <=> {lit}
                LIMIT %s
                """,
                (self.collection, top_k),
            )
            rows = cur.fetchall()
        ids = [d["doc_id"] if isinstance(d, dict) else d[0] for d in self.docs_ref()]
        out: List[Tuple[int, float]] = []
        for doc_id, sim in rows:
            if doc_id in ids:
                out.append((ids.index(doc_id), float(sim)))
        return out

    def docs_ref(self) -> List[Dict[str, object]]:
        if not self.__dict__.get("_docs_cache"):
            with self.conn.cursor() as cur:
                cur.execute(
                    """SELECT doc_id, clause_id, title, content, source,
                              standard, chapter, page
                       FROM landscape_spec_chunks WHERE collection=%s""",
                    (self.collection,),
                )
                cols = ["doc_id", "clause_id", "title", "content",
                        "source", "standard", "chapter", "page"]
                self._docs_cache = [dict(zip(cols, r)) for r in cur.fetchall()]
        return self._docs_cache

    def all_docs(self) -> List[Dict[str, object]]:
        self._docs_cache = []
        return self.docs_ref()

    @property
    def size(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM landscape_spec_chunks WHERE collection=%s",
                        (self.collection,))
            return cur.fetchone()[0]

    def clear(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM landscape_spec_chunks WHERE collection=%s",
                        (self.collection,))
        self._docs_cache = []


# ---------------------------------------------------------------- 门面


class VectorStore:
    """条文检索门面：混合检索 + 阈值拒答 + 双后端自动切换。

    backend 取值：auto（默认，能连 PG 就用 pgvector）/ pg / local
    """

    def __init__(self, backend: str = "auto") -> None:
        cfg = get_settings()
        self.cfg = cfg
        self.embedder = Embeddings()
        self.backend_name = "local"
        self._kw: Optional[KeywordIndex] = None

        if backend in ("auto", "pg"):
            try:
                self._pg = PgVectorStore(cfg.postgres.psycopg_dsn, cfg.postgres.collection)
                self.backend_name = "pg"
            except Exception as exc:
                if backend == "pg":
                    raise
                warning("pgvector_unavailable", error=str(exc),
                        hint="降级本地后端；编译好 pgvector 后重跑即可切换")
        if self.backend_name == "local":
            self._pg = None
            self._local = LocalVectorStore()

        info("vector_store_ready", backend=self.backend_name,
             size=self.size, embeddings=("api" if self.embedder.real else "hash"))

    # ---- 属性
    @property
    def size(self) -> int:
        return (self._pg.size if self._pg else self._local.size)

    def _docs(self) -> List[Dict[str, object]]:
        return self._pg.all_docs() if self._pg else self._local.all_docs()

    # ---- 写入
    def ingest(self, chunks: Sequence[Chunk]) -> int:
        """切片落库（幂等）。空列表直接返回 0。"""
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.embed_text() for c in chunks])
        added = (self._pg.upsert(chunks, vectors) if self._pg
                 else self._local.upsert(chunks, vectors))
        self._kw = None
        info("ingest_done", added=added, total=chunks, backend=self.backend_name)
        return added

    def ingest_dir(self, dir_path: Optional[Path] = None) -> int:
        """扫描目录落库；目录为空时自动灌入内置样例语料，保证 demo 可跑。"""
        target = Path(dir_path or self.cfg.app.specs_dir)
        chunks = load_dir(target)
        if not chunks:
            info("no_spec_pdf_using_samples", dir=str(target))
            chunks = build_sample_corpus()
        return self.ingest(chunks)

    # ---- 检索
    def _keyword_index(self) -> KeywordIndex:
        if self._kw is None:
            self._kw = KeywordIndex([f"{d['clause_id']} {d['title']} {d['content']}"
                                     for d in self._docs()])
        return self._kw

    def search(self, query: str, top_k: Optional[int] = None,
               where: Optional[Dict[str, str]] = None) -> List[SpecHit]:
        """混合检索。where 支持 source / standard / chapter 精确过滤。"""
        k = top_k or self.cfg.retrieval.top_k
        docs = self._docs()
        if not docs:
            return []

        # 1) 向量分
        qvec = self.embedder.embed([query])[0]
        if self._pg:
            raw = self._pg.search(qvec, max(k * 4, 20))
        else:
            raw = self._local.search(qvec, max(k * 4, 20))
        vec_scores = [0.0] * len(docs)
        for idx, sim in raw:
            if 0 <= idx < len(docs):
                vec_scores[idx] = max(sim, 0.0)
        vmax = max(vec_scores) or 1.0
        vec_norm = [s / vmax for s in vec_scores]

        # 2) 关键词分
        kw_scores = self._keyword_index().score(query)
        kmax = max(kw_scores) or 1.0
        kw_norm = [s / kmax for s in kw_scores]

        # 3) 融合 + 条号加成 + 过滤
        w = self.cfg.retrieval
        fused: List[Tuple[float, int]] = []
        for i, d in enumerate(docs):
            if where and any(d.get(k2) != v for k2, v in where.items()):
                continue
            score = (w.vector_weight * vec_norm[i]
                     + w.keyword_weight * kw_norm[i]
                     + _clause_bonus(query, Chunk(
                         clause_id=str(d["clause_id"]), title="", content="",
                         source=str(d["source"]), standard=str(d.get("standard", "")))))
            fused.append((score, i))
        fused.sort(reverse=True)

        hits: List[SpecHit] = []
        for score, i in fused[:k]:
            d = docs[i]
            hits.append(SpecHit(
                clause_id=str(d["clause_id"]),
                title=str(d.get("title", "")),
                content=str(d["content"]),
                source=str(d["source"]),
                score=round(min(score, 1.0), 4),
                page=d.get("page"),
                kind="hybrid",
            ))
        return hits

    def search_with_threshold(self, query: str,
                              top_k: Optional[int] = None) -> List[SpecHit]:
        """带拒答阈值的检索：库里没有就返回 []，让上层去说「查不到」。"""
        hits = self.search(query, top_k)
        if not hits or hits[0].score < self.cfg.retrieval.min_score:
            return []
        return [h for h in hits if h.score >= self.cfg.retrieval.min_score]

    def clear(self) -> None:
        if self._pg:
            self._pg.clear()
        else:
            self._local.clear()
        self._kw = None


# ---------------------------------------------------------------- CLI：建库


def main() -> None:
    """python -m infra.data_center.vector_store [规范目录]

    不传目录时用 data/specs；目录空则灌内置样例。
    跑完打印条数 + 3 条自检检索，一眼看出库是否可用。
    """
    import sys
    store = VectorStore(backend="auto")
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    with timed("ingest"):
        added = store.ingest_dir(target)
    print(f"[建库完成] 新增 {added} 条，库内共 {store.size} 条，后端={store.backend_name}")
    for q in ["居住区绿地率最低要求", "3.0.2", "乔木覆土厚度", "无障碍坡道坡度"]:
        hits = store.search(q, top_k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  {h.score:.3f}  {h.clause_id} {h.title}  ← {h.source}")


if __name__ == "__main__":
    main()
