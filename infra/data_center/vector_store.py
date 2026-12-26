"""条文级混合检索库：运行期固定 pgvector（dc_knowledge schema）；local 仅离线测试/评测。

设计要点：
    主键  doc_id = md5(source|clause_id)，同一条文更新覆盖旧记录；
    指纹  content_hash 记录正文摘要，同步任务用它判断是否变更；
    空间  embedding_space 写入库元数据，换模型/维度后拒绝混写；
    混合  向量召回 + BM25 近似关键词召回 + 条号强加成；
    拒答  最高分低于阈值返回空，宁可承认不知道也不硬凑。
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Optional

from common.config import get_settings
from common.logger import info, timed, warning
from common.types import SpecHit

from .embeddings import Embeddings, EmbeddingError
from .rerank import Reranker
from .spec_loader import Chunk, build_sample_corpus, load_dir

SCHEMA_VERSION = 2


def _normalize(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n > 0 else list(v)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------- 关键词分


_RE_TOKEN = re.compile(r"[\u4e00-\u9fa5]{2,}|[a-z0-9/]+")


def _tokens(text: str) -> list[str]:
    lowered = text.lower()
    toks = _RE_TOKEN.findall(lowered)
    grams: list[str] = []
    for tok in toks:
        if re.fullmatch(r"[\u4e00-\u9fa5]+", tok):
            grams.extend(tok[i:i + 2] for i in range(len(tok) - 1))
            grams.append(tok)
        else:
            grams.append(tok)
    return grams


class KeywordIndex:
    """轻量 BM25 近似，规范库规模在万条以内用纯 Python 足够。"""

    def __init__(self, docs: Sequence[str]) -> None:
        self.n = len(docs)
        self.tf: list[dict[str, int]] = []
        self.df: dict[str, int] = {}
        self.len: list[int] = []
        for doc in docs:
            toks = _tokens(doc)
            counter: dict[str, int] = {}
            for token in toks:
                counter[token] = counter.get(token, 0) + 1
            self.tf.append(counter)
            self.len.append(max(len(toks), 1))
            for token in counter:
                self.df[token] = self.df.get(token, 0) + 1
        self.avg_len = (sum(self.len) / self.n) if self.n else 1.0

    def score(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_toks = set(_tokens(query))
        out: list[float] = []
        for i, counter in enumerate(self.tf):
            total = 0.0
            for token in q_toks:
                freq = counter.get(token)
                if not freq:
                    continue
                df = self.df.get(token, 0)
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                denom = freq + k1 * (1 - b + b * self.len[i] / self.avg_len)
                total += idf * freq * (k1 + 1) / denom
            out.append(total)
        return out


# ---------------------------------------------------------------- 条号加成

_RE_Q_CLAUSE = re.compile(r"\b(\d+(?:\.\d+){1,4})\b")
_RE_Q_STD = re.compile(
    r"\b((?:GB|JGJ|CJJ|DB)\s?/?\s?[A-Z]{0,4}\s?\d{3,5}\s?[-—]?\s?\d{0,4})\b",
    re.I,
)


def _clause_bonus(query: str, chunk: Chunk) -> float:
    """用户问了条号/标准号时，精确匹配必须压过语义相似度。"""
    bonus = 0.0
    q_nums = set(_RE_Q_CLAUSE.findall(query))
    if q_nums and chunk.clause_id in q_nums:
        bonus += 1.0
    q_std = {re.sub(r"\s+", "", s).upper() for s in _RE_Q_STD.findall(query)}
    if q_std and chunk.standard:
        if any(s in re.sub(r"\s+", "", chunk.standard).upper() for s in q_std):
            bonus += 0.5
    return bonus


def _doc_matches_where(doc: Mapping[str, object],
                       where: Optional[Mapping[str, object]]) -> bool:
    if not where:
        return True
    return all(doc.get(key) == value for key, value in where.items())


# ---------------------------------------------------------------- 本地后端


class LocalVectorStore:
    """JSON 落盘的极简向量库（无服务依赖）。"""

    def __init__(self, persist_dir: Optional[Path] = None) -> None:
        cfg = get_settings()
        self.path = Path(persist_dir or (cfg.app.specs_dir.parent / "vector_store.json"))
        self.docs: list[dict[str, object]] = []
        self.vecs: list[list[float]] = []
        self.embedding_space = ""
        self._legacy_path: Optional[Path] = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            warning("vector_store_load_failed", error=str(exc))
            return
        if not isinstance(data, dict):
            warning("vector_store_load_failed", error="顶层不是对象")
            return
        meta = data.get("meta")
        if not isinstance(meta, dict) or meta.get("schema_version") != SCHEMA_VERSION:
            # 旧格式（doc_id 含正文前 40 字）不能直接混用：下次落盘前先备份退役。
            self._legacy_path = self.path
            warning("vector_store_legacy_format", path=str(self.path),
                    note="旧格式库不载入，将在下次写入时备份为 .bak 并重建")
            return
        docs = data.get("docs")
        vecs = data.get("vecs")
        if not isinstance(docs, list) or not isinstance(vecs, list) or len(docs) != len(vecs):
            warning("vector_store_load_failed", error="docs/vecs 结构不一致")
            return
        self.docs = [dict(d) for d in docs if isinstance(d, dict)]
        self.vecs = [list(v) for v in vecs if isinstance(v, list)]
        self.embedding_space = str(meta.get("embedding_space") or "")

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._legacy_path is not None and self.path == self._legacy_path and self.path.exists():
            backup = self.path.with_name(self.path.name + ".bak")
            try:
                self.path.replace(backup)
                info("vector_store_backup", path=str(backup))
            except OSError as exc:
                warning("vector_store_backup_failed", error=str(exc))
            self._legacy_path = None
        elif self._legacy_path is not None and self.path != self._legacy_path:
            self._legacy_path = None
        payload = {
            "meta": {
                "schema_version": SCHEMA_VERSION,
                "embedding_space": self.embedding_space,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
            "docs": self.docs,
            "vecs": self.vecs,
        }
        self.path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        existing = {str(d.get("doc_id")): i for i, d in enumerate(self.docs)}
        changed = 0
        for chunk, vec in zip(chunks, vectors):
            row = chunk.to_dict()
            idx = existing.get(chunk.doc_id)
            if idx is not None:
                self.docs[idx] = row
                self.vecs[idx] = list(vec)
            else:
                existing[chunk.doc_id] = len(self.docs)
                self.docs.append(row)
                self.vecs.append(list(vec))
            changed += 1
        self._save()
        return changed

    def delete_doc_ids(self, doc_ids: Sequence[str]) -> int:
        targets = {str(x) for x in doc_ids if str(x)}
        if not targets:
            return 0
        kept_docs: list[dict[str, object]] = []
        kept_vecs: list[list[float]] = []
        for doc, vec in zip(self.docs, self.vecs):
            if str(doc.get("doc_id")) in targets:
                continue
            kept_docs.append(doc)
            kept_vecs.append(vec)
        removed = len(self.docs) - len(kept_docs)
        if removed:
            self.docs, self.vecs = kept_docs, kept_vecs
            self._save()
        return removed

    def search(self, qvec: Sequence[float], top_k: int) -> list[tuple[int, float]]:
        scored = [(i, cosine(qvec, v)) for i, v in enumerate(self.vecs)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def all_docs(self) -> list[dict[str, object]]:
        return [dict(d) for d in self.docs]

    def clear(self) -> None:
        self.docs = []
        self.vecs = []
        self.embedding_space = ""
        self._save()

    @property
    def size(self) -> int:
        return len(self.docs)


# ---------------------------------------------------------------- pgvector 后端


def _pg_errors() -> tuple[type[BaseException], ...]:
    try:
        import psycopg
    except ImportError:
        return ()
    return (psycopg.Error,)


def _to_vec_literal(vec: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vec) + "]"


class PgVectorStore:
    """PostgreSQL + pgvector 后端：固定落在 dc_knowledge schema。

    表职责：
        dc_knowledge.spec_chunks   条文正文 + 向量（(collection, doc_id) 主键）
        dc_knowledge.spec_meta     按 collection 隔离的元数据（embedding_space 等）
        dc_knowledge.spec_manifest 按 collection 保存同步清单（不再写本地 JSON）
    """

    SCHEMA = "dc_knowledge"

    def __init__(self, dsn: str, collection: str, dim: int = 1024) -> None:
        self._docs_cache: list[dict[str, object]] = []
        self._dsn = dsn
        self.collection = collection
        self.dim = int(dim)
        import psycopg
        self._psycopg = psycopg
        self.conn = self._connect()
        with self.conn.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            row = cur.fetchone()
            if not row:
                raise RuntimeError(
                    "PostgreSQL 已连接，但未安装 pgvector 扩展。"
                    "请由 DBA 在库上执行一次：CREATE EXTENSION vector;"
                )
            self.pgvector_version = row[0]
        self._ensure_table()

    def _connect(self) -> object:
        return self._psycopg.connect(self._dsn, autocommit=True, connect_timeout=5)

    def _ensure_conn(self) -> None:
        """连接被数据库重启/网络闪断关闭后，下一次调用自动重连。"""
        if self.conn is None or getattr(self.conn, "closed", False):
            self.conn = self._connect()

    def close(self) -> None:
        if self.conn is not None and not getattr(self.conn, "closed", False):
            self.conn.close()

    def _ensure_table(self) -> None:
        self._ensure_conn()
        dim = self.dim
        with self.conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.SCHEMA}")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS public.schema_migrations (
                    version    text PRIMARY KEY,
                    applied_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.spec_chunks (
                    collection   text NOT NULL,
                    doc_id       text NOT NULL,
                    clause_id    text NOT NULL,
                    title        text NOT NULL DEFAULT '',
                    content      text NOT NULL,
                    content_hash text NOT NULL DEFAULT '',
                    source       text NOT NULL,
                    standard     text NOT NULL DEFAULT '',
                    chapter      text NOT NULL DEFAULT '',
                    page         integer,
                    embedding    vector({dim}) NOT NULL,
                    created_at   timestamptz NOT NULL DEFAULT now(),
                    updated_at   timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (collection, doc_id),
                    UNIQUE (collection, source, clause_id)
                )
                """
            )
            cur.execute(
                f"CREATE INDEX IF NOT EXISTS idx_spec_chunks_coll_source "
                f"ON {self.SCHEMA}.spec_chunks (collection, source)"
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.spec_meta (
                    collection text NOT NULL,
                    key        text NOT NULL,
                    value      text NOT NULL,
                    updated_at timestamptz NOT NULL DEFAULT now(),
                    PRIMARY KEY (collection, key)
                )
                """
            )
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.SCHEMA}.spec_manifest (
                    collection text PRIMARY KEY,
                    payload    jsonb NOT NULL,
                    updated_at timestamptz NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute(
                "INSERT INTO public.schema_migrations (version) VALUES (%s) "
                "ON CONFLICT (version) DO NOTHING",
                ("001_dc_knowledge",),
            )

    # ---------------------------------------------------------------- 元数据/清单

    def load_space(self) -> str:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT value FROM {self.SCHEMA}.spec_meta "
                "WHERE collection=%s AND key='embedding_space'",
                (self.collection,),
            )
            row = cur.fetchone()
        return str(row[0]) if row else ""

    def save_space(self, space: str) -> None:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.SCHEMA}.spec_meta (collection, key, value)
                VALUES (%s, 'embedding_space', %s)
                ON CONFLICT (collection, key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = now()
                """,
                (self.collection, space),
            )

    def load_manifest(self) -> dict[str, object] | None:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT payload FROM {self.SCHEMA}.spec_manifest WHERE collection=%s",
                (self.collection,),
            )
            row = cur.fetchone()
        if not row:
            return None
        raw = row[0]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return None
        return dict(raw) if isinstance(raw, dict) else None

    def save_manifest(self, payload: Mapping[str, object]) -> None:
        self._ensure_conn()
        text = json.dumps(dict(payload), ensure_ascii=False)
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {self.SCHEMA}.spec_manifest (collection, payload)
                VALUES (%s, %s::jsonb)
                ON CONFLICT (collection) DO UPDATE
                SET payload = EXCLUDED.payload, updated_at = now()
                """,
                (self.collection, text),
            )

    def acquire_sync_lock(self) -> bool:
        """会话级 advisory lock：跨进程串行化同一 collection 的 sync。"""
        self._ensure_conn()
        key = "knowledge_sync:" + str(self.collection)
        with self.conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_lock(hashtext(%s)::bigint)", (key,))
        return True

    def release_sync_lock(self) -> None:
        if self.conn is None or getattr(self.conn, "closed", False):
            return
        key = "knowledge_sync:" + str(self.collection)
        with self.conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_unlock(hashtext(%s)::bigint)", (key,))

    def revision(self) -> tuple[object, ...]:
        """给 DataCenter 做报告缓存指纹：条数 + 最近更新时间。"""
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT count(*), max(updated_at) FROM {self.SCHEMA}.spec_chunks "
                "WHERE collection=%s",
                (self.collection,),
            )
            chunks = cur.fetchone() or (0, None)
            cur.execute(
                f"SELECT max(updated_at), max(updated_at) FROM {self.SCHEMA}.spec_manifest "
                "WHERE collection=%s",
                (self.collection,),
            )
            manifest = cur.fetchone() or (None, None)
        return (int(chunks[0] or 0), str(chunks[1] or ""), str(manifest[0] or ""))

    # ---------------------------------------------------------------- 条文写入/查询

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        changed = 0
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                for chunk, vec in zip(chunks, vectors):
                    cur.execute(
                        f"""
                        INSERT INTO {self.SCHEMA}.spec_chunks
                            (collection, doc_id, clause_id, title, content, content_hash,
                             source, standard, chapter, page, embedding)
                        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)
                        ON CONFLICT (collection, doc_id) DO UPDATE SET
                            clause_id = EXCLUDED.clause_id,
                            title = EXCLUDED.title,
                            content = EXCLUDED.content,
                            content_hash = EXCLUDED.content_hash,
                            source = EXCLUDED.source,
                            standard = EXCLUDED.standard,
                            chapter = EXCLUDED.chapter,
                            page = EXCLUDED.page,
                            embedding = EXCLUDED.embedding,
                            updated_at = now()
                        """,
                        (self.collection, chunk.doc_id, chunk.clause_id, chunk.title,
                         chunk.content, chunk.content_hash, chunk.source, chunk.standard,
                         chunk.chapter, chunk.page, _to_vec_literal(vec)),
                    )
                    changed += cur.rowcount
        self._docs_cache = []
        return changed

    def delete_doc_ids(self, doc_ids: Sequence[str]) -> int:
        targets = [str(x) for x in doc_ids if str(x)]
        if not targets:
            return 0
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"DELETE FROM {self.SCHEMA}.spec_chunks "
                "WHERE collection=%s AND doc_id = ANY(%s)",
                (self.collection, targets),
            )
            removed = cur.rowcount
        self._docs_cache = []
        return removed

    def search(self, qvec: Sequence[float], top_k: int) -> list[tuple[int, float]]:
        lit = _to_vec_literal(qvec)
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT doc_id, 1 - (embedding <=> %s::vector) AS sim
                FROM {self.SCHEMA}.spec_chunks
                WHERE collection = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (lit, self.collection, lit, int(top_k)),
            )
            rows = cur.fetchall()
        id2idx: dict[str, int] = {}
        for i, doc in enumerate(self.docs_ref()):
            did = doc.get("doc_id")
            if did is not None:
                id2idx[str(did)] = i
        out: list[tuple[int, float]] = []
        for row in rows:
            idx = id2idx.get(str(row[0]))
            if idx is not None:
                out.append((idx, float(row[1])))
        return out

    def docs_ref(self) -> list[dict[str, object]]:
        if not self._docs_cache:
            self._ensure_conn()
            with self.conn.cursor() as cur:
                cur.execute(
                    f"""SELECT doc_id, clause_id, title, content, content_hash,
                              source, standard, chapter, page
                       FROM {self.SCHEMA}.spec_chunks WHERE collection=%s""",
                    (self.collection,),
                )
                cols = ["doc_id", "clause_id", "title", "content", "content_hash",
                        "source", "standard", "chapter", "page"]
                self._docs_cache = [dict(zip(cols, r)) for r in cur.fetchall()]
        return self._docs_cache

    def all_docs(self) -> list[dict[str, object]]:
        self._docs_cache = []
        return self.docs_ref()

    @property
    def size(self) -> int:
        self._ensure_conn()
        with self.conn.cursor() as cur:
            cur.execute(
                f"SELECT count(*) FROM {self.SCHEMA}.spec_chunks WHERE collection=%s",
                (self.collection,),
            )
            return int(cur.fetchone()[0])

    def clear(self) -> None:
        self._ensure_conn()
        with self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {self.SCHEMA}.spec_chunks WHERE collection=%s",
                    (self.collection,),
                )
                cur.execute(
                    f"DELETE FROM {self.SCHEMA}.spec_meta WHERE collection=%s",
                    (self.collection,),
                )
                cur.execute(
                    f"DELETE FROM {self.SCHEMA}.spec_manifest WHERE collection=%s",
                    (self.collection,),
                )
        self._docs_cache = []


# ---------------------------------------------------------------- 门面


class VectorStore:
    """条文检索门面：混合检索 + 阈值拒答 + 双后端切换。"""

    def __init__(self, backend: str = "auto") -> None:
        cfg = get_settings()
        self.cfg = cfg
        self.embedder = Embeddings()
        self.backend_name = "local"
        self._kw: Optional[KeywordIndex] = None
        self._pg: Optional[PgVectorStore] = None
        self._local: Optional[LocalVectorStore] = None

        if backend in ("auto", "pg"):
            pg_errors = _pg_errors()
            try:
                self._pg = PgVectorStore(
                    cfg.postgres.psycopg_dsn, cfg.postgres.collection,
                    dim=self.embedder.dim,
                )
                self.backend_name = "pg"
            except (ImportError, OSError, RuntimeError, ValueError, KeyError,
                    TypeError) + pg_errors:
                if backend == "pg":
                    raise
                warning("pgvector_unavailable", error="pgvector 不可用，降级本地后端")
        if self._pg is None:
            self._local = LocalVectorStore()
        info("vector_store_ready", backend=self.backend_name,
             size=self.size, embeddings=("api" if self.embedder.real else "hash"))

    @property
    def backend(self) -> str:
        return self.backend_name

    @property
    def size(self) -> int:
        if self._pg is not None:
            return self._pg.size
        if self._local is not None:
            return self._local.size
        return 0

    def _docs(self) -> list[dict[str, object]]:
        if self._pg is not None:
            return self._pg.all_docs()
        if self._local is not None:
            return self._local.all_docs()
        return []

    def all_docs(self) -> list[dict[str, object]]:
        return self._docs()

    def _stored_space(self) -> str:
        if self._pg is not None:
            return self._pg.load_space()
        if self._local is not None:
            return self._local.embedding_space
        return ""

    def probe_embedding(self) -> None:
        """重建前最小预检：确认当前 embedding 配置可用且维度正确，不写库。"""
        vec = self.embedder.embed_query("知识库重建预检")
        if len(vec) != self.embedder.dim:
            raise ValueError(
                f"embedding 维度不符：返回 {len(vec)}，期望 {self.embedder.dim}")

    @property
    def collection(self) -> str:
        return str(self.cfg.postgres.collection)

    def load_manifest(self) -> dict[str, object] | None:
        """PG 后端清单落 dc_knowledge.spec_manifest；本地后端仍走文件（仅测试/迁移）。"""
        if self._pg is not None:
            return self._pg.load_manifest()
        return None

    def save_manifest(self, payload: Mapping[str, object]) -> bool:
        if self._pg is not None:
            self._pg.save_manifest(payload)
            return True
        return False

    def acquire_sync_lock(self) -> bool:
        if self._pg is not None:
            return self._pg.acquire_sync_lock()
        return False

    def release_sync_lock(self) -> None:
        if self._pg is not None:
            self._pg.release_sync_lock()

    def revision(self) -> tuple[object, ...]:
        if self._pg is not None:
            return self._pg.revision()
        if self._local is not None:
            path = getattr(self._local, "path", None)
            if path is not None:
                try:
                    path = Path(path)
                    stat = path.stat()
                    return ("local", stat.st_mtime_ns, stat.st_size)
                except OSError:
                    return ("local", None)
        return ("none",)

    def close(self) -> None:
        if self._pg is not None:
            self._pg.close()

    # ---- 写入
    def ingest(self, chunks: Sequence[Chunk]) -> int:
        """切片增量落库：同主键覆盖更新，不会残留旧正文。"""
        if not chunks:
            return 0
        space = self.embedder.space_id
        stored = self._stored_space()
        if stored and stored != space:
            raise ValueError(
                f"向量空间不一致：库内={stored}，当前={space}；请先同步/重建，禁止混写")
        try:
            vectors = self.embedder.embed([c.embed_text() for c in chunks])
        except EmbeddingError as exc:
            warning("ingest_embedding_failed", error=str(exc))
            raise
        if len(vectors) != len(chunks):
            raise ValueError(f"向量条数不符：切片 {len(chunks)}，向量 {len(vectors)}")
        if self._pg is not None:
            changed = self._pg.upsert(chunks, vectors)
            if not stored:
                self._pg.save_space(space)
        else:
            if self._local is None:
                raise RuntimeError("向量库后端未初始化")
            if not stored:
                self._local.embedding_space = space
            changed = self._local.upsert(chunks, vectors)
        self._kw = None
        info("ingest_done", changed=changed, total=len(chunks), backend=self.backend_name)
        return changed

    def ingest_dir(self, dir_path: Optional[Path] = None) -> int:
        """扫描目录落库；目录为空时灌入内置样例语料，保证 demo 可跑。"""
        target = Path(dir_path or self.cfg.app.specs_dir)
        chunks = load_dir(target)
        if not chunks:
            info("no_spec_pdf_using_samples", dir=str(target))
            chunks = build_sample_corpus()
        return self.ingest(chunks)

    def remove_source(self, source: str, keep_clause_ids: Optional[Sequence[str]] = None) -> int:
        """按 source 删除失效条文；传入保留条号集合时只删已消失的条文。"""
        keep = {str(x) for x in keep_clause_ids} if keep_clause_ids is not None else None
        doc_ids: list[str] = []
        for doc in self._docs():
            if str(doc.get("source") or "") != str(source):
                continue
            if keep is not None and str(doc.get("clause_id") or "") in keep:
                continue
            doc_id = str(doc.get("doc_id") or "")
            if doc_id:
                doc_ids.append(doc_id)
        if not doc_ids:
            return 0
        if self._pg is not None:
            removed = self._pg.delete_doc_ids(doc_ids)
        elif self._local is not None:
            removed = self._local.delete_doc_ids(doc_ids)
        else:
            removed = 0
        self._kw = None
        return removed

    def delete_doc_ids(self, doc_ids: Sequence[str]) -> int:
        if self._pg is not None:
            removed = self._pg.delete_doc_ids(doc_ids)
        elif self._local is not None:
            removed = self._local.delete_doc_ids(doc_ids)
        else:
            removed = 0
        if removed:
            self._kw = None
        return removed

    # ---- 检索
    def _keyword_index(self) -> KeywordIndex:
        if self._kw is None:
            self._kw = KeywordIndex([
                f"{d.get('clause_id', '')} {d.get('title', '')} {d.get('content', '')}"
                for d in self._docs()
            ])
        return self._kw

    def search(self, query: str, top_k: Optional[int] = None,
               where: Optional[Mapping[str, object]] = None) -> list[SpecHit]:
        """混合检索。where 支持 source / standard / chapter 等精确过滤。"""
        k = top_k or self.cfg.retrieval.top_k
        docs = self._docs()
        if not docs:
            return []
        q = (query or "").strip()
        if re.fullmatch(r"\d+(?:\.\d+){1,3}", q):
            for doc in docs:
                if not _doc_matches_where(doc, where):
                    continue
                if str(doc.get("clause_id", "")) == q:
                    return [SpecHit(
                        clause_id=str(doc["clause_id"]),
                        title=str(doc.get("title", "")),
                        content=str(doc["content"]),
                        source=str(doc["source"]),
                        score=1.0,
                        page=doc.get("page"),
                        kind="exact",
                    )]

        qvec = self.embedder.embed([query])[0]
        if self._pg is not None:
            raw = self._pg.search(qvec, max(k * 4, 20))
        elif self._local is not None:
            raw = self._local.search(qvec, max(k * 4, 20))
        else:
            raw = []
        vec_scores = [0.0] * len(docs)
        for idx, sim in raw:
            if 0 <= idx < len(docs):
                vec_scores[idx] = max(sim, 0.0)
        vmax = max(vec_scores) or 1.0
        vec_norm = [score / vmax for score in vec_scores]

        kw_scores = self._keyword_index().score(query)
        kmax = max(kw_scores) or 1.0
        kw_norm = [score / kmax for score in kw_scores]

        w = self.cfg.retrieval
        fused: list[tuple[float, int]] = []
        for i, doc in enumerate(docs):
            if not _doc_matches_where(doc, where):
                continue
            probe = Chunk(
                clause_id=str(doc.get("clause_id", "")), title="", content="",
                source=str(doc.get("source", "")),
                standard=str(doc.get("standard", "")),
            )
            score = (w.vector_weight * vec_norm[i]
                     + w.keyword_weight * kw_norm[i]
                     + _clause_bonus(query, probe))
            fused.append((score, i))
        fused.sort(reverse=True)

        candidate_n = max(k * 4, 20)
        candidates: list[SpecHit] = []
        for score, i in fused[:candidate_n]:
            doc = docs[i]
            candidates.append(SpecHit(
                clause_id=str(doc["clause_id"]),
                title=str(doc.get("title", "")),
                content=str(doc["content"]),
                source=str(doc["source"]),
                score=round(min(score, 1.0), 4),
                page=doc.get("page"),
                kind="hybrid",
            ))
        if not candidates:
            return []

        try:
            ranked = Reranker().rerank(query, [h.content for h in candidates], top_n=k)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            warning("rerank_skipped", error=str(exc), note="退回融合排序")
            ranked = []

        if not ranked:
            return candidates[:k]

        hits: list[SpecHit] = []
        for idx, rel in ranked:
            if idx >= len(candidates):
                continue
            hit = candidates[idx]
            hits.append(SpecHit(
                clause_id=hit.clause_id,
                title=hit.title,
                content=hit.content,
                source=hit.source,
                score=round(min(max(rel, 0.0), 1.0), 4),
                page=hit.page,
                kind="rerank",
            ))
        try:
            rerank_min_score = float(self.cfg.retrieval.rerank_min_score)
        except (TypeError, ValueError):
            rerank_min_score = 0.40
        if hits:
            top = max(float(hit.score) for hit in hits)
            if top < rerank_min_score:
                warning("retrieval_weak", top_score=round(top, 4),
                        threshold=rerank_min_score, query=query,
                        note="相关度过低，建议生成层拒答")
        return hits[:k]

    def search_with_threshold(self, query: str, top_k: Optional[int] = None,
                              where: Optional[Mapping[str, object]] = None) -> list[SpecHit]:
        """带拒答阈值的检索：库里没有就返回 []，让上层去说「查不到」。"""
        hits = self.search(query, top_k, where=where)
        if not hits or hits[0].score < self.cfg.retrieval.rerank_min_score:
            return []
        return [h for h in hits if h.score >= self.cfg.retrieval.rerank_min_score]

    def clear(self) -> None:
        if self._pg is not None:
            self._pg.clear()
        elif self._local is not None:
            self._local.clear()
        self._kw = None


# ---------------------------------------------------------------- CLI：建库


def main() -> None:
    """python -m infra.data_center.vector_store [规范目录]"""
    import sys
    store = VectorStore(backend="pg")
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    with timed("ingest"):
        added = store.ingest_dir(target)
    print(f"[建库完成] 写入 {added} 条，库内共 {store.size} 条，后端={store.backend_name}")
    for q in ["居住区绿地率最低要求", "2.2.3", "乔木覆土厚度", "无障碍坡道坡度"]:
        hits = store.search(q, top_k=3)
        print(f"\nQ: {q}")
        for h in hits:
            print(f"  {h.score:.3f}  {h.clause_id} {h.title}  ← {h.source}")


if __name__ == "__main__":
    main()
