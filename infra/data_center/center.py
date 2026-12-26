"""数据中台中心：四库一体封装 + 能力报告。

DataCenter 只负责组合四个可拆拔的库（知识/业务/技能/会话），
对执行核暴露稳定端口，并提供调用前能力报告与体检入口。

命令行：
    python -m infra.data_center.center report
    python -m infra.data_center.center sync
    python -m infra.data_center.center rebuild  # 清空旧向量空间后全量重建（需 --yes）
    python -m infra.data_center.center check
    python -m infra.data_center.center migrate   # 本地旧数据一次性导入 PG
    python -m infra.data_center.center cleanup   # 生命周期清理
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from common.config import get_settings
from common.logger import warning
from common.types import CapabilityReport, LibraryCapability, norm_clause
from infra.ports.data_port import (BusinessPort, DataCenterPort,
                                   KnowledgePort, SessionPort, SkillPort)

from .spec_loader import load_file

def _pg_errors() -> tuple[type[BaseException], ...]:
    try:
        from psycopg import Error
    except ImportError:
        return ()
    return (Error,)


#: 数据中台读库/写库/读文件可能抛出的具体异常（不含宽泛 Exception）
_DB_ERRORS = (OSError, RuntimeError, ValueError, TypeError, KeyError,
              AttributeError) + _pg_errors()

MANIFEST_SCHEMA = 1
SUPPORTED_SUFFIXES = (".pdf", ".txt", ".md")
EMBEDDING_HEALTH_TTL_SECONDS = 60.0
PROBE_TOP_K = 3
PROBE_QUERY_CHARS = 40
MIN_PROBE_CONTENT = 12
_SYNC_LOCK = threading.Lock()
_FIELD_NAMES = ("clause_id", "title", "content", "source", "score", "page", "kind")


class _SyncLockFailed(RuntimeError):
    """知识库写操作共用互斥锁获取失败（只由 _sync_guard 抛出）。"""


@contextmanager
def _sync_guard(store: object) -> Iterator[None]:
    """sync / rebuild 共用互斥区：进程内锁 + 存储层跨进程 advisory lock。"""
    with _SYNC_LOCK:
        locker = getattr(store, "acquire_sync_lock", None)
        locked = False
        try:
            if callable(locker):
                locked = bool(locker())
        except _DB_ERRORS as exc:
            warning("knowledge_sync_lock_failed", error=str(exc))
            raise _SyncLockFailed("同步锁获取失败，未开始写入") from exc
        try:
            yield
        finally:
            if locked:
                unlocker = getattr(store, "release_sync_lock", None)
                if callable(unlocker):
                    try:
                        unlocker()
                    except _DB_ERRORS as exc:
                        warning("knowledge_sync_unlock_failed", error=str(exc))


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _spec_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files: list[Path] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(path)
    return files


def _probe_query(row: Mapping[str, object]) -> str:
    """取真实条文首句作为自然语言检索探针，不再写死样例条号。"""
    content = str(row.get("content") or "").strip()
    for sep in ("。", "；", ";", "：", ":"):
        index = content.find(sep)
        if index > 0:
            content = content[:index]
            break
    return content.strip()[:PROBE_QUERY_CHARS]


class KnowledgeLibrary:
    """知识库实现（KnowledgePort）：包装 VectorStore + 同步清单 + 能力报告。"""

    name = "knowledge"

    def __init__(self, store: object, specs_dir: object = None,
                 manifest_path: object = None) -> None:
        self._store = store
        cfg = get_settings()
        if specs_dir is None:
            self._specs_dir = Path(cfg.app.specs_dir)
        elif isinstance(specs_dir, Path):
            self._specs_dir = specs_dir
        else:
            self._specs_dir = Path(str(specs_dir))
        self._manifest_path: Path | None = None
        self._embedding_health_cache: dict[str, object] | None = None
        self._embedding_health_checked_at = 0.0
        if str(getattr(store, "backend_name", "")) == "pg":
            # PG 后端的清单存 dc_knowledge.spec_manifest，不落本地文件
            self._manifest_path = None
        elif manifest_path is None:
            self._manifest_path = self._specs_dir.parent / "knowledge_manifest.json"
        elif isinstance(manifest_path, Path):
            self._manifest_path = manifest_path
        else:
            self._manifest_path = Path(str(manifest_path))

    # ---------------------------------------------------------------- 基础属性

    @property
    def size(self) -> int:
        try:
            return int(getattr(self._store, "size", 0) or 0)
        except _DB_ERRORS:
            return 0

    @property
    def backend(self) -> str:
        return str(getattr(self._store, "backend_name", None)
                   or getattr(self._store, "backend", "local"))

    @property
    def specs_dir(self) -> Path:
        return self._specs_dir

    def embedding_health(self) -> dict[str, object]:
        """真实 embedding 的最小探针；结果缓存 60 秒，hash 离线模式跳过。"""
        now = time.monotonic()
        cached = self._embedding_health_cache
        if cached is not None and now - self._embedding_health_checked_at < EMBEDDING_HEALTH_TTL_SECONDS:
            return dict(cached)
        embedder = getattr(self._store, "embedder", None)
        if embedder is None or not bool(getattr(embedder, "real", False)):
            result: dict[str, object] = {
                "status": "skipped",
                "detail": "当前为离线 hash 向量，未执行真实 embedding 探针",
            }
        else:
            probe = getattr(self._store, "probe_embedding", None)
            if not callable(probe):
                result = {"status": "error", "detail": "当前知识库不支持 embedding 探针"}
            else:
                try:
                    probe()
                except _DB_ERRORS as exc:
                    warning("embedding_probe_failed", error=str(exc))
                    result = {"status": "error", "detail": f"embedding 探针失败：{exc}"}
                else:
                    result = {"status": "ok", "detail": "embedding 可用"}
        result["checked_at"] = _now_iso()
        self._embedding_health_cache = result
        self._embedding_health_checked_at = now
        return dict(result)

    @property
    def manifest_path(self) -> Path | None:
        return self._manifest_path

    @property
    def manifest_source(self) -> str:
        if self._manifest_path is None:
            return "postgres:dc_knowledge.spec_manifest"
        return self._manifest_path.name

    def revision(self) -> tuple[object, ...]:
        """给 DataCenter 做能力报告缓存：条数/存储更新时间/清单指纹。"""
        store_rev: tuple[object, ...] = ()
        getter = getattr(self._store, "revision", None)
        if callable(getter):
            try:
                store_rev = tuple(getter())
            except _DB_ERRORS:
                store_rev = ("revision_error",)
        manifest_rev: object = None
        if self._manifest_path is not None:
            try:
                stat = self._manifest_path.stat()
                manifest_rev = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                manifest_rev = None
        return (self.backend, self.size, store_rev, manifest_rev)

    def _embedding_space(self) -> str:
        embedder = getattr(self._store, "embedder", None)
        space = getattr(embedder, "space_id", "")
        return str(space or "")

    def _stored_space(self) -> str:
        getter = getattr(self._store, "_stored_space", None)
        if callable(getter):
            try:
                return str(getter() or "")
            except _DB_ERRORS:
                return ""
        embedder = getattr(self._store, "embedder", None)
        return str(getattr(embedder, "space_id", "") or "")

    # ---------------------------------------------------------------- 检索/就绪

    @staticmethod
    def _row(hit: object) -> dict[str, object]:
        if isinstance(hit, dict):
            return dict(hit)
        return {name: getattr(hit, name, "") for name in _FIELD_NAMES}

    async def search(self, query: str, top_k: int = 5, *,
                     source: str | None = None,
                     strict: bool = False) -> list[dict[str, object]]:
        where = {"source": source} if source else None
        try:
            if strict and hasattr(self._store, "search_with_threshold"):
                hits = self._store.search_with_threshold(query, top_k, where=where)
            else:
                hits = self._store.search(query, top_k, where=where)
        except _DB_ERRORS as exc:
            warning("knowledge_search_failed", error=str(exc))
            return []
        return [self._row(hit) for hit in (hits or [])]

    async def ensure_ready(self) -> None:
        if self.size > 0:
            return
        try:
            self._store.ingest_dir(self._specs_dir)
        except _DB_ERRORS as exc:
            warning("knowledge_ensure_failed", error=str(exc))

    # ---------------------------------------------------------------- 同步

    def _load_manifest(self) -> tuple[dict[str, object], str]:
        raw: object
        if self._manifest_path is None:
            getter = getattr(self._store, "load_manifest", None)
            if not callable(getter):
                return {}, "error:当前后端不支持清单读取"
            try:
                raw = getter()
            except _DB_ERRORS as exc:
                return {}, f"error:{exc}"
            if raw is None:
                return {}, "missing"
        else:
            if not self._manifest_path.exists():
                return {}, "missing"
            try:
                raw = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
                return {}, f"error:{exc}"
        if not isinstance(raw, dict) or raw.get("schema") != MANIFEST_SCHEMA:
            return {}, "error:清单格式或版本不正确"
        files = raw.get("files")
        if not isinstance(files, dict):
            return {}, "error:清单 files 字段不正确"
        return raw, "ok"

    def _manifest_fingerprint(self) -> tuple[dict[str, object], str]:
        raw, status = self._load_manifest()
        if status != "ok":
            return {}, status
        if raw.get("embedding_space") != self._embedding_space():
            return raw, "space_mismatch"
        recorded = raw.get("files")
        if not isinstance(recorded, dict):
            return raw, "error:清单 files 字段不正确"
        actual_paths = _spec_files(self._specs_dir)
        actual_names = {path.name for path in actual_paths}
        recorded_names = set(str(name) for name in recorded)
        if self._manifest_path is None and not actual_paths:
            # 生产部署可不带 PDF 源文件：以库内清单为准，不因缺少导入源误报 stale
            return raw, "ok"
        if actual_names != recorded_names:
            return raw, "stale"
        for path in actual_paths:
            entry = recorded.get(path.name)
            if not isinstance(entry, dict):
                return raw, "stale"
            try:
                stat = path.stat()
            except OSError as exc:
                return raw, f"error:{exc}"
            if (int(entry.get("size", -1)) != stat.st_size
                    or int(entry.get("mtime_ns", -1)) != stat.st_mtime_ns):
                return raw, "stale"
        return raw, "ok"

    def sync(self, dir_path: object = None) -> dict[str, object]:
        """增量同步入口：进程内互斥 + PG advisory lock 跨进程互斥。

        同一 collection 重复/并发 sync 不会写重：doc_id 主键覆盖、清单按指纹去重。
        """
        target = self._specs_dir if dir_path is None else Path(str(dir_path))
        summary: dict[str, object] = {
            "dir": str(target), "files": 0, "changed": 0,
            "written": 0, "removed": 0, "errors": 0,
        }
        try:
            with _sync_guard(self._store):
                return self._sync_locked(target, summary)
        except _SyncLockFailed as exc:
            warning("knowledge_sync_lock_failed", error=str(exc))
            summary["errors"] = 1
            summary["message"] = str(exc)
            return summary
        except _DB_ERRORS as exc:
            warning("knowledge_sync_failed", error=str(exc))
            summary["errors"] = 1
            summary["message"] = f"同步失败：{exc}"
            return summary

    def rebuild(self, dir_path: object = None, *,
                confirm: bool = False,
                allow_hash: bool = False) -> dict[str, object]:
        """清空当前 collection 后全量重建知识库。

        清空与写入都由知识库/存储层自己负责；与 sync 共用同一把进程内锁和
        PG advisory lock。默认只输出计划，confirm=True 才真正清空并重建；
        离线 hash 向量需显式 allow_hash=True，防止覆盖真实向量库。
        """
        target = self._specs_dir if dir_path is None else Path(str(dir_path))
        target_space = self._embedding_space()
        summary: dict[str, object] = {
            "dir": str(target),
            "target_space": target_space,
            "stored_space": self._stored_space(),
            "previous_docs": self.size,
            "files": 0, "cleared": False,
            "changed": 0, "written": 0, "removed": 0, "errors": 0,
        }
        if not target.exists():
            summary["errors"] = 1
            summary["message"] = f"规范目录不存在：{target}"
            return summary
        files = _spec_files(target)
        summary["files"] = len(files)
        if not files:
            summary["errors"] = 1
            summary["message"] = "规范目录没有可重建的文件"
            return summary
        if not target_space:
            summary["errors"] = 1
            summary["message"] = "无法确定当前 embedding 向量空间"
            return summary
        if not confirm:
            summary["message"] = (
                "未执行：将清空当前知识库 collection 后全量重建，"
                "确认后加 --yes 重新运行")
            return summary
        if target_space.startswith("hash:") and not allow_hash:
            summary["errors"] = 1
            summary["message"] = (
                "当前为离线 hash 向量，拒绝重建；请先配置真实 embedding key"
                "（仅离线测试可加 allow_hash/--allow-hash）")
            return summary
        try:
            with _sync_guard(self._store):
                # 拿到锁后重新读实际状态，避免预览后、清空前被并发 sync 改写
                summary["stored_space"] = self._stored_space()
                summary["previous_docs"] = self.size
                self._store.probe_embedding()
                self._store.clear()
                summary["cleared"] = True
                sync_summary = self._sync_locked(target, {
                    "dir": str(target), "files": 0, "changed": 0,
                    "written": 0, "removed": 0, "errors": 0,
                }, full=True)
                for key in ("files", "changed", "written", "removed",
                            "errors", "message"):
                    if key in sync_summary:
                        summary[key] = sync_summary[key]
                summary["after_docs"] = self._store.size
                summary["after_space"] = self._stored_space()
                return summary
        except _SyncLockFailed as exc:
            warning("knowledge_rebuild_lock_failed", error=str(exc))
            summary["errors"] = 1
            summary["message"] = str(exc)
            return summary
        except _DB_ERRORS as exc:
            warning("knowledge_rebuild_failed", error=str(exc))
            summary["errors"] = 1
            summary["message"] = f"重建失败：{exc}"
            return summary

    def _sync_locked(self, target: Path, summary: dict[str, object],
                     *, full: bool = False) -> dict[str, object]:
        """持锁后的同步主体：默认增量；full=True 时忽略旧清单全量写入。"""
        if not target.exists():
            summary["errors"] = 1
            summary["message"] = "规范目录不存在"
            return summary
        space = self._embedding_space()
        stored_space = self._stored_space()
        if stored_space and space and stored_space != space:
            raise ValueError(
                f"向量空间不一致：库内={stored_space}，当前={space}；请先重建知识库")
        manifest_files: dict[str, object] = {}
        if not full:
            raw_manifest, status = self._load_manifest()
            if status == "ok" and raw_manifest.get("embedding_space") == space:
                old_files = raw_manifest.get("files")
                if isinstance(old_files, dict):
                    manifest_files = dict(old_files)
            elif status.startswith("error"):
                warning("knowledge_manifest_reset", reason=status)

        paths = _spec_files(target)
        summary["files"] = len(paths)
        current_names = {path.name for path in paths}
        for path in paths:
            try:
                stat = path.stat()
                fingerprint = {
                    "sha256": _file_sha256(path),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            except OSError as exc:
                warning("knowledge_file_stat_failed", path=str(path), error=str(exc))
                summary["errors"] = int(summary["errors"]) + 1
                continue
            old = manifest_files.get(path.name)
            if (isinstance(old, dict)
                    and old.get("sha256") == fingerprint["sha256"]
                    and old.get("size") == fingerprint["size"]):
                continue
            try:
                chunks = load_file(path)
                written = self._store.ingest(chunks) if chunks else 0
                removed = self._store.remove_source(
                    path.name, [chunk.clause_id for chunk in chunks])
            except _DB_ERRORS + (ImportError,) as exc:
                warning("knowledge_sync_file_failed", path=str(path), error=str(exc))
                summary["errors"] = int(summary["errors"]) + 1
                continue
            manifest_files[path.name] = {
                **fingerprint,
                "clauses": len(chunks),
                "synced_at": _now_iso(),
            }
            summary["changed"] = int(summary["changed"]) + 1
            summary["written"] = int(summary["written"]) + int(written)
            summary["removed"] = int(summary["removed"]) + int(removed)

        # 目录里已不存在的来源统一下架（无论清单是否缺失/损坏/空间不一致）
        try:
            docs = self._store.all_docs()
        except _DB_ERRORS:
            docs = []
        known_sources = {str(doc.get("source") or "") for doc in docs}
        for name in sorted(known_sources - current_names):
            if not name:
                continue
            try:
                removed = self._store.remove_source(name)
            except _DB_ERRORS as exc:
                warning("knowledge_sync_remove_failed", source=name, error=str(exc))
                summary["errors"] = int(summary["errors"]) + 1
                continue
            manifest_files.pop(name, None)
            summary["removed"] = int(summary["removed"]) + int(removed)

        payload = {
            "schema": MANIFEST_SCHEMA,
            "embedding_space": space,
            "updated_at": _now_iso(),
            "files": manifest_files,
        }
        try:
            saver = getattr(self._store, "save_manifest", None)
            if self._manifest_path is None and callable(saver):
                if not saver(payload):
                    raise OSError("当前后端未接受清单写入")
            else:
                if self._manifest_path is None:
                    raise OSError("清单保存目标未初始化")
                self._manifest_path.parent.mkdir(parents=True, exist_ok=True)
                self._manifest_path.write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except _DB_ERRORS as exc:
            warning("knowledge_manifest_write_failed", error=str(exc))
            summary["errors"] = int(summary["errors"]) + 1
        return summary

    # ---------------------------------------------------------------- 校验/能力

    def has_clause(self, clause_id: str) -> bool:
        target = norm_clause(clause_id)
        if not target:
            return False
        try:
            docs = self._store.all_docs()
        except _DB_ERRORS:
            return False
        for doc in docs:
            if norm_clause(str(doc.get("clause_id") or "")) == target:
                return True
        return False

    def validate(self) -> list[str]:
        issues: list[str] = []
        try:
            docs = self._store.all_docs()
        except _DB_ERRORS as exc:
            return [f"知识库读取失败：{exc}"]
        if not docs and self.size > 0:
            issues.append("知识库条数与可读记录不一致")
        seen: set[tuple[str, str]] = set()
        for doc in docs:
            cid = str(doc.get("clause_id") or "").strip()
            source = str(doc.get("source") or "").strip()
            content = str(doc.get("content") or "").strip()
            if not cid or not source or not content:
                issues.append("存在缺少 clause_id/source/content 的条文记录")
                continue
            key = (source, cid)
            if key in seen:
                issues.append(f"来源 {source} 条号 {cid} 重复")
            seen.add(key)
        space = self._embedding_space()
        stored_space = self._stored_space()
        if space and stored_space and space != stored_space:
            issues.append(f"向量空间不一致：库内={stored_space}，当前={space}")
        raw, status = self._manifest_fingerprint()
        if status == "space_mismatch":
            issues.append("同步清单记录的向量空间与当前不一致")
        if status.startswith("error"):
            issues.append(f"同步清单损坏：{status.split(':', 1)[-1]}")
        return issues

    def _manifest_status(self) -> tuple[str, dict[str, object]]:
        raw, status = self._manifest_fingerprint()
        return status, raw

    def capability(self) -> LibraryCapability:
        issues = list(self.validate())
        status, manifest = self._manifest_status()
        size = self.size
        space = self._embedding_space()
        stored_space = self._stored_space()
        cfg = get_settings().retrieval
        hash_mode = bool(space.startswith("hash:"))
        if size == 0:
            if status.startswith("error"):
                stage = "error"
            else:
                stage = "empty"
        elif any(item.startswith("同步清单损坏") or "读取失败" in item for item in issues):
            stage = "error"
        elif status in ("stale", "missing", "space_mismatch") and not (
                status == "space_mismatch" and space and stored_space and space != stored_space):
            stage = "stale"
        elif issues or hash_mode:
            stage = "degraded"
        elif status.startswith("error"):
            stage = "error"
        else:
            stage = "ready"

        source_names: set[str] = set()
        try:
            for doc in self._store.all_docs():
                source = str(doc.get("source") or "")
                if source:
                    source_names.add(source)
        except _DB_ERRORS:
            pass

        structural_ok = not any("缺少" in item or "重复" in item for item in issues)
        caps: list[str] = []
        if size > 0:
            if structural_ok:
                caps.append("knowledge.exact_clause")
                caps.append("knowledge.natural_search")
            caps.append("knowledge.source_filter")
            if float(cfg.rerank_min_score) > 0:
                caps.append("knowledge.strict_reject")
        if status == "ok":
            caps.append("knowledge.sync_incremental")
        guard_ok = (not stored_space or not space or stored_space == space) and (
            status != "space_mismatch")
        if space and guard_ok:
            caps.append("knowledge.embedding_space_guard")

        guarantees: list[str] = []
        if size > 0 and structural_ok:
            guarantees = [
                "检索返回的每条条文都带 clause_id 与 source",
                "source 过滤只返回指定来源条文",
                "strict=True 时低于阈值返回空列表",
            ]
            if not hash_mode:
                guarantees.append("使用当前嵌入空间向量，召回质量依赖真实嵌入模型")
        if status == "ok":
            guarantees.append("增量同步只重切变更文件，同条号更新覆盖旧条、消失条下架")
        limitations: list[str] = []
        if hash_mode:
            limitations.append("离线 hash 向量，仅保证流程可用，不保证召回质量")
        if status == "missing":
            limitations.append("同步清单缺失，无法确认知识库与 data/specs 的时效一致性")
        elif status == "stale":
            limitations.append("data/specs 文件指纹与同步清单不一致，请执行知识库同步")
        elif status == "space_mismatch":
            limitations.append("同步清单向量空间与当前不一致，需重建知识库")
        if size == 0:
            limitations.append("知识库为空，无法检索条文")
        structural_issues = [item for item in issues
                             if "缺少" in item or "重复" in item]
        if structural_issues:
            limitations.append("知识库存在条文结构校验问题，检索能力保证已暂停输出")
        other_issues = [item for item in issues if item not in structural_issues]
        if other_issues:
            limitations.append("知识库存在同步或向量空间校验问题，请查看 issues")
        rerank_cfg = get_settings().rerank
        rerank_url = str(getattr(rerank_cfg, "base_url", "") or "")
        rerank_configured = bool(
            getattr(rerank_cfg, "enabled", False)
            and rerank_url and not rerank_url.startswith("/")
        )
        if not rerank_configured:
            limitations.append("未启用精排，使用融合排序")
        counts = {"documents": size, "sources": len(source_names)}
        facts: dict[str, object] = {
            "embedding_space": space,
            "stored_space": stored_space,
            "manifest_source": self.manifest_source,
            "manifest_status": status,
            "manifest_files": len(manifest.get("files") or {})
            if isinstance(manifest.get("files"), dict) else 0,
            "top_k": cfg.top_k,
            "rerank_min_score": cfg.rerank_min_score,
            "rerank_enabled": getattr(rerank_cfg, "enabled", False),
            "rerank_configured": rerank_configured,
            "specs_dir": str(self._specs_dir.name),
        }
        return LibraryCapability(
            name=self.name, stage=stage, backend=self.backend, counts=counts,
            facts=facts, capabilities=tuple(caps), guarantees=tuple(guarantees),
            limitations=tuple(limitations), issues=tuple(issues),
        )

    def run_probes(self) -> list[str]:
        """慢体检：用真实库内条文验证检索能力，不依赖样例条号或固定关键词。"""
        failures: list[str] = []
        if self.size == 0:
            return ["知识库为空，检索探针无法执行"]
        try:
            target: Mapping[str, object] | None = None
            for doc in self._store.all_docs():
                cid = norm_clause(str(doc.get("clause_id") or ""))
                content = str(doc.get("content") or "").strip()
                if cid and cid != "PRE" and len(content) >= MIN_PROBE_CONTENT:
                    target = doc
                    break
            if target is None:
                return ["知识库缺少可检索的正文条文，检索探针无法执行"]
            clause_id = norm_clause(str(target.get("clause_id") or ""))
            query = _probe_query(target)
            exact = self._store.search(clause_id, top_k=1)
            if not exact or norm_clause(str(self._row(exact[0]).get("clause_id"))) != clause_id:
                failures.append(f"knowledge.exact_clause 探针失败：{clause_id} 未排首位")
            natural = self._store.search(query, top_k=PROBE_TOP_K)
            ids = {norm_clause(str(self._row(hit).get("clause_id"))) for hit in natural}
            if clause_id not in ids:
                failures.append(f"knowledge.natural_search 探针失败：自然语句未召回 {clause_id}")
            filtered = self._store.search(
                query, top_k=PROBE_TOP_K, where={"source": "__not_exists__"})
            if filtered:
                failures.append("knowledge.source_filter 探针失败：不存在的来源仍返回结果")
            cfg = get_settings().retrieval
            old_threshold = float(cfg.rerank_min_score)
            try:
                cfg.rerank_min_score = 1.01
                rejected = self._store.search_with_threshold(
                    "zzzzqqqqxxxx", top_k=PROBE_TOP_K)
            finally:
                cfg.rerank_min_score = old_threshold
            if rejected:
                failures.append("knowledge.strict_reject 探针失败：高于阈值的分数未被拒答")
        except _DB_ERRORS as exc:
            failures.append(f"知识库检索探针异常：{exc}")
        return failures


class DataCenter:
    """数据中台总入口：四库 + 能力报告。"""

    name = "data_center"

    def __init__(self, knowledge: KnowledgePort, business: BusinessPort,
                 skills: SkillPort, sessions: SessionPort) -> None:
        self.knowledge = knowledge
        self.business = business
        self.skills = skills
        self.sessions = sessions
        self._report_cache_key: tuple[object, ...] = ()
        self._report_cache: CapabilityReport | None = None

    def _state_key(self) -> tuple[object, ...]:
        """只通过端口方法取各库版本指纹，不读任何 store 私有属性。"""
        parts: list[object] = []
        for name, library in (("knowledge", self.knowledge),
                              ("business", self.business),
                              ("skills", self.skills),
                              ("sessions", self.sessions)):
            getter = getattr(library, "revision", None)
            if callable(getter):
                try:
                    parts.append((name, tuple(getter())))
                    continue
                except _DB_ERRORS:
                    parts.append((name, "revision_error"))
                    continue
            parts.append((name, type(library).__name__))
        return tuple(parts)

    def close(self) -> None:
        """关闭各 store 持有的连接（进程退出/测试 teardown 调用）。"""
        for library in (self.knowledge, self.business, self.skills, self.sessions):
            closer = getattr(library, "close", None)
            if callable(closer):
                try:
                    closer()
                except _DB_ERRORS:
                    pass

    @staticmethod
    def _overall_stage(stages: list[str], cross_errors: list[str]) -> str:
        if "error" in stages:
            return "error"
        if "stale" in stages:
            return "stale"
        if "degraded" in stages or cross_errors:
            return "degraded"
        if "syncing" in stages:
            return "syncing"
        empty_count = stages.count("empty")
        if empty_count:
            if empty_count == len(stages):
                return "empty"
            return "degraded"
        if all(stage == "ready" for stage in stages):
            return "ready"
        return "degraded"

    def capability_report(self) -> CapabilityReport:
        state_key = self._state_key()
        if self._report_cache is not None and self._report_cache_key == state_key:
            return self._report_cache
        reports: list[LibraryCapability] = []
        issues: list[str] = []
        capabilities: list[str] = []
        cross_errors: list[str] = []
        for library in (self.knowledge, self.business, self.skills, self.sessions):
            report = library.capability()
            reports.append(report)
            for issue in report.issues:
                issues.append(f"{report.name}: {issue}")
            for code in report.capabilities:
                if code not in capabilities:
                    capabilities.append(code)
        try:
            limits = self.business.limits()
        except _DB_ERRORS as exc:
            cross_errors.append(f"business: 读取限值失败：{exc}")
            limits = {}
        if self.knowledge.size > 0:
            for key, limit in limits.items():
                clause = norm_clause(limit.clause_id)
                if clause and not self.knowledge.has_clause(clause):
                    cross_errors.append(
                        f"business: 限值 {key} 的条号 {clause} 在知识库中未找到")
        all_issues = issues + cross_errors
        stages = [report.stage for report in reports]
        overall = self._overall_stage(stages, cross_errors)
        if "center.capability_report" not in capabilities:
            capabilities.append("center.capability_report")
        report = CapabilityReport(
            generated_at=_now_iso(), overall_stage=overall,
            libraries=tuple(reports), capabilities=tuple(capabilities),
            issues=tuple(all_issues),
        )
        self._report_cache = report
        self._report_cache_key = state_key
        return report

    def supports(self, code: str) -> bool:
        return str(code) in self.capability_report().capabilities

    def issues(self) -> list[str]:
        return list(self.capability_report().issues)

    def embedding_health(self) -> dict[str, object]:
        """转发知识库的 embedding 健康探针，接口固定返回 status/detail。"""
        getter = getattr(self.knowledge, "embedding_health", None)
        if not callable(getter):
            return {"status": "skipped", "detail": "当前知识库未提供 embedding 健康探针"}
        try:
            result = getter()
        except _DB_ERRORS as exc:
            return {"status": "error", "detail": f"embedding 健康探针异常：{exc}"}
        if not isinstance(result, Mapping):
            return {"status": "error", "detail": "embedding 健康探针返回格式不正确"}
        return {
            "status": str(result.get("status", "unknown")),
            "detail": str(result.get("detail", "")),
        }

    def data_health(self) -> list[str]:
        """慢体检：能力报告问题 + 知识库离线检索探针 + embedding 探针。"""
        report = self.capability_report()
        problems = list(report.issues)
        try:
            probes = self.knowledge.run_probes()
        except _DB_ERRORS as exc:
            probes = [f"知识库探针异常：{exc}"]
        problems.extend(probes)
        embedding = self.embedding_health()
        if embedding.get("status") == "error":
            problems.append("knowledge: " + str(embedding.get("detail", "embedding 不可用")))
        return problems


# ---------------------------------------------------------------- CLI


def _format_report(report: CapabilityReport) -> str:
    lines = [
        f"overall_stage: {report.overall_stage}",
        f"generated_at: {report.generated_at}",
        f"capabilities: {', '.join(report.capabilities) or '-'}",
    ]
    if report.issues:
        lines.append("issues:")
        lines.extend(f"  - {issue}" for issue in report.issues)
    for library in report.libraries:
        lines.append(f"\n{library.name}: stage={library.stage} backend={library.backend}")
        counts = ", ".join(f"{key}={value}" for key, value in library.counts.items())
        lines.append(f"  counts: {counts}")
        if library.facts:
            facts = ", ".join(f"{key}={value}" for key, value in library.facts.items())
            lines.append(f"  facts: {facts}")
        lines.append(f"  capabilities: {', '.join(library.capabilities) or '-'}")
        if library.guarantees:
            lines.append("  guarantees:")
            lines.extend(f"    - {item}" for item in library.guarantees)
        if library.limitations:
            lines.append("  limitations:")
            lines.extend(f"    - {item}" for item in library.limitations)
        if library.issues:
            lines.append("  issues:")
            lines.extend(f"    - {item}" for item in library.issues)
    return "\n".join(lines)


def _build_default_center() -> DataCenter:
    from infra.facade import build_center
    return build_center()


def _migrate_local(center: DataCenter) -> dict[str, object]:
    """一次性迁移：旧 business.json / skills.json / data/sessions/*.json → PG。

    知识库向量与清单需由规范源文件重建，迁移后单独执行 center sync；
    本命令不自动读取 PDF，避免启动/迁移阶段隐式解析大文件。
    """
    summary: dict[str, object] = {"business": 0, "skills": 0, "sessions": 0,
                                  "errors": []}
    errors = summary["errors"]
    if not isinstance(errors, list):
        errors = []
        summary["errors"] = errors
    business = getattr(center, "business", None)
    seeder = getattr(business, "seed_from_json", None)
    if callable(seeder):
        try:
            summary["business"] = int(seeder())
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) + _pg_errors() as exc:
            errors.append(f"business: {exc}")
    skills = getattr(center, "skills", None)
    seeder = getattr(skills, "seed_from_json", None)
    if callable(seeder):
        try:
            summary["skills"] = int(seeder())
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) + _pg_errors() as exc:
            errors.append(f"skills: {exc}")
    sessions = getattr(center, "sessions", None)
    importer = getattr(sessions, "import_state", None)
    if callable(importer):
        base = Path(get_settings().app.specs_dir).parent
        session_dir = base / "sessions"
        imported = 0
        if session_dir.exists():
            for path in sorted(session_dir.glob("*.json")):
                if path.name.startswith("."):
                    continue
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, Mapping):
                        imported += int(importer(path.stem, raw))
                except (OSError, json.JSONDecodeError, UnicodeDecodeError,
                        ValueError, TypeError, KeyError) + _pg_errors() as exc:
                    errors.append(f"session {path.name}: {exc}")
        legacy = base / "sessions.json"
        if legacy.exists():
            try:
                raw = json.loads(legacy.read_text(encoding="utf-8"))
                if isinstance(raw, Mapping):
                    for sid, state in raw.items():
                        if isinstance(state, Mapping):
                            imported += int(importer(str(sid), state))
            except (OSError, json.JSONDecodeError, UnicodeDecodeError,
                    ValueError, TypeError, KeyError) + _pg_errors() as exc:
                errors.append(f"session legacy: {exc}")
        summary["sessions"] = imported
    else:
        errors.append("sessions: 当前会话库不支持 import_state")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="数据中台命令行：能力报告 / 增量同步 / 重建 / 体检 / 迁移 / 清理")
    parser.add_argument("command",
                        choices=("report", "sync", "rebuild", "check",
                                 "migrate", "cleanup"))
    parser.add_argument("--dir", default=None, help="覆盖规范目录（默认 data/specs）")
    parser.add_argument("--yes", action="store_true",
                        help="rebuild 确认真正清空当前知识库并全量重建")
    parser.add_argument("--allow-hash", action="store_true",
                        help="rebuild 允许离线 hash 向量（仅离线测试，生产不要用）")
    parser.add_argument("--retention-days", type=int, default=None,
                        help="cleanup 覆盖原话保留天数")
    args = parser.parse_args(argv)
    try:
        center = _build_default_center()
    except _DB_ERRORS as exc:
        print(f"数据中台初始化失败：{exc}", file=sys.stderr)
        return 2
    try:
        if args.command == "sync":
            summary = center.knowledge.sync(args.dir)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 1 if int(summary.get("errors", 0)) else 0
        if args.command == "rebuild":
            summary = center.knowledge.rebuild(
                args.dir, confirm=bool(args.yes), allow_hash=bool(args.allow_hash))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            if summary.get("errors"):
                return 1
            return 0 if args.yes else 1
        if args.command == "check":
            problems = center.data_health()
            if problems:
                print("发现问题：")
                for item in problems:
                    print(f"  - {item}")
                return 1
            print("数据中台体检通过")
            return 0
        if args.command == "migrate":
            summary = _migrate_local(center)
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 1 if summary.get("errors") else 0
        if args.command == "cleanup":
            cleaner = getattr(center.sessions, "cleanup", None)
            if not callable(cleaner):
                print("当前会话库不支持 cleanup", file=sys.stderr)
                return 1
            result = cleaner(retention_days=args.retention_days)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        report = center.capability_report()
        print(_format_report(report))
        return 0
    finally:
        closer = getattr(center, "close", None)
        if callable(closer):
            closer()


__all__ = ["KnowledgeLibrary", "DataCenter", "main"]

if __name__ == "__main__":
    sys.exit(main())
