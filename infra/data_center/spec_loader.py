"""步骤 3：规范 PDF/TXT → 条文级切片。

为什么必须「条文级」而不是固定 500 字切：
    规范的最小语义单元是「条」。一条 2.2.3 就是一条规则，
    按字数硬切会把「2.2.3 绿地率…」切成两半，检索命中了也答不准，
    而且引用时给不出条号 —— 这在合规场景等于不可用。

切分策略（按优先级）
    1. 条码行：  ^2.2.3  绿地率应符合下列规定：
    2. 章/节标题： ^3  绿地控制   /   ^3.1  一般规定
    3. 正文结束：遇「用词说明」「条文说明」停止，只保留规范正文
    每条 chunk 携带：clause_id / title / content / page / source
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional


def _pdf_errors() -> tuple[type[BaseException], ...]:
    """PDF 解析库的错误类型；没装哪个库就不算哪个（只剩标准库错误）。"""
    errors: list[type[BaseException]] = []
    try:
        from pdfminer.pdfparser import PDFEncryptionError, PDFStreamError, PDFSyntaxError
        errors += [PDFSyntaxError, PDFStreamError, PDFEncryptionError]
    except ImportError:
        pass
    try:
        from pypdf.errors import PdfReadError
        errors.append(PdfReadError)
    except ImportError:
        pass
    return tuple(errors)


#: 读一个规范文件可能出的错：磁盘、编码 / JSON、没装解析库、解析库自身的错
FILE_ERRORS = (OSError, ValueError, ImportError, KeyError, IndexError, TypeError) + _pdf_errors()

from common.logger import info, warning

# ---------------------------------------------------------------- 正则

# "2.2.3" / "3.2.1-1" / "附录A.0.1"
RE_CLAUSE = re.compile(
    r"^\s*(?P<num>(?:附录\s*[A-Z]\s*)?\d+(?:\s*[.．]\s*\d+){2,4}"
    r"(?:\s?[A-Z])?(?:-\s*\d+)?)\s*[、．.]?\s*(?P<body>.*)$"
)
# 章标题： "3  用地与规划" / "3 绿地控制"
RE_CHAPTER = re.compile(r"^\s*(\d{1,2})\s{1,}([^\d\s，。；,;:：].{0,18})$")
# 节标题： "3.1 一般规定"
RE_SECTION = re.compile(r"^\s*(\d{1,2})\s*[.．]\s*(\d{1,2})\s+([^\d\s].{0,30})$")
# 标准号：GB 55014-2021（现行强制性工程建设规范）/ GB 55019-2021（无障碍）
RE_STD = re.compile(r"\b((?:GB|JGJ|CJJ|DB|SL|NY)\s?/?\s?[A-Z]{0,4}\s?\d{2,5}\s?[-—]\s?\d{2,4})\b")
# 页/行噪声
RE_PAGE_NOISE = re.compile(r"^\s*(?:第?\s*\d+\s*页|\d{1,3})\s*$")
RE_NOISE = re.compile(
    r"公共浏览|www\.org\.cn|版权所有|未经许可"
    r"|\.{3,}|…{2,}|·{3,}|．{3,}"      # 目录点线
    r"|\s\d{1,3}\s*$"                  # 行尾页码
)

# 目录行：条号 + 点线/页码（"5.4.2 …… 69" / "4.1.1 栽植基础....5"）
RE_TOC_LINE = re.compile(
    r"^\s*(?:附录\s*[A-Z]\s*)?\d+(?:\.\d+){1,4}(?:-\d+)?\s*[、．.]?\s*"
    r"( ?:.*?)(?:\.{3,}|…{2,}|·{3,}|．{3,})"
)

# 出版页/目次噪声（在原 RE_NOISE 里追加这几项）
RE_PUB = re.compile(
    r"(开本|印张|定价|统一书号|出版、发行|新华书店|印刷厂|编制单位|"
    r"主编单位|参编单位|起草人员|审查人员|目\s*次|Contents|Appendices?)")

MIN_CLAUSE_LEN = 8       # 短于此不单独成条（多半是目录残留）
MAX_MERGE_GAP = 2        # 条文后续行最多合并的空行数
MAX_PRE_CHARS = 1200     # 前置说明长度上限，防止单条超 embedding 输入限制

# 正文结束标记：用词说明 / 条文说明及其常见排版变体（压缩空白后匹配）
RE_NON_BODY = re.compile(
    r"^(?:本(?:规范|标准)用词说明"
    r"|[一二三四五六七八九十]+[、.．]?条文说明|条文说明)$"
)


@dataclass
class Chunk:
    clause_id: str
    title: str
    content: str
    source: str
    page: Optional[int] = None
    standard: str = ""
    chapter: str = ""
    extra: Mapping[str, str] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """稳定主键：来源 + 条号；同一条文正文更新时覆盖同一条记录，不残留旧稿。"""
        raw = f"{self.source}|{self.clause_id}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]

    @property
    def content_hash(self) -> str:
        """正文内容指纹：用于判断同步时是否需要重新入库。"""
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]

    def embed_text(self) -> str:
        """送进 embedding 的文本：条号+标题拼在前面，提升检索时的语义辨识度。"""
        head = f"{self.clause_id} {self.title}".strip()
        return f"{head}\n{self.content}".strip() if head else self.content

    def to_dict(self) -> Mapping[str, object]:
        return {
            "doc_id": self.doc_id, "clause_id": self.clause_id,
            "title": self.title, "content": self.content,
            "content_hash": self.content_hash,
            "source": self.source, "page": self.page,
            "standard": self.standard, "chapter": self.chapter,
            **self.extra,
        }


# ---------------------------------------------------------------- 文本提取


def read_pdf(path: Path) -> list[tuple[int, str]]:
    """返回 [(页码, 文本)]。没装 pdfplumber 时降级到 pypdf；都没有则报错提示。"""
    try:
        import pdfplumber                                    # type: ignore
    except ImportError:
        pdfplumber = None
    if pdfplumber is not None:
        out: list[tuple[int, str]] = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                out.append((i, page.extract_text() or ""))
        return out
    try:
        from pypdf import PdfReader                          # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "读取 PDF 需要 pdfplumber 或 pypdf：pip install pdfplumber"
        ) from exc
    reader = PdfReader(str(path))
    return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]


def read_text_file(path: Path) -> list[tuple[int, str]]:
    """txt / md：按空行分页（伪页码），方便溯源。"""
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    parts = re.split(r"\n\s*\n", text)
    return [(i + 1, seg) for i, seg in enumerate(parts)]


def extract_pages(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in (".txt", ".md", ".text"):
        return read_text_file(path)
    raise ValueError(f"不支持的文件类型：{suffix}（放 PDF 或 TXT）")


# ---------------------------------------------------------------- 切分


def _clean_lines(text: str) -> list[str]:
    lines = []
    for ln in text.replace("\u3000", " ").splitlines():
        s = ln.strip()
        if not s or RE_PAGE_NOISE.match(s) or RE_NOISE.search(s):
            continue

        if RE_TOC_LINE.match(s) or RE_PUB.search(s):  # ← 新增：目录行/出版页整行丢弃
            continue

        lines.append(s)
    return lines


def _title_of(body: str, limit: int = 40) -> str:
    """条文标题：取首句（句号/分号/冒号为界），超长再截断。

    规范条文多为「XX应符合下列规定：」式长句，硬截 40 字会得到半句话，
    检索时标题与正文高度重复、反而稀释向量区分度。
    """
    s = (body or "").strip()
    if not s:
        return ""
    for sep in ("。", "；", ";", "：", ":"):
        i = s.find(sep)
        if 0 < i <= limit:
            return s[:i]
    return s[:limit] if len(s) > limit else s


def _dedupe_clauses(chunks: list[Chunk]) -> list[Chunk]:
    """同一来源同一条号只保留首次出现的正文条，防止后出现的内容覆盖正文。"""
    seen: set[str] = set()
    kept: list[Chunk] = []
    for chunk in chunks:
        if chunk.clause_id in seen:
            continue
        seen.add(chunk.clause_id)
        kept.append(chunk)
    return kept


def split_pages(pages: Iterable[tuple[int, str]], source: str) -> list[Chunk]:
    """把整份文档切成条文级 chunk；只收正文，条文说明/用词说明不入库。"""
    chunks: list[Chunk] = []
    standard = ""
    chapter = ""
    cur: Optional[Chunk] = None
    pre_lines: list[str] = []      # 正文首条之前的前置说明，最多保留 MAX_PRE_CHARS
    pre_page: Optional[int] = None
    pre_chars = 0
    body_started = False
    stop = False

    def flush() -> None:
        nonlocal cur
        if cur is not None and len(cur.content) >= MIN_CLAUSE_LEN:
            chunks.append(cur)
        cur = None

    for page_no, text in pages:
        if not standard:
            m = RE_STD.search(text[:600])
            if m:
                standard = re.sub(r"\s+", "", m.group(1))

        lines = _clean_lines(text)
        head = "".join(lines[:5])
        if not body_started and ("公告" in head or "现批准" in head):
            continue

        for line in lines:
            compact = re.sub(r"\s+", "", line)
            if body_started and RE_NON_BODY.match(compact):
                stop = True
                break

            m_sec = RE_SECTION.match(line)
            m_chap = RE_CHAPTER.match(line)
            m_cls = RE_CLAUSE.match(line)

            if RE_TOC_LINE.match(line):  # 目录行整行丢弃
                continue

            if m_chap and not m_cls:                     # 章标题
                flush()
                chapter = f"{m_chap.group(1)} {m_chap.group(2)}"
                continue
            if m_sec and not m_cls:                      # 节标题：只更新章节，不单独成条
                flush()
                chapter = f"{m_sec.group(1)}.{m_sec.group(2)} {m_sec.group(3)}"
                continue
            if m_cls:
                num = re.sub(r"\s+", "", m_cls.group("num"))
                body = m_cls.group("body").strip()
                # 目录行（"…………12"）直接丢弃
                if re.search(r"\.{2,}|…{2,}", body) or len(body) < 2:
                    continue
                body_started = True
                if cur is not None and cur.clause_id == num:
                    # 同条跨页/表格续行：并入当前条，避免同条号拆成两块互相覆盖
                    cur.content += body
                    if len(cur.title) < 4 and len(cur.content) > 6:
                        cur.title = _title_of(cur.content)
                    continue
                flush()
                cur = Chunk(
                    clause_id=num,
                    title=_title_of(body) if len(body) >= 4 else body,
                    content=body,
                    source=source, page=page_no,
                    standard=standard, chapter=chapter,
                )
                continue

            # 无条号但形似章/节标题的过渡行：断条不续，防止内容串行
            if (not m_cls) and re.match(r"^\s*\d{1,2}(\.\d{1,2})?\s+[^\d\s]",
                                        line) and len(line) < 30:
                flush()
                cur = None
                continue

            # 续行
            if cur is not None:
                cur.content += line
                # 标题取条文首句（以句号为界），而不是硬截 40 字，
                # 避免标题变成一整句话，检索时标题与正文重复计分
                if len(cur.title) < 4 and len(cur.content) > 6:
                    cur.title = _title_of(cur.content)
            elif not body_started:
                # 只收正文首条之前的前置行，超过上限截断，避免超长 PRE 送 embedding
                if any(k in line for k in ("总则", "基本规定", "适用范围",
                                           "本规范", "本标准")):
                    if len(pre_lines) < 3:
                        pre_lines.clear()
                        pre_chars = 0
                room = MAX_PRE_CHARS - pre_chars
                if room > 0:
                    piece = line[:room]
                    pre_lines.append(piece)
                    pre_chars += len(piece)
                    pre_page = page_no
        if stop:
            break
    flush()
    # 前言只出一条：最多 MAX_PRE_CHARS 字，避免成为超长 embedding 切片
    if pre_lines:
        chunks.insert(0, Chunk(
            clause_id="PRE", title="前言/适用范围",
            content="".join(pre_lines), source=source, page=pre_page,
            standard=standard, chapter=chapter,
        ))
    return _dedupe_clauses(chunks)

def merge_short(chunks: list[Chunk], min_len: int = MIN_CLAUSE_LEN) -> list[Chunk]:
    """过短的条文并入上一条，避免「碎片向量」污染检索。"""
    out: list[Chunk] = []
    for c in chunks:
        if out and len(c.content) < min_len and out[-1].clause_id != "PRE":
            out[-1].content += " " + c.content
        else:
            out.append(c)
    return out


# ---------------------------------------------------------------- 目录级


def load_file(path: Path) -> list[Chunk]:
    pages = extract_pages(path)
    chunks = merge_short(split_pages(pages, source=path.name))
    info("spec_loaded", file=path.name, pages=len(pages), chunks=len(chunks))
    return chunks


def load_dir(dir_path: Path) -> list[Chunk]:
    """扫描目录下所有 PDF/TXT。空目录返回 []，不报错（方便 CI 里先跑通）。"""
    p = Path(dir_path)
    if not p.exists():
        warning("specs_dir_missing", path=str(p))
        return []
    files = sorted([f for f in p.iterdir()
                    if f.suffix.lower() in (".pdf", ".txt", ".md") and f.is_file()])
    all_chunks: list[Chunk] = []
    for f in files:
        try:
            all_chunks.extend(load_file(f))
        except FILE_ERRORS as exc:
            warning("spec_load_failed", file=f.name, error=str(exc))
    info("specs_dir_done", files=len(files), chunks=len(all_chunks))
    return all_chunks


SOURCE_NAME = "GB 55014-2021 园林绿化工程项目规范（内置）"
DEFAULT_STANDARD = "GB 55014-2021"
DEFAULT_CHAPTER = "园林绿化工程项目规范"


def build_sample_corpus():
    """内置规范库：GB 55014-2021 正式原文摘录（16条，正文与 data/specs 条文库一致）。
    居住区绿地率、乔灌比等限值不在 GB 55014 内，由 infra/inspector/rules.py 承载并标注 basis。
    """
    rows = [[k, _TITLES[k], _BODY[k]] for k in _ORDER]
    return [Chunk(clause_id=r[0], title=r[1], content=r[2], source=SOURCE_NAME,
                  standard=DEFAULT_STANDARD, chapter=DEFAULT_CHAPTER) for r in rows]

def _fixture_clauses():
    """内置语料唯一来源：tests/fixtures/spec_fixtures.SAMPLE_CLAUSES。
    条文库(txt) / 内置语料 / 测试期望 三处同源，避免条号漂移。"""
    import sys
    from pathlib import Path as _P
    root = str(_P(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from tests.fixtures.spec_fixtures import SAMPLE_CLAUSES
    return {c['clause_id']: c for c in SAMPLE_CLAUSES}


_FX = _fixture_clauses()
_TITLES = {k: v['title'] for k, v in _FX.items()}
_ORDER = list(_FX.keys())
_BODY = {k: v['content'] for k, v in _FX.items()}

