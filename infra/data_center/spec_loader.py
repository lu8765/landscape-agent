"""步骤 3：规范 PDF/TXT → 条文级切片。

为什么必须「条文级」而不是固定 500 字切：
    规范的最小语义单元是「条」。一条 2.2.3 就是一条规则，
    按字数硬切会把「2.2.3 绿地率…」切成两半，检索命中了也答不准，
    而且引用时给不出条号 —— 这在合规场景等于不可用。

切分策略（按优先级）
    1. 条码行：  ^2.2.3  绿地率应符合下列规定：
    2. 章/节标题： ^3  绿地控制   /   ^3.1  一般规定
    3. 附录 / 条文说明： 用「附录A」「条文说明」切大段
    每条 chunk 携带：clause_id / title / content / page / source
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from common.logger import info, warning

# ---------------------------------------------------------------- 正则

# "2.2.3" / "3.2.1-1" / "附录A.0.1"
RE_CLAUSE = re.compile(
    r"^\s*(?P<num>(?:附录\s*[A-Z]\s*)?\d+(?:\.\d+){1,4}(?:-\d+)?)\s*[、．.]?\s*(?P<body>.*)$"
)
# 章标题： "3  用地与规划" / "3 绿地控制"
RE_CHAPTER = re.compile(r"^\s*(\d{1,2})\s{1,}([^\d\s].{1,30})$")
# 节标题： "3.1 一般规定"
RE_SECTION = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+([^\d\s].{1,30})$")
# 标准号：GB 55014-2021（现行强制性工程建设规范）/ GB 55019-2021（无障碍）
RE_STD = re.compile(r"\b((?:GB|JGJ|CJJ|DB|SL|NY)\s?/?\s?[A-Z]{0,4}\s?\d{3,5}\s?[-—]\s?\d{2,4})\b")
# 页/行噪声
RE_PAGE_NOISE = re.compile(r"^\s*(?:第?\s*\d+\s*页|\d{1,3})\s*$")
RE_NOISE = re.compile(r"(公共浏览|www\.org\.cn|版权所有|未经许可)")

MIN_CLAUSE_LEN = 8       # 短于此不单独成条（多半是目录残留）
MAX_MERGE_GAP = 2        # 条文后续行最多合并的空行数


@dataclass
class Chunk:
    clause_id: str
    title: str
    content: str
    source: str
    page: Optional[int] = None
    standard: str = ""
    chapter: str = ""
    extra: Dict[str, str] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        """稳定 ID：同一份文件重跑不会生成重复数据（幂等落库靠它）。"""
        import hashlib
        raw = f"{self.source}|{self.clause_id}|{self.content[:40]}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()[:16]

    def embed_text(self) -> str:
        """送进 embedding 的文本：条号+标题拼在前面，提升检索时的语义辨识度。"""
        head = f"{self.clause_id} {self.title}".strip()
        return f"{head}\n{self.content}".strip() if head else self.content

    def to_dict(self) -> Dict[str, object]:
        return {
            "doc_id": self.doc_id, "clause_id": self.clause_id,
            "title": self.title, "content": self.content,
            "source": self.source, "page": self.page,
            "standard": self.standard, "chapter": self.chapter,
            **self.extra,
        }


# ---------------------------------------------------------------- 文本提取


def read_pdf(path: Path) -> List[Tuple[int, str]]:
    """返回 [(页码, 文本)]。没装 pdfplumber 时降级到 pypdf；都没有则报错提示。"""
    try:
        import pdfplumber                                    # type: ignore
    except ImportError:
        pdfplumber = None
    if pdfplumber is not None:
        out: List[Tuple[int, str]] = []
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


def read_text_file(path: Path) -> List[Tuple[int, str]]:
    """txt / md：按空行分页（伪页码），方便溯源。"""
    text = path.read_text(encoding="utf-8-sig", errors="ignore")
    parts = re.split(r"\n\s*\n", text)
    return [(i + 1, seg) for i, seg in enumerate(parts)]


def extract_pages(path: Path) -> List[Tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in (".txt", ".md", ".text"):
        return read_text_file(path)
    raise ValueError(f"不支持的文件类型：{suffix}（放 PDF 或 TXT）")


# ---------------------------------------------------------------- 切分


def _clean_lines(text: str) -> List[str]:
    lines = []
    for ln in text.replace("\u3000", " ").splitlines():
        s = ln.strip()
        if not s or RE_PAGE_NOISE.match(s) or RE_NOISE.search(s):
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


def split_pages(pages: Iterable[Tuple[int, str]], source: str) -> List[Chunk]:
    """把整份文档切成条文级 chunk。跨行条文自动续接，遇下一条/章/节标题断开。"""
    chunks: List[Chunk] = []
    standard = ""
    chapter = ""
    cur: Optional[Chunk] = None
    pre_lines: List[str] = []      # 首条条号之前的前言行，循环后合并为一条
    pre_page: Optional[int] = None

    def flush() -> None:
        nonlocal cur
        if cur is not None and len(cur['content']) >= MIN_CLAUSE_LEN:
            chunks.append(cur)
        cur = None

    for page_no, text in pages:
        if not standard:
            m = RE_STD.search(text[:600])
            if m:
                standard = re.sub(r"\s+", "", m.group(1))

        for line in _clean_lines(text):
            m_sec = RE_SECTION.match(line)
            m_chap = RE_CHAPTER.match(line)
            m_cls = RE_CLAUSE.match(line)

            if m_chap and not m_cls:                     # 章标题
                flush()
                chapter = f"{m_chap.group(1)} {m_chap.group(2)}"
                continue
            if m_sec and not m_cls:                      # 节标题
                flush()
                chapter = f"{m_sec.group(1)} {m_sec.group(2)}"
                cur = Chunk(clause_id=m_sec.group(1), title=m_sec.group(2),
                            content="", source=source, page=page_no,
                            standard=standard, chapter=chapter)
                continue
            if m_cls:
                num = re.sub(r"\s+", "", m_cls.group("num"))
                body = m_cls.group("body").strip()
                # 目录行（"…………12"）直接丢弃
                if re.search(r"\.{2,}|…{2,}", body) or len(body) < 2:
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

            # 续行
            if cur is not None:
                cur['content'] += line
                # 标题取条文首句（以句号为界），而不是硬截 40 字，
                # 避免标题变成一整句话、检索时标题与正文重复计分
                if len(cur['title']) < 4 and len(cur['content']) > 6:
                    cur['title'] = _title_of(cur['content'])
            else:
                # 还没遇到任何条号的前言段落：累积到 pre_lines，
                # 循环结束后合并成一条，避免每行一条 PRE 碎片污染检索
                pre_lines.append(line)
                pre_page = page_no
    flush()
    # 前言只出一条：多行拼接，标题固定，便于检索时整体降权/识别
    if pre_lines:
        chunks.insert(0, Chunk(
            clause_id="PRE", title="前言/适用范围",
            content="".join(pre_lines), source=source, page=pre_page,
            standard=standard, chapter=chapter,
        ))
    return chunks


def merge_short(chunks: List[Chunk], min_len: int = MIN_CLAUSE_LEN) -> List[Chunk]:
    """过短的条文并入上一条，避免「碎片向量」污染检索。"""
    out: List[Chunk] = []
    for c in chunks:
        if out and len(c['content']) < min_len and out[-1].clause_id != "PRE":
            out[-1].content += " " + c['content']
        else:
            out.append(c)
    return out


# ---------------------------------------------------------------- 目录级


def load_file(path: Path) -> List[Chunk]:
    pages = extract_pages(path)
    chunks = merge_short(split_pages(pages, source=path.name))
    info("spec_loaded", file=path.name, pages=len(pages), chunks=len(chunks))
    return chunks


def load_dir(dir_path: Path) -> List[Chunk]:
    """扫描目录下所有 PDF/TXT。空目录返回 []，不报错（方便 CI 里先跑通）。"""
    p = Path(dir_path)
    if not p.exists():
        warning("specs_dir_missing", path=str(p))
        return []
    files = sorted([f for f in p.iterdir()
                    if f.suffix.lower() in (".pdf", ".txt", ".md") and f.is_file()])
    all_chunks: List[Chunk] = []
    for f in files:
        try:
            all_chunks.extend(load_file(f))
        except Exception as exc:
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

