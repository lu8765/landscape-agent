"""步骤 3：规范 PDF/TXT → 条文级切片。

为什么必须「条文级」而不是固定 500 字切：
    规范的最小语义单元是「条」。一条 3.0.2 就是一条规则，
    按字数硬切会把「3.0.2 绿地率…」切成两半，检索命中了也答不准，
    而且引用时给不出条号 —— 这在合规场景等于不可用。

切分策略（按优先级）
    1. 条码行：  ^3.0.2  绿地率应符合下列规定：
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

# "3.0.2" / "3.2.1-1" / "附录A.0.1"
RE_CLAUSE = re.compile(
    r"^\s*(?P<num>(?:附录\s*[A-Z]\s*)?\d+(?:\.\d+){1,4}(?:-\d+)?)\s*[、．.]?\s*(?P<body>.*)$"
)
# 章标题： "3  用地与规划" / "3 绿地控制"
RE_CHAPTER = re.compile(r"^\s*(\d{1,2})\s{1,}([^\d\s].{1,30})$")
# 节标题： "3.1 一般规定"
RE_SECTION = re.compile(r"^\s*(\d{1,2}\.\d{1,2})\s+([^\d\s].{1,30})$")
# 标准号：GB 50420-2007 / GB50180-2018 / CJJ/T 82-2012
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


def split_pages(pages: Iterable[Tuple[int, str]], source: str) -> List[Chunk]:
    """把整份文档切成条文级 chunk。跨行条文自动续接，遇下一条/章/节标题断开。"""
    chunks: List[Chunk] = []
    standard = ""
    chapter = ""
    cur: Optional[Chunk] = None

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
                    title=body[:40] if len(body) >= 4 else body,
                    content=body,
                    source=source, page=page_no,
                    standard=standard, chapter=chapter,
                )
                continue

            # 续行
            if cur is not None:
                cur.content += line
                if len(cur.title) < 4 and len(cur.content) > 6:
                    cur.title = cur.content[:40]
            else:
                # 还没遇到任何条号的前言段落，按段落兜底收录（标为前言）
                chunks.append(Chunk(
                    clause_id="PRE", title="前言/适用范围",
                    content=line, source=source, page=page_no,
                    standard=standard, chapter=chapter,
                ))
    flush()
    return chunks


def merge_short(chunks: List[Chunk], min_len: int = MIN_CLAUSE_LEN) -> List[Chunk]:
    """过短的条文并入上一条，避免「碎片向量」污染检索。"""
    out: List[Chunk] = []
    for c in chunks:
        if out and len(c.content) < min_len and out[-1].clause_id != "PRE":
            out[-1].content += " " + c.content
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


def build_sample_corpus() -> List[Chunk]:
    """内置样例规范库（12 条）。

    作用有两个：
      1. data/specs 还没放 PDF 时，B 组检索测试和 demo 也能跑；
      2. 面试时可直接演示「条文级召回 + 条号引用」的效果。
    真实 PDF 放进 data/specs 后会自动与样例合并（source 不同，doc_id 不冲突）。
    """
    std = "GB50420-2007"
    rows: List[Tuple[str, str, str]] = [
        ("3.0.2", "绿地率", "新建居住区绿地率不应低于30%，旧区改建不宜低于25%。绿地率指绿地面积占用地总面积的比例。"),
        ("3.0.3", "人均公园绿地", "新建居住区人均公园绿地面积不应低于1.0㎡/人，且应满足居民步行500m内可达一处公园绿地。"),
        ("3.0.4", "公园用地构成", "综合公园内绿化用地面积占陆地面积比例不宜小于65%，管理建筑占地面积不宜大于3%。"),
        ("5.0.8", "游憩设施", "公园应设置休息座椅、垃圾桶与指示标识。座椅宜按陆地面积每公顷不少于1组设置，并布置于林荫下或视线开阔处。"),
        ("5.0.11", "安全防护", "水体岸边、临空处及地形高差大于0.7m的部位应设置防护栏杆，栏杆高度不应低于1.20m，竖向栏杆净距不应大于0.11m。"),
        ("6.1.3", "种植结构", "乔灌木种植面积占绿地总面积比例不宜小于50%，应控制单一草坪比重，以降低养护成本、提升生态效益。"),
        ("6.2.4", "种植覆土", "乔木种植区覆土厚度不应小于1.5m；栽于地下车库顶板等构筑物之上时，应满足乔木根系生长所需的最小覆土深度。"),
        ("7.1.3", "场地排水", "绿地排水坡度不应小于0.3%，坡向雨水口或下凹绿地；坡度不足处应加密雨水口，避免积水影响植物生长。"),
        ("7.2.1", "园路铺装", "主园路宽度宜为2.0~3.0m，次园路宜为1.2~2.0m；园路纵坡超过8%时应设防滑处置并考虑无障碍替代路线。"),
        ("4.1.2", "竖向控制", "场地竖向设计应满足土方就地平衡原则，绿化种植区宜低于道路路面5~10cm，形成自然汇水。"),
        ("3.0.5", "植物配置", "乡土植物种类占比不宜低于70%，严禁使用入侵物种；常绿与落叶乔木比例宜为3:7至4:6，兼顾冬季景观效果。"),
        ("8.0.2", "海绵设施", "新建绿地宜采用下凹绿地、雨水花园等海绵设施，下凹绿地面积不宜小于绿地总面积的30%，蓄水深度宜为10~20cm。"),
    ]
    chunks: List[Chunk] = []
    for num, title, content in rows:
        chunks.append(Chunk(
            clause_id=num, title=title, content=content,
            source=f"{std} 城市绿地设计规范（样例）", page=None,
            standard=std, chapter="内置样例",
        ))
    return chunks
