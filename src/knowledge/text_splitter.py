# -*- coding: utf-8 -*-
"""面向《商业地产决策理论与战略实践》一书的分块器。

设计要点（来自对原文 OCR 与通俗讲解的真实样本调研）：
1. OCR 标题级别不可信（见 `### 5.2.2`），必须靠数字前缀正则识别章/节/子节。
2. 原文 OCR 残留大量页边噪声（PAGE 标记、`**页码**: NN`、运行页眉重复 100+ 次、
   "### 解析说明" 这类 OCR 后处理段），必须先清洗再切。
3. 案例段、公式推导链、Markdown 表格、自检题+答案 必须整块保留，否则召回断层。
4. chunk 上限 1500 字（中文段落更长），下限 200 字（小块合并），保护单元可破例。
"""
import re
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger


class Document:
    def __init__(self, page_content: str, metadata: Dict[str, Any]):
        self.page_content = page_content
        self.metadata = metadata

    def __repr__(self):
        preview = self.page_content[:80].replace("\n", " ")
        return f"Document('{preview}...', metadata={self.metadata})"


# ── 公共工具 ──────────────────────────────────────────────────────────────────

_PAT_CHAPTER = re.compile(r"^#{1,3}\s*第\s*(\d+)\s*章\s*(.*)$", re.MULTILINE)
# 节、子节按数字前缀识别（不依赖 # 数量）
_PAT_SECTION_NUM = re.compile(r"^(\d+\.\d+)(?:\.\d+)?")
_PAT_SUBSEC_NUM = re.compile(r"^(\d+\.\d+\.\d+)")

# 案例名词典（命中即标记 case_name 并整块保留）
_CASE_NAMES = [
    "南谷购物中心", "代顿百货", "唐纳森百货", "上海正大广场", "上海第一八佰伴",
    "上海新天地", "上海七宝", "七宝万科", "赏味市集", "苏宁云店", "苏宁电器",
    "墨尔本格兰", "西田悉尼", "西田美国", "西田集团",
    "广州天河城", "King Kullen", "库伦王国",
    "Woolworths", "Coles", "ALDI", "亚马逊", "西尔斯",
    "恒隆", "上海中心", "上海虹桥", "深圳万象城", "广州太古汇",
    "北京 SKP", "南京德基",
]

# 核心概念词典（命中标记 concept_name）
_CONCEPT_NAMES = [
    "购物中心", "百货商场", "商业综合体", "商业地产", "住宅地产",
    "中心地理论", "霍特林", "比较购物", "外部性", "地租理论",
    "网络思维", "幂次法则", "幂律", "克莱伯定律", "城市缩放",
    "资本化率", "Cap Rate", "NOI", "戈登模型", "收益还原法",
    "渗透率", "坪效", "VUCA", "熊彼特", "次级波", "轻资产",
    "购物限程", "需求门槛", "最小差异化", "无尺度网络",
]


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return bool(s) and s.startswith("|") and s.endswith("|") and "|" in s[1:-1]


def _is_table_separator(line: str) -> bool:
    s = line.strip()
    return bool(re.match(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$", s))


def _detect_concept_names(text: str) -> List[str]:
    found = []
    for name in _CONCEPT_NAMES:
        if name in text:
            found.append(name)
    return found[:5]  # 最多 5 个，避免 metadata 膨胀


def _detect_case_names(text: str) -> List[str]:
    found = []
    for name in _CASE_NAMES:
        if name in text:
            found.append(name)
    return found[:5]


def _attach_extracted_meta(doc: "Document") -> "Document":
    """从 chunk 内容提取概念名/案例名写入 metadata。"""
    concepts = _detect_concept_names(doc.page_content)
    cases = _detect_case_names(doc.page_content)
    if concepts:
        doc.metadata["concept_names"] = concepts
    if cases:
        doc.metadata["case_names"] = cases
    return doc


# ── OCR 噪声清洗（仅原文用）─────────────────────────────────────────────────

_NOISE_PATTERNS_LINE = [
    re.compile(r"^<!--\s*=+\s*PAGE\s+\d+\s*=+\s*-->\s*$"),                          # 页边标记
    re.compile(r"^\*\*页码\*?\*?\s*[:：]\s*[\dXVIVxiv\-—]+\s*$"),                      # 页码
    re.compile(r"^\*\*页眉\*?\*?\s*[:：].*$"),
    re.compile(r"^\*\*页脚\*?\*?\s*[:：].*$"),
    re.compile(r"^\*\*图表\*?\*?\s*[:：].*$"),
    re.compile(r"^\*\*公式\*?\*?\s*[:：].*$"),
    re.compile(r"^\*\*表格\*?\*?\s*[:：].*$"),
    re.compile(r"^\*\*其他.*\*?\*?\s*[:：].*$"),
    re.compile(r"^[-=]{3,}\s*$"),                                                    # 多余水平线
    re.compile(r"^###\s+商业地产决策理论与战略实践\s*$"),                              # 偶数页运行页眉
]

# 删除整段："### 解析说明"/"### 说明"/"### 总结"/"### 注释"/"### 图表标注" 等 OCR 后处理段
_NOISE_BLOCK_HEADS = re.compile(
    r"^###\s+(解析说明|说明|总结|注释|图表标注|页脚|页眉)\s*[:：]?\s*$"
)


def _clean_ocr_noise(text: str) -> str:
    """清洗原文 OCR 残留噪声。

    1. 行级删除：PAGE 标记、页码/页眉/页脚元数据行、纯水平线、单独成行的运行页眉。
    2. 段级删除："### 解析说明：" 至下一 heading 为止。
    3. 剥离把正文又包了一层的 ```plaintext / ```markdown 代码块外壳。
    4. `### 第 X 章 ...` 的过滤：保留首次出现（真章标题），删除所有重复出现（运行页眉）。
    """
    # 4. 先做章标题去重
    chapter_seen = set()

    lines = text.split("\n")
    out_lines: List[str] = []
    skip_block = False

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 段级 noise：吃到下一 heading
        if _NOISE_BLOCK_HEADS.match(line):
            skip_block = True
            i += 1
            continue
        if skip_block:
            if re.match(r"^#{1,6}\s", line) or re.match(r"^<!--\s*=+\s*PAGE", stripped):
                skip_block = False
                # 不消费当前行，让它正常进入处理
            else:
                i += 1
                continue

        # 行级 noise
        if any(pat.match(line) for pat in _NOISE_PATTERNS_LINE):
            i += 1
            continue

        # 章标题去重（运行页眉 vs 真章标题）
        m_ch = re.match(r"^###\s+第\s*(\d+)\s*章\b", stripped)
        if m_ch:
            n = m_ch.group(1)
            if n in chapter_seen:
                # 重复出现 → 视作运行页眉，跳过
                i += 1
                continue
            chapter_seen.add(n)
            # 保留为章标题，统一改成一级标题方便后续识别
            out_lines.append(f"# 第 {n} 章 " + stripped[m_ch.end():].lstrip(" -—|"))
            i += 1
            continue

        # 把 ```plaintext / ```markdown 这种二次嵌套代码块剥壳
        if stripped in ("```plaintext", "```markdown", "```text"):
            # 寻找配对的 ```，剥掉这两行（保留中间内容）
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            # 跳过当前行
            i += 1
            # 中间内容透传，由外层循环处理
            while i < j:
                out_lines.append(lines[i])
                i += 1
            i += 1  # 跳过结尾 ```
            continue

        out_lines.append(line)
        i += 1

    cleaned = "\n".join(out_lines)
    # 折叠 3+ 空行为 2 空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ── 共享：递归字符切分（仅作为兜底） ────────────────────────────────────────

class RecursiveCharacterTextSplitter:
    def __init__(
        self,
        chunk_size: int = 1500,
        chunk_overlap: int = 120,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = max(0, chunk_overlap)
        self.separators = separators if separators is not None else ["\n\n", "\n", "。", " ", ""]

    def split_text(self, text: str) -> List[str]:
        return self._split(text, self.separators)

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        chunks: List[str] = []
        current_parts: List[str] = []
        current_len = 0
        sep_len = len(separator)
        for piece in splits:
            piece_len = len(piece)
            added_len = piece_len + (sep_len if current_parts else 0)
            if current_len + added_len > self.chunk_size and current_parts:
                chunk = separator.join(current_parts).strip()
                if chunk:
                    chunks.append(chunk)
                while current_parts and current_len > self.chunk_overlap:
                    removed = current_parts.pop(0)
                    current_len -= len(removed) + sep_len
                    current_len = max(0, current_len)
            current_parts.append(piece)
            current_len += added_len
        if current_parts:
            chunk = separator.join(current_parts).strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def _split(self, text: str, separators: List[str]) -> List[str]:
        if not text.strip():
            return []
        if len(text) <= self.chunk_size:
            return [text]
        for idx, separator in enumerate(separators):
            if separator == "":
                step = max(1, self.chunk_size - self.chunk_overlap)
                return [
                    text[i:i + self.chunk_size]
                    for i in range(0, len(text), step)
                    if text[i:i + self.chunk_size].strip()
                ]
            if separator in text:
                raw_splits = text.split(separator)
                remaining = separators[idx + 1:]
                good_splits: List[str] = []
                for part in raw_splits:
                    if len(part) > self.chunk_size and remaining:
                        good_splits.extend(self._split(part, remaining))
                    elif part.strip():
                        good_splits.append(part)
                return self._merge_splits(good_splits, separator)
        return [text]


# ── 受保护单元识别（共享） ──────────────────────────────────────────────────

def _extract_protected_units(text: str) -> List[Dict[str, Any]]:
    """从文本中识别"必须整块保留"的单元，返回 [{start, end, type, payload}]。

    类型：
    - table：连续 markdown 表格行（含分隔行）
    - mermaid：```mermaid 代码块
    - formula_block：连续多个 $$...$$ 块（中间允许夹文字段）
    """
    spans: List[Dict[str, Any]] = []
    lines = text.split("\n")
    line_offsets = [0]
    for ln in lines:
        line_offsets.append(line_offsets[-1] + len(ln) + 1)  # +1 for \n

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # mermaid 块
        if stripped.startswith("```mermaid"):
            j = i + 1
            while j < len(lines) and lines[j].strip() != "```":
                j += 1
            spans.append({"start": line_offsets[i], "end": line_offsets[j + 1] if j + 1 < len(line_offsets) else line_offsets[-1], "type": "mermaid"})
            i = j + 1
            continue

        # markdown 表格
        if i + 1 < len(lines) and _is_table_line(line) and _is_table_separator(lines[i + 1]):
            j = i + 2
            while j < len(lines) and _is_table_line(lines[j]):
                j += 1
            spans.append({"start": line_offsets[i], "end": line_offsets[j], "type": "table"})
            i = j
            continue

        # 公式 $$...$$（多块连续也视为一个单元）
        if stripped.startswith("$$") and stripped != "$$":
            # 单行 $$ ... $$ 公式
            spans.append({"start": line_offsets[i], "end": line_offsets[i + 1], "type": "formula"})
            i += 1
            continue
        if stripped == "$$":
            j = i + 1
            while j < len(lines) and lines[j].strip() != "$$":
                j += 1
            spans.append({"start": line_offsets[i], "end": line_offsets[j + 1] if j + 1 < len(line_offsets) else line_offsets[-1], "type": "formula"})
            i = j + 1
            continue

        i += 1

    return spans


def _split_with_protected_units(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    fallback_separators: Optional[List[str]] = None,
) -> List[str]:
    """按保护单元 + 段落软切分。保护单元整块；普通文本按段落 + 句号软切。"""
    if not text.strip():
        return []

    spans = _extract_protected_units(text)
    spans.sort(key=lambda s: s["start"])

    # 把 text 按 spans 分成 [自由段, 保护单元, 自由段, ...]
    pieces: List[Tuple[str, str]] = []  # (text, type) type in {"free","protected"}
    cursor = 0
    for sp in spans:
        if sp["start"] > cursor:
            pieces.append((text[cursor:sp["start"]], "free"))
        pieces.append((text[sp["start"]:sp["end"]], "protected"))
        cursor = sp["end"]
    if cursor < len(text):
        pieces.append((text[cursor:], "free"))

    # 自由段按段落 -> 句号 软切；保护单元整块（即使超 chunk_size）
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=fallback_separators or ["\n\n", "\n", "。", " ", ""],
    )
    chunks: List[str] = []
    for piece_text, piece_type in pieces:
        if not piece_text.strip():
            continue
        if piece_type == "protected":
            chunks.append(piece_text.strip())
        else:
            chunks.extend(splitter.split_text(piece_text.strip()))
    return [c for c in chunks if c.strip()]


# ── 原文 splitter（含 OCR 清洗 + 编号正则边界）──────────────────────────────

class OriginalChapterSplitter:
    """处理 chapters/ch*.md（OCR 原文）。

    流程：
    1. 清洗 OCR 噪声（PAGE 标记、页码/页脚行、运行页眉、解析说明段、嵌套代码块外壳）。
    2. 按数字前缀正则识别 章 / 节(X.Y) / 子节(X.Y.Z) 三级边界。
    3. 切到子节粒度。子节超 chunk_size 时按保护单元 + 段落软切。
    4. 章简介（章标题到第一个节标题之间）作为 metadata.chapter_intro 注入每个 chunk。
    """

    def __init__(
        self,
        max_chunk_size: int = 1500,
        min_chunk_size: int = 200,
        chunk_overlap: int = 120,
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str, base_metadata: Dict[str, Any]) -> List[Document]:
        cleaned = _clean_ocr_noise(text)
        return self._split_cleaned(cleaned, base_metadata)

    def _iter_headings(self, text: str):
        """逐行扫描，产出 (line_idx, char_offset, level, num, title)。
        level: 'chapter' | 'section' | 'subsection'
        """
        lines = text.split("\n")
        offset = 0
        for idx, line in enumerate(lines):
            stripped = line.strip()
            # 章
            m_ch = re.match(r"^#{1,3}\s+第\s*(\d+)\s*章\s*(.*)$", stripped)
            if m_ch:
                yield (idx, offset, "chapter", m_ch.group(1), m_ch.group(2).strip())
                offset += len(line) + 1
                continue
            # 节 / 子节：先剥掉 # 前缀
            m_h = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if m_h:
                title_raw = m_h.group(2).strip()
                m_subsec = _PAT_SUBSEC_NUM.match(title_raw)
                if m_subsec:
                    yield (idx, offset, "subsection", m_subsec.group(1), title_raw[m_subsec.end():].lstrip(" .-—:：").strip() or title_raw)
                    offset += len(line) + 1
                    continue
                m_sec = _PAT_SECTION_NUM.match(title_raw)
                if m_sec:
                    yield (idx, offset, "section", m_sec.group(1), title_raw[m_sec.end():].lstrip(" .-—:：").strip() or title_raw)
                    offset += len(line) + 1
                    continue
            offset += len(line) + 1

    def _split_cleaned(self, text: str, base_metadata: Dict[str, Any]) -> List[Document]:
        if not text.strip():
            return []

        headings = list(self._iter_headings(text))
        if not headings:
            # 无标题：当作单段处理
            return self._make_chunks(text, base_metadata, chunk_seq=0)

        # 找章名和章简介
        chapter_num = None
        chapter_title = None
        chapter_intro = ""
        first_section_offset = None
        for idx, off, level, num, title in headings:
            if level == "chapter":
                chapter_num = num
                chapter_title = title
            elif level in ("section", "subsection") and first_section_offset is None:
                first_section_offset = off

        if chapter_num is None:
            # 从 base_metadata 推断
            chapter_num = str(base_metadata.get("chapter_num") or "")
            chapter_title = base_metadata.get("chapter_title") or ""

        # 章简介：第一个 chapter heading 之后到第一个 section/subsection 之间
        first_chapter_offset = next(
            (off for _, off, lev, _, _ in headings if lev == "chapter"), None
        )
        if first_chapter_offset is not None and first_section_offset is not None:
            # 跳过章标题行本身
            line_end = text.find("\n", first_chapter_offset) + 1
            intro = text[line_end:first_section_offset].strip()
            # 取前 300 字作为 intro（避免太长）
            chapter_intro = intro[:300]

        # 切节边界
        section_boundaries: List[Tuple[int, str, str, str]] = []  # (offset, level, num, title)
        for idx, off, level, num, title in headings:
            if level in ("section", "subsection"):
                section_boundaries.append((off, level, num, title))

        if not section_boundaries:
            # 整章作为一个区段切分
            chapter_meta = {
                **base_metadata,
                "chapter_num": chapter_num,
                "chapter_title": chapter_title,
                "chapter_intro": chapter_intro,
            }
            return self._make_chunks(text, chapter_meta, chunk_seq=0)

        # 在节边界后追加文末作为终止点
        section_boundaries.append((len(text), "end", "", ""))

        documents: List[Document] = []
        chunk_seq = 0
        current_section_num = None
        current_section_title = None
        current_subsection_num = None
        current_subsection_title = None

        for i in range(len(section_boundaries) - 1):
            start, level, num, title = section_boundaries[i]
            end, _, _, _ = section_boundaries[i + 1]
            block = text[start:end].strip()
            if not block:
                continue

            if level == "section":
                current_section_num = num
                current_section_title = title
                current_subsection_num = None
                current_subsection_title = None
            elif level == "subsection":
                current_subsection_num = num
                current_subsection_title = title
                # 推断 section
                sec = num.rsplit(".", 1)[0]
                if current_section_num != sec:
                    current_section_num = sec
                    # section_title 可能未变更，沿用

            section_meta = {
                **base_metadata,
                "chapter_num": chapter_num,
                "chapter_title": chapter_title,
                "chapter_intro": chapter_intro,
                "section": current_section_num,
                "section_title": current_section_title,
                "subsection": current_subsection_num,
                "subsection_title": current_subsection_title,
            }

            chunks = self._make_chunks(block, section_meta, chunk_seq=chunk_seq)
            documents.extend(chunks)
            chunk_seq += len(chunks)

        # 小块合并（同 section 内）
        documents = self._merge_small_chunks(documents)
        for idx, doc in enumerate(documents):
            doc.metadata["chunk_id"] = idx
            _attach_extracted_meta(doc)
        return documents

    def _make_chunks(self, block: str, meta: Dict[str, Any], chunk_seq: int) -> List[Document]:
        """单个节/子节内部切块。≤ max_chunk_size 整块；超长按保护单元+段落软切。"""
        documents: List[Document] = []
        if len(block) <= self.max_chunk_size:
            documents.append(Document(page_content=block, metadata=dict(meta)))
            return documents
        chunks = _split_with_protected_units(
            block, self.max_chunk_size, self.chunk_overlap
        )
        for c in chunks:
            documents.append(Document(page_content=c, metadata=dict(meta)))
        return documents

    def _merge_small_chunks(self, documents: List[Document]) -> List[Document]:
        if not documents:
            return []
        # 第一遍：向前合并"仅含章节标题行"的小 chunk（< min）到下一 chunk
        forward_merged: List[Document] = []
        i = 0
        while i < len(documents):
            cur = documents[i]
            content_lines = [ln for ln in cur.page_content.splitlines() if ln.strip()]
            is_heading_only = (
                len(cur.page_content) < self.min_chunk_size
                and len(content_lines) <= 2
                and any(re.match(r"^#{1,6}\s", ln) for ln in content_lines)
            )
            if is_heading_only and i + 1 < len(documents):
                nxt = documents[i + 1]
                if cur.metadata.get("section") == nxt.metadata.get("section") and (
                    len(cur.page_content) + len(nxt.page_content) + 2 <= self.max_chunk_size
                ):
                    nxt.page_content = cur.page_content + "\n\n" + nxt.page_content
                    i += 1
                    continue
            forward_merged.append(cur)
            i += 1

        # 第二遍：向后合并剩余小 chunk 到 prev（同节同子节）
        merged: List[Document] = []
        for cur in forward_merged:
            if not merged:
                merged.append(cur)
                continue
            prev = merged[-1]
            same_section = cur.metadata.get("section") == prev.metadata.get("section")
            if (
                same_section
                and len(cur.page_content) < self.min_chunk_size
                and len(prev.page_content) + len(cur.page_content) <= self.max_chunk_size
            ):
                prev.page_content += "\n\n" + cur.page_content
            else:
                merged.append(cur)
        return merged


# ── Markdown splitter（通俗讲解 / 学习指南 / 思维导图）──────────────────────

class MarkdownChapterSplitter:
    r"""处理结构整齐的 Markdown：通俗讲解、学习指南、思维导图。

    策略：
    - 按 ``^##\s`` 切大节，>chunk_size 时按 ``^###\s`` 子标题再切。
    - 表格、mermaid、公式块整块保留（保护单元）。
    - 学习指南类内容：识别"自检题 + 答案"对（题号 1-12 在不同段落），合成单 chunk。
    - 章/节标题写入 metadata 但不再依赖编号正则（heading 级别可信）。
    """

    def __init__(
        self,
        max_chunk_size: int = 1500,
        min_chunk_size: int = 200,
        chunk_overlap: int = 120,
        bind_qa_pairs: bool = False,
    ):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.chunk_overlap = chunk_overlap
        self.bind_qa_pairs = bind_qa_pairs

    def split_text(self, text: str, base_metadata: Dict[str, Any]) -> List[Document]:
        if not text.strip():
            return []

        # 学习指南特殊处理：先把题目和答案绑定
        if self.bind_qa_pairs:
            text, qa_chunks = self._extract_qa_pairs(text, base_metadata)
        else:
            qa_chunks = []

        documents: List[Document] = []
        # 按二级标题切大节
        lines = text.split("\n")
        # 找所有 ## 二级标题位置
        section_starts: List[Tuple[int, str]] = []
        for idx, ln in enumerate(lines):
            if re.match(r"^##\s+\S", ln):
                section_starts.append((idx, ln.strip()))

        # 章名（# 一级标题）
        chapter_title = ""
        for ln in lines[:20]:
            m = re.match(r"^#\s+(.+)$", ln.strip())
            if m:
                chapter_title = m.group(1).strip()
                break
        chapter_num = ""
        m_ch = re.search(r"第\s*(\d+)\s*章", chapter_title)
        if m_ch:
            chapter_num = m_ch.group(1)

        if not section_starts:
            # 整篇当一节
            chunks = _split_with_protected_units(text, self.max_chunk_size, self.chunk_overlap)
            for c in chunks:
                documents.append(Document(page_content=c, metadata={
                    **base_metadata,
                    "chapter_num": chapter_num,
                    "chapter_title": chapter_title,
                }))
        else:
            section_starts.append((len(lines), ""))
            for i in range(len(section_starts) - 1):
                start_line, header = section_starts[i]
                end_line = section_starts[i + 1][0]
                block = "\n".join(lines[start_line:end_line]).strip()
                if not block:
                    continue
                section_title = re.sub(r"^##\s+", "", header).strip()
                # 提取 X.Y 编号（如有），并把编号从标题里剥掉避免重复
                section_num = ""
                m_sec = _PAT_SECTION_NUM.match(section_title)
                if m_sec:
                    section_num = m_sec.group(1)
                    section_title = section_title[m_sec.end():].lstrip(" .-—:：").strip() or section_title

                meta = {
                    **base_metadata,
                    "chapter_num": chapter_num,
                    "chapter_title": chapter_title,
                    "section": section_num,
                    "section_title": section_title,
                }
                if len(block) <= self.max_chunk_size:
                    documents.append(Document(page_content=block, metadata=meta))
                else:
                    # 按三级标题再切
                    sub_chunks = self._split_by_h3_or_protected(block, meta)
                    documents.extend(sub_chunks)

        # 小块合并
        documents = self._merge_small_chunks(documents)
        # 再追加 Q&A 整块
        documents.extend(qa_chunks)
        for idx, doc in enumerate(documents):
            doc.metadata["chunk_id"] = idx
            _attach_extracted_meta(doc)
        return documents

    def _split_by_h3_or_protected(self, block: str, meta: Dict[str, Any]) -> List[Document]:
        """节内进一步按 ### 子标题或保护单元切。"""
        lines = block.split("\n")
        h3_starts = [i for i, ln in enumerate(lines) if re.match(r"^###\s+\S", ln)]
        if not h3_starts:
            chunks = _split_with_protected_units(block, self.max_chunk_size, self.chunk_overlap)
            return [Document(page_content=c, metadata=dict(meta)) for c in chunks]

        documents: List[Document] = []
        h3_starts.append(len(lines))
        # 节首段（## 标题到第一个 ###）
        if h3_starts[0] > 0:
            preamble = "\n".join(lines[:h3_starts[0]]).strip()
            if preamble and len(preamble) >= self.min_chunk_size:
                chunks = _split_with_protected_units(preamble, self.max_chunk_size, self.chunk_overlap)
                for c in chunks:
                    documents.append(Document(page_content=c, metadata=dict(meta)))

        for i in range(len(h3_starts) - 1):
            start = h3_starts[i]
            end = h3_starts[i + 1]
            sub_block = "\n".join(lines[start:end]).strip()
            if not sub_block:
                continue
            sub_meta = dict(meta)
            sub_title = re.sub(r"^###\s+", "", lines[start]).strip()
            sub_meta["subsection_title"] = sub_title
            if len(sub_block) <= self.max_chunk_size:
                documents.append(Document(page_content=sub_block, metadata=sub_meta))
            else:
                chunks = _split_with_protected_units(sub_block, self.max_chunk_size, self.chunk_overlap)
                for c in chunks:
                    documents.append(Document(page_content=c, metadata=dict(sub_meta)))
        return documents

    def _merge_small_chunks(self, documents: List[Document]) -> List[Document]:
        if not documents:
            return []
        merged: List[Document] = [documents[0]]
        for cur in documents[1:]:
            prev = merged[-1]
            same_section = cur.metadata.get("section") == prev.metadata.get("section")
            if (
                same_section
                and len(cur.page_content) < self.min_chunk_size
                and len(prev.page_content) + len(cur.page_content) <= self.max_chunk_size
            ):
                prev.page_content += "\n\n" + cur.page_content
            else:
                merged.append(cur)
        return merged

    def _extract_qa_pairs(
        self, text: str, base_metadata: Dict[str, Any]
    ) -> Tuple[str, List[Document]]:
        """识别学习指南的"自检题 + 参考答案"对，绑定为单 chunk。

        题面识别：`**1.（填空）**` / `**1.（单选）**` / `**1.（约 100 字）**` 等。
        答案识别：`### 基础题答案` / `### 理论题答案` / `### 实战题答案` 之后的 `**1.** ...` 段。
        """
        qa_documents: List[Document] = []

        # 找题面
        question_pat = re.compile(
            r"^\*\*(\d+)[.．]\s*[（(](填空|单选|多选|案例分析|约\s*\d+\s*字|约\s*\d+字)[)）]\*\*\s*(.*)",
            re.MULTILINE,
        )
        questions: Dict[str, str] = {}
        for m in question_pat.finditer(text):
            qid = m.group(1)
            # 题面：从 m.start() 到下一个题号或答案块或 `## ` 标题
            start = m.start()
            # 往后找终止点
            tail = text[m.end():]
            stop_match = re.search(r"^\*\*\d+[.．]\s*[（(]|^##\s|^### ", tail, re.MULTILINE)
            end = m.end() + (stop_match.start() if stop_match else len(tail))
            questions[qid] = text[start:end].strip()

        # 找答案：在 "### 基础题答案"/"### 理论题答案"/"### 实战题答案" 之后
        answers: Dict[str, str] = {}
        answer_block_pat = re.compile(
            r"^###\s+(基础题|理论题|实战题|参考答案|自检题答案).*$", re.MULTILINE
        )
        for m_block in answer_block_pat.finditer(text):
            block_start = m_block.end()
            tail = text[block_start:]
            next_h2 = re.search(r"^##\s", tail, re.MULTILINE)
            block_end = block_start + (next_h2.start() if next_h2 else len(tail))
            block = text[block_start:block_end]
            # 在块内提取 `1. **xxx**` 或 `**1.** xxx` 形式的编号答案
            ans_pat = re.compile(
                r"(?:^|\n)\s*(?:\*\*(\d+)[.．]\*\*|(\d+)[.．])\s+",
                re.MULTILINE,
            )
            ans_matches = list(ans_pat.finditer(block))
            for i, ma in enumerate(ans_matches):
                qid = ma.group(1) or ma.group(2)
                if qid in answers:
                    continue
                ans_start = ma.start()
                ans_end = ans_matches[i + 1].start() if i + 1 < len(ans_matches) else len(block)
                answers[qid] = block[ans_start:ans_end].strip()

        # 合成 Q&A chunk
        for qid in sorted(questions.keys(), key=int):
            q_text = questions[qid]
            a_text = answers.get(qid, "")
            content = f"【自检题 {qid}】\n{q_text}"
            if a_text:
                content += f"\n\n【参考答案】\n{a_text}"
            meta = {
                **base_metadata,
                "is_qa_pair": True,
                "question_id": qid,
            }
            qa_documents.append(Document(page_content=content, metadata=meta))

        return text, qa_documents
