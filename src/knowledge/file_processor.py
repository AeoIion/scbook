# -*- coding: utf-8 -*-
"""书本知识库文件解析。

只处理 markdown 文件。原文 OCR 与通俗讲解使用同一个读取器，分块时由不同 splitter 处理。
"""
import os
import re
from typing import Any, Dict, Tuple


def _read_text(file_path: str) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            with open(file_path, "r", encoding=encoding, errors="replace") as f:
                return f.read()
        except Exception:
            continue
    return ""


def extract_book_chapter(
    file_path: str, source_type: str
) -> Tuple[str, Dict[str, Any]]:
    """读取一份书本相关的 markdown 文件并构造基础 metadata。

    source_type:
      - "ocr_original"   chapters/ch*.md，OCR 原文，将由 OriginalChapterSplitter 处理
      - "explained"      chapters_explained/ch*.md，通俗讲解
      - "study_guide"    学习指南.md，含自检题
      - "mindmap"        总思维导图.md
    """
    raw = _read_text(file_path)
    if not raw:
        return "", {}

    filename = os.path.basename(file_path)
    stem = os.path.splitext(filename)[0]

    # 推断章号
    chapter_num = None
    chapter_title = None
    m_filename = re.match(r"^ch(\d+)", stem, re.IGNORECASE)
    if m_filename:
        chapter_num = m_filename.group(1)
    # 从首部内容里抓真章名
    head = raw[:2000]
    m_in_text = re.search(r"^#{1,3}\s+第\s*(\d+)\s*章\s*(.*)$", head, re.MULTILINE)
    if m_in_text:
        chapter_num = m_in_text.group(1)
        chapter_title = m_in_text.group(2).strip()
    if not chapter_title:
        # 用文件名（如 "ch3" 或 "学习指南_..."）作为兜底
        chapter_title = stem

    metadata: Dict[str, Any] = {
        "doc_title": "商业地产决策理论与战略实践",
        "source_file": filename,
        "file_path": file_path,
        "source_type": source_type,
        "chapter_num": chapter_num,
        "chapter_title": chapter_title,
    }
    return raw, metadata
