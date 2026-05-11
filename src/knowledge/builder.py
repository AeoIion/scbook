# -*- coding: utf-8 -*-
"""知识库索引构建器：扫描书本素材，分块、Embedding、写入 pgvector。

两个 KB：
- kb_raw       原文 OCR：chapters/ch1.md ~ ch7.md
- kb_explained 合并的导读：chapters_explained/ + 学习指南 + 思维导图
"""
import os
from typing import List, Optional

import numpy as np
from loguru import logger

from ..config import Config
from ..utils.embedding import embed_texts
from .file_processor import extract_book_chapter
from .pg_store import PgVectorStore
from .text_splitter import (
    Document,
    MarkdownChapterSplitter,
    OriginalChapterSplitter,
)


class KnowledgeBaseBuilder:
    def __init__(self, project_root: Optional[str] = None):
        # 优先级: 显式参数 > Config.KB_ROOT 环境变量 > search/ 父目录（开发默认）
        if project_root:
            self.project_root = project_root
        elif Config.KB_ROOT:
            self.project_root = Config.KB_ROOT
        else:
            self.project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
            # 该路径指向 search/，向上一层是书本根
            self.project_root = os.path.dirname(self.project_root)
        self.store = PgVectorStore()
        self.original_splitter = OriginalChapterSplitter(
            max_chunk_size=Config.CHUNK_SIZE_MAX,
            min_chunk_size=Config.CHUNK_SIZE_MIN,
            chunk_overlap=Config.CHUNK_OVERLAP,
        )
        self.markdown_splitter = MarkdownChapterSplitter(
            max_chunk_size=Config.CHUNK_SIZE_MAX,
            min_chunk_size=Config.CHUNK_SIZE_MIN,
            chunk_overlap=Config.CHUNK_OVERLAP,
        )
        self.guide_splitter = MarkdownChapterSplitter(
            max_chunk_size=Config.CHUNK_SIZE_MAX,
            min_chunk_size=Config.CHUNK_SIZE_MIN,
            chunk_overlap=Config.CHUNK_OVERLAP,
            bind_qa_pairs=True,
        )

    def build_all(self, skip_existing: bool = False):
        logger.info("== 开始构建商业地产书本知识库 ==")
        self.store.ensure_schema()
        self.build_kb_raw(skip_existing=skip_existing)
        self.build_kb_explained(skip_existing=skip_existing)
        stats = self.store.get_stats()
        logger.info(f"== 知识库构建完成 | 统计: {stats} ==")
        return stats

    # ── KB_RAW: 原文 chapters/ ──────────────────────────────────────────────

    def build_kb_raw(self, skip_existing: bool = False):
        kb_dir = os.path.join(self.project_root, Config.KB_RAW_DIR)
        if not os.path.isdir(kb_dir):
            logger.warning(f"kb_raw 目录不存在: {kb_dir}")
            return

        # 只处理 ch1.md ~ ch7.md（ch0 是前言目录，OCR 噪声多且无问答价值）
        chapter_files = []
        for fname in sorted(os.listdir(kb_dir)):
            if not fname.lower().endswith(".md"):
                continue
            if not fname.lower().startswith("ch"):
                continue
            # 跳过 ch0 前言目录
            if fname.lower().startswith("ch0"):
                continue
            chapter_files.append(os.path.join(kb_dir, fname))

        logger.info(f"kb_raw: 找到 {len(chapter_files)} 个章节文件")
        for fpath in chapter_files:
            self._process_file(
                fpath=fpath,
                kb_id="kb_raw",
                source_type="ocr_original",
                splitter=self.original_splitter,
                skip_existing=skip_existing,
            )

    # ── KB_EXPLAINED: 通俗讲解 + 学习指南 + 思维导图 ────────────────────────

    def build_kb_explained(self, skip_existing: bool = False):
        # 1. chapters_explained/ch1.md ~ ch7.md
        ex_dir = os.path.join(self.project_root, Config.KB_EXPLAINED_DIR)
        if os.path.isdir(ex_dir):
            ex_files = []
            for fname in sorted(os.listdir(ex_dir)):
                if fname.lower().endswith(".md"):
                    ex_files.append(os.path.join(ex_dir, fname))
            logger.info(f"kb_explained: 通俗讲解 {len(ex_files)} 个文件")
            for fpath in ex_files:
                self._process_file(
                    fpath=fpath,
                    kb_id="kb_explained",
                    source_type="explained",
                    splitter=self.markdown_splitter,
                    skip_existing=skip_existing,
                )
        else:
            logger.warning(f"kb_explained 目录不存在: {ex_dir}")

        # 2. 学习指南
        guide_path = os.path.join(self.project_root, Config.KB_STUDY_GUIDE)
        if os.path.isfile(guide_path):
            self._process_file(
                fpath=guide_path,
                kb_id="kb_explained",
                source_type="study_guide",
                splitter=self.guide_splitter,
                skip_existing=skip_existing,
            )
        else:
            logger.warning(f"学习指南不存在: {guide_path}")

        # 3. 总思维导图
        mindmap_path = os.path.join(self.project_root, Config.KB_MINDMAP)
        if os.path.isfile(mindmap_path):
            self._process_file(
                fpath=mindmap_path,
                kb_id="kb_explained",
                source_type="mindmap",
                splitter=self.markdown_splitter,
                skip_existing=skip_existing,
            )
        else:
            logger.warning(f"思维导图不存在: {mindmap_path}")

    # ── 通用处理 ────────────────────────────────────────────────────────────

    def _process_file(
        self,
        fpath: str,
        kb_id: str,
        source_type: str,
        splitter,
        skip_existing: bool,
    ):
        rel_path = os.path.relpath(fpath, self.project_root).replace("\\", "/")
        try:
            if skip_existing and self.store.file_exists(kb_id, rel_path):
                logger.info(f"跳过已存在: {rel_path}")
                return
            text, base_meta = extract_book_chapter(fpath, source_type=source_type)
            if not text or not text.strip():
                logger.warning(f"空文件: {rel_path}")
                return
            documents = splitter.split_text(text, base_metadata=base_meta)
            if not documents:
                logger.warning(f"未产出任何 chunk: {rel_path}")
                return
            self._embed_and_store(
                documents,
                kb_id=kb_id,
                file_path=rel_path,
                source=base_meta.get("chapter_title") or os.path.basename(fpath),
            )
            logger.info(f"{kb_id}: {rel_path} -> {len(documents)} chunks")
        except Exception as e:
            logger.exception(f"处理失败 {fpath}: {e}")

    def _embed_and_store(
        self,
        documents: List[Document],
        kb_id: str,
        file_path: str,
        source: str,
    ):
        # 把 splitter 产出的书本原生字段（chapter_num / section / subsection）
        # 映射到 pg_store 期望的 legacy 列（chapter / article / item），保持 schema 兼容。
        for doc in documents:
            md = doc.metadata
            if md.get("chapter_num") and not md.get("chapter"):
                md["chapter"] = f"第{md['chapter_num']}章 {md.get('chapter_title') or ''}".strip()
            if md.get("section") and not md.get("article"):
                md["article"] = f"{md['section']} {md.get('section_title') or ''}".strip()
            if md.get("subsection") and not md.get("item"):
                md["item"] = f"{md['subsection']} {md.get('subsection_title') or ''}".strip()
            if not md.get("doc_title"):
                md["doc_title"] = "商业地产决策理论与战略实践"

        texts = [doc.page_content for doc in documents]
        batch_size = Config.EMBEDDING_BATCH_SIZE
        all_vecs: List[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            vecs = embed_texts(batch)
            all_vecs.append(vecs)
        embeddings = (
            np.concatenate(all_vecs, axis=0)
            if all_vecs
            else np.empty((0, Config.EMBEDDING_DIM))
        )
        self.store.upsert_chunks(
            kb_id=kb_id,
            file_path=file_path,
            source=source,
            documents=documents,
            embeddings=embeddings,
        )
