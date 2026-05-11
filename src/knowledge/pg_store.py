# -*- coding: utf-8 -*-
"""PostgreSQL + pgvector 向量数据库封装。"""
import json
import time
from contextlib import contextmanager
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import psycopg
from psycopg.rows import dict_row
from loguru import logger

from ..config import Config, _sanitize_text, _parse_date, _vector_to_pgvector_literal
from .jieba_utils import tokenize_for_fts, build_tsquery


class PgVectorStore:
    def __init__(self, config: Config = None):
        self.config = config or Config()

    def _dsn(self) -> str:
        parts = [
            f"host={Config.PG_HOST}",
            f"port={Config.PG_PORT}",
            f"dbname={Config.PG_DB}",
            f"user={Config.PG_USER}",
        ]
        if Config.PG_PASSWORD:
            parts.append(f"password={Config.PG_PASSWORD}")
        return " ".join(parts)

    @contextmanager
    def _connect(self):
        with psycopg.connect(self._dsn(), row_factory=dict_row) as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute("LOAD 'vector';")
            except Exception:
                pass
            yield conn

    @contextmanager
    def _connect_autocommit(self):
        with psycopg.connect(self._dsn(), row_factory=dict_row, autocommit=True) as conn:
            try:
                with conn.cursor() as cur:
                    cur.execute("LOAD 'vector';")
            except Exception:
                pass
            yield conn

    def ensure_schema(self):
        """建表、建索引（幂等）。"""
        table = Config.PG_TABLE
        dim = Config.EMBEDDING_DIM
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        id BIGSERIAL PRIMARY KEY,
                        kb_id TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        source TEXT,
                        chunk_id INTEGER NOT NULL DEFAULT 0,
                        content TEXT NOT NULL,
                        content_tokens TEXT,
                        content_fts tsvector GENERATED ALWAYS AS (
                            to_tsvector('simple', coalesce(content_tokens, ''))
                        ) STORED,
                        chapter TEXT,
                        article TEXT,
                        item TEXT,
                        doc_number TEXT,
                        doc_title TEXT,
                        issue_date DATE,
                        metadata JSONB,
                        embedding vector({dim}) NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                    );
                """)
                cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_kb_file_idx ON {table} (kb_id, file_path);")
                cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_issue_date_idx ON {table} (issue_date);")
                cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_fts_idx ON {table} USING GIN(content_fts);")
            conn.commit()

        index_type = Config.PG_VECTOR_INDEX_TYPE
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SET LOCAL maintenance_work_mem = '512MB';")
                cur.execute("SET LOCAL max_parallel_maintenance_workers = 0;")
                if index_type == "hnsw":
                    cur.execute(f"""
                        CREATE INDEX IF NOT EXISTS {table}_embedding_hnsw_idx
                        ON {table} USING hnsw (embedding vector_l2_ops)
                        WITH (m = {Config.PG_HNSW_M}, ef_construction = {Config.PG_HNSW_EF_CONSTRUCTION});
                    """)
                else:
                    cur.execute(f"""
                        CREATE INDEX IF NOT EXISTS {table}_embedding_ivfflat_idx
                        ON {table} USING ivfflat (embedding vector_l2_ops)
                        WITH (lists = {Config.PG_IVFFLAT_LISTS});
                    """)
            conn.commit()
        logger.info(f"数据库 schema 已就绪（表={table}, dim={dim}, index={index_type}）")

    def upsert_chunks(
        self,
        kb_id: str,
        file_path: str,
        source: str,
        documents: List[Any],
        embeddings: np.ndarray,
    ):
        """插入 chunks（先删除同 file_path 旧数据）。"""
        table = Config.PG_TABLE
        file_path = _sanitize_text(file_path) or ""
        source = _sanitize_text(source) or ""

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"DELETE FROM {table} WHERE kb_id=%s AND file_path=%s;",
                    (kb_id, file_path),
                )
                rows = []
                for idx, (doc, vec) in enumerate(zip(documents, embeddings)):
                    md = doc.metadata or {}
                    tokens_src = _sanitize_text(doc.page_content) or ""
                    content_tokens = tokenize_for_fts(tokens_src)
                    rows.append((
                        kb_id,
                        file_path,
                        source,
                        int(md.get("chunk_id", idx)),
                        _sanitize_text(doc.page_content) or "",
                        content_tokens,
                        _sanitize_text(md.get("chapter")),
                        _sanitize_text(md.get("article")),
                        _sanitize_text(md.get("item")),
                        _sanitize_text(md.get("doc_number")),
                        _sanitize_text(md.get("doc_title")),
                        _parse_date(md.get("issue_date")),
                        json.dumps(md, ensure_ascii=False),
                        _vector_to_pgvector_literal(vec),
                    ))
                sql = f"""
                    INSERT INTO {table} (
                        kb_id, file_path, source, chunk_id,
                        content, content_tokens,
                        chapter, article, item,
                        doc_number, doc_title, issue_date, metadata, embedding
                    ) VALUES (
                        %s,%s,%s,%s,
                        %s,%s,
                        %s,%s,%s,
                        %s,%s,%s,%s,(%s)::vector
                    );
                """
                batch_size = Config.PG_WRITE_BATCH_SIZE
                for i in range(0, len(rows), batch_size):
                    cur.executemany(sql, rows[i: i + batch_size])
            conn.commit()

    def vector_search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        kb_ids: Optional[List[str]] = None,
        trace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """向量检索，返回 top_k 条（含 id, kb_id, file_path, chunk_id, score）。"""
        table = Config.PG_TABLE
        qvec_literal = _vector_to_pgvector_literal(query_vector)
        t0 = time.perf_counter()

        with self._connect() as conn:
            with conn.cursor() as cur:
                index_type = Config.PG_VECTOR_INDEX_TYPE
                cur.execute("SET LOCAL enable_seqscan = off;")
                if index_type == "hnsw":
                    cur.execute(f"SET LOCAL hnsw.ef_search = {Config.PG_HNSW_EF_SEARCH};")
                else:
                    cur.execute(f"SET LOCAL ivfflat.probes = {Config.PG_IVFFLAT_PROBES};")

                if kb_ids:
                    placeholders = ','.join(['%s'] * len(kb_ids))
                    sql = f"""
                        SELECT id, kb_id, file_path, source, chunk_id,
                               (embedding <-> (%s)::vector) AS score
                        FROM {table}
                        WHERE kb_id IN ({placeholders})
                        ORDER BY embedding <-> (%s)::vector
                        LIMIT %s;
                    """
                    params = [qvec_literal, *kb_ids, qvec_literal, top_k]
                else:
                    sql = f"""
                        SELECT id, kb_id, file_path, source, chunk_id,
                               (embedding <-> (%s)::vector) AS score
                        FROM {table}
                        ORDER BY embedding <-> (%s)::vector
                        LIMIT %s;
                    """
                    params = [qvec_literal, qvec_literal, top_k]

                cur.execute(sql, params)
                rows = cur.fetchall() or []

        ms = (time.perf_counter() - t0) * 1000
        logger.info(f"[trace={trace_id}] vector_search | rows={len(rows)} | ms={ms:.1f}")
        return rows

    def keyword_search(
        self,
        keywords: List[str],
        top_k: int,
        kb_ids: Optional[List[str]] = None,
        trace_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """FTS 关键词检索，返回 top_k 条（score 为 ts_rank_cd，越大越好）。"""
        if not keywords:
            return []
        tsquery_str = build_tsquery(keywords)
        if not tsquery_str:
            return []

        table = Config.PG_TABLE
        t0 = time.perf_counter()

        with self._connect() as conn:
            with conn.cursor() as cur:
                # Step1: GIN 索引命中 id
                gin_sql = f"""
                    SELECT id FROM {table}
                    WHERE content_fts @@ to_tsquery('simple', %s)
                    LIMIT 5000
                """
                cur.execute(gin_sql, [tsquery_str])
                gin_rows = cur.fetchall() or []
                if not gin_rows:
                    return []
                gin_ids = [r["id"] for r in gin_rows]

                # Step2: scope 过滤 + 评分
                if kb_ids:
                    placeholders = ','.join(['%s'] * len(kb_ids))
                    sql2 = f"""
                        SELECT id, kb_id, file_path, source, chunk_id,
                               ts_rank_cd(content_fts, to_tsquery('simple', %s)) AS score
                        FROM {table}
                        WHERE id = ANY(%s) AND kb_id IN ({placeholders})
                        ORDER BY score DESC
                        LIMIT %s;
                    """
                    cur.execute(sql2, [tsquery_str, gin_ids, *kb_ids, top_k])
                else:
                    sql2 = f"""
                        SELECT id, kb_id, file_path, source, chunk_id,
                               ts_rank_cd(content_fts, to_tsquery('simple', %s)) AS score
                        FROM {table}
                        WHERE id = ANY(%s)
                        ORDER BY score DESC
                        LIMIT %s;
                    """
                    cur.execute(sql2, [tsquery_str, gin_ids, top_k])
                rows = cur.fetchall() or []

        ms = (time.perf_counter() - t0) * 1000
        logger.info(f"[trace={trace_id}] keyword_search | tsquery={tsquery_str!r} | rows={len(rows)} | ms={ms:.1f}")
        return rows

    def fetch_chunks_by_ids(self, ids: List[int]) -> Dict[int, Dict[str, Any]]:
        """批量按 id 取完整 chunk 内容。"""
        if not ids:
            return {}
        table = Config.PG_TABLE
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, kb_id, file_path, source, chunk_id, content,
                           doc_number, doc_title, issue_date, chapter, article, metadata
                    FROM {table}
                    WHERE id = ANY(%s);
                    """,
                    (ids,),
                )
                rows = cur.fetchall() or []
        return {int(r["id"]): r for r in rows}

    def hybrid_search(
        self,
        query_vector: np.ndarray,
        keywords: List[str],
        top_k: int,
        kb_ids: Optional[List[str]] = None,
        trace_id: Optional[str] = None,
        vector_top_k: Optional[int] = None,
        keyword_top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """向量检索 + 关键词检索，RRF 融合后取 top_k，再批量拉取 content。"""
        rrf_k = Config.RRF_K
        vec_top = vector_top_k or max(top_k, Config.SEARCH_TOP_K)
        kw_top = keyword_top_k if keyword_top_k is not None else (Config.KEYWORD_SEARCH_TOP_K if Config.KEYWORD_SEARCH_ENABLED else 0)
        if not Config.KEYWORD_SEARCH_ENABLED:
            kw_top = 0

        vec_rows = self.vector_search(query_vector, vec_top, kb_ids, trace_id)
        kw_rows = self.keyword_search(keywords, kw_top, kb_ids, trace_id) if kw_top else []

        # RRF 融合
        rrf: Dict[int, float] = {}
        for rank, row in enumerate(vec_rows, 1):
            rid = int(row["id"])
            rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, row in enumerate(kw_rows, 1):
            rid = int(row["id"])
            rrf[rid] = rrf.get(rid, 0.0) + 1.0 / (rrf_k + rank)

        sorted_ids = sorted(rrf, key=lambda x: -rrf[x])[:top_k]
        chunks = self.fetch_chunks_by_ids(sorted_ids)

        results = []
        for rid in sorted_ids:
            chunk = chunks.get(rid)
            if chunk:
                chunk = dict(chunk)
                chunk["rrf_score"] = rrf[rid]
                results.append(chunk)
        return results

    def file_exists(self, kb_id: str, file_path: str) -> bool:
        """Return whether a knowledge-base file already has stored chunks."""
        table = Config.PG_TABLE
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT 1 FROM {table} WHERE kb_id=%s AND file_path=%s LIMIT 1;",
                    (kb_id, file_path),
                )
                return cur.fetchone() is not None

    def get_stats(self) -> Dict[str, int]:
        """返回各 kb_id 的 chunk 数量统计。"""
        table = Config.PG_TABLE
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT kb_id, COUNT(*) AS cnt FROM {table} GROUP BY kb_id ORDER BY kb_id;")
                rows = cur.fetchall() or []
        return {r["kb_id"]: int(r["cnt"]) for r in rows}

    def list_chapters(self, kb_id: str = "kb_raw") -> List[Dict[str, Any]]:
        """返回该 kb 下去重的 chapter 列表（带每个章节的 chunk 计数）。"""
        table = Config.PG_TABLE
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT chapter, COUNT(*) AS cnt
                    FROM {table}
                    WHERE kb_id = %s AND chapter IS NOT NULL AND chapter <> ''
                    GROUP BY chapter
                    ORDER BY chapter;
                    """,
                    (kb_id,),
                )
                rows = cur.fetchall() or []
        # 章节标题如 "第1章 ..." / "第10章 ..."，按数字而非字典序排
        def _chapter_num(name: str) -> int:
            import re as _re
            m = _re.search(r"第\s*(\d+)\s*章", name or "")
            return int(m.group(1)) if m else 999
        rows.sort(key=lambda r: (_chapter_num(r["chapter"]), r["chapter"] or ""))
        return [{"chapter": r["chapter"], "count": int(r["cnt"])} for r in rows]

    def sample_chunks_by_chapters(
        self,
        chapters: List[str],
        sample_size: int,
        kb_id: str = "kb_raw",
        min_content_len: int = 200,
    ) -> List[Dict[str, Any]]:
        """从给定章节列表中随机抽 sample_size 个 chunk（按 PG random()）。

        过滤掉过短的 chunk（如 OCR 噪声/空段），保证抽到的内容足以出题。
        """
        if not chapters or sample_size <= 0:
            return []
        table = Config.PG_TABLE
        placeholders = ','.join(['%s'] * len(chapters))
        sql = f"""
            SELECT id, kb_id, file_path, source, chunk_id, content,
                   chapter, article, doc_title, metadata
            FROM {table}
            WHERE kb_id = %s
              AND chapter IN ({placeholders})
              AND char_length(content) >= %s
            ORDER BY random()
            LIMIT %s;
        """
        params = [kb_id, *chapters, min_content_len, sample_size]
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                rows = cur.fetchall() or []
        return [dict(r) for r in rows]
