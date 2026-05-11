# -*- coding: utf-8 -*-
import os
import re
from datetime import date, datetime
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()


class Config:
    # ── 服务地址 ──────────────────────────────────────────────────────────────
    LLM_API_URL = os.getenv("LLM_API_URL", "http://127.0.0.1:8000/v1/chat/completions")
    LLM_MODEL_ID = os.getenv("LLM_MODEL_ID", "llm")
    LLM_API_KEY = os.getenv("LLM_API_KEY", "")  # OpenAI/DeepSeek 等需要鉴权时填；本地 vLLM 留空
    EMBEDDING_API_URL = os.getenv("EMBEDDING_API_URL", "http://127.0.0.1:8001/embed")
    RERANK_API_URL = os.getenv("RERANK_API_URL", "http://127.0.0.1:8002/rerank")

    # ── PostgreSQL + pgvector ─────────────────────────────────────────────────
    PG_HOST = os.getenv("PG_HOST", "127.0.0.1")
    PG_PORT = int(os.getenv("PG_PORT", "5434"))
    PG_DB = os.getenv("PG_DB", "scbook")
    PG_USER = os.getenv("PG_USER", "scbook_user")
    PG_PASSWORD = os.getenv("PG_PASSWORD", "your_strong_password")
    PG_TABLE = os.getenv("PG_TABLE", "scbook_chunks")
    PG_WRITE_BATCH_SIZE = int(os.getenv("PG_WRITE_BATCH_SIZE", "200"))

    # pgvector 索引
    PG_VECTOR_INDEX_TYPE = os.getenv("PG_VECTOR_INDEX_TYPE", "hnsw").strip().lower()
    PG_HNSW_M = int(os.getenv("PG_HNSW_M", "16"))
    PG_HNSW_EF_CONSTRUCTION = int(os.getenv("PG_HNSW_EF_CONSTRUCTION", "64"))
    PG_HNSW_EF_SEARCH = int(os.getenv("PG_HNSW_EF_SEARCH", "64"))
    PG_IVFFLAT_LISTS = int(os.getenv("PG_IVFFLAT_LISTS", "256"))
    PG_IVFFLAT_PROBES = int(os.getenv("PG_IVFFLAT_PROBES", "10"))
    PG_DROP_UNUSED_VECTOR_INDEX = os.getenv("PG_DROP_UNUSED_VECTOR_INDEX", "false").lower() in ("true", "1")
    PG_PREFILTER_EXACT_MAX_ROWS = int(os.getenv("PG_PREFILTER_EXACT_MAX_ROWS", "50000"))
    PG_INCLUDE_UNDATED_WHEN_DATE_FILTER = os.getenv("PG_INCLUDE_UNDATED_WHEN_DATE_FILTER", "true").lower() in ("true", "1")

    # ── Embedding 参数 ────────────────────────────────────────────────────────
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

    # ── 检索参数 ──────────────────────────────────────────────────────────────
    SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "10"))
    SEARCH_CANDIDATE_TOP_K = int(os.getenv("SEARCH_CANDIDATE_TOP_K", "128"))
    FINAL_RESULT_TOP_K = int(os.getenv("FINAL_RESULT_TOP_K", "16"))
    KEYWORD_SEARCH_ENABLED = os.getenv("KEYWORD_SEARCH_ENABLED", "true").lower() in ("true", "1")
    KEYWORD_SEARCH_TOP_K = int(os.getenv("KEYWORD_SEARCH_TOP_K", "20"))
    RRF_K = int(os.getenv("RRF_K", "60"))

    # Rerank
    USE_RERANK = os.getenv("USE_RERANK", "true").lower() in ("true", "1")
    RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))
    RERANK_BATCH_SIZE = int(os.getenv("RERANK_BATCH_SIZE", "32"))

    # ── 多跳检索参数 ──────────────────────────────────────────────────────────
    SEARCH_MAX_HOPS = int(os.getenv("SEARCH_MAX_HOPS", "3"))
    MAX_COMPRESSED_CHARS = int(os.getenv("MAX_COMPRESSED_CHARS", "2000"))

    # ── Agent 模式开关 ────────────────────────────────────────────────────────
    # USE_AGENT_FLOW=1 时，/chat 走单 Agent + 工具调用路径；否则走旧的多段式
    USE_AGENT_FLOW = os.getenv("USE_AGENT_FLOW", "0").strip().lower() in ("1", "true", "yes")
    # AGENT_ENABLE_THINKING=1 时，agent 流程允许 LLM 进入推理模式（reasoning_content）
    # 推理 token 不可见，但能显著提升模型决策质量（"该不该搜"、"够不够"）
    AGENT_ENABLE_THINKING = os.getenv("AGENT_ENABLE_THINKING", "1").strip().lower() in ("1", "true", "yes")
    # 推理打开后单次调用预算需要相应放大，避免 content 被推理挤空
    AGENT_MAX_TOKENS = int(os.getenv("AGENT_MAX_TOKENS", "8000"))

    # ── LLM 生成参数 ──────────────────────────────────────────────────────────
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
    LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))

    # ── 知识库路径 ───────────────────────────────────────────────────────────
    # KB_ROOT 是书本素材根目录（包含 chapters/, chapters_explained/, 学习指南.md, 思维导图.md）
    # 默认 search/ 的父目录（开发环境）；部署时可通过环境变量覆盖
    KB_ROOT = os.getenv("KB_ROOT", "")
    KB_RAW_DIR = os.getenv("KB_RAW_DIR", "chapters")
    KB_EXPLAINED_DIR = os.getenv("KB_EXPLAINED_DIR", "chapters_explained")
    KB_STUDY_GUIDE = os.getenv("KB_STUDY_GUIDE", "学习指南_商业地产决策理论与战略实践.md")
    KB_MINDMAP = os.getenv("KB_MINDMAP", "00_总思维导图.md")

    # 分块参数
    CHUNK_SIZE_MAX = int(os.getenv("CHUNK_SIZE_MAX", "1500"))
    CHUNK_SIZE_MIN = int(os.getenv("CHUNK_SIZE_MIN", "200"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))


def _sanitize_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(value).replace("\x00", "")


def _parse_date(value: Any) -> Optional[date]:
    if value is None:
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    s = str(value).strip()
    if not s:
        return None
    m = re.search(r'(\d{4})[年\-/\.](\d{1,2})[月\-/\.](\d{1,2})', s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    return None


def _vector_to_pgvector_literal(vec: Any) -> str:
    import numpy as np
    if isinstance(vec, np.ndarray):
        flat = vec.reshape(-1).tolist()
    else:
        flat = list(vec)
    return '[' + ','.join(f'{float(x):.10f}' for x in flat) + ']'


def _strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = cleaned.replace("<think>", "").replace("</think>", "")
    return cleaned.strip()
