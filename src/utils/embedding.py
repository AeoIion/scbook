# -*- coding: utf-8 -*-
"""Embedding API 封装。"""
from typing import List

import httpx
import numpy as np
from loguru import logger

from ..config import Config


def _normalize_vectors(data):
    if not data:
        return []
    if isinstance(data[0], float):
        return [data]
    return data


_EMBED_MAX_CHARS = 2000   # 单条文本最大字符数，超出则截断（避免 embedding 服务 424）


def _truncate_for_embed(texts: List[str]) -> List[str]:
    return [t[:_EMBED_MAX_CHARS] if len(t) > _EMBED_MAX_CHARS else t for t in texts]


def embed_texts(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, Config.EMBEDDING_DIM), dtype=np.float32)

    all_vecs = []
    batch_size = Config.EMBEDDING_BATCH_SIZE
    with httpx.Client(timeout=120) as client:
        for idx in range(0, len(texts), batch_size):
            batch = _truncate_for_embed(texts[idx:idx + batch_size])
            try:
                resp = client.post(Config.EMBEDDING_API_URL, json={"inputs": batch})
                resp.raise_for_status()
                all_vecs.extend(_normalize_vectors(resp.json()))
            except Exception as exc:
                logger.error(f"Embedding 请求失败 batch={idx // batch_size}: {exc}")
                raise
    return np.array(all_vecs, dtype=np.float32)


async def embed_texts_async(texts: List[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, Config.EMBEDDING_DIM), dtype=np.float32)

    all_vecs = []
    batch_size = Config.EMBEDDING_BATCH_SIZE
    async with httpx.AsyncClient(timeout=120) as client:
        for idx in range(0, len(texts), batch_size):
            batch = _truncate_for_embed(texts[idx:idx + batch_size])
            try:
                resp = await client.post(Config.EMBEDDING_API_URL, json={"inputs": batch})
                resp.raise_for_status()
                all_vecs.extend(_normalize_vectors(resp.json()))
            except Exception as exc:
                logger.error(f"Embedding 请求失败 batch={idx // batch_size}: {exc}")
                raise
    return np.array(all_vecs, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]


async def embed_query_async(text: str) -> np.ndarray:
    return (await embed_texts_async([text]))[0]
