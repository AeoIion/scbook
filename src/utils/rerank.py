# -*- coding: utf-8 -*-
"""Rerank API wrapper."""
import asyncio
from typing import List

import httpx
from loguru import logger

from ..config import Config


def _normalize_scores(results, size: int) -> List[float]:
    scores = [0.0] * size
    for item in results or []:
        try:
            scores[int(item["index"])] = float(item["score"])
        except Exception:
            continue
    return scores


def _chunks(items: List[str], size: int):
    size = max(1, size)
    for idx in range(0, len(items), size):
        yield idx, items[idx:idx + size]


def rerank(query: str, texts: List[str]) -> List[float]:
    if not texts:
        return []

    scores = [0.0] * len(texts)
    batch_size = max(1, Config.RERANK_BATCH_SIZE)
    try:
        with httpx.Client(timeout=60) as client:
            for start, batch in _chunks(texts, batch_size):
                resp = client.post(Config.RERANK_API_URL, json={"query": query, "texts": batch})
                resp.raise_for_status()
                batch_scores = _normalize_scores(resp.json(), len(batch))
                scores[start:start + len(batch)] = batch_scores
        return scores
    except Exception as exc:
        logger.error(f"Rerank 请求失败: {exc}")
        return [0.0] * len(texts)


async def rerank_async(query: str, texts: List[str]) -> List[float]:
    if not texts:
        return []

    scores = [0.0] * len(texts)
    batch_size = max(1, Config.RERANK_BATCH_SIZE)

    async def _fetch(client: httpx.AsyncClient, start: int, batch: List[str]):
        resp = await client.post(Config.RERANK_API_URL, json={"query": query, "texts": batch})
        resp.raise_for_status()
        return start, _normalize_scores(resp.json(), len(batch))

    try:
        async with httpx.AsyncClient(timeout=60) as client:
            tasks = [_fetch(client, start, batch) for start, batch in _chunks(texts, batch_size)]
            for start, batch_scores in await asyncio.gather(*tasks):
                scores[start:start + len(batch_scores)] = batch_scores
        return scores
    except Exception as exc:
        logger.error(f"Rerank 请求失败: {exc}")
        return [0.0] * len(texts)
