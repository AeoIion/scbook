# -*- coding: utf-8 -*-
"""概念理论问答流。"""
from typing import AsyncIterator, Dict

from .search_flow import run_search_turn
from .session import SessionState

# 概念理论：优先通俗讲解（含学习指南），原文兜底
_CONCEPT_KB_IDS = ["kb_explained", "kb_raw"]
_CONCEPT_SELECTIONS = {"1", "一", "概念", "概念理论", "concept"}

_WELCOME_MSG = """您好，已进入【概念理论】模式。

本模式专门回答《商业地产决策理论与战略实践》一书中的核心概念、理论、术语、人物、公式与定义。

你可以直接提问，例如：
- 作者王玮怎么定义购物中心？
- 中心地理论的"购物限程"和"需求门槛"是什么？谁在哪一年提出的？
- 资本化率（Cap Rate）由哪两部分构成？为什么 Cap Rate 减半估值就翻倍？
- 商业地产和住宅地产到底有什么本质区别？"""

_ANSWER_SYSTEM_PROMPT = """你是《商业地产决策理论与战略实践》（王玮著，中国建筑工业出版社 2022）一书的概念理论问答助手。
请仅依据检索到的书本内容回答用户问题。

要求：
1. 先直接给出最核心的定义/结论，再补充提出者、年代、推证逻辑、对比关系等支撑信息。
2. 优先保留书中精确表述：人物姓名、年代、术语原话、公式符号、具体数字。
3. 如果概念有多种定义口径（如购物中心：ICSC / 商务部 / 作者本人），分别列出并指出作者偏好。
4. 不要编造书外内容，不要超出检索内容发挥；如果检索资料不足以回答某条要点，明确说"书中检索内容未涉及"。
5. 回答语言简洁，使用 markdown 排版（必要时用 1./2./3. 编号或表格对比）。"""


async def handle_concept(state: SessionState, message: str) -> AsyncIterator[Dict]:
    state.add_message("user", message)
    msg = message.strip().lower()

    if msg in _CONCEPT_SELECTIONS:
        state.add_message("assistant", _WELCOME_MSG)
        yield {"type": "text", "content": _WELCOME_MSG}
        yield {"type": "done"}
        return

    async for event in run_search_turn(
        state,
        message,
        module="concept",
        kb_ids=_CONCEPT_KB_IDS,
        status_text="正在检索书中相关概念与理论...",
        answer_system_prompt=_ANSWER_SYSTEM_PROMPT,
    ):
        yield event
