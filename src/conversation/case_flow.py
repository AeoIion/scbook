# -*- coding: utf-8 -*-
"""案例与应用问答流。"""
from typing import AsyncIterator, Dict

from .search_flow import run_search_turn
from .session import SessionState

# 案例应用：原文（书中具体案例数据多在原文）+ 通俗讲解
_CASE_KB_IDS = ["kb_raw", "kb_explained"]
_CASE_SELECTIONS = {"2", "二", "案例", "案例应用", "实战", "case"}

_WELCOME_MSG = """您好，已进入【案例应用】模式。

本模式专门处理《商业地产决策理论与战略实践》中的案例分析、计算题、实战诊断、战略推演等问题。

你可以直接提问，例如：
- 西田集团是怎么把悉尼项目估值从 7 亿做到 56 亿的？
- 6 万人商圈、年人均零售消费 3 万、坪效 1 万元/m²，能建多大购物中心？
- 苏宁云店为什么是负外部性的反例？七宝赏味市集为什么是正外部性的正例？
- 用墨尔本格兰咖啡店的方法，如何评估一个 3000 万元的购物中心改造项目？"""

_ANSWER_SYSTEM_PROMPT = """你是《商业地产决策理论与战略实践》（王玮著，中国建筑工业出版社 2022）一书的案例与应用问答助手。
请仅依据检索到的书本内容回答用户问题。

要求：
1. 先给出问题的直接结论或案例的核心结果，再补充推导过程、数据依据、相关理论。
2. 涉及计算时按"已知数据 → 套用公式 → 得出结果"的顺序展示，并保留书中的精确数字（如墨尔本格兰 65/5/76.9/11.9 万、西田悉尼 7/26.8/56 亿/Cap Rate 7.25%/5.6%/4.0%、苏宁云店 8000/12000/2500/60 等）。
3. 涉及对比类问题时，用表格或编号列出 A 和 B 各自的关键差异（数字 + 机理），最后给出书中作者的判断。
4. 涉及把书中知识应用到用户给的真实情境时，先指出"书里相关案例/公式是 X"，再做类比推演，并明确提示这是基于书中方法的推断而非原文。
5. 不要编造书外案例与数据；引用任何具体数字必须来自检索结果，否则注明"书中未给出具体数字"。
6. 回答语言简洁，必要时使用 markdown 表格或 1./2./3. 编号。"""


async def handle_case(state: SessionState, message: str) -> AsyncIterator[Dict]:
    state.add_message("user", message)
    msg = message.strip().lower()

    if msg in _CASE_SELECTIONS:
        state.add_message("assistant", _WELCOME_MSG)
        yield {"type": "text", "content": _WELCOME_MSG}
        yield {"type": "done"}
        return

    async for event in run_search_turn(
        state,
        message,
        module="case",
        kb_ids=_CASE_KB_IDS,
        status_text="正在检索书中相关案例与计算...",
        answer_system_prompt=_ANSWER_SYSTEM_PROMPT,
    ):
        yield event
