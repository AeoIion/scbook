# -*- coding: utf-8 -*-
"""Common search-and-answer flow."""
import asyncio
from typing import AsyncIterator, Dict, List

from .session import SessionState
from ..knowledge.searcher import multi_hop_search
from ..utils.llm import llm_stream


def _combine_question(base_question: str, clarification: str) -> str:
    return f"用户原问题：{base_question}\n用户补充信息：{clarification}"


async def run_search_turn(
    state: SessionState,
    message: str,
    *,
    module: str,
    kb_ids: List[str],
    status_text: str,
    answer_system_prompt: str,
) -> AsyncIterator[Dict]:
    base_question = state.pending_question or message
    if state.awaiting_clarification and state.pending_question:
        question = _combine_question(state.pending_question, message)
        state.clear_clarification()
    else:
        question = message

    yield {"type": "status", "content": status_text}

    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: Dict) -> None:
        await queue.put(event)

    search_task = asyncio.create_task(
        multi_hop_search(
            question=question,
            kb_ids=kb_ids,
            history_messages=state.get_history_messages(max_turns=6),
            module=module,
            event_callback=emit,
        )
    )

    while True:
        if search_task.done() and queue.empty():
            break
        try:
            event = await asyncio.wait_for(queue.get(), timeout=0.1)
            yield event
        except asyncio.TimeoutError:
            continue

    search_result = await search_task

    if search_result.get("final_action") == "ask_user":
        follow_up_question = search_result.get("follow_up_question") or "请补充最关键的背景信息，我再继续为您搜索。"
        state.awaiting_clarification = True
        state.pending_question = base_question
        state.pending_decision = search_result.get("decision", {})
        state.add_message("assistant", follow_up_question)
        yield {"type": "text", "content": follow_up_question}
        yield {"type": "done"}
        return

    notes = search_result.get("notes", "")
    sources = search_result.get("sources", [])
    # 末尾的用户消息已包含在 "用户问题：..." 中，去掉避免重复
    history = state.get_history_messages(max_turns=6)
    if history and history[-1].get("role") == "user":
        history = history[:-1]
    messages = [
        {"role": "system", "content": answer_system_prompt},
        *history,
        {
            "role": "user",
            "content": f"用户问题：{question}\n\n检索内容：\n{notes}\n\n请根据以上检索内容输出最终回答。",
        },
    ]

    full_reply = ""
    yield {"type": "text", "content": ""}
    async for token in llm_stream(messages):
        full_reply += token
        yield {"type": "token", "content": token}

    state.clear_clarification()
    state.add_message("assistant", full_reply)
    yield {"type": "sources", "sources": sources}
    yield {"type": "done"}
