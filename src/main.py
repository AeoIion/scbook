# -*- coding: utf-8 -*-
"""FastAPI 应用入口。"""
import asyncio
import json
import os
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from .api_models import (
    BuildKBRequest,
    ChatRequest,
    QuizAnswerRequest,
    QuizGenerateRequest,
    SessionResponse,
)
from .config import Config
from .conversation.agent_flow import handle_agent
from .conversation.case_flow import handle_case
from .conversation.concept_flow import handle_concept
from .conversation.persistence import conversation_store, make_title
from .conversation.quiz_flow import (
    generate_quiz,
    grade_answer,
    list_chapters_for_quiz,
)
from .conversation.router import detect_module
from .conversation.session import session_manager
from .utils.llm import llm_stream

app = FastAPI(title="《商业地产决策理论与战略实践》智能问答系统", version="2.0.0")


@app.on_event("startup")
async def _ensure_history_schema():
    try:
        conversation_store.ensure_schema()
    except Exception as e:
        logger.exception(f"对话历史 schema 初始化失败: {e}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_frontend_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend"
)
if os.path.isdir(_frontend_dir):
    app.mount("/static", StaticFiles(directory=_frontend_dir), name="static")

_MODULE_WELCOME = """您好，欢迎使用《商业地产决策理论与战略实践》（王玮著）智能问答助手。

请选择服务模块，或者直接输入你的问题，系统会自动判断：
1. 概念理论 —— 书中的概念定义、理论、术语、人物、公式
2. 案例应用 —— 案例分析、计算题、对比诊断、实战推演"""

_CHITCHAT_SYSTEM = """你是《商业地产决策理论与战略实践》（王玮著，中国建筑工业出版社 2022）的智能问答助手，专注两类问题：
1. 概念理论——书中的核心概念、理论、术语、公式、人物、年代
2. 案例应用——书中的具体案例、计算题、对比诊断、实战推演

用户发来的消息不属于以上业务范围。处理规则：
- 如果用户在询问对话历史（如"我刚才问了什么""你之前说了什么"），直接从上方对话记录中找到答案如实回复，不要说"我不记得"。
- 如果用户在问候或闲聊，简短回应，并用 1-2 个本书相关的具体示例引导用户提问（如"中心地理论是什么？""西田悉尼是怎么把估值从 7 亿做到 56 亿的？"）。
- 语气自然，不超过 3 句话。"""


@app.get("/")
async def index():
    idx = os.path.join(_frontend_dir, "index.html")
    if os.path.isfile(idx):
        return FileResponse(
            idx,
            media_type="text/html",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    return {"message": "《商业地产决策理论与战略实践》智能问答系统 API", "docs": "/docs"}


@app.get("/health")
async def health():
    return {"status": "ok", "sessions": session_manager.count()}


@app.post("/session", response_model=SessionResponse)
async def create_session():
    state = session_manager.create()
    return SessionResponse(session_id=state.session_id)


@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    session_manager.delete(session_id)
    return {"status": "deleted"}


@app.post("/chat")
async def chat(req: ChatRequest):
    state = session_manager.get_or_create(req.session_id)

    async def event_stream() -> AsyncIterator[str]:
        # 持久化辅助变量
        persisted_user = False
        assistant_buffer = ""
        last_sources: list = []
        # 决策与搜索轨迹累积器（用于持久化 + 历史回灌）
        trace_acc: dict = {"decision": None, "rounds": []}

        def _get_or_create_round(round_no: int) -> dict:
            for r in trace_acc["rounds"]:
                if r.get("round") == round_no:
                    return r
            r = {"round": round_no, "queries": [], "results": [], "result_count": 0}
            trace_acc["rounds"].append(r)
            trace_acc["rounds"].sort(key=lambda x: x.get("round") or 0)
            return r

        def _accumulate_trace(event: dict):
            etype = event.get("type")
            data = event.get("data") or {}
            if etype == "decision":
                trace_acc["decision"] = data
            elif etype == "search_plan":
                rno = data.get("round") or 1
                r = _get_or_create_round(rno)
                r["search_prompt"] = data.get("search_prompt") or r.get("search_prompt") or ""
                r["queries"] = data.get("queries") or r.get("queries") or []
            elif etype == "search_results":
                rno = data.get("round") or 1
                r = _get_or_create_round(rno)
                # search_results 的 queries 含 elapsed_ms / candidate_count，覆盖更全
                if data.get("queries"):
                    r["queries"] = data["queries"]
                r["search_prompt"] = data.get("search_prompt") or r.get("search_prompt") or ""
                r["result_count"] = data.get("result_count") or 0
                r["results"] = data.get("results") or []
                r["notes"] = data.get("notes") or ""
                r["elapsed_ms"] = data.get("elapsed_ms")
            elif etype == "search_assessment":
                rno = data.get("round") or 1
                r = _get_or_create_round(rno)
                r["assessment"] = data.get("assessment") or {}

        def _persist_user_once(user_msg: str, module_hint: str = None):
            nonlocal persisted_user
            if persisted_user:
                return
            try:
                title = make_title(user_msg)
                conversation_store.upsert_conversation(state.session_id, title=title, module=module_hint)
                conversation_store.add_message(state.session_id, "user", user_msg, module=module_hint)
                persisted_user = True
            except Exception as e:
                logger.warning(f"持久化用户消息失败: {e}")

        def _persist_assistant():
            if not assistant_buffer.strip():
                return
            try:
                trace_payload = trace_acc if (trace_acc["decision"] or trace_acc["rounds"]) else None
                conversation_store.add_message(
                    state.session_id, "assistant",
                    assistant_buffer,
                    sources=last_sources,
                    module=state.module,
                    trace=trace_payload,
                )
            except Exception as e:
                logger.warning(f"持久化助手消息失败: {e}")

        try:
            message = req.message.strip()
            if not message:
                yield _ndjson({"type": "error", "content": "消息不能为空"})
                return

            if not req.session_id or req.session_id != state.session_id:
                yield _ndjson({"type": "session_id", "session_id": state.session_id})

            # ★ Agent 模式：USE_AGENT_FLOW=1 时统一走单 Agent + 工具调用
            if Config.USE_AGENT_FLOW:
                module_hint = req.module or _parse_module_selection(message) or state.module
                if module_hint in ("concept", "case"):
                    state.module = module_hint
                _persist_user_once(message, module_hint=module_hint)
                async for event in handle_agent(state, message, module_hint=module_hint):
                    etype = event.get("type")
                    if etype == "token":
                        assistant_buffer += event.get("content") or ""
                    elif etype == "text":
                        txt = event.get("content") or ""
                        if txt:
                            assistant_buffer += txt
                    elif etype == "sources":
                        last_sources = event.get("sources") or []
                    elif etype in ("decision", "search_plan", "search_results", "search_assessment"):
                        _accumulate_trace(event)
                    yield _ndjson(event)
                _persist_assistant()
                return

            if req.module:
                state.module = req.module
            else:
                manual_module = _parse_module_selection(message)
                if manual_module:
                    state.module = manual_module
                else:
                    yield _ndjson({"type": "status", "content": "正在理解问题..."})
                    detected = await detect_module(message)
                    if detected in {"concept", "case"}:
                        state.module = detected
                    else:
                        # 意图不明确，闲聊兜底
                        _persist_user_once(message, module_hint=None)
                        state.add_message("user", message)
                        full_reply = ""
                        yield _ndjson({"type": "text", "content": ""})
                        async for token in llm_stream([
                            {"role": "system", "content": _CHITCHAT_SYSTEM},
                            *state.get_history_messages(max_turns=4),
                        ]):
                            full_reply += token
                            assistant_buffer += token
                            yield _ndjson({"type": "token", "content": token})
                        state.add_message("assistant", full_reply)
                        _persist_assistant()
                        yield _ndjson({"type": "done"})
                        return

            # 走概念/案例正常 RAG 链路：先持久化用户消息（含模块）
            _persist_user_once(message, module_hint=state.module)

            if state.module == "concept":
                handler = handle_concept(state, message)
            elif state.module == "case":
                handler = handle_case(state, message)
            else:
                yield _ndjson({"type": "text", "content": _MODULE_WELCOME})
                yield _ndjson({"type": "done"})
                return

            async for event in handler:
                # 累积 assistant 文本 + 捕获 sources + 收集 trace
                etype = event.get("type")
                if etype == "token":
                    assistant_buffer += event.get("content") or ""
                elif etype == "text":
                    txt = event.get("content") or ""
                    if txt:
                        assistant_buffer += txt
                elif etype == "sources":
                    last_sources = event.get("sources") or []
                elif etype in ("decision", "search_plan", "search_results", "search_assessment"):
                    _accumulate_trace(event)
                yield _ndjson(event)

            _persist_assistant()

        except Exception as exc:
            logger.exception(f"处理请求出错: {exc}")
            # 出错也尽量保存已经流出的部分
            _persist_assistant()
            yield _ndjson({"type": "error", "content": f"系统错误: {exc}"})

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"X-Session-Id": state.session_id},
    )


@app.get("/conversations")
async def list_conversations(limit: int = 100):
    try:
        return {"conversations": conversation_store.list_conversations(limit=limit)}
    except Exception as e:
        logger.exception(f"列举对话失败: {e}")
        return {"conversations": [], "error": str(e)}


@app.get("/conversations/{session_id}")
async def get_conversation(session_id: str):
    data = conversation_store.get_messages(session_id)
    if not data:
        return {"error": "not found"}
    # 加载到内存 session 以支持继续提问
    state = session_manager.get_or_create(session_id)
    state.module = data.get("module")
    # 将 DB 历史回填到内存（以便 multi-hop 用 history_messages）
    state.history = [
        {"role": m["role"], "content": m["content"]}
        for m in data["messages"] if m["role"] in ("user", "assistant")
    ]
    return data


@app.delete("/conversations/{session_id}")
async def delete_conversation(session_id: str):
    ok = conversation_store.delete_conversation(session_id)
    session_manager.delete(session_id)
    return {"status": "deleted" if ok else "not_found", "session_id": session_id}


@app.patch("/conversations/{session_id}")
async def rename_conversation(session_id: str, payload: dict):
    title = (payload.get("title") or "").strip()
    if not title:
        return {"error": "title required"}
    ok = conversation_store.update_title(session_id, title[:60])
    return {"status": "ok" if ok else "not_found", "session_id": session_id, "title": title}


# ── 题库练习 ────────────────────────────────────────────────────────────────

@app.get("/quiz/chapters")
async def quiz_chapters():
    try:
        chapters = list_chapters_for_quiz()
        return {"chapters": chapters}
    except Exception as e:
        logger.exception(f"列举章节失败: {e}")
        return {"chapters": [], "error": str(e)}


@app.post("/quiz/generate")
async def quiz_generate(req: QuizGenerateRequest):
    return StreamingResponse(
        generate_quiz(
            mode=req.mode,
            chapters=req.chapters,
            instruction=req.instruction,
            qtype=req.qtype,
            count=req.count,
            difficulty=req.difficulty,
        ),
        media_type="application/x-ndjson",
    )


@app.post("/quiz/answer")
async def quiz_answer(req: QuizAnswerRequest):
    return StreamingResponse(
        grade_answer(
            quiz_id=req.quiz_id,
            question_id=req.question_id,
            user_answer=req.user_answer,
        ),
        media_type="application/x-ndjson",
    )


@app.post("/admin/build_kb")
async def build_kb(req: BuildKBRequest):
    async def _run():
        from .knowledge.builder import KnowledgeBaseBuilder

        builder = KnowledgeBaseBuilder()
        if req.kb == "all":
            builder.build_all(skip_existing=req.skip_existing)
        elif req.kb == "kb_raw":
            builder.store.ensure_schema()
            builder.build_kb_raw(skip_existing=req.skip_existing)
        elif req.kb == "kb_explained":
            builder.store.ensure_schema()
            builder.build_kb_explained(skip_existing=req.skip_existing)

    asyncio.create_task(_run())
    return {"status": "started", "kb": req.kb}


def _ndjson(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False) + "\n"


def _parse_module_selection(message: str):
    msg = message.strip().lower()
    if msg in {"1", "一", "概念", "概念理论", "理论", "concept"}:
        return "concept"
    if msg in {"2", "二", "案例", "案例应用", "实战", "应用", "case"}:
        return "case"
    return None
