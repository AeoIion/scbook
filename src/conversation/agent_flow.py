# -*- coding: utf-8 -*-
"""单 Agent + 工具调用的统一对话流。

设计：
- 一个工具：`search_book(query, keywords, kb_scope?)`
- LLM 自主决定何时调、调几次、查什么
- 元对话/闲聊/历史回顾：模型直接用 history 回答，不调工具
- 多跳：emergent — 模型看完上一轮结果后自然决定要不要再搜一次
- 硬上限：MAX_AGENT_HOPS = 5（防御性），不写在 prompt 里
"""
import asyncio
import json
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional

from loguru import logger

from ..config import Config
from ..knowledge.searcher import (
    _BODY_CHARS,
    _CANDIDATE_TOP_K,
    _FINAL_RESULT_TOP_K,
    _build_full_context,
    _build_source_ref,
    _merge_query_results,
    _rerank_candidates,
    _search_one_query,
    _serialize_result,
)
from ..utils.llm import llm_stream_tools
from .session import SessionState

MAX_AGENT_HOPS = 5

SEARCH_BOOK_TOOL = {
    "type": "function",
    "function": {
        "name": "search_book",
        "description": (
            "搜索《商业地产决策理论与战略实践》（王玮著）一书的知识库。"
            "需要书中具体事实、概念定义、案例数字、公式、人物年代、章节内容时调用。"
            "返回若干相关文本片段及其章节出处与来源类型。"
            "不要为了闲聊或回顾对话历史而调用此工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "中文检索短语，包含核心概念词。例如：'中心地理论 限程 门槛'",
                },
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "用于关键词全文检索的术语列表。例如：['中心地理论','克里斯泰勒','1933']",
                },
                "kb_scope": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["kb_raw", "kb_explained"]},
                    "description": (
                        "可选。kb_raw=原文 7 章；kb_explained=通俗讲解 + 学习指南 + 思维导图。"
                        "不填则两库都查。"
                    ),
                },
            },
            "required": ["query", "keywords"],
        },
    },
}


def _build_system_prompt(module_hint: Optional[str]) -> str:
    if module_hint == "concept":
        hint = "用户当前选了【概念理论】模式，回答时偏向理论解释、定义对比、提出者与年代。"
    elif module_hint == "case":
        hint = "用户当前选了【案例应用】模式，回答时偏向具体案例、数值计算、对比诊断、实战推演。"
    else:
        hint = "用户没有指定模块，按问题性质自由回答。"
    return f"""你是《商业地产决策理论与战略实践》（王玮著，中国建筑工业出版社 2022）的智能问答助手。

{hint}

你拥有一个工具：
- search_book(query, keywords, kb_scope?) —— 搜索本书知识库

# 关于你自己（被问到身份/模型时）

- 如果用户问"你是 GPT 吗 / 哪个模型 / 谁开发的"等身份相关问题，**直接老实地说"我是一个大语言模型，不便透露具体厂商和版本，但我专门用于这本书的问答"**
- **绝不要编造公司名（如 "Soul AI"）或来源**——既不要承认是 GPT/DeepSeek 也不要瞎安一个虚构出处
- 简短回答即可，不需要列出"我能做什么"的功能清单

# 关于闲聊和越界问题（天气、推荐、感谢、问候）

- 简短自然地回应即可。如果用户问的是你不知道的常识（如实时天气），就直接说不知道，不需要添加"我是这本书的问答助手"等冗长说明
- **不要在每个闲聊回答末尾都强行加一段"如果有书的相关问题欢迎提问"**——只在用户明显在找书相关帮助时才提
- 友好但克制，避免说教感

# ⚠ 核心准则：用户问的是"书里怎么说"，不是"通识知识"

用户的目标是了解《商业地产决策理论与战略实践》这本特定书里的内容。
**即使问题听起来是通识问题（克莱伯定律、幂次法则、中心地理论等），你也不能用训练知识答，因为：**
- 本书可能给出非通识的特殊视角（比如把克莱伯定律类比到购物中心规模上限）
- 本书可能引用了具体数字、案例、章节论证（你训练数据里没有）
- 用户的"参考来源"列表是从你工具调用的结果生成的，不调工具就没有 sources，用户立刻能看出你在编

# 必须调用 search_book 的硬性规则

只要用户问题涉及以下任一情形，**第一步就必须先调用 search_book**：

1. **任何具体数字**：估值/金额/Cap Rate/坪效/面积/人数/百分比/年份/增长率/比例
2. **任何人物姓名**：克里斯泰勒、霍特林、克莱伯、Geoffrey West、王玮、迈克尔·库伦、巴拉巴西、熊彼特……
3. **任何案例名**：西田悉尼、西田美国、墨尔本格兰、苏宁云店、七宝赏味市集、南谷购物中心、King Kullen、Coles+Woolworths……
4. **任何公式或定理**：中心地理论、霍特林最小差异化、克莱伯 3/4 定律、戈登模型、幂次法则、城市缩放法则、外部性理论、地租理论 P=R/i……
5. **任何章节内容**："第 X 章讲了什么"、"X.Y 节的定义"等
6. **"书中"或"作者"的提法**：用户问"书里怎么说……"、"作者认为……"

# 反例（错误行为）

❌ "克莱伯定律我知道是 3/4 定律，直接答" → 错。必须搜，因为本书把它和'做大做强'警告挂钩，不搜你不知道
❌ "西田悉尼估值我大概记得是 7 亿到 56 亿" → 错。具体数字记忆不可靠，必须搜
❌ "前一轮我已经搜过中心地理论，这轮的克莱伯不搜了" → 错。每个新问题独立判断
❌ 第一次搜索没找到完整数据，就用"大约"、"约"等含糊数字凑答 → 错。再搜一次

# 唯一可以不搜的情况

只有这些情况可以直接回答：
- "你好"、"在吗"等纯问候
- "我刚才问了什么"、"你之前说了什么"等关于对话本身的元问题
- 用户明确要求"不要查书，凭你的常识答"

# 多次调用与多跳

- 第一次搜索结果若缺少用户要的某些数字（如缺 2010 年估值），**立刻再次调用 search_book，换不同关键词**
- 最多 5 跳；多数复杂问题 2 跳就够
- 不要凑活作答

# 回答风格

- 用 markdown 排版；公式用 $$..$$ 块或 $..$ 行内
- 引用书中章节用方括号 [1] [2] 形式
- 不要照搬 search_book 的杂讯，按用户问题重新组织
- **绝不编造数字**：如果搜索结果里没有用户要的具体数据，明说"书中检索内容未给出该具体数字"，不要瞎填
"""


# ── 工具实现 ──────────────────────────────────────────────────────────────────

async def _execute_search_book(
    args: Dict[str, Any],
    default_kb_scope: List[str],
    round_no: int,
) -> Dict[str, Any]:
    """运行 search_book：复用 searcher 里的 hybrid search + rerank。
    返回 {results: [...], context_text: "..."} —— context_text 是给模型看的总文本。
    """
    query = (args.get("query") or "").strip()
    keywords = args.get("keywords") or []
    if isinstance(keywords, str):
        keywords = [keywords]
    keywords = [k for k in keywords if isinstance(k, str) and k.strip()]
    if not keywords:
        keywords = [query] if query else []
    kb_scope = args.get("kb_scope") or default_kb_scope
    if isinstance(kb_scope, str):
        kb_scope = [kb_scope]
    # 过滤非法 kb_id
    kb_scope = [k for k in kb_scope if k in ("kb_raw", "kb_explained")] or default_kb_scope

    if not query:
        return {"results": [], "context_text": "（未提供 query，搜索跳过）", "error": "empty query"}

    started = time.perf_counter()
    try:
        run = await _search_one_query(
            query=query,
            keywords=keywords,
            intent="agent tool call",
            kb_ids=kb_scope,
            round_no=round_no,
        )
    except Exception as e:
        logger.exception(f"search_book 工具执行失败: {e}")
        return {"results": [], "context_text": f"（检索出错：{e}）", "error": str(e)}

    merged = _merge_query_results([run])
    final_results = await _rerank_candidates(query, query, merged)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

    return {
        "results": final_results,
        "context_text": _build_full_context(final_results),
        "query": query,
        "keywords": keywords,
        "kb_scope": kb_scope,
        "elapsed_ms": elapsed_ms,
    }


def _kb_scope_default(module_hint: Optional[str]) -> List[str]:
    if module_hint == "concept":
        return ["kb_explained", "kb_raw"]
    if module_hint == "case":
        return ["kb_raw", "kb_explained"]
    return ["kb_raw", "kb_explained"]


# ── 主循环 ────────────────────────────────────────────────────────────────────

async def handle_agent(
    state: SessionState,
    message: str,
    *,
    module_hint: Optional[str] = None,
) -> AsyncIterator[Dict]:
    """统一 agent 处理流。

    yields 事件：
      {"type":"status", ...}                    进度状态
      {"type":"search_plan", "data":{...}}      工具调用计划（兼容旧前端轨迹）
      {"type":"search_results", "data":{...}}   工具结果
      {"type":"text", "content":""}             答案开始（标志位）
      {"type":"token", "content":"..."}         答案流式 token
      {"type":"sources", "sources":[...]}       聚合来源
      {"type":"done"}                           本轮结束
    """
    state.add_message("user", message)

    sys_prompt = _build_system_prompt(module_hint)
    history_msgs = state.get_history_messages(max_turns=10)
    # state.add_message 已经把 user 加进 history；history_msgs 末尾就是当前 user

    messages: List[Dict] = [{"role": "system", "content": sys_prompt}, *history_msgs]
    default_kb_scope = _kb_scope_default(module_hint)

    accumulated_sources: List[str] = []
    accumulated_results_map: Dict[int, Dict] = {}
    full_reply = ""
    answer_started = False  # 是否已 emit "text" 开始事件
    decision_emitted = False  # 是否已补 decision 事件（首个工具调用时补）

    yield {"type": "status", "content": "正在分析问题..."}

    for hop in range(1, MAX_AGENT_HOPS + 1):
        # 累积本轮的工具调用：index -> {id, name, arguments}
        round_tool_calls: Dict[int, Dict] = {}
        round_text_buf = ""
        round_reasoning_buf = ""  # 思考模式：必须把 reasoning_content 回传给下一轮
        finish_reason: Optional[str] = None

        thinking_announced = False
        async for ev in llm_stream_tools(
            messages=messages,
            tools=[SEARCH_BOOK_TOOL],
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=Config.AGENT_MAX_TOKENS,
            enable_thinking=Config.AGENT_ENABLE_THINKING,
        ):
            t = ev.get("type")
            if t == "reasoning_delta":
                round_reasoning_buf += ev.get("content") or ""
                if not thinking_announced:
                    yield {"type": "status", "content": f"Agent 正在思考（第 {hop} 轮）..."}
                    thinking_announced = True
                continue
            if t == "reasoning_done":
                continue
            if t == "content_delta":
                tok = ev.get("content") or ""
                if not tok:
                    continue
                # 第一次出文本：emit "text" 开始事件
                if not answer_started:
                    yield {"type": "text", "content": ""}
                    answer_started = True
                round_text_buf += tok
                full_reply += tok
                yield {"type": "token", "content": tok}
            elif t == "tool_call_delta":
                # 仅累积，不向前端 emit（避免噪音）
                idx = ev["index"]
                bucket = round_tool_calls.setdefault(idx, {
                    "index": idx, "id": "", "name": "", "arguments": ""
                })
                if ev.get("id"):
                    bucket["id"] = ev["id"]
                if ev.get("name"):
                    bucket["name"] = ev["name"]
                if ev.get("arguments_partial"):
                    bucket["arguments"] += ev["arguments_partial"]
            elif t == "tool_call_done":
                # llm_stream_tools 在 finish 前会把每个 idx 的累积一次性发过来
                idx = ev["index"]
                round_tool_calls[idx] = {
                    "index": idx,
                    "id": ev["id"],
                    "name": ev["name"],
                    "arguments": ev["arguments_str"],
                }
            elif t == "finish":
                finish_reason = ev["reason"]
                break

        # 没有工具调用：本轮就是最终答复，结束
        if finish_reason == "stop" or not round_tool_calls:
            # 第一轮就直接答（没调任何工具）→ 补一个 decision 事件让前端知道
            if hop == 1 and not decision_emitted:
                yield {
                    "type": "decision",
                    "data": {
                        "action": "answer_directly",
                        "decision_summary": "Agent 判断本题不需要检索（闲聊 / 元对话 / 已有上下文足够）",
                        "reason": "未调用 search_book 工具",
                        "search_goal": "",
                        "queries": [],
                    },
                }
                decision_emitted = True
            # 回填上一轮（如果有过工具调用）的最终评估为 answer
            if hop > 1:
                yield {
                    "type": "search_assessment",
                    "data": {
                        "round": hop - 1,
                        "assessment": {
                            "sufficient": True,
                            "next_action": "answer",
                            "reason": "Agent 判断信息已充分，开始作答",
                            "refine_focus": "",
                        },
                    },
                }
            break

        # 有工具调用：把 assistant 的本轮 turn（含 tool_calls）写回 messages
        assistant_turn = {
            "role": "assistant",
            "content": round_text_buf,  # 模型可能在 tool_call 前流了一段引导文本
            "tool_calls": [
                {
                    "id": round_tool_calls[i]["id"],
                    "type": "function",
                    "function": {
                        "name": round_tool_calls[i]["name"],
                        "arguments": round_tool_calls[i]["arguments"],
                    },
                }
                for i in sorted(round_tool_calls)
            ],
        }
        # 思考模式：DeepSeek 要求把 reasoning_content 一并回传
        if round_reasoning_buf and Config.AGENT_ENABLE_THINKING:
            assistant_turn["reasoning_content"] = round_reasoning_buf
        messages.append(assistant_turn)

        # 首个工具调用：补 decision 事件，让前端轨迹卡片有"决策"块
        if not decision_emitted:
            first_tc = round_tool_calls[sorted(round_tool_calls)[0]]
            try:
                first_args = json.loads(first_tc["arguments"] or "{}")
            except Exception:
                first_args = {}
            yield {
                "type": "decision",
                "data": {
                    "action": "search",
                    "decision_summary": (round_text_buf.strip() or "需要检索书中相关内容再回答"),
                    "reason": "Agent 自主判断需要调用 search_book 工具",
                    "search_goal": first_args.get("query") or message[:80],
                    "queries": [
                        {
                            "query": first_args.get("query", ""),
                            "keywords": first_args.get("keywords", []),
                            "intent": "agent 首次工具调用",
                        }
                    ],
                },
            }
            decision_emitted = True

        # 逐个执行 tool_call
        for i in sorted(round_tool_calls):
            tc = round_tool_calls[i]
            try:
                args = json.loads(tc["arguments"] or "{}")
            except Exception as e:
                args = {}
                logger.warning(f"tool_call 参数 JSON 解析失败: {e!r} raw={tc['arguments']!r}")

            # 向前端 emit 计划（兼容轨迹卡片）
            yield {
                "type": "search_plan",
                "data": {
                    "round": hop,
                    "search_prompt": args.get("query", ""),
                    "queries": [
                        {
                            "query": args.get("query", ""),
                            "keywords": args.get("keywords", []),
                            "intent": "agent 自主调用",
                        }
                    ],
                },
            }
            yield {"type": "status", "content": f"第 {hop} 轮：检索 {args.get('query', '')[:24]}..."}

            tool_result = await _execute_search_book(args, default_kb_scope, round_no=hop)
            results = tool_result.get("results", [])

            # 向前端 emit 结果（兼容前端轨迹）
            serialized = [_serialize_result(r) for r in results]
            yield {
                "type": "search_results",
                "data": {
                    "round": hop,
                    "search_prompt": args.get("query", ""),
                    "queries": [
                        {
                            "query": args.get("query", ""),
                            "keywords": args.get("keywords", []),
                            "intent": "agent 自主调用",
                            "elapsed_ms": tool_result.get("elapsed_ms"),
                            "candidate_count": len(results),
                        }
                    ],
                    "result_count": len(serialized),
                    "results": serialized,
                    "notes": tool_result.get("context_text", ""),
                    "elapsed_ms": tool_result.get("elapsed_ms"),
                },
            }

            # 收集 sources
            for r in results:
                rid = int(r.get("id") or 0)
                if rid and rid not in accumulated_results_map:
                    accumulated_results_map[rid] = r
                ref = _build_source_ref(r)
                if ref and ref not in accumulated_sources:
                    accumulated_sources.append(ref)
            if accumulated_sources:
                yield {"type": "sources", "sources": accumulated_sources[:16]}

            # tool 角色消息塞回 messages 给下一轮 LLM 读
            tool_msg_body = {
                "results": [
                    {
                        "kb": r.get("kb_id"),
                        "chapter": r.get("chapter"),
                        "section": r.get("article"),
                        "subsection": r.get("item") or (r.get("metadata") or {}).get("item"),
                        "source_type": (r.get("metadata") or {}).get("source_type"),
                        "snippet": (r.get("content") or "")[:_BODY_CHARS],
                    }
                    for r in results[:10]
                ],
                "result_count": len(results),
            }
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": tc["name"],
                "content": json.dumps(tool_msg_body, ensure_ascii=False),
            })

        # 本轮工具执行完毕：先发一个临时评估事件（next_action=refine_search），
        # 如果下一轮模型决定直接答（不再调工具），上面会把这条 assessment 覆盖为 "answer"
        yield {
            "type": "search_assessment",
            "data": {
                "round": hop,
                "assessment": {
                    "sufficient": False,
                    "next_action": "refine_search",
                    "reason": "本轮检索完成，由 Agent 判断是否需要继续搜索或直接作答",
                    "refine_focus": "",
                },
            },
        }

        # 下一轮，看模型是不是要再搜或开始答
    else:
        # 跑满 MAX_AGENT_HOPS 还在调工具：让模型基于已有上下文给个答案
        logger.warning(f"Agent reached MAX_AGENT_HOPS={MAX_AGENT_HOPS}，强制收尾")
        # 把最后一轮 assessment 改成 "answer"
        yield {
            "type": "search_assessment",
            "data": {
                "round": MAX_AGENT_HOPS,
                "assessment": {
                    "sufficient": True,
                    "next_action": "answer",
                    "reason": f"已达最大检索轮次 {MAX_AGENT_HOPS}，基于已有信息直接作答",
                    "refine_focus": "",
                },
            },
        }
        messages.append({
            "role": "user",
            "content": "（系统提示：已达最大检索轮次，请基于已有信息直接给出最终回答，不要再调工具）",
        })
        if not answer_started:
            yield {"type": "text", "content": ""}
            answer_started = True
        try:
            async for ev in llm_stream_tools(
                messages=messages,
                tools=[],  # 强制不许再调工具
                temperature=Config.LLM_TEMPERATURE,
                max_tokens=Config.AGENT_MAX_TOKENS,
                enable_thinking=Config.AGENT_ENABLE_THINKING,
            ):
                t = ev.get("type")
                if t == "reasoning_delta" or t == "reasoning_done":
                    continue
                if t == "content_delta":
                    tok = ev.get("content") or ""
                    if tok:
                        full_reply += tok
                        yield {"type": "token", "content": tok}
                elif t == "finish":
                    break
        except Exception as e:
            logger.exception(f"收尾生成失败: {e}")
            yield {"type": "token", "content": "\n\n（已达最大检索轮次，未能完整答复。）"}

    # 末尾兜底：如果没有 emit "text" 也没有 token，说明模型啥也没说
    if not answer_started:
        yield {"type": "text", "content": ""}
        msg = "（无法生成回答，请换个问法或缩小范围。）"
        full_reply = msg
        yield {"type": "token", "content": msg}

    state.add_message("assistant", full_reply)
    yield {"type": "sources", "sources": accumulated_sources[:16]}
    yield {"type": "done"}
