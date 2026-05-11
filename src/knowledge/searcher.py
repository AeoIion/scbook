# -*- coding: utf-8 -*-
"""Multi-hop retrieval orchestrator."""
import asyncio
import json
import re
import time
from typing import Awaitable, Callable, Dict, List, Optional

from loguru import logger

from ..config import Config
from ..utils.embedding import embed_query_async
from ..utils.llm import llm_call
from ..utils.rerank import rerank_async
from .pg_store import PgVectorStore

_store = PgVectorStore()

_BODY_CHARS = 900
_MAX_PLAN_QUERIES = 3
_CANDIDATE_TOP_K = Config.SEARCH_CANDIDATE_TOP_K
_FINAL_RESULT_TOP_K = Config.FINAL_RESULT_TOP_K

EventCallback = Optional[Callable[[Dict], Awaitable[None]]]

_DECISION_PROMPT = """你是《商业地产决策理论与战略实践》一书智能问答系统的检索规划助手。

用户问题：
{question}

所属模块：{module_name}（concept=概念理论 / case=案例应用）

最近对话：
{history_text}

请先判断这一轮应该：
1. 直接搜索书本知识库并回答
2. 先向用户追问一个最关键的澄清问题

规则：
- 如果用户的消息是问候语（如"你好"、"在吗"、"hello"）或完全不含业务诉求，必须 ask_user，追问用户想了解书中哪部分内容。
- 如果用户的问题过于宽泛（如"我想了解一下"、"帮我看看"），无法生成有效搜索词，必须 ask_user，追问具体诉求。
- 如果用户描述的是 ta 自己项目的真实场景（如"我有一个 6 万人的县城，想做项目"），需要追问具体已知数据（人口/坪效/预算等），再用书中公式推演。
- 如果是关于书中明确写过的概念、人物、年代、案例、数字、公式等事实问答，直接搜索。
- 只允许追问一个最关键的问题。

请严格输出 JSON：
{{
  "action": "search" 或 "ask_user",
  "decision_summary": "一句话说明决策",
  "reason": "一句话说明原因",
  "question_to_user": "若追问则填写，否则为空",
  "search_goal": "若直接搜索，概括本轮搜索目标；否则可为空",
  "search_prompt": "若直接搜索，写一句首轮搜索提示词；否则为空",
  "queries": [
    {{
      "query": "首轮搜索词组",
      "keywords": ["关键词1", "关键词2"],
      "intent": "该搜索词想解决的子问题"
    }}
  ]
}}"""

_PLAN_PROMPT = """你是《商业地产决策理论与战略实践》一书智能问答系统的搜索提示词编写助手。

用户问题：
{question}

所属模块：{module_name}（concept=概念理论 / case=案例应用）

最近对话：
{history_text}

已有检索内容：
{notes}

本轮检索焦点：
{focus}

请生成本轮知识库搜索计划。要求：
- 生成 1-3 个中文搜索词组，每个尽量精确、可直接用于向量检索和关键词检索。
- 优先使用书中术语：如"中心地理论"、"霍特林"、"资本化率"、"Cap Rate"、"NOI"、"幂次法则"、"克莱伯定律"、"西田悉尼"、"墨尔本格兰"、"七宝赏味市集"等。
- 同时输出一个简短 search_prompt，描述本轮想找什么信息。
- 避免输出解释性废话，避免整段复述用户原话。

请严格输出 JSON：
{{
  "search_prompt": "一句话检索目标",
  "queries": [
    {{
      "query": "搜索词组",
      "keywords": ["关键词1", "关键词2"],
      "intent": "该搜索词想解决的子问题"
    }}
  ]
}}"""

_EVAL_PROMPT = """你是《商业地产决策理论与战略实践》一书知识库检索评估助手。

用户问题：
{question}

当前累计检索内容：
{notes}

请判断这些书本内容是否已经足以回答用户问题。

规则：
- 如果检索内容已经覆盖问题中的核心概念/数字/案例，可以可靠回答，next_action 必须是 "answer"。
- 如果还缺少书中可继续检索的关键信息（例如：用户问了 A 和 B 的对比，但目前只检索到 A 那部分），next_action 设为 "refine_search"，并在 refine_focus 中说明下一轮要补什么。
- 如果用户问的是真实项目情境而 ta 还没给出关键已知数据，需要追问，next_action 设为 "ask_user"。
- 默认优先继续搜索，而不是追问。

请严格输出 JSON：
{{
  "sufficient": true 或 false,
  "reason": "一句话说明判断",
  "next_action": "answer" 或 "refine_search" 或 "ask_user",
  "refine_focus": "若需要继续搜索，填写新的检索焦点，否则为空",
  "question_to_user": "若需要追问，填写问题，否则为空"
}}"""


def _history_to_text(history_messages: Optional[List[Dict[str, str]]]) -> str:
    if not history_messages:
        return "（无）"
    lines: List[str] = []
    for item in history_messages[-8:]:
        role = "用户" if item.get("role") == "user" else "助手"
        content = (item.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines) if lines else "（无）"


def _parse_json_block(text: str) -> Dict:
    if not text:
        return {}
    cleaned = text.strip()
    cleaned = cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}


def _clean_query_text(text: str, *, limit: int = 64) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    text = text.replace("<think>", "").replace("</think>", "")
    return text[:limit]


def _normalize_plan(plan: Dict, question: str) -> Dict:
    search_prompt = _clean_query_text(plan.get("search_prompt") or question, limit=96)
    queries: List[Dict] = []
    seen = set()
    for item in plan.get("queries") or []:
        query = _clean_query_text(item.get("query"))
        if not query or query in seen:
            continue
        seen.add(query)
        keywords: List[str] = []
        for keyword in item.get("keywords") or []:
            cleaned = _clean_query_text(keyword, limit=24)
            if cleaned and cleaned not in keywords:
                keywords.append(cleaned)
        intent = _clean_query_text(item.get("intent") or "", limit=80)
        queries.append(
            {
                "query": query,
                "keywords": keywords or [query],
                "intent": intent,
            }
        )
    if not queries:
        fallback = _clean_query_text(question, limit=32) or question[:32]
        queries = [{"query": fallback, "keywords": [fallback], "intent": "直接搜索原问题"}]
    return {"search_prompt": search_prompt, "queries": queries[:_MAX_PLAN_QUERIES]}


def _normalize_decision(data: Dict, question: str = "") -> Dict:
    action = data.get("action")
    if action not in {"search", "ask_user"}:
        action = "search"
    plan = _normalize_plan(
        {
            "search_prompt": data.get("search_prompt") or data.get("search_goal") or "",
            "queries": data.get("queries") or [],
        },
        data.get("search_goal") or question,  # 用原始问题作为 fallback，避免空字符串送入 embed
    )
    return {
        "action": action,
        "decision_summary": (data.get("decision_summary") or "").strip() or "默认先直接搜索知识库。",
        "reason": (data.get("reason") or "").strip(),
        "question_to_user": (data.get("question_to_user") or "").strip(),
        "search_goal": (data.get("search_goal") or "").strip(),
        "search_prompt": plan.get("search_prompt") or "",
        "queries": plan.get("queries") or [],
    }


def _normalize_eval(data: Dict) -> Dict:
    next_action = data.get("next_action")
    if next_action not in {"answer", "refine_search", "ask_user"}:
        next_action = "answer" if data.get("sufficient") else "refine_search"
    return {
        "sufficient": bool(data.get("sufficient")),
        "reason": (data.get("reason") or "").strip(),
        "next_action": next_action,
        "refine_focus": (data.get("refine_focus") or "").strip(),
        "question_to_user": (data.get("question_to_user") or "").strip(),
    }


async def _emit(event_callback: EventCallback, event: Dict) -> None:
    if not event_callback:
        return
    try:
        await event_callback(event)
    except Exception:
        logger.exception("Failed to emit search event")


async def _decide(question: str, module: Optional[str], history_messages: Optional[List[Dict[str, str]]]) -> Dict:
    resp = await llm_call(
        messages=[
            {
                "role": "user",
                "content": _DECISION_PROMPT.format(
                    question=question,
                    module_name=module or "unknown",
                    history_text=_history_to_text(history_messages),
                ),
            }
        ],
        temperature=0.0,
        max_tokens=2000,
    )
    decision = _normalize_decision(_parse_json_block(resp), question=question)
    if decision["action"] == "ask_user" and not decision["question_to_user"]:
        decision["question_to_user"] = "请补充最关键的背景信息，我再继续为您搜索。"
    return decision


async def _plan_round(
    question: str,
    module: Optional[str],
    history_messages: Optional[List[Dict[str, str]]],
    notes: str,
    focus: str,
) -> Dict:
    resp = await llm_call(
        messages=[
            {
                "role": "user",
                "content": _PLAN_PROMPT.format(
                    question=question,
                    module_name=module or "unknown",
                    history_text=_history_to_text(history_messages),
                    notes=notes or "（无）",
                    focus=focus or "围绕用户原问题直接检索",
                ),
            }
        ],
        temperature=0.0,
        max_tokens=2000,
    )
    return _normalize_plan(_parse_json_block(resp), question)


def _build_source_ref(result: Dict) -> str:
    metadata = result.get("metadata") or {}
    parts = []
    # 书名 + 章 + 节 + 子节
    for field in ["doc_title", "chapter", "article", "item"]:
        value = result.get(field)
        if value and value not in parts:
            parts.append(str(value))
    src_type = metadata.get("source_type")
    if src_type:
        parts.append({
            "ocr_original": "原文",
            "explained": "通俗讲解",
            "study_guide": "学习指南",
            "mindmap": "思维导图",
        }.get(src_type, src_type))
    return " | ".join(parts)


def _build_rerank_text(result: Dict) -> str:
    metadata = result.get("metadata") or {}
    case_names = metadata.get("case_names") or []
    concept_names = metadata.get("concept_names") or []
    values = [
        f"知识库：{result.get('kb_id') or ''}",
        f"书名：{result.get('doc_title') or ''}",
        f"章：{result.get('chapter') or ''}",
        f"节：{result.get('article') or ''}",
        f"子节：{metadata.get('item') or result.get('item') or ''}",
        f"来源类型：{metadata.get('source_type') or ''}",
        f"概念：{' / '.join(map(str, concept_names)) if concept_names else ''}",
        f"案例：{' / '.join(map(str, case_names)) if case_names else ''}",
        f"是否自检题：{'是' if metadata.get('is_qa_pair') else ''}",
        f"路径：{result.get('file_path') or ''}",
        f"正文：{result.get('content') or ''}",
    ]
    return "\n".join(values)


def _serialize_result(result: Dict) -> Dict:
    metadata = result.get("metadata") or {}
    content = (result.get("content") or "").strip()
    return {
        "id": result.get("id"),
        "kb_id": result.get("kb_id"),
        "file_path": result.get("file_path"),
        "source": result.get("source"),
        "chunk_id": result.get("chunk_id"),
        "doc_title": result.get("doc_title"),
        "chapter": result.get("chapter"),
        "article": result.get("article"),
        "item": metadata.get("item") or result.get("item"),
        "source_type": metadata.get("source_type"),
        "concept_names": metadata.get("concept_names") or [],
        "case_names": metadata.get("case_names") or [],
        "is_qa_pair": bool(metadata.get("is_qa_pair")),
        "question_id": metadata.get("question_id"),
        "matched_queries": result.get("matched_queries") or [],
        "rrf_score": result.get("aggregate_score"),
        "rerank_score": result.get("rerank_score"),
        "score": result.get("rerank_score", result.get("aggregate_score")),
        "content": content,
        "snippet": content[:_BODY_CHARS],
        "metadata": metadata,
    }


async def _search_one_query(
    *,
    query: str,
    keywords: List[str],
    intent: str,
    kb_ids: Optional[List[str]],
    round_no: int,
) -> Dict:
    started = time.perf_counter()
    query_vector = await embed_query_async(query)
    trace_id = f"hop{round_no}:{query[:18]}"
    results = await asyncio.to_thread(
        _store.hybrid_search,
        query_vector,
        keywords or [query],
        _CANDIDATE_TOP_K,
        kb_ids,
        trace_id,
        _CANDIDATE_TOP_K,
        max(Config.KEYWORD_SEARCH_TOP_K, _CANDIDATE_TOP_K),
    )
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    return {
        "query": query,
        "keywords": keywords or [query],
        "intent": intent,
        "elapsed_ms": elapsed_ms,
        "results": results,
    }


def _merge_query_results(query_runs: List[Dict]) -> List[Dict]:
    merged: Dict[int, Dict] = {}
    for run in query_runs:
        for rank, result in enumerate(run["results"], 1):
            rid = int(result["id"])
            bucket = merged.setdefault(
                rid,
                {
                    "score": 0.0,
                    "matched_queries": [],
                    "result": dict(result),
                },
            )
            bucket["score"] += 1.0 / (Config.RRF_K + rank)
            if run["query"] not in bucket["matched_queries"]:
                bucket["matched_queries"].append(run["query"])
            bucket["result"]["matched_queries"] = bucket["matched_queries"]
            bucket["result"]["aggregate_score"] = bucket["score"]
    ordered = sorted(merged.values(), key=lambda item: -item["score"])
    return [item["result"] for item in ordered[:_CANDIDATE_TOP_K]]


async def _rerank_candidates(question: str, search_prompt: str, candidates: List[Dict]) -> List[Dict]:
    if not candidates:
        return []
    if not Config.USE_RERANK:
        return candidates[:_FINAL_RESULT_TOP_K]

    rerank_query = f"{question}\n检索目标：{search_prompt}"
    scores = await rerank_async(rerank_query, [_build_rerank_text(item) for item in candidates])
    for item, score in zip(candidates, scores):
        item["rerank_score"] = float(score)
    candidates.sort(key=lambda item: (-item.get("rerank_score", 0.0), -item.get("aggregate_score", 0.0)))
    return candidates[:_FINAL_RESULT_TOP_K]


def _build_full_context(results: List[Dict]) -> str:
    """构建完整检索内容，不做任何截断，供 LLM 直接使用。"""
    if not results:
        return "（未检索到相关内容）"
    parts = []
    for i, result in enumerate(results, 1):
        meta = result.get("metadata") or {}
        source_bits = [
            result.get("chapter") or "",
            result.get("article") or "",
            meta.get("item") or result.get("item") or "",
            {
                "ocr_original": "[原文]",
                "explained": "[通俗讲解]",
                "study_guide": "[学习指南]",
                "mindmap": "[思维导图]",
            }.get(meta.get("source_type") or "", ""),
        ]
        source_text = " | ".join(str(b) for b in source_bits if b)
        content = (result.get("content") or "").strip()
        parts.append(f"[{i}] 来源：{source_text}\n{content}")
    return "\n\n".join(parts)


async def _evaluate(question: str, notes: str) -> Dict:
    resp = await llm_call(
        messages=[
            {
                "role": "user",
                "content": _EVAL_PROMPT.format(question=question, notes=notes or "（无）"),
            }
        ],
        temperature=0.0,
        # reasoning model 需要预算给 reasoning_content
        max_tokens=2000,
    )
    return _normalize_eval(_parse_json_block(resp))


async def multi_hop_search(
    question: str,
    kb_ids: Optional[List[str]] = None,
    max_hops: int = None,
    history_messages: Optional[List[Dict[str, str]]] = None,
    module: Optional[str] = None,
    event_callback: EventCallback = None,
) -> Dict:
    if max_hops is None:
        max_hops = Config.SEARCH_MAX_HOPS

    await _emit(event_callback, {"type": "status", "content": "正在分析问题，规划检索策略..."})
    decision = await _decide(question=question, module=module, history_messages=history_messages)
    await _emit(event_callback, {"type": "decision", "data": decision})
    if decision["action"] == "ask_user":
        return {
            "notes": "",
            "sources": [],
            "raw_results": [],
            "hops_used": 0,
            "queries_used": [],
            "decision": decision,
            "rounds": [],
            "final_action": "ask_user",
            "follow_up_question": decision["question_to_user"],
        }

    rounds: List[Dict] = []
    all_sources: List[str] = []
    queries_used: List[str] = []
    all_results_map: Dict[int, Dict] = {}   # 跨轮次去重，key = result id
    cumulative_context: str = ""
    focus = decision.get("search_goal") or question
    final_action = "answer"
    follow_up_question = ""

    for hop in range(1, max_hops + 1):
        if hop == 1 and decision.get("queries"):
            plan = {
                "search_prompt": decision.get("search_prompt") or decision.get("search_goal") or question,
                "queries": decision.get("queries") or [],
            }
        else:
            await _emit(event_callback, {"type": "status", "content": f"正在规划第 {hop} 轮检索焦点..."})
            plan = await _plan_round(
                question=question,
                module=module,
                history_messages=history_messages,
                notes=cumulative_context,
                focus=focus,
            )
        await _emit(
            event_callback,
            {
                "type": "search_plan",
                "data": {
                    "round": hop,
                    "search_prompt": plan["search_prompt"],
                    "queries": plan["queries"],
                },
            },
        )

        for item in plan["queries"]:
            queries_used.append(item["query"])

        round_started = time.perf_counter()
        query_runs = await asyncio.gather(
            *[
                _search_one_query(
                    query=item["query"],
                    keywords=item.get("keywords") or [item["query"]],
                    intent=item.get("intent") or "",
                    kb_ids=kb_ids,
                    round_no=hop,
                )
                for item in plan["queries"]
            ]
        )
        merged_candidates = _merge_query_results(query_runs)
        final_results = await _rerank_candidates(question, plan["search_prompt"], merged_candidates)
        round_elapsed_ms = round((time.perf_counter() - round_started) * 1000, 1)
        logger.info(
            "multi_hop_search hop={}/{} focus={!r} queries={} hits={} ms={}",
            hop,
            max_hops,
            focus,
            [item["query"] for item in plan["queries"]],
            len(final_results),
            round_elapsed_ms,
        )

        # 跨轮次去重：同一 id 保留 rerank_score 更高的版本
        for result in final_results:
            rid = int(result.get("id") or 0)
            if not rid:
                continue
            new_score = result.get("rerank_score") or result.get("aggregate_score") or 0.0
            existing = all_results_map.get(rid)
            old_score = (existing.get("rerank_score") or existing.get("aggregate_score") or 0.0) if existing else 0.0
            if existing is None or new_score > old_score:
                all_results_map[rid] = result

        # 累积结果按 rerank_score 降序排列
        accumulated = sorted(
            all_results_map.values(),
            key=lambda r: (-(r.get("rerank_score") or 0.0), -(r.get("aggregate_score") or 0.0)),
        )
        cumulative_context = _build_full_context(accumulated)
        round_context = _build_full_context(final_results)   # 本轮原文，用于前端展示

        serialized_results = [_serialize_result(result) for result in final_results]
        round_data = {
            "round": hop,
            "search_prompt": plan["search_prompt"],
            "queries": [
                {
                    "query": run["query"],
                    "keywords": run["keywords"],
                    "intent": run["intent"],
                    "elapsed_ms": run["elapsed_ms"],
                    "candidate_count": len(run["results"]),
                }
                for run in query_runs
            ],
            "result_count": len(serialized_results),
            "results": serialized_results,
            "notes": round_context,
            "elapsed_ms": round_elapsed_ms,
            "assessment": {},
        }
        rounds.append(round_data)

        await _emit(
            event_callback,
            {
                "type": "search_results",
                "data": {
                    "round": hop,
                    "search_prompt": plan["search_prompt"],
                    "queries": round_data["queries"],
                    "result_count": round_data["result_count"],
                    "results": serialized_results,
                    "notes": round_context,
                    "elapsed_ms": round_elapsed_ms,
                },
            },
        )

        for result in final_results:
            ref = _build_source_ref(result)
            if ref and ref not in all_sources:
                all_sources.append(ref)
        await _emit(event_callback, {"type": "sources", "sources": all_sources[:16]})

        if hop >= max_hops:
            assessment = _normalize_eval(
                {
                    "sufficient": True,
                    "reason": "已到最大搜索轮次，使用当前命中结果生成回答。",
                    "next_action": "answer",
                }
            )
        else:
            await _emit(event_callback, {"type": "status", "content": f"正在评估第 {hop} 轮检索结果..."})
            assessment = await _evaluate(question=question, notes=cumulative_context)

        round_data["assessment"] = assessment
        await _emit(
            event_callback,
            {
                "type": "search_assessment",
                "data": {"round": hop, "assessment": assessment},
            },
        )

        if assessment["next_action"] == "answer" or assessment["sufficient"]:
            break
        if assessment["next_action"] == "ask_user":
            final_action = "ask_user"
            follow_up_question = assessment["question_to_user"] or "请补充最关键的背景信息，我再继续为您搜索。"
            break
        focus = assessment["refine_focus"] or question

    return {
        "notes": cumulative_context,        # 完整累积内容，无截断
        "sources": all_sources[:16],
        "raw_results": list(all_results_map.values()),
        "hops_used": len(rounds),
        "queries_used": queries_used,
        "decision": decision,
        "rounds": rounds,
        "final_action": final_action,
        "follow_up_question": follow_up_question,
    }
