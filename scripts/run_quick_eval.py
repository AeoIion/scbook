#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""运行一个轻量的 RAG 快速评测。"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge.searcher import multi_hop_search  # noqa: E402
from src.utils.llm import llm_call  # noqa: E402

CONCEPT_PROMPT = """你是《商业地产决策理论与战略实践》一书的概念理论问答助手。请仅依据给定检索要点回答用户问题。
要求：
1. 先给出定义或核心结论，再补充提出者、年代、推证逻辑、对比关系等支撑信息。
2. 优先保留书中精确表述：人物、年代、术语、公式符号。
3. 不要编造书外内容，不要超出检索要点发挥。
4. 语言简洁，使用中文。"""

CASE_PROMPT = """你是《商业地产决策理论与战略实践》一书的案例与应用问答助手。请仅依据给定检索要点回答用户问题。
要求：
1. 先给出案例的核心结果，再展示推导过程、数据依据、相关理论。
2. 涉及计算时按"已知数据 → 套用公式 → 得出结果"的顺序展示，保留书中的精确数字。
3. 不要编造书外案例与数据。
4. 语言简洁，使用中文。"""


def load_cases(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def evaluate_hints(text: str, hints: List[str]) -> Dict[str, Any]:
    text = text or ""
    hits = [hint for hint in hints if hint in text]
    misses = [hint for hint in hints if hint not in text]
    ratio = len(hits) / len(hints) if hints else 1.0
    return {"hits": hits, "misses": misses, "ratio": ratio}


async def synthesize_answer(case: Dict[str, Any], notes: str) -> str:
    system_prompt = CASE_PROMPT if case.get("module") == "case" else CONCEPT_PROMPT
    user_prompt = (
        f"用户问题：{case['question']}\n\n"
        f"检索要点：\n{notes}\n\n"
        "请输出最终回答。"
    )
    return await llm_call(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=1200,
    )


async def run_case(case: Dict[str, Any], generate_answer: bool) -> Dict[str, Any]:
    search_result = await multi_hop_search(
        question=case["question"],
        kb_ids=case.get("kb_scope"),
        module=case.get("module"),
    )
    notes = search_result["notes"]
    sources = search_result["sources"]
    hops_used = search_result.get("hops_used", 0)
    queries_used = search_result.get("queries_used", [])
    final_action = search_result.get("final_action", "answer")
    follow_up_question = search_result.get("follow_up_question", "")
    if final_action == "ask_user":
        answer = follow_up_question or "需要用户补充信息。"
    else:
        answer = await synthesize_answer(case, notes) if generate_answer else notes

    answer_eval = evaluate_hints(answer, case.get("expected_points", []))
    source_eval = evaluate_hints("\n".join(sources), case.get("expected_source_hints", []))
    score = round(answer_eval["ratio"] * 0.7 + source_eval["ratio"] * 0.3, 4)

    return {
        "id": case["id"],
        "module": case.get("module"),
        "question": case["question"],
        "kb_scope": case.get("kb_scope", []),
        "target_docs": case.get("target_docs", []),
        "decision": search_result.get("decision", {}),
        "rounds": search_result.get("rounds", []),
        "notes": notes,
        "sources": sources,
        "hops_used": hops_used,
        "queries_used": queries_used,
        "final_action": final_action,
        "follow_up_question": follow_up_question,
        "answer": answer,
        "answer_eval": answer_eval,
        "source_eval": source_eval,
        "score": score,
    }


def select_cases(cases: List[Dict[str, Any]], wanted_ids: List[str]) -> List[Dict[str, Any]]:
    if not wanted_ids:
        return cases
    wanted = set(wanted_ids)
    return [case for case in cases if case["id"] in wanted]


def print_summary(results: List[Dict[str, Any]]) -> None:
    print("id\taction\tscore\thops\tanswer_hit\tsource_hit")
    for result in results:
        print(
            f"{result['id']}\t{result.get('final_action', 'answer')}\t{result['score']:.2f}\t{result.get('hops_used', 0)}\t"
            f"{result['answer_eval']['ratio']:.2f}\t{result['source_eval']['ratio']:.2f}"
        )


def save_results(results: List[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run quick RAG evaluation cases.")
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "eval" / "book_eval_v1.json"),
        help="评测集 JSON 路径。",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="cases",
        help="只运行指定 case id，可重复传入。",
    )
    parser.add_argument(
        "--no-generate",
        action="store_true",
        help="不生成最终回答，直接评测检索 notes。",
    )
    parser.add_argument(
        "--output",
        default="",
        help="结果输出 JSON 路径；默认写入 eval/results 目录。",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    cases = select_cases(load_cases(dataset_path), args.cases or [])
    if not cases:
        raise SystemExit("No evaluation cases selected.")

    results = []
    for case in cases:
        results.append(await run_case(case, generate_answer=not args.no_generate))

    print_summary(results)

    output_path = (
        Path(args.output)
        if args.output
        else PROJECT_ROOT / "eval" / "results" / f"quick_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    )
    save_results(results, output_path)
    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
