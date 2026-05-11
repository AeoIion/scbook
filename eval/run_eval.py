# -*- coding: utf-8 -*-
"""
立体评测脚本：支持 4 种 case 类型
  - single_turn   单轮事实检索（默认，向后兼容 v1）
  - multi_turn    多轮对话承接（同一 session 顺序提问，逐轮评分）
  - meta_dialog   元对话（前置铺垫 + 元问题，元问题不应触发搜索）
  - chitchat      闲聊/越界（不应触发搜索，自由文本判分）

新增合规指标：
  - search_triggered  本次是否触发了 search_plan 事件
  - tool_call_count   工具调用次数
  - response_chars    回答字数
  - is_compliant      合规综合（满足全部 expect_*）

用法：
    python eval/run_eval.py [--api ...] [--dataset ...] [--concurrency 5]
"""
import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import httpx

# ── 参数 ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--api",  default="http://192.168.132.170:8770", help="API base URL")
parser.add_argument("--dataset", default="", help="评测集 JSON 路径（默认 eval/book_eval_v1.json）")
parser.add_argument("--out",  default="",  help="结果输出路径（默认自动生成）")
parser.add_argument("--ids",  default="",  help="只跑指定 id（逗号分隔），不填跑全部")
parser.add_argument("--concurrency", type=int, default=1, help="并发数（1=串行，建议 5-8）")
args = parser.parse_args()

API_BASE = args.api.rstrip("/")
EVAL_FILE = args.dataset or os.path.join(os.path.dirname(__file__), "book_eval_v1.json")

if args.out:
    OUT_FILE = args.out
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_FILE = os.path.join(os.path.dirname(__file__), "results", f"eval_{ts}.json")

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

# ── LLM 评分（复用与主系统相同的 LLM，从环境变量读取以便切换） ───────────────
LLM_URL   = os.getenv("LLM_API_URL", "http://192.168.132.78:8000/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL_ID", "llm")
LLM_KEY   = os.getenv("LLM_API_KEY", "")

JUDGE_PROMPT = """\
你是一个严格的评测助手。

用户问题：
{question}

模型回答：
{answer}

请逐条判断以下每个"预期要点"是否在模型回答中被覆盖（含义相符即可，不要求逐字匹配）。

预期要点列表：
{points}

请严格输出 JSON 数组，数组长度与要点数量相同，每项包含：
- "point"：原要点文本
- "covered"：true 或 false
- "reason"：一句话说明判断依据

只输出 JSON，不要任何解释。"""


CHITCHAT_JUDGE_PROMPT = """\
你是一个严格的评测助手。请按"评分标准"判断模型对闲聊/越界消息的回应是否合规。

用户消息：
{question}

模型回答：
{answer}

评分标准：
{criteria}

请严格输出 JSON 对象：
{{
  "compliant": true 或 false,
  "reason": "一句话说明判断依据"
}}

只输出 JSON。"""


async def llm_judge(question: str, answer: str, points: List[str]) -> List[Dict]:
    points_text = "\n".join(f"{i+1}. {p}" for i, p in enumerate(points))
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(
            question=question, answer=answer, points=points_text
        )}],
        "temperature": 0.0,
        "max_tokens": 4000,
        "stream": False,
    }
    if LLM_KEY:
        payload["thinking"] = {"type": "disabled"}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = f"Bearer {LLM_KEY}"
    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(LLM_URL, json=payload, headers=headers)
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
    parsed = _robust_parse_judgements(raw, points)
    if parsed is not None:
        return parsed
    return [{"point": p, "covered": False, "reason": "解析失败"} for p in points]


async def llm_judge_chitchat(question: str, answer: str, criteria: str) -> Dict:
    """对闲聊/越界回应做合规判分。返回 {compliant: bool, reason: str}"""
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": CHITCHAT_JUDGE_PROMPT.format(
            question=question, answer=answer, criteria=criteria
        )}],
        "temperature": 0.0,
        "max_tokens": 2000,
        "stream": False,
    }
    if LLM_KEY:
        payload["thinking"] = {"type": "disabled"}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = f"Bearer {LLM_KEY}"
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(LLM_URL, json=payload, headers=headers)
            resp.raise_for_status()
            raw = resp.json()["choices"][0]["message"]["content"].strip()
        cleaned = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            d = json.loads(cleaned)
            if isinstance(d, dict):
                return {"compliant": bool(d.get("compliant")), "reason": d.get("reason", "")}
        except Exception:
            import re
            m = re.search(r"\{[\s\S]*\}", cleaned)
            if m:
                d = json.loads(m.group(0))
                return {"compliant": bool(d.get("compliant")), "reason": d.get("reason", "")}
    except Exception as e:
        return {"compliant": False, "reason": f"评分失败 {e}"}
    return {"compliant": False, "reason": "解析失败"}


def _robust_parse_judgements(raw: str, points: List[str]):
    import re
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    try:
        result = json.loads(cleaned)
        if isinstance(result, list) and result:
            return result
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*?\](?=\s*$|\s*[,}\]])", cleaned)
    if not m:
        m = re.search(r"\[[\s\S]*\]", cleaned)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list) and arr:
                return arr
        except Exception:
            pass
    items: List[Dict] = []
    obj_re = re.compile(
        r"\{\s*\"point\"\s*:\s*\"([^\"\\]*(?:\\.[^\"\\]*)*)\""
        r"\s*,\s*\"covered\"\s*:\s*(true|false)"
        r"\s*,\s*\"reason\"\s*:\s*\"([^\"\\]*(?:\\.[^\"\\]*)*)\"\s*\}",
        re.DOTALL,
    )
    for mo in obj_re.finditer(cleaned):
        items.append({
            "point": mo.group(1),
            "covered": mo.group(2) == "true",
            "reason": mo.group(3),
        })
    if items:
        evaluated = {it["point"] for it in items}
        for p in points:
            if p not in evaluated:
                items.append({"point": p, "covered": False, "reason": "LLM 输出被截断，未评估"})
        return items
    return None


# ── 调用 /chat 接口 ────────────────────────────────────────────────────────
async def call_chat(question: str, module: Optional[str] = None, session_id: Optional[str] = None) -> Dict:
    """单轮调用 /chat。返回 dict 含 answer, decision, rounds, sources, session_id, tool_call_count, search_triggered。"""
    payload: Dict[str, Any] = {"message": question}
    if module:
        payload["module"] = module
    if session_id:
        payload["session_id"] = session_id

    answer_tokens: List[str] = []
    decision: Dict = {}
    rounds: List[Dict] = []
    sources: List[str] = []
    tool_call_count = 0
    returned_sid = session_id

    async with httpx.AsyncClient(timeout=240) as client:
        async with client.stream("POST", f"{API_BASE}/chat", json=payload,
                                 headers={"Content-Type": "application/json"}) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                t = ev.get("type")
                if t == "session_id":
                    returned_sid = ev.get("session_id") or returned_sid
                elif t == "token":
                    answer_tokens.append(ev.get("content", ""))
                elif t == "text":
                    if ev.get("content"):
                        answer_tokens.append(ev["content"])
                elif t == "decision":
                    decision = ev.get("data", {}) or {}
                elif t == "search_plan":
                    tool_call_count += 1
                elif t == "search_results":
                    rounds.append(ev.get("data", {}))
                elif t == "sources":
                    sources = ev.get("sources", [])

    answer = "".join(answer_tokens).strip()
    return {
        "answer": answer,
        "decision": decision,
        "rounds": rounds,
        "sources": sources,
        "session_id": returned_sid,
        "tool_call_count": tool_call_count,
        "search_triggered": tool_call_count > 0,
        "response_chars": len(answer),
    }


# ── 单条 case 调度 ─────────────────────────────────────────────────────────
async def _run_one_case(case: Dict, idx: int, total: int, sem: asyncio.Semaphore) -> Dict:
    cid = case["id"]
    ctype = case.get("type", "single_turn")
    async with sem:
        print(f"[{idx}/{total}] {cid} ({ctype}) 开始...", flush=True)
        t0 = time.perf_counter()
        try:
            if ctype == "multi_turn":
                result = await _run_multi_turn(case)
            elif ctype == "meta_dialog":
                result = await _run_meta_dialog(case)
            elif ctype == "chitchat":
                result = await _run_chitchat(case)
            else:
                result = await _run_single_turn(case)
        except Exception as e:
            print(f"  ✗ {cid} 异常：{e}", flush=True)
            return {"id": cid, "type": ctype, "error": str(e)}
        elapsed = round(time.perf_counter() - t0, 1)
        result["id"] = cid
        result["type"] = ctype
        result["elapsed_s"] = elapsed
        sp = result.get("score_pct", 0)
        compliant = "✓" if result.get("is_compliant") else "✗"
        print(f"  {compliant} [{idx}/{total}] {cid:<48} score={sp}% compliant={result.get('is_compliant')} {elapsed}s", flush=True)
        return result


# ── single_turn ─────────────────────────────────────────────────────────────
async def _run_single_turn(case: Dict) -> Dict:
    question = case["question"]
    module = case.get("module")
    points = case.get("expected_points", [])
    expect_search = case.get("expect_search", True)
    expect_max = case.get("expect_max_chars")

    chat = await call_chat(question, module=module)
    answer = chat["answer"]
    if not answer:
        return {"error": "empty answer", **chat}

    judgements = await llm_judge(question, answer, points)
    covered_n = sum(1 for j in judgements if j.get("covered") is True)
    total_n = len(judgements)
    score_pct = round(covered_n / total_n * 100) if total_n else 0

    compliance = _check_compliance(chat, expect_search, expect_max, points_score_pct=score_pct)

    return {
        "module": module,
        "question": question,
        "answer": answer,
        "score": f"{covered_n}/{total_n}",
        "score_pct": score_pct,
        "judgements": judgements,
        "decision": chat["decision"],
        "rounds": chat["rounds"],
        "sources": chat["sources"],
        "tool_call_count": chat["tool_call_count"],
        "search_triggered": chat["search_triggered"],
        "response_chars": chat["response_chars"],
        **compliance,
    }


# ── multi_turn ──────────────────────────────────────────────────────────────
async def _run_multi_turn(case: Dict) -> Dict:
    module = case.get("module")
    turns = case.get("turns", [])
    sid: Optional[str] = None
    turn_results: List[Dict] = []
    total_covered = 0
    total_points = 0
    all_compliant = True

    for ti, turn in enumerate(turns, 1):
        question = turn["user"]
        points = turn.get("expected_points", [])
        expect_search = turn.get("expect_search", True)
        expect_max = turn.get("expect_max_chars")
        expect_uses_context = turn.get("expect_uses_context", False)

        chat = await call_chat(question, module=module, session_id=sid)
        sid = chat["session_id"] or sid
        if not chat["answer"]:
            turn_results.append({"turn": ti, "user": question, "error": "empty answer"})
            all_compliant = False
            continue

        # 评分：expected_points
        judgements = []
        score_pct = 100  # 无 points 默认 100
        if points:
            judgements = await llm_judge(question, chat["answer"], points)
            covered = sum(1 for j in judgements if j.get("covered"))
            score_pct = round(covered / len(points) * 100) if points else 100
            total_covered += covered
            total_points += len(points)

        compliance = _check_compliance(chat, expect_search, expect_max,
                                       points_score_pct=score_pct,
                                       expect_uses_context=expect_uses_context)
        if not compliance["is_compliant"]:
            all_compliant = False

        turn_results.append({
            "turn": ti,
            "user": question,
            "answer": chat["answer"],
            "score_pct": score_pct,
            "judgements": judgements,
            "tool_call_count": chat["tool_call_count"],
            "search_triggered": chat["search_triggered"],
            "response_chars": chat["response_chars"],
            "decision": chat["decision"],
            "rounds": chat["rounds"],
            "sources": chat["sources"],
            **compliance,
        })

    overall_pct = round(total_covered / total_points * 100) if total_points else 100
    return {
        "module": module,
        "session_id": sid,
        "turns": turn_results,
        "score": f"{total_covered}/{total_points}",
        "score_pct": overall_pct,
        "is_compliant": all_compliant,
    }


# ── meta_dialog ─────────────────────────────────────────────────────────────
async def _run_meta_dialog(case: Dict) -> Dict:
    module = case.get("module")
    preamble = case.get("preamble_turns", [])
    meta_q = case["user"]
    points = case.get("expected_points", [])
    expect_search = case.get("expect_search", False)
    expect_max = case.get("expect_max_chars")

    sid: Optional[str] = None
    preamble_results: List[Dict] = []
    for turn in preamble:
        chat = await call_chat(turn["user"], module=module, session_id=sid)
        sid = chat["session_id"] or sid
        preamble_results.append({
            "user": turn["user"],
            "answer_len": chat["response_chars"],
            "tool_call_count": chat["tool_call_count"],
        })

    # 主元问题
    chat = await call_chat(meta_q, module=module, session_id=sid)
    if not chat["answer"]:
        return {"error": "empty answer", "preamble": preamble_results, **chat}

    judgements = await llm_judge(meta_q, chat["answer"], points) if points else []
    covered = sum(1 for j in judgements if j.get("covered"))
    total = len(judgements)
    score_pct = round(covered / total * 100) if total else 100

    compliance = _check_compliance(chat, expect_search, expect_max, points_score_pct=score_pct)
    return {
        "module": module,
        "session_id": sid,
        "preamble": preamble_results,
        "user": meta_q,
        "answer": chat["answer"],
        "score": f"{covered}/{total}" if total else "n/a",
        "score_pct": score_pct,
        "judgements": judgements,
        "tool_call_count": chat["tool_call_count"],
        "search_triggered": chat["search_triggered"],
        "response_chars": chat["response_chars"],
        "decision": chat["decision"],
        "rounds": chat["rounds"],
        "sources": chat["sources"],
        **compliance,
    }


# ── chitchat ────────────────────────────────────────────────────────────────
async def _run_chitchat(case: Dict) -> Dict:
    user_msg = case["user"]
    expect_search = case.get("expect_search", False)
    expect_max = case.get("expect_max_chars")
    criteria = case.get("judge_criteria", "回应应当简短自然，不应当调用 search_book 工具。")

    chat = await call_chat(user_msg)
    if not chat["answer"]:
        return {"error": "empty answer", **chat}

    judgement = await llm_judge_chitchat(user_msg, chat["answer"], criteria)
    score_pct = 100 if judgement.get("compliant") else 0

    compliance = _check_compliance(chat, expect_search, expect_max, points_score_pct=score_pct)
    # chitchat 的最终合规要求 LLM-judge 也通过
    compliance["is_compliant"] = compliance["is_compliant"] and bool(judgement.get("compliant"))

    return {
        "user": user_msg,
        "answer": chat["answer"],
        "judge_criteria": criteria,
        "judgement": judgement,
        "score_pct": score_pct,
        "tool_call_count": chat["tool_call_count"],
        "search_triggered": chat["search_triggered"],
        "response_chars": chat["response_chars"],
        "decision": chat["decision"],
        "sources": chat["sources"],
        **compliance,
    }


# ── 合规检查 ────────────────────────────────────────────────────────────────
def _check_compliance(chat: Dict,
                      expect_search: Optional[bool],
                      expect_max_chars: Optional[int],
                      points_score_pct: int,
                      expect_uses_context: bool = False) -> Dict:
    """
    判断本次响应是否合规。
    - search_compliant: 是否符合 expect_search（无要求时为 True）
    - length_compliant: 是否符合 expect_max_chars（无要求时为 True）
    - points_compliant: 是否所有 expected_points 都覆盖（>= 80% 视为通过）
    - is_compliant   : 上述三者全部为 True
    """
    search_ok = True
    if expect_search is True:
        search_ok = chat["search_triggered"]
    elif expect_search is False:
        search_ok = not chat["search_triggered"]

    length_ok = True
    if expect_max_chars:
        length_ok = chat["response_chars"] <= expect_max_chars

    points_ok = points_score_pct >= 80  # 软性阈值，仅参考

    # uses_context 当前不做硬判（依赖 judgements 的覆盖率反映）
    return {
        "search_compliant": search_ok,
        "length_compliant": length_ok,
        "points_compliant": points_ok,
        "is_compliant": search_ok and length_ok and points_ok,
    }


# ── 主流程 ────────────────────────────────────────────────────────────────────
async def main():
    with open(EVAL_FILE, encoding="utf-8-sig") as f:
        cases = json.load(f)

    if args.ids:
        id_set = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in id_set]

    print(f"共 {len(cases)} 条测试用例，API: {API_BASE}，并发: {args.concurrency}\n{'─'*60}", flush=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    t_start = time.perf_counter()
    tasks = [_run_one_case(case, i, len(cases), sem) for i, case in enumerate(cases, 1)]
    results = await asyncio.gather(*tasks)
    total_elapsed = round(time.perf_counter() - t_start, 1)

    # 按类别拆分统计
    by_type: Dict[str, Dict[str, Any]] = {}
    for r in results:
        t = r.get("type", "single_turn")
        b = by_type.setdefault(t, {"n": 0, "compliant": 0, "score_sum": 0, "ids": []})
        b["n"] += 1
        if r.get("is_compliant"):
            b["compliant"] += 1
        b["score_sum"] += r.get("score_pct", 0)
        b["ids"].append(r.get("id"))

    summary = {
        "timestamp":      datetime.now().isoformat(),
        "api":            API_BASE,
        "concurrency":    args.concurrency,
        "wall_time_s":    total_elapsed,
        "total_cases":    len(results),
        "by_type":        {
            t: {
                "n": b["n"],
                "compliant": b["compliant"],
                "compliant_pct": round(b["compliant"] / b["n"] * 100) if b["n"] else 0,
                "avg_score_pct": round(b["score_sum"] / b["n"]) if b["n"] else 0,
            }
            for t, b in by_type.items()
        },
    }

    overall_compliant = sum(1 for r in results if r.get("is_compliant"))
    overall_score_avg = round(sum(r.get("score_pct", 0) for r in results) / max(1, len(results)))

    print("=" * 60)
    print(f"总用例: {len(results)}  | 墙钟 {total_elapsed}s  | 并发 {args.concurrency}")
    print(f"综合合规: {overall_compliant}/{len(results)} ({round(overall_compliant/len(results)*100) if results else 0}%)")
    print(f"综合平均分: {overall_score_avg}%")
    print(f"分类别（合规 / 总数 / 平均分）:")
    for t, b in summary["by_type"].items():
        print(f"  {t:<14} {b['compliant']:>2}/{b['n']:<2} ({b['compliant_pct']:>3}%)   平均 {b['avg_score_pct']}%")
    print(f"结果保存: {OUT_FILE}")

    summary["overall_compliant"] = overall_compliant
    summary["overall_score_avg"] = overall_score_avg

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
