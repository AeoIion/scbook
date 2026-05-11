# -*- coding: utf-8 -*-
"""scbook 题库练习评测主驱动。

直接 import generate_quiz / grade_answer 走代码内部，避免 HTTP 一层（也方便 peek refs）。
6 个维度：
  A 答案接地  B 要点接地  C 引用相关性  D 干扰项纯度（A/B/D 由 G1 一次判完）
  E 判分一致性（注入 gold/wrong/partial 三种答案，比对 grade verdict）
  F 出题质量（5 轴 1-5）

用法：
  cd /data/scbook/search
  python3 eval/run_quiz_eval.py [--out eval/results/quiz_v1_<name>.json] [--concurrency 5] [--ids ch1-e,ch2-h]
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

# ── 让 src 可 import ──────────────────────────────────────────────────────
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.conversation.quiz_flow import (
    generate_quiz,
    grade_answer,
    _quiz_state,
)
from eval.quiz_judge_prompts import (
    build_judge_grounding,
    build_judge_source_relevance,
    build_judge_question_quality,
    parse_grade_verdict,
    grading_verdict_ok,
)

# ── CLI ───────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default=str(_HERE / "quiz_eval_v1.json"))
parser.add_argument("--out", default="")
parser.add_argument("--ids", default="", help="只跑指定 id（逗号分隔）")
parser.add_argument("--concurrency", type=int, default=5)
parser.add_argument("--gen-concurrency", type=int, default=3, help="generate 阶段并发（防过载）")
args = parser.parse_args()

if not args.out:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out = str(_HERE / "results" / f"quiz_v1_{ts}.json")
os.makedirs(os.path.dirname(args.out), exist_ok=True)

# ── Judge LLM（与主系统同一份配置） ───────────────────────────────────────
LLM_URL   = os.getenv("LLM_API_URL", "http://192.168.132.78:8000/v1/chat/completions")
LLM_MODEL = os.getenv("LLM_MODEL_ID", "llm")
LLM_KEY   = os.getenv("LLM_API_KEY", "")
JUDGE_THINKING = os.getenv("JUDGE_THINKING", "1").lower() in ("1", "true", "yes")
JUDGE_TIMEOUT = int(os.getenv("JUDGE_TIMEOUT", "240"))


async def call_judge(prompt: str, max_tokens: int = 4000) -> str:
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if LLM_KEY:
        if not JUDGE_THINKING:
            payload["thinking"] = {"type": "disabled"}
        # else: 不加 thinking 字段，DeepSeek 默认推理模式开
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if LLM_KEY:
        headers["Authorization"] = f"Bearer {LLM_KEY}"
    async with httpx.AsyncClient(timeout=JUDGE_TIMEOUT) as client:
        resp = await client.post(LLM_URL, json=payload, headers=headers)
        resp.raise_for_status()
        return (resp.json()["choices"][0]["message"]["content"] or "").strip()


def parse_json_block(text: str) -> Dict:
    if not text:
        return {}
    cleaned = text.strip()
    cleaned = cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", cleaned)
        if not m:
            return {}
        try:
            return json.loads(m.group(0))
        except Exception:
            return {}


# ── 调用 generate_quiz：消费 NDJSON 流，捕获 quiz_id + public_questions ───
async def run_generate(case: Dict) -> Dict:
    payload = {
        "mode": case["mode"],
        "chapters": case.get("chapters"),
        "instruction": case.get("instruction"),
        "qtype": case["qtype"],
        "count": case.get("count", 1),
        "difficulty": case.get("difficulty", "medium"),
    }
    quiz_id = None
    public_questions = []
    chunks_preview = []
    elapsed_ms = None
    error = None
    started = time.perf_counter()
    try:
        async for line in generate_quiz(**payload):
            line = (line or "").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            t = ev.get("type")
            if t == "quiz_id":
                quiz_id = ev.get("quiz_id")
            elif t == "chunks":
                chunks_preview = ev.get("chunks") or []
            elif t == "questions":
                public_questions = ev.get("questions") or []
                elapsed_ms = ev.get("elapsed_ms")
                quiz_id = ev.get("quiz_id") or quiz_id
            elif t == "error":
                error = ev.get("content")
    except Exception as e:
        error = f"generate exception: {e!r}"
    wall_ms = round((time.perf_counter() - started) * 1000, 1)

    # peek quiz_state 拿真实内部 refs / answer / key_points
    internal_questions = []
    verification_log = None
    if quiz_id and quiz_id in _quiz_state:
        verification_log = _quiz_state[quiz_id].get("verification")
        for q in _quiz_state[quiz_id]["questions"]:
            internal_questions.append({
                "id": q["id"],
                "type": q["type"],
                "question": q["question"],
                "options": q.get("options"),
                "answer": q.get("answer"),
                "key_points": q.get("key_points") or [],
                "dropped_kps": q.get("_dropped_kps") or [],
                "refs": [
                    {
                        "kb_id": r.get("kb_id"),
                        "chapter": r.get("chapter"),
                        "article": r.get("article"),
                        "item": r.get("item"),
                        "source_type": r.get("source_type"),
                        "content": r.get("content") or "",
                    }
                    for r in (q.get("refs") or [])
                ],
            })
    return {
        "quiz_id": quiz_id,
        "public_questions": public_questions,
        "internal_questions": internal_questions,
        "chunks_preview": chunks_preview,
        "generate_elapsed_ms": elapsed_ms,
        "wall_ms": wall_ms,
        "verification": verification_log,
        "error": error,
    }


# ── 维度 A/B/D（合并 G1） / C（G2） / F（G3） ─────────────────────────────
async def judge_one_question(q: Dict, requested_difficulty: str, requested_qtype: str) -> Dict:
    refs = q.get("refs") or []
    g1_prompt = build_judge_grounding(q, refs)
    g2_prompt = build_judge_source_relevance(q, refs)
    g3_prompt = build_judge_question_quality(q, refs, requested_difficulty, requested_qtype)
    g1_raw, g2_raw, g3_raw = await asyncio.gather(
        _safe_judge(g1_prompt),
        _safe_judge(g2_prompt),
        _safe_judge(g3_prompt),
        return_exceptions=False,
    )
    return {
        "grounding":  parse_json_block(g1_raw),
        "relevance":  parse_json_block(g2_raw),
        "quality":    parse_json_block(g3_raw),
        "raw_grounding": g1_raw[:500],
        "raw_relevance": g2_raw[:500],
        "raw_quality":   g3_raw[:500],
    }


async def _safe_judge(prompt: str) -> str:
    try:
        return await call_judge(prompt)
    except Exception as e:
        return json.dumps({"_error": str(e)}, ensure_ascii=False)


# ── 维度 E：判分一致性 ───────────────────────────────────────────────────
def build_canned_answers(q: Dict) -> List[Dict]:
    """为一道题构造 gold / wrong / partial 三种答案。"""
    qtype = q.get("type")
    options = q.get("options") or []
    answer = q.get("answer") or ""
    key_points = q.get("key_points") or []

    out = []
    if qtype == "mcq":
        # gold = 正确选项原文（带字母前缀以匹配前端发送格式）
        gold_letter = "?"
        for i, opt in enumerate(options):
            if (opt or "").strip() == answer.strip():
                gold_letter = chr(65 + i)
                break
        out.append({"label": "gold", "user_answer": f"{gold_letter}. {answer}"})
        # wrong = 不同的选项；找一个与 answer 不同的
        wrong_opt = next((o for o in options if (o or "").strip() != answer.strip()), None)
        if wrong_opt:
            wrong_letter = chr(65 + options.index(wrong_opt))
            out.append({"label": "wrong", "user_answer": f"{wrong_letter}. {wrong_opt}"})
        # mcq 没有 partial
    else:
        out.append({"label": "gold",    "user_answer": answer or "（无）"})
        out.append({"label": "wrong",   "user_answer": "我不知道，跟题目无关，随便写两句。"})
        # 单 kp 题（key_points[0] ≈ 标准答案）跑 partial 测试没意义——partial 必然等于 gold
        # 只在 ≥ 2 个 kp 时跑 partial：取前一半 kp 拼起来作为"半对"答案
        if len(key_points) >= 2:
            half = max(1, len(key_points) // 2)
            partial_text = "；".join(str(kp) for kp in key_points[:half])
            out.append({"label": "partial", "user_answer": partial_text})
    return out


async def run_grading_test(quiz_id: str, q: Dict) -> List[Dict]:
    """跑 gold/wrong/(partial) 三档答案，回收 verdict + 一致性。"""
    canned = build_canned_answers(q)
    qtype = q.get("type")
    out: List[Dict] = []

    async def _one(answer_obj: Dict) -> Dict:
        grade_md = ""
        err = None
        try:
            async for line in grade_answer(
                quiz_id=quiz_id,
                question_id=q["id"],
                user_answer=answer_obj["user_answer"],
            ):
                line = (line or "").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                t = ev.get("type")
                if t == "grade_md":
                    grade_md = ev.get("content") or grade_md
                elif t == "error":
                    err = ev.get("content")
        except Exception as e:
            err = f"grade exception: {e!r}"
        verdict = parse_grade_verdict(grade_md, qtype)
        ok = grading_verdict_ok(answer_obj["label"], verdict, qtype)
        return {
            "label": answer_obj["label"],
            "user_answer": answer_obj["user_answer"],
            "grade_md_preview": grade_md[:500],
            "verdict": verdict,
            "expected_ok": ok,
            "error": err,
        }

    # gold/wrong/partial 串行（避免 grade LLM 并发）
    for c in canned:
        out.append(await _one(c))
    return out


# ── 单 case 流程 ─────────────────────────────────────────────────────────
async def process_case(case: Dict, sem_judge: asyncio.Semaphore) -> Dict:
    case_started = time.perf_counter()
    print(f"[case] {case['id']} mode={case['mode']} qtype={case['qtype']} diff={case.get('difficulty')} count={case.get('count', 1)}")
    gen = await run_generate(case)
    if gen.get("error") or not gen.get("internal_questions"):
        return {
            "case": case,
            "generate": gen,
            "questions": [],
            "wall_ms": round((time.perf_counter() - case_started) * 1000, 1),
        }

    quiz_id = gen["quiz_id"]
    requested_difficulty = case.get("difficulty", "medium")
    requested_qtype = case.get("qtype")

    async def _per_q(q: Dict) -> Dict:
        async with sem_judge:
            judge_res = await judge_one_question(q, requested_difficulty, requested_qtype)
        # 判分一致性单独跑（grade_answer 也调 LLM，受限于 sem_judge）
        async with sem_judge:
            grading_res = await run_grading_test(quiz_id, q)
        return {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "options": q.get("options"),
            "answer": q.get("answer"),
            "key_points": q.get("key_points") or [],
            "refs_count": len(q.get("refs") or []),
            "judge": judge_res,
            "grading": grading_res,
        }

    q_results = await asyncio.gather(*[_per_q(q) for q in gen["internal_questions"]])
    return {
        "case": case,
        "generate": {
            "quiz_id": gen["quiz_id"],
            "public_questions": gen["public_questions"],
            "chunks_preview": gen["chunks_preview"],
            "generate_elapsed_ms": gen["generate_elapsed_ms"],
            "wall_ms": gen["wall_ms"],
            "internal_question_count": len(gen["internal_questions"]),
            "verification": gen.get("verification"),
        },
        "questions": q_results,
        "wall_ms": round((time.perf_counter() - case_started) * 1000, 1),
    }


# ── 聚合 ────────────────────────────────────────────────────────────────
def aggregate(results: List[Dict]) -> Dict:
    """计算 6 维总体指标 + 分难度/qtype/mode 切片。"""
    flat_q: List[Tuple[Dict, Dict]] = []  # (case, q_result)
    for r in results:
        case = r.get("case") or {}
        for q in r.get("questions", []):
            flat_q.append((case, q))

    if not flat_q:
        return {
            "summary": {"error": "no questions evaluated", "n_cases": len(results)},
            "by_difficulty": {},
            "by_qtype": {},
            "by_mode": {},
        }

    f_axes = ["clarity", "difficulty_match", "knowledge_value", "answer_uniqueness", "qtype_fit"]
    def _avg(xs): return round(sum(xs) / len(xs), 2) if xs else None

    # ── 维度 A：answer_grounded （含 unknown 桶；分母固定 = n_questions）
    a_grounded = a_partial = a_fab = a_unknown = 0
    for _, q in flat_q:
        v = (q["judge"]["grounding"] or {}).get("answer_grounded")
        if v == "grounded":   a_grounded += 1
        elif v == "partial":  a_partial += 1
        elif v == "fabricated": a_fab += 1
        else:                 a_unknown += 1

    # ── 维度 B：key_points —— 分母 = 内部 kp 总数；judge 漏判的算 unknown
    b_grounded = b_ungrounded = b_unknown = 0
    for _, q in flat_q:
        internal_kps = q.get("key_points") or []
        judge_kps = (q["judge"]["grounding"] or {}).get("key_points") or []
        # 长度对齐：用内部计数为权威；judge 多出来的丢弃，少了的算 unknown
        for i in range(len(internal_kps)):
            if i < len(judge_kps):
                kp = judge_kps[i]
                g = kp.get("grounded")
                if g is True:    b_grounded += 1
                elif g is False: b_ungrounded += 1
                else:            b_unknown += 1
            else:
                b_unknown += 1
    b_total = b_grounded + b_ungrounded + b_unknown   # = sum(internal_kps)

    # ── 维度 C：source_relevance —— 分母 = 内部 refs 总数
    c_used = c_loose = c_unused = c_unknown = 0
    for _, q in flat_q:
        internal_refs = q.get("refs_count") or 0
        judge_refs = (q["judge"]["relevance"] or {}).get("refs") or []
        for i in range(internal_refs):
            if i < len(judge_refs):
                v = judge_refs[i].get("verdict")
                if v == "yes":   c_used += 1
                elif v == "loose": c_loose += 1
                elif v == "no":  c_unused += 1
                else:            c_unknown += 1
            else:
                c_unknown += 1
    c_total = c_used + c_loose + c_unused + c_unknown

    # ── 维度 D：mcq 干扰项纯度 —— 按位置分（正确位置 vs 干扰位置）
    d_correct_total = d_correct_grounded = d_correct_misverdict = 0
    d_distractor_total = d_distractor_safe = d_distractor_redflag = d_distractor_fab = d_distractor_unknown = 0
    for _, q in flat_q:
        if q["type"] != "mcq":
            continue
        ans = (q.get("answer") or "").strip()
        opts_judge = (q["judge"]["grounding"] or {}).get("options") or []
        for opt in opts_judge:
            v = opt.get("verdict")
            otext = (opt.get("option") or "").strip()
            is_correct_pos = (otext == ans)
            if is_correct_pos:
                d_correct_total += 1
                if v == "true_correct":
                    d_correct_grounded += 1
                else:
                    # 正确选项被 judge 标其他 verdict（fabricated / fact_in_book... / true_distractor）都是真问题
                    d_correct_misverdict += 1
            else:
                d_distractor_total += 1
                if v == "true_distractor":
                    d_distractor_safe += 1
                elif v == "fact_in_book_but_marked_wrong":
                    d_distractor_redflag += 1   # ← 唯一的真红旗
                elif v == "fabricated":
                    d_distractor_fab += 1        # mcq 正常造干扰，不算红旗
                else:
                    d_distractor_unknown += 1

    # ── 维度 E：grading
    e_total = e_ok = 0
    for _, q in flat_q:
        for g in q["grading"] or []:
            e_total += 1
            if g.get("expected_ok"):
                e_ok += 1

    # ── 维度 F：质量——先算每题 5 轴均分，再题间均分（per-q mean → mean of means）
    per_q_avgs: List[float] = []
    f_axis_per_q: Dict[str, List[float]] = {ax: [] for ax in f_axes}
    for _, q in flat_q:
        qual = q["judge"]["quality"] or {}
        axis_vals = []
        for ax in f_axes:
            v = qual.get(ax)
            if isinstance(v, (int, float)) and 1 <= v <= 5:
                axis_vals.append(float(v))
                f_axis_per_q[ax].append(float(v))
        if axis_vals:
            per_q_avgs.append(sum(axis_vals) / len(axis_vals))

    summary = {
        "n_cases": len(results),
        "n_questions": len(flat_q),
        "A_answer_grounded_pct":  pct(a_grounded, len(flat_q)),
        "A_partial_pct":          pct(a_partial,  len(flat_q)),
        "A_fabricated_pct":       pct(a_fab,      len(flat_q)),
        "A_unknown_pct":          pct(a_unknown,  len(flat_q)),
        "B_keypoint_grounded_pct":  pct(b_grounded, b_total),
        "B_keypoint_ungrounded_pct": pct(b_ungrounded, b_total),
        "B_keypoint_unknown_pct":    pct(b_unknown, b_total),
        "B_keypoint_total": b_total,
        "C_used_pct":    pct(c_used, c_total),
        "C_loose_pct":   pct(c_loose, c_total),
        "C_unused_pct":  pct(c_unused, c_total),
        "C_unknown_pct": pct(c_unknown, c_total),
        "C_total_refs":  c_total,
        # D 拆分：正确位置（应 100% true_correct）vs 干扰位置（只看 redflag）
        "D_correct_total":          d_correct_total,
        "D_correct_grounded_pct":   pct(d_correct_grounded, d_correct_total) if d_correct_total else None,
        "D_correct_misverdict_pct": pct(d_correct_misverdict, d_correct_total) if d_correct_total else None,
        "D_distractor_total":       d_distractor_total,
        "D_distractor_safe_pct":    pct(d_distractor_safe, d_distractor_total) if d_distractor_total else None,
        "D_distractor_redflag_pct": pct(d_distractor_redflag, d_distractor_total) if d_distractor_total else None,
        "D_distractor_fabricated_pct": pct(d_distractor_fab, d_distractor_total) if d_distractor_total else None,
        "D_distractor_unknown_pct": pct(d_distractor_unknown, d_distractor_total) if d_distractor_total else None,
        "E_grading_ok_pct": pct(e_ok, e_total),
        "E_total_grades":   e_total,
        "F_quality_axes_avg": {ax: _avg(f_axis_per_q[ax]) for ax in f_axes},
        "F_quality_overall_avg": _avg(per_q_avgs),  # per-q 均分再题间均分
    }

    # 分切片
    def _slice(filt) -> Dict:
        sub = [(c, q) for c, q in flat_q if filt(c, q)]
        if not sub:
            return {"n_questions": 0}
        a_g = sum(1 for _, q in sub if (q["judge"]["grounding"] or {}).get("answer_grounded") == "grounded")
        e_t = e_o = 0
        for _, q in sub:
            for g in q["grading"] or []:
                e_t += 1
                if g.get("expected_ok"):
                    e_o += 1
        # F：先每题平均，再题间平均
        per_q = []
        for _, q in sub:
            qual = q["judge"]["quality"] or {}
            vs = [qual[ax] for ax in f_axes if isinstance(qual.get(ax), (int, float)) and 1 <= qual[ax] <= 5]
            if vs:
                per_q.append(sum(vs) / len(vs))
        avg_refs = round(sum(q["refs_count"] for _, q in sub) / len(sub), 2)
        return {
            "n_questions": len(sub),
            "A_answer_grounded_pct": pct(a_g, len(sub)),
            "E_grading_ok_pct": pct(e_o, e_t) if e_t else None,
            "F_quality_avg": _avg(per_q),
            "avg_refs_per_q": avg_refs,
        }

    by_difficulty = {
        d: _slice(lambda c, q, d=d: (c.get("difficulty") or "medium") == d)
        for d in ("easy", "medium", "hard")
    }
    by_qtype = {
        t: _slice(lambda c, q, t=t: c.get("qtype") == t)
        for t in ("mcq", "short")
    }
    by_mode = {
        m: _slice(lambda c, q, m=m: c.get("mode") == m)
        for m in ("chapter", "instruction")
    }

    # 失败 / 红旗 case 排名（只把"真问题"算分；mcq 干扰项编造合理错误选项是正常行为）
    suspects = []
    for case, q in flat_q:
        score = 0
        flags = []
        g = q["judge"]["grounding"] or {}
        # A：答案接地
        if g.get("answer_grounded") == "fabricated":
            score += 100; flags.append("answer_fabricated")
        elif g.get("answer_grounded") == "partial":
            score += 30;  flags.append("answer_partial")
        # B：要点接地
        ungrounded_kp = sum(1 for kp in (g.get("key_points") or []) if not kp.get("grounded"))
        if ungrounded_kp:
            score += 10 * ungrounded_kp
            flags.append(f"kp_not_grounded_x{ungrounded_kp}")
        # D：选项问题——只算真红旗。区分"正确选项位置"vs"干扰项位置"
        correct_text = (q.get("answer") or "").strip()
        for opt in (g.get("options") or []):
            opt_text = (opt.get("option") or "").strip()
            v = opt.get("verdict")
            is_correct_pos = (opt_text == correct_text)
            if is_correct_pos:
                if v == "fabricated":
                    score += 100; flags.append("correct_answer_fabricated"); break
                if v == "fact_in_book_but_marked_wrong":
                    score += 100; flags.append("correct_answer_misclassified"); break
                # true_correct 是预期；true_distractor 在正确位置才是错的
                if v == "true_distractor":
                    score += 60; flags.append("correct_answer_judge_says_wrong"); break
            else:
                # 干扰项位置：fabricated 是 mcq 正常造干扰；只有 fact_in_book_but_marked_wrong 才红旗
                if v == "fact_in_book_but_marked_wrong":
                    score += 50; flags.append("distractor_redflag"); break
        # E：判分一致性
        for grade in q["grading"] or []:
            if not grade.get("expected_ok"):
                score += 20; flags.append(f"grade_fail_{grade.get('label')}")
        # F：质量低于阈值
        qual = q["judge"]["quality"] or {}
        f_vals_q = [qual[ax] for ax in f_axes if isinstance(qual.get(ax), (int, float))]
        avg_q = _avg(f_vals_q) if f_vals_q else None
        if avg_q is not None and avg_q < 3.5:
            score += int((3.5 - avg_q) * 40); flags.append(f"low_quality_{avg_q}")
        # 单轴极低也红旗（如 knowledge_value=2 表示考的是垃圾内容）
        for ax in f_axes:
            v = qual.get(ax)
            if isinstance(v, (int, float)) and v <= 2:
                score += 20; flags.append(f"low_{ax}_{v}")
        if score > 0:
            suspects.append({
                "case_id": case.get("id"),
                "qid": q.get("id"),
                "qtype": q.get("type"),
                "difficulty": case.get("difficulty"),
                "score": score,
                "flags": list(dict.fromkeys(flags)),  # 去重保序
                "question": q.get("question"),
                "answer": q.get("answer"),
                "judge_quality_comments": qual.get("comments"),
            })
    suspects.sort(key=lambda x: -x["score"])
    top_suspects = suspects[:10]

    return {
        "summary": summary,
        "by_difficulty": by_difficulty,
        "by_qtype": by_qtype,
        "by_mode": by_mode,
        "top_suspects": top_suspects,
    }


def pct(num: int, denom: int) -> Optional[float]:
    if not denom:
        return None
    return round(100.0 * num / denom, 1)


# ── 主入口 ───────────────────────────────────────────────────────────────
async def main():
    with open(args.dataset, "r", encoding="utf-8") as f:
        data = json.load(f)
    cases = data.get("cases") or []
    if args.ids:
        wanted = set(s.strip() for s in args.ids.split(",") if s.strip())
        cases = [c for c in cases if c.get("id") in wanted]
    if not cases:
        print("no cases to run")
        return

    sem_gen = asyncio.Semaphore(max(1, args.gen_concurrency))
    sem_judge = asyncio.Semaphore(max(1, args.concurrency))

    async def _wrapped(case):
        async with sem_gen:
            try:
                return await process_case(case, sem_judge)
            except Exception as e:
                traceback.print_exc()
                return {"case": case, "error": f"{e!r}", "questions": []}

    started = time.perf_counter()
    results = await asyncio.gather(*[_wrapped(c) for c in cases])
    wall_s = round(time.perf_counter() - started, 1)

    aggregated = aggregate(results)
    out = {
        "meta": {
            "dataset": args.dataset,
            "timestamp": datetime.now().isoformat(),
            "n_cases_run": len(cases),
            "wall_time_s": wall_s,
            "judge_thinking": JUDGE_THINKING,
            "concurrency_judge": args.concurrency,
            "concurrency_gen":   args.gen_concurrency,
        },
        **aggregated,
        "results": results,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n=== DONE in {wall_s}s ===")
    print(f"output: {args.out}")
    print(json.dumps(aggregated["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
