# -*- coding: utf-8 -*-
"""题库练习：按章节随机出题 / 按指令出题，等用户作答后判分。

关键点：
- 题目和「答案 + 关键要点 + 引用片段」分两路：流给前端的题面只有 question + options
  （选择题），答案与原文留在服务端 quiz_state，等用户提交后再用来判分。
- 判分时，原文出处由后端确定性拼接，避免模型篡改章节/原文。
- 状态在内存（quiz_state），重启即丢，目前不持久化。
"""
import asyncio
import json
import random
import re
import threading
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from loguru import logger

from ..config import Config
from ..knowledge.pg_store import PgVectorStore
from ..knowledge.searcher import (
    _build_full_context,
    _merge_query_results,
    _rerank_candidates,
    _search_one_query,
)
from ..utils.llm import llm_call

_store = PgVectorStore()

# 出题难度档位：调控喂给模型的原文片段规模 + 出题 prompt 指引。
# 难度越高，参考材料范围越大、模型需要把更多段落串联起来出题；
# 但 source_idx 机制保证模型只能引用给定片段标号，原文准确性不会因为难度变化而退化。
_DIFFICULTY_PROFILES = {
    "easy": {
        "label": "简单",
        "per_q": 2,    # 每题平均"备料"块数
        "cap":   8,    # 总块数上限
        "hint":  "单点知识考察：题目基于单段原文中的明确事实/定义/数字即可，不要刻意串联多段。",
    },
    "medium": {
        "label": "中等",
        "per_q": 4,
        "cap":   16,
        "hint":  "综合题：题目应该把同一章/相关节的 2-3 段原文中的事实关联起来作答，考察理解而不仅是记忆。",
    },
    "hard": {
        "label": "困难",
        "per_q": 7,
        "cap":   28,
        "hint":  (
            "统筹题：题目应当跨主题、跨小节融合多段原文，考察对全局逻辑的统筹能力。"
            "例如让用户对比不同理论 / 推演多步因果 / 整合多组数据。"
            "**每个 key_point 都必须能在你给出的 source_idx 引用片段中找到原文依据**——"
            "可以是直接陈述，也可以是简单合理推论，但禁止扩展到原文未提及的领域、案例或推论。"
            "如果某个'统筹观点'你想写但原文支撑不足，就不要写，宁可留白也不要外推。"
        ),
    },
}
_DEFAULT_DIFFICULTY = "medium"

# Hard 难度的接地校验：出题后用 judge LLM 校验每个 key_point 是否在 refs 里；
# 失败则带反馈重出 1 次；最终仍失败则丢弃未接地的 kp。
_HARD_VERIFY_RETRIES = 1

# 内存态（单进程单实例就够用；上规模再换 redis/PG）
_quiz_state: Dict[str, Dict[str, Any]] = {}
_quiz_lock = threading.RLock()


# ── 工具：JSON 抽取 ────────────────────────────────────────────────────────
def _parse_json_block(text: str) -> Dict:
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


def _ndjson(data: Dict) -> str:
    return json.dumps(data, ensure_ascii=False) + "\n"


# ── 元数据格式化 ────────────────────────────────────────────────────────────
def _ref_meta(chunk: Dict) -> Dict:
    """从 PG 返回行 / serialize 后的 chunk 抽取统一元数据视图。"""
    md = chunk.get("metadata") or {}
    return {
        "kb_id": chunk.get("kb_id") or "",
        "doc_title": chunk.get("doc_title") or md.get("doc_title") or "商业地产决策理论与战略实践",
        "chapter": chunk.get("chapter") or "",
        "article": chunk.get("article") or md.get("article") or "",
        "item": (md.get("item") or chunk.get("item") or ""),
        "source_type": md.get("source_type") or "",
        "content": (chunk.get("content") or "").strip(),
        "id": chunk.get("id"),
        "chunk_id": chunk.get("chunk_id"),
    }


_SOURCE_TYPE_LABEL = {
    "ocr_original": "原文",
    "explained": "通俗讲解",
    "study_guide": "学习指南",
    "mindmap": "思维导图",
}


def _format_ref_label(ref: Dict) -> str:
    bits = [
        ref.get("chapter"),
        ref.get("article"),
        ref.get("item"),
        _SOURCE_TYPE_LABEL.get(ref.get("source_type") or "", ""),
    ]
    return " | ".join(b for b in bits if b)


def _format_chunks_for_prompt(refs: List[Dict]) -> str:
    """把若干 ref 拼成 LLM prompt 中的"参考原文"段。"""
    lines = []
    for i, ref in enumerate(refs, 1):
        head = _format_ref_label(ref) or f"片段 {i}"
        body = (ref.get("content") or "").strip()
        lines.append(f"[{i}] 出处：{head}\n{body}")
    return "\n\n".join(lines) if lines else "（无）"


# ── 出题 prompt ────────────────────────────────────────────────────────────
_QTYPE_LABEL = {"mcq": "选择题（单选，4 个选项）", "short": "简答题"}


def _build_quiz_prompt(
    qtype: str,
    count: int,
    refs: List[Dict],
    extra_hint: str = "",
    difficulty: str = _DEFAULT_DIFFICULTY,
    retry_hint: str = "",
) -> str:
    qlabel = _QTYPE_LABEL.get(qtype, qtype)
    refs_text = _format_chunks_for_prompt(refs)
    profile = _DIFFICULTY_PROFILES.get(difficulty, _DIFFICULTY_PROFILES[_DEFAULT_DIFFICULTY])
    constraints = """要求：
- 题目必须能从下方原文中明确得到答案，不要凭训练知识造题，也不要写原文里没有的细节
- 选择题：4 个选项，1 个正确，3 个干扰项要合理（同主题、似是而非）
- 简答题：题面要让答案明确，避免开放发散
- answer 字段：选择题填正确选项的完整文本（不是字母）；简答题填一段标准答案
- key_points：作答要点列表（用于判分，简答题尤其重要）；**每个要点必须在 source_idx 引用片段中可核验**
- source_idx：本题依据的片段标号数组（如 [1, 3]），必须在给定片段范围内，且要真实包含你所引用的所有片段"""

    json_schema = """{
  "questions": [
    {
      "type": "mcq" 或 "short",
      "question": "题面（不要写'根据原文'之类的提示语，假装独立成题）",
      "options": ["选项A完整文本", "选项B...", "选项C...", "选项D..."],
      "answer": "标准答案",
      "key_points": ["要点1", "要点2"],
      "source_idx": [1, 2]
    }
  ]
}"""

    extra = f"\n\n出题侧重：{extra_hint}" if extra_hint else ""
    retry_block = f"\n\n⚠ 上一轮反馈（请认真看，不要重复同样的问题）：\n{retry_hint}" if retry_hint else ""
    difficulty_block = f"难度档位：**{profile['label']}**\n{profile['hint']}"
    return f"""你是《商业地产决策理论与战略实践》（王玮著）一书的出题老师。

请基于下方原文片段出 **{count} 道 {qlabel}**。{extra}{retry_block}

{difficulty_block}

{constraints}

参考原文：
{refs_text}

严格输出 JSON（不要多余文字、不要 markdown 代码块包装）：
{json_schema}"""


# ── 接地校验 prompt（hard 难度做 kp 校验；所有 mcq 做干扰项校验） ─────────
def _is_negation_question(text: str) -> bool:
    """否定句式探测——这种题型干扰项必然是真事实，不构成 redflag。"""
    text = text or ""
    return any(k in text for k in (
        "不是", "未被", "未明", "未在", "除了", "不属于",
        "哪一项不", "不包括", "不正确", "错误的是", "不符合",
    ))


def _build_verify_prompt(
    questions: List[Dict],
    refs: List[Dict],
    *,
    check_kps: bool = True,
    check_distractors: bool = False,
) -> str:
    refs_text = _format_chunks_for_prompt(refs)
    blocks = []
    has_negation_mcq = False
    for qi, q in enumerate(questions, 1):
        block_lines = [
            f"题 {qi}（type={q.get('type')}）：{q.get('question','')}",
            f"标准答案：{q.get('answer','')}",
        ]
        if check_kps:
            kps = q.get("key_points") or []
            kp_lines = "\n".join(f"  {ki}. {kp}" for ki, kp in enumerate(kps, 1)) or "  （无要点）"
            block_lines.append(f"key_points：\n{kp_lines}")
        if check_distractors and q.get("type") == "mcq":
            opts = q.get("options") or []
            ans = (q.get("answer") or "").strip()
            opt_lines = []
            for oi, opt in enumerate(opts, 1):
                marker = " ←标准答案" if (opt or "").strip() == ans else ""
                opt_lines.append(f"  {oi}. {opt}{marker}")
            block_lines.append("选项：\n" + "\n".join(opt_lines))
            if _is_negation_question(q.get("question") or ""):
                has_negation_mcq = True
                block_lines.append("⚠ 本题为**否定句式**：干扰项必然是原文里的真事实，正确答案才是'例外'。这种情况下任何干扰项都不应判 redflag。")
        blocks.append("\n".join(block_lines))
    questions_block = "\n\n".join(blocks)

    # 动态拼装审核条目
    audit_items = []
    if check_kps:
        audit_items.append("""
**A. 答案 + key_points 接地**（三档判定，与最终评测器对齐）：
- "grounded"   = 标准答案的所有关键事实/数据/概念/举例都能在原文直接读到（同义改写可）
- "partial"    = 大部分有依据但**有一部分（哪怕一句话/一个具体限定）原文未明确写**——例如：
  * "把 A 应用到 B" 而原文里没有 A→B 的直接联系（哪怕 A、B 各自都在原文）
  * 答案中加了原文未提及的限定（如"假设 X 不变"、"启示是 Y"）
  * 答案最后给了一个"结论/启示"是合理推断但原文没明说
- "ungrounded" = 答案的核心事实就是原文没有的（编造或外推）
- key_points：每条独立判 grounded true/false（同标准）""")
    if check_distractors:
        audit_items.append("""
**B. mcq 干扰项纯度**——判断每个**非答案**选项是否构成"red flag"：
- redflag 定义：「该选项**作为本题答案**在原文中**也成立**」，会让答题者无法在标准答案和该干扰项之间分辨
- **不是 redflag** 的情况（这些都正常）：
  * 选项里某个词在书里别处出现过，但作为本题答案在原文里不成立 → 是 true_distractor，不算 redflag
  * 否定句式题（"哪项不..."）的所有干扰项 → 不算 redflag（题型本身就要求干扰项是真事实）
  * 干扰项内容是合理编造的错误选项（mcq 正常做法）→ 不算 redflag
- **是 redflag** 的情况（要标）：
  * 原文里关于本题对象的描述就**正好是**这个干扰项内容，与标准答案并存""")

    schema_keys = ['"qid": 1']
    if check_kps:
        schema_keys += [
            '"answer_grounded": "grounded" 或 "partial" 或 "ungrounded"',
            '"answer_ungrounded_parts": "若不是 grounded，简述哪些部分原文没依据；若 grounded 留空"',
            '"key_points": [{"idx": 1, "grounded": true 或 false, "reason": "..."}]',
        ]
    if check_distractors:
        schema_keys += [
            '"distractors": [{"idx": 1, "is_redflag": true 或 false, "reason": "..."}]   // 仅对非答案选项给 verdict',
        ]
    schema = "{\n      " + ",\n      ".join(schema_keys) + "\n    }"

    return f"""你是严格的题目审核员。

原文片段：
{refs_text}

待审核：
{questions_block}

请逐项判断：
{"".join(audit_items)}

只输出 JSON（不要多余说明、不要 markdown）：
{{
  "questions": [
    {schema}
  ]
}}"""


async def _verify_grounding(
    questions: List[Dict],
    refs: List[Dict],
    *,
    check_kps: bool = True,
    check_distractors: bool = False,
) -> Dict:
    """统一校验：可选 kp 接地（hard 用）+ 可选 mcq 干扰项纯度（任何 mcq 用）。

    返回：{
        "passed": bool,
        "by_qid": {qid: {"kp_all_grounded","ungrounded":[],"answer_grounded","redflag_distractors":[]}},
        "feedback_text": "...",
    }
    校验调用失败时返回 passed=True（fail-open）。
    """
    if not check_kps and not check_distractors:
        return {"passed": True, "by_qid": {}, "feedback_text": "", "skipped": True}
    try:
        prompt = _build_verify_prompt(
            questions, refs,
            check_kps=check_kps,
            check_distractors=check_distractors,
        )
        raw = await llm_call(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=4000,
        )
    except Exception as e:
        logger.warning(f"verify LLM 调用失败，fail-open: {e}")
        return {"passed": True, "by_qid": {}, "feedback_text": "", "error": str(e)}

    parsed = _parse_json_block(raw)
    by_qid: Dict[int, Dict] = {}
    fb_lines: List[str] = []
    for q_entry in (parsed.get("questions") or []):
        try:
            qid = int(q_entry.get("qid"))
        except Exception:
            continue
        src_q = questions[qid - 1] if 1 <= qid <= len(questions) else None
        entry: Dict = {
            "kp_all_grounded": True,
            "ungrounded": [],
            "answer_grounded": None,
            "answer_problem": "",
            "redflag_distractors": [],
        }
        # ── kp 接地 ─────────────────────────────────
        if check_kps:
            for kp in (q_entry.get("key_points") or []):
                try:
                    idx = int(kp.get("idx"))
                except Exception:
                    continue
                if not kp.get("grounded"):
                    kp_text = ""
                    if src_q:
                        src_kps = src_q.get("key_points") or []
                        if 1 <= idx <= len(src_kps):
                            kp_text = src_kps[idx - 1]
                    entry["ungrounded"].append({
                        "idx": idx, "text": kp_text, "reason": kp.get("reason") or "",
                    })
                    if kp_text:
                        fb_lines.append(f"- 题{qid} 要点{idx}「{kp_text}」 → {kp.get('reason') or '原文找不到依据'}")
            entry["kp_all_grounded"] = not entry["ungrounded"]
            # answer_grounded 三档：grounded / partial / ungrounded（兼容旧 true/false）
            ag_raw = q_entry.get("answer_grounded")
            if ag_raw is True:
                entry["answer_grounded"] = "grounded"
            elif ag_raw is False:
                entry["answer_grounded"] = "ungrounded"
            elif isinstance(ag_raw, str) and ag_raw in ("grounded", "partial", "ungrounded"):
                entry["answer_grounded"] = ag_raw
            else:
                entry["answer_grounded"] = None  # judge 没返回有效值——保守视为通过（fail-open）
            entry["answer_problem"] = (q_entry.get("answer_ungrounded_parts") or "").strip()
            if entry["answer_grounded"] in ("partial", "ungrounded") and entry["answer_problem"]:
                fb_lines.append(
                    f"- 题{qid} 答案接地={entry['answer_grounded']}：{entry['answer_problem']}"
                )

        # ── mcq 干扰项 redflag ──────────────────────
        if check_distractors and src_q and src_q.get("type") == "mcq":
            ans = (src_q.get("answer") or "").strip()
            opts = src_q.get("options") or []
            for d in (q_entry.get("distractors") or []):
                try:
                    didx = int(d.get("idx"))
                except Exception:
                    continue
                if not (1 <= didx <= len(opts)):
                    continue
                opt_text = (opts[didx - 1] or "").strip()
                # 跳过正确答案位置（防止 judge 错把答案塞进 distractors 数组）
                if opt_text == ans:
                    continue
                if d.get("is_redflag"):
                    entry["redflag_distractors"].append({
                        "idx": didx,
                        "text": opt_text,
                        "reason": d.get("reason") or "",
                    })
                    fb_lines.append(
                        f"- 题{qid} 选项{didx}「{opt_text}」← redflag：原文中关于本题对象就是这个内容，与标准答案并存。"
                        f"重出时请改这个干扰项，避免与标准答案在原文中并立。"
                    )

        # 总通过判定（与最终评测器对齐：partial 也视为不通过）
        ok = True
        if check_kps:
            ag = entry["answer_grounded"]
            answer_ok = (ag is None) or (ag == "grounded")  # None=judge没返回，fail-open
            ok = ok and entry["kp_all_grounded"] and answer_ok
        if check_distractors:
            ok = ok and not entry["redflag_distractors"]
        entry["all_ok"] = ok
        by_qid[qid] = entry

    passed = all(v.get("all_ok") for v in by_qid.values()) if by_qid else True
    return {
        "passed": passed,
        "by_qid": by_qid,
        "feedback_text": "\n".join(fb_lines),
        "raw": raw[:600],
    }


def _drop_ungrounded_kps(questions: List[Dict], verify_result: Dict) -> List[Dict]:
    """接地校验失败、且重试后仍失败时调用：把未接地的 kp 从 question 中剔除。"""
    by_qid = verify_result.get("by_qid") or {}
    for qi, q in enumerate(questions, 1):
        info = by_qid.get(qi) or {}
        ungrounded = info.get("ungrounded") or []
        if not ungrounded:
            continue
        bad_idxs = {u["idx"] for u in ungrounded}
        new_kps = [kp for ki, kp in enumerate(q.get("key_points") or [], 1) if ki not in bad_idxs]
        q["key_points"] = new_kps
        q["_dropped_kps"] = [u.get("text") for u in ungrounded]
    return questions


# ── 判分 prompt ────────────────────────────────────────────────────────────
def _build_grade_prompt(question: Dict, user_answer: str, refs: List[Dict]) -> str:
    qtype = question.get("type")
    refs_text = _format_chunks_for_prompt(refs)
    options_text = ""
    if qtype == "mcq" and question.get("options"):
        options_text = "选项：\n" + "\n".join(
            f"  {chr(65 + i)}. {opt}" for i, opt in enumerate(question["options"])
        ) + "\n"

    if qtype == "mcq":
        rule = """- 给出"判定：✅ 正确 / ❌ 错误"
- 简要说明用户答案错在哪里、正确选项对在哪里（基于原文）
- 不要重复贴原文（系统会自动拼接出处）"""
        head = "## 判定\n"
    else:
        rule = """- 给出"评分：N / 10 分"（0-10 整数）
- 列出用户答案覆盖了哪些 key_points，遗漏了哪些
- 给出 1-2 条改进建议
- 不要重复贴原文（系统会自动拼接出处）"""
        head = "## 评分\n"

    return f"""你是《商业地产决策理论与战略实践》一书的判卷老师。请判断用户的答案。

题目：{question.get("question", "")}
{options_text}标准答案：{question.get("answer", "")}
关键要点：{json.dumps(question.get("key_points") or [], ensure_ascii=False)}

用户答案：
{user_answer}

参考原文：
{refs_text}

要求：
{rule}

输出 markdown，结构：
{head}xxx

## 评分理由
xxx
"""


# ── 出题主流程 ──────────────────────────────────────────────────────────────
def _sample_size_for(count: int, difficulty: str) -> int:
    profile = _DIFFICULTY_PROFILES.get(difficulty, _DIFFICULTY_PROFILES[_DEFAULT_DIFFICULTY])
    return min(profile["cap"], max(count * profile["per_q"], profile["per_q"]))


async def _gather_chunks_chapter_mode(
    chapters: List[str], count: int, difficulty: str
) -> List[Dict]:
    """按章节随机抽 chunk。难度越高抽得越多。"""
    sample_size = _sample_size_for(count, difficulty)
    rows = await asyncio.to_thread(
        _store.sample_chunks_by_chapters, chapters, sample_size, "kb_raw"
    )
    return rows


async def _gather_chunks_instruction_mode(
    instruction: str, count: int, difficulty: str
) -> List[Dict]:
    """按指令搜索：复用 _search_one_query 取相关原文（kb_raw + kb_explained）。"""
    target = _sample_size_for(count, difficulty)
    run = await _search_one_query(
        query=instruction,
        keywords=[instruction],
        intent="quiz instruction mode",
        kb_ids=["kb_raw", "kb_explained"],
        round_no=1,
    )
    merged = _merge_query_results([run])
    final = await _rerank_candidates(instruction, instruction, merged)
    return final[:target]


async def generate_quiz(
    *,
    mode: str,
    chapters: Optional[List[str]],
    instruction: Optional[str],
    qtype: str,
    count: int,
    difficulty: str = _DEFAULT_DIFFICULTY,
) -> AsyncIterator[str]:
    """流式出题。事件类型：
      status / chunks / questions / error
    """
    if difficulty not in _DIFFICULTY_PROFILES:
        difficulty = _DEFAULT_DIFFICULTY
    quiz_id = uuid.uuid4().hex
    yield _ndjson({"type": "quiz_id", "quiz_id": quiz_id})

    try:
        # 1) 拿到候选 chunks
        diff_label = _DIFFICULTY_PROFILES[difficulty]["label"]
        if mode == "chapter":
            if not chapters:
                yield _ndjson({"type": "error", "content": "未指定章节"})
                return
            yield _ndjson({"type": "status", "content": f"[{diff_label}] 从 {len(chapters)} 个章节随机抽取原文..."})
            chunks = await _gather_chunks_chapter_mode(chapters, count, difficulty)
        elif mode == "instruction":
            instr = (instruction or "").strip()
            if not instr:
                yield _ndjson({"type": "error", "content": "未提供出题指令"})
                return
            yield _ndjson({"type": "status", "content": f"[{diff_label}] 按指令检索：{instr[:40]}..."})
            chunks = await _gather_chunks_instruction_mode(instr, count, difficulty)
        else:
            yield _ndjson({"type": "error", "content": f"未知 mode: {mode}"})
            return

        if not chunks:
            yield _ndjson({"type": "error", "content": "未找到合适的原文片段，换个章节或换个指令试试"})
            return

        refs = [_ref_meta(c) for c in chunks]
        # 章节模式：把抽到的原文也回传给前端做"出题素材"展示（可选折叠）
        yield _ndjson({
            "type": "chunks",
            "chunks": [
                {
                    "kb_id": r.get("kb_id"),
                    "chapter": r.get("chapter"),
                    "article": r.get("article"),
                    "item": r.get("item"),
                    "source_type": r.get("source_type"),
                    "label": _format_ref_label(r),
                    "preview": (r.get("content") or "")[:240],
                }
                for r in refs
            ],
        })

        # 2) 调 LLM 出题（hard 难度带接地校验 + 1 次重试）
        yield _ndjson({"type": "status", "content": f"正在生成 {count} 道{_QTYPE_LABEL[qtype]}（{diff_label}）..."})
        extra_hint = instruction.strip() if (mode == "instruction" and instruction) else ""

        async def _gen_once(retry_hint: str = "") -> Tuple[List[Dict], float, str]:
            prompt = _build_quiz_prompt(
                qtype, count, refs,
                extra_hint=extra_hint,
                difficulty=difficulty,
                retry_hint=retry_hint,
            )
            t0 = time.perf_counter()
            try:
                raw = await llm_call(
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.5,  # 出题需要一些多样性
                    max_tokens=Config.AGENT_MAX_TOKENS,
                )
            except Exception as e:
                logger.exception(f"出题 LLM 调用失败: {e}")
                return [], 0.0, ""
            ms = round((time.perf_counter() - t0) * 1000, 1)
            parsed = _parse_json_block(raw)
            return parsed.get("questions") or [], ms, raw

        questions_raw, elapsed_ms, raw = await _gen_once()
        if not questions_raw:
            logger.warning(f"quiz LLM 未返回 questions: raw={raw[:500]!r}")
            yield _ndjson({"type": "error", "content": "出题失败：模型未返回有效题目"})
            return

        # 出题校验：以下任一情形开启 kp/answer 接地校验
        #   - difficulty=hard（任何题型）
        #   - 题型含 short（medium/easy 短答最容易"合理推断"外推，必须查）
        # 任何 mcq 题额外做干扰项纯度校验。
        # 任一失败都触发 1 次重出；仍失败则丢弃 ungrounded kp（mcq redflag 留 log）。
        verification_log: Dict[str, Any] = {"enabled": False}
        has_short = any(q.get("type") == "short" for q in questions_raw)
        check_kps = (difficulty == "hard") or has_short
        check_distractors = any(q.get("type") == "mcq" for q in questions_raw)
        if check_kps or check_distractors:
            verification_log["enabled"] = True
            verification_log["check_kps"] = check_kps
            verification_log["check_distractors"] = check_distractors
            scope = " + ".join(filter(None, [
                "kp 接地" if check_kps else "",
                "mcq 干扰项纯度" if check_distractors else "",
            ]))
            yield _ndjson({"type": "status", "content": f"校验：{scope}..."})
            v1 = await _verify_grounding(
                questions_raw, refs,
                check_kps=check_kps, check_distractors=check_distractors,
            )
            verification_log["round_1"] = {
                "passed": v1.get("passed"),
                "issue_summary": v1.get("feedback_text", "")[:600],
            }
            if not v1.get("passed"):
                logger.info(f"出题校验失败，进入重试。issues:\n{v1.get('feedback_text','')}")
                yield _ndjson({"type": "status", "content": "校验未通过，正在重新出题..."})
                retry_hint = (
                    "下面是上一轮出题的具体问题。重出时请避免：\n"
                    "1) 任何 key_point 在原文里找不到依据 → 该要点直接省掉，不要硬凑\n"
                    "2) 任何 mcq 干扰项与标准答案在原文中并立成立 → 改换其它合理错误选项\n"
                    + v1["feedback_text"]
                )
                q2, ms2, raw2 = await _gen_once(retry_hint=retry_hint)
                if q2:
                    v2 = await _verify_grounding(
                        q2, refs,
                        check_kps=check_kps, check_distractors=check_distractors,
                    )
                    verification_log["round_2"] = {
                        "passed": v2.get("passed"),
                        "issue_summary": v2.get("feedback_text", "")[:600],
                    }
                    if v2.get("passed"):
                        questions_raw = q2
                        elapsed_ms = elapsed_ms + ms2
                    else:
                        # 第 2 次仍失败：丢未接地 kp（mcq redflag 没法自动修，留题面+log）
                        questions_raw = _drop_ungrounded_kps(q2, v2) if check_kps else q2
                        verification_log["fallback"] = "kp_dropped" if check_kps else "redflag_distractor_kept"
                        elapsed_ms = elapsed_ms + ms2
                else:
                    questions_raw = _drop_ungrounded_kps(questions_raw, v1) if check_kps else questions_raw
                    verification_log["fallback"] = "retry_failed_dropped_round1"

        # 3) 规范化 + 把 source_idx 解析为完整 ref（保存到 quiz_state）
        normalized_questions: List[Dict] = []
        public_questions: List[Dict] = []
        for i, q in enumerate(questions_raw, 1):
            qid = f"q{i}"
            qt = q.get("type") or qtype
            options = q.get("options") if qt == "mcq" else None
            if qt == "mcq" and (not options or not isinstance(options, list) or len(options) < 2):
                # 降级为简答
                qt = "short"
                options = None

            src_idx = q.get("source_idx") or []
            if not isinstance(src_idx, list):
                src_idx = []
            picked: List[Dict] = []
            for idx in src_idx:
                try:
                    j = int(idx) - 1
                    if 0 <= j < len(refs):
                        picked.append(refs[j])
                except Exception:
                    continue
            if not picked:
                picked = refs[:_CHUNKS_PER_QUESTION]   # 兜底：拿前几条

            normalized_questions.append({
                "id": qid,
                "type": qt,
                "question": (q.get("question") or "").strip(),
                "options": options,
                "answer": (q.get("answer") or "").strip(),
                "key_points": q.get("key_points") or [],
                "refs": picked,
            })
            public_questions.append({
                "id": qid,
                "type": qt,
                "question": (q.get("question") or "").strip(),
                "options": options,
            })

        # 4) 入内存 quiz_state
        with _quiz_lock:
            _quiz_state[quiz_id] = {
                "questions": normalized_questions,
                "qtype": qtype,
                "mode": mode,
                "chapters": chapters or [],
                "instruction": instruction or "",
                "difficulty": difficulty,
                "verification": verification_log,
                "created_at": time.time(),
            }

        # 5) 把题面（不含答案）发给前端
        yield _ndjson({
            "type": "questions",
            "quiz_id": quiz_id,
            "questions": public_questions,
            "elapsed_ms": elapsed_ms,
        })
        yield _ndjson({"type": "done"})
    except Exception as e:
        logger.exception(f"generate_quiz 异常: {e}")
        yield _ndjson({"type": "error", "content": f"系统错误：{e}"})


# ── 判分主流程 ──────────────────────────────────────────────────────────────
async def grade_answer(
    *,
    quiz_id: str,
    question_id: str,
    user_answer: str,
) -> AsyncIterator[str]:
    """流式判分。事件类型：status / grade_token / refs / done / error"""
    with _quiz_lock:
        quiz = _quiz_state.get(quiz_id)
    if not quiz:
        yield _ndjson({"type": "error", "content": "题目状态已过期，请重新出题"})
        return
    question = next((q for q in quiz["questions"] if q["id"] == question_id), None)
    if not question:
        yield _ndjson({"type": "error", "content": "未找到该题"})
        return

    user_answer = (user_answer or "").strip()
    if not user_answer:
        yield _ndjson({"type": "error", "content": "答案不能为空"})
        return

    yield _ndjson({"type": "status", "content": "正在判分..."})

    refs = question.get("refs") or []
    prompt = _build_grade_prompt(question, user_answer, refs)
    try:
        verdict_md = await llm_call(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=2000,
        )
    except Exception as e:
        logger.exception(f"判分 LLM 调用失败: {e}")
        yield _ndjson({"type": "error", "content": f"判分失败：{e}"})
        return

    yield _ndjson({"type": "grade_md", "content": verdict_md})
    # 原文出处（确定性，不交给模型）
    refs_payload = [
        {
            "label": _format_ref_label(r),
            "kb_id": r.get("kb_id"),
            "chapter": r.get("chapter"),
            "article": r.get("article"),
            "item": r.get("item"),
            "source_type": r.get("source_type"),
            "content": r.get("content") or "",
        }
        for r in refs
    ]
    yield _ndjson({"type": "refs", "refs": refs_payload})
    # 同时把"标准答案 / 关键要点"摊开给前端展示（已经判完分，可以露出来）
    yield _ndjson({
        "type": "answer_key",
        "answer": question.get("answer") or "",
        "key_points": question.get("key_points") or [],
    })
    yield _ndjson({"type": "done"})


# ── 章节列表（同步即可，前端只调一次） ─────────────────────────────────────
def list_chapters_for_quiz() -> List[Dict[str, Any]]:
    return _store.list_chapters(kb_id="kb_raw")


# ── 调试 / 清理 ────────────────────────────────────────────────────────────
def gc_quiz_state(max_age_seconds: int = 24 * 3600) -> int:
    """清理过期 quiz_state，返回删除条数。"""
    now = time.time()
    removed = 0
    with _quiz_lock:
        for qid in list(_quiz_state.keys()):
            if now - _quiz_state[qid].get("created_at", 0) > max_age_seconds:
                _quiz_state.pop(qid, None)
                removed += 1
    return removed
