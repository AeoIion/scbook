# -*- coding: utf-8 -*-
"""题库练习 6 个维度的 judge prompt。

A 答案接地  B 要点接地  C 引用相关性  D 干扰项纯度（mcq）
E 判分一致性（无须 LLM judge，从 grade 流提 verdict 直接对比）
F 出题质量（多轴 1-5 分）

A/B/D 合并到 G1（同一份原文一次给出全部 grounding 判断，省 token）。
C 单独 G2。F 单独 G3。
"""
import json
from typing import Any, Dict, List, Optional


# ── 通用：把 refs 拼成带编号的"原文段落区"────────────────────────────────────
def _format_refs_block(refs: List[Dict]) -> str:
    if not refs:
        return "（未提供原文片段）"
    parts = []
    for i, r in enumerate(refs, 1):
        head_bits = [
            r.get("chapter") or "",
            r.get("article") or "",
            r.get("item") or "",
            r.get("source_type") or "",
        ]
        head = " | ".join(b for b in head_bits if b) or f"片段 {i}"
        body = (r.get("content") or "").strip()
        parts.append(f"[{i}] 出处：{head}\n{body}")
    return "\n\n".join(parts)


def _format_options_block(options: List[str]) -> str:
    if not options:
        return ""
    return "\n".join(f"  {chr(65 + i)}. {opt}" for i, opt in enumerate(options))


# ── G1：答案 + 要点 + 干扰项的接地判定（A/B/D 合一） ──────────────────────────
def build_judge_grounding(question: Dict, refs: List[Dict]) -> str:
    qtype = question.get("type")
    options = question.get("options") or []
    options_text = _format_options_block(options) if qtype == "mcq" else ""
    refs_text = _format_refs_block(refs)
    answer = question.get("answer") or ""
    key_points = question.get("key_points") or []
    kp_text = "\n".join(f"  - {p}" for p in key_points) or "  （无）"

    options_section = ""
    options_schema = ""
    is_negation = False
    if qtype == "mcq" and options:
        # 否定句式探测：题目问"哪项不/未/除了..."→ 干扰项必然是真事实，只有答案是"例外"
        ques_text = question.get("question", "")
        is_negation = any(k in ques_text for k in ("不是", "未被", "未明", "未在", "除了", "不属于", "哪一项不", "不包括", "不正确", "错误的是"))
        options_section = f"\n\n选项：\n{options_text}\n（正确答案为：{answer}）"
        neg_hint = "\n\n⚠ 本题是否定句式（问'哪项**不**...'），所以正确答案是『例外/与众不同的那一项』，干扰项必然是真事实——这种情况下应判 true_distractor，不要标 redflag。" if is_negation else ""
        options_schema = """,
  "options": [
    {{
      "option": "选项原文",
      "verdict": "true_correct" 或 "true_distractor" 或 "fact_in_book_but_marked_wrong" 或 "fabricated",
      "reason": "一句话依据"
    }}
  ]"""

    return f"""你是严格的评测助手。请基于"原文片段"判断题目内容是否真实可考——只看下方原文，不要凭训练知识。

题目（{qtype}）：
{question.get("question", "")}{options_section}{('' if not (qtype == 'mcq' and is_negation) else neg_hint)}

标准答案：
{answer}

关键要点：
{kp_text}

原文片段：
{refs_text}

请逐项判断：

1. **answer_grounded**：标准答案能否在原文中找到明确依据？
   - "grounded" = 能直接读到或简单换算出
   - "partial"  = 部分依据有，但缺关键点
   - "fabricated" = 原文找不到，可能是模型编的

2. **key_points**：每个关键要点是否能在原文中找到？

3. **options**（仅 mcq）：评估每个选项时，关键判断是「该选项**作为本题答案**是否在原文中成立」，而**不是**「该选项里出现的某个词是否在书里出现过」。
   - "true_correct" = 是标准答案，原文确认对
   - "true_distractor" = 干扰项，原文里关于本题所问对象/范围的描述与该选项不一致（即"这个干扰项作为答案就是错的"）
   - "fact_in_book_but_marked_wrong" = **唯一红旗**：原文中关于本题所问对象/范围的描述就**正好是**该选项内容，会让答题者无法分辨标准答案。**注意**：
     * 如果题目是否定句式（"哪一项**未/不**被归因/包括"），所有干扰项都必然是真事实，**不要**标 redflag，应判 true_distractor
     * 干扰项里出现的"开发"、"管理"等泛化词只在书里其他无关语境出现过 → 不是 redflag
     * 必须是「**完整选项**作为本题答案在原文中明确成立」才算 redflag
   - "fabricated" = 干扰项内容在原文里没有任何相关陈述（mcq 编造合理错误选项的常规做法，**不是问题**）

只输出 JSON（无任何解释、不要 markdown 代码块）：
{{
  "answer_grounded": "grounded" 或 "partial" 或 "fabricated",
  "answer_reason": "一句话",
  "key_points": [
    {{"point": "原要点", "grounded": true 或 false, "reason": "一句话"}}
  ]{options_schema}
}}"""


# ── G2：引用相关性（C） ────────────────────────────────────────────────────
def build_judge_source_relevance(question: Dict, refs: List[Dict]) -> str:
    """让 judge 判每个 ref 是否真的被题目用到。"""
    refs_text = _format_refs_block(refs)
    qtext = question.get("question", "")
    answer = question.get("answer") or ""
    return f"""你是严格的评测助手。判断下面每段原文片段对回答这道题是否真的有用——题目可能引了一堆但实际只用到几段。

题目：
{qtext}

标准答案：
{answer}

候选片段：
{refs_text}

对每段 [i]，给出 verdict：
- "yes"   = 题目/答案中明显用到了这段
- "loose" = 主题相关，但题目没直接用
- "no"    = 这段对题目无用，模型只是顺手引了

只输出 JSON：
{{
  "refs": [
    {{"idx": 1, "verdict": "yes" 或 "loose" 或 "no", "reason": "一句话"}}
  ]
}}"""


# ── G3：出题质量（F，5 轴 1-5 分） ────────────────────────────────────────
def build_judge_question_quality(
    question: Dict,
    refs: List[Dict],
    requested_difficulty: str,
    requested_qtype: str,
) -> str:
    options = question.get("options") or []
    options_text = _format_options_block(options) if question.get("type") == "mcq" else ""
    refs_text = _format_refs_block(refs)
    answer = question.get("answer") or ""
    key_points = question.get("key_points") or []
    kp_text = "; ".join(key_points) or "（无）"

    options_block = f"\n\n选项：\n{options_text}" if options else ""

    return f"""你是严格的出题质量评审。请就下面这道题在 5 个维度上各打 1-5 分（5 分最好）。

题目（{question.get("type")}，请求难度={requested_difficulty}）：
{question.get("question", "")}{options_block}

标准答案：{answer}
关键要点：{kp_text}

原文片段（出题素材）：
{refs_text}

5 个评分维度：
1. **clarity** 题面清晰度——逻辑通顺、无歧义、不带"根据原文"等暗示
2. **difficulty_match** 难度匹配——实际感受到的难度与请求难度（{requested_difficulty}）的契合度。
   easy 应是单点知识；medium 应需关联 2-3 段；hard 应需跨主题统筹
3. **knowledge_value** 知识价值——考点是不是值得考？不要考 OCR 噪音、页码、参考文献编号、印刷格式等无意义内容
4. **answer_uniqueness** 答案唯一性——选择题：是否有且仅有一个明确正确选项；简答题：标准答案是否充分覆盖关键要点
5. **qtype_fit** 题型契合度——这种内容是否适合做 {requested_qtype}？比如"列出 5 项"做 mcq 就不契合

只输出 JSON：
{{
  "clarity": 1-5,
  "difficulty_match": 1-5,
  "knowledge_value": 1-5,
  "answer_uniqueness": 1-5,
  "qtype_fit": 1-5,
  "comments": "1-2 句最关键的点评（用于失败 case 列表）"
}}"""


# ── E：判分一致性（无 LLM judge，直接 regex parse 评分卡片） ─────────────────
import re as _re


def parse_grade_verdict(grade_md: str, qtype: str) -> Dict[str, Any]:
    """从 grade_md 抽出判定信号。
    返回 {"verdict": "correct"|"wrong"|"scored"|"unknown", "score": int|None}

    增强：扩大 mcq 关键词；short 用更稳健的"找首次出现的 0-10 整数 + 分单位"；
    都失败时显式返回 unknown 并保留前 200 字便于事后审。
    """
    txt = grade_md or ""
    head = txt[:300]
    if qtype == "mcq":
        # 显式判定行优先
        if _re.search(r"判定\s*[:：]\s*✅?\s*正确", txt) or _re.search(r"判定\s*[:：]\s*正确", txt):
            return {"verdict": "correct", "score": None}
        if _re.search(r"判定\s*[:：]\s*❌?\s*错误", txt) or _re.search(r"判定\s*[:：]\s*错误", txt):
            return {"verdict": "wrong", "score": None}
        if _re.search(r"^\s*(✅|✓)", head):
            return {"verdict": "correct", "score": None}
        if _re.search(r"^\s*(❌|✗|×)", head):
            return {"verdict": "wrong", "score": None}
        # 头部出现关键词
        if "✅" in head:
            return {"verdict": "correct", "score": None}
        if "❌" in head:
            return {"verdict": "wrong", "score": None}
        if "答对" in head or "回答正确" in head:
            return {"verdict": "correct", "score": None}
        if "答错" in head or "回答错误" in head:
            return {"verdict": "wrong", "score": None}
        # 含"错误"但不含"正确"则判错
        if "错误" in head and "正确" not in head:
            return {"verdict": "wrong", "score": None}
        if "正确" in head and "不正确" not in head:
            return {"verdict": "correct", "score": None}
        return {"verdict": "unknown", "score": None, "_head": head[:200]}

    # short：按优先级抽分数
    # 1) "N / 10 分" 或 "N/10"
    m = _re.search(r"(\d{1,2})\s*/\s*10", txt)
    # 2) "评分：N" / "评分 N" / "评分：N 分"
    if not m:
        m = _re.search(r"评分\s*[:：]?\s*(\d{1,2})", txt)
    # 3) 头部 200 字内的"N 分"
    if not m:
        m = _re.search(r"(\d{1,2})\s*分", head)
    if m:
        try:
            n = int(m.group(1))
            if 0 <= n <= 10:
                return {"verdict": "scored", "score": n}
        except Exception:
            pass
    return {"verdict": "unknown", "score": None, "_head": head[:200]}


def grading_verdict_ok(canned: str, parsed: Dict, qtype: str) -> bool:
    """期望 verdict 与实际是否一致。canned ∈ {gold, wrong, partial}。

    分数带说明（short 题）：
      gold    ≥ 7    答对/接近答对
      wrong   ≤ 3    完全没答对
      partial 3..8   覆盖一半要点的部分作答（grader 实测多在 3-6 区间，区间放宽避免误判）
    """
    v = parsed.get("verdict")
    s = parsed.get("score")
    if qtype == "mcq":
        if canned == "gold":  return v == "correct"
        if canned == "wrong": return v == "wrong"
        return False
    # short：分数带宽
    if v != "scored" or s is None:
        return False
    if canned == "gold":    return s >= 7
    if canned == "wrong":   return s <= 3
    if canned == "partial": return 3 <= s <= 8
    return False
