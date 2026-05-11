# -*- coding: utf-8 -*-
"""把 KB 问答精度评测（v2）和 题库练习评测（quiz_v1）合并成一份 markdown。

用法：
  python3 eval/build_combined_report.py \
    --kb eval/results/run_v2_agent_thinking.json \
    --quiz eval/results/quiz_v1_<run>.json \
    --out eval/results/combined_report_<date>.md

省缺：自动找最新的 run_v2_*.json 和 quiz_v1_*.json。
"""
import argparse
import glob
import json
import os
from datetime import datetime
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_RES = _HERE / "results"


def _latest(glob_pat: str):
    files = sorted(glob.glob(str(_RES / glob_pat)), key=os.path.getmtime, reverse=True)
    return files[0] if files else None


parser = argparse.ArgumentParser()
parser.add_argument("--kb",   default="", help="KB v2 结果 json，缺省取 results/run_v2_*.json 最新")
parser.add_argument("--quiz", default="", help="Quiz v1 结果 json，缺省取 results/quiz_v1_*.json 最新")
parser.add_argument("--out",  default="")
args = parser.parse_args()

kb_path   = args.kb   or _latest("run_v2_*.json")   or _latest("run_*.json")
quiz_path = args.quiz or _latest("quiz_v1_*.json")

if not kb_path:
    print("⚠ 未找到 KB 评测结果（results/run_v2_*.json）")
if not quiz_path:
    print("⚠ 未找到 Quiz 评测结果（results/quiz_v1_*.json）")

if not args.out:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.out = str(_RES / f"combined_report_{ts}.md")
os.makedirs(os.path.dirname(args.out), exist_ok=True)


def _load(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _kb_case_question(r):
    """提取 KB case 的代表性 question 文本（按 type 分别处理）。

    - single_turn: 直接 question 字段
    - multi_turn:  找第一个不合规的 turn 的 user；都合规则取第 1 turn
    - meta_dialog / chitchat: 顶层 user 字段
    """
    t = r.get("type")
    if t == "multi_turn":
        turns = r.get("turns") or []
        for turn in turns:
            if not turn.get("is_compliant", True):
                return turn.get("user", "") or ""
        if turns:
            return turns[0].get("user", "") or ""
        return ""
    if t in ("meta_dialog", "chitchat"):
        return r.get("user", "") or ""
    # single_turn / 兜底
    return r.get("question", "") or r.get("user", "") or ""


def _kb_compliance_subflags(obj):
    sub = []
    if obj.get("search_compliant") is False: sub.append("search")
    if obj.get("length_compliant") is False: sub.append("length")
    if obj.get("points_compliant") is False: sub.append("points")
    return sub


def _kb_case_reason(r):
    """根据子合规标记拼失败原因。multi_turn 时列出每个不合规 turn。"""
    t = r.get("type")
    if t == "multi_turn":
        bits = []
        for turn in (r.get("turns") or []):
            if turn.get("is_compliant", True):
                continue
            sub = _kb_compliance_subflags(turn)
            label = f"turn{turn.get('turn','?')}"
            if sub:
                label += " 失分:" + "/".join(sub)
            sc = turn.get("score_pct")
            if sc is not None:
                label += f" 分数 {sc}%"
            bits.append(label)
        return "; ".join(bits) or "—"
    sub = _kb_compliance_subflags(r)
    if not sub:
        sc = r.get("score_pct")
        return f"分数 {sc}%（合规判断失败）" if sc is not None else "—"
    label = "失分维度:" + "/".join(sub)
    sc = r.get("score_pct")
    if sc is not None:
        label += f"，分数 {sc}%"
    return label


kb = _load(kb_path)
quiz = _load(quiz_path)

# ── Markdown 拼接 ─────────────────────────────────────────────────────────
def render():
    lines = []
    lines.append(f"# scbook 综合评测报告")
    lines.append("")
    lines.append(f"_生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}_")
    lines.append("")
    src_lines = []
    if kb_path:   src_lines.append(f"- KB 评测源：`{os.path.relpath(kb_path)}`")
    if quiz_path: src_lines.append(f"- 题库评测源：`{os.path.relpath(quiz_path)}`")
    lines.extend(src_lines)
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── 第一部分：KB 问答精度 ──────────────────────────────────────────
    lines.append("## 一、知识库问答精度（v2 立体评测）")
    lines.append("")
    if not kb:
        lines.append("> ⚠ 缺少 KB 评测结果文件，跳过本节。")
    else:
        s = kb.get("summary") or {}
        lines.append(f"- 评测集大小：{s.get('total_cases', '—')} 题")
        lines.append(f"- 整体合规：**{s.get('overall_compliant', '—')} / {s.get('total_cases', '—')}**")
        lines.append(f"- 整体平均分：**{s.get('overall_score_avg', '—')}%**")
        lines.append(f"- 墙钟：{s.get('wall_time_s', '—')} 秒（concurrency={s.get('concurrency', '—')}）")
        lines.append("")
        bt = s.get("by_type") or {}
        if bt:
            lines.append("### 1.1 按 case 类型分解")
            lines.append("")
            lines.append("| 类型 | 题数 | 合规 | 合规率 | 平均分 |")
            lines.append("|---|---:|---:|---:|---:|")
            for k in ("single_turn", "multi_turn", "meta_dialog", "chitchat"):
                if k not in bt: continue
                v = bt[k]
                lines.append(
                    f"| {k} | {v.get('n','—')} | {v.get('compliant','—')} | "
                    f"{v.get('compliant_pct','—')}% | {v.get('avg_score_pct','—')}% |"
                )
            lines.append("")

        # 列出 KB 评测里的不合规 case
        not_compliant = [r for r in (kb.get("results") or []) if not r.get("is_compliant", True)]
        if not_compliant:
            lines.append(f"### 1.2 未合规 case（共 {len(not_compliant)} 条）")
            lines.append("")
            for r in not_compliant:
                qid = r.get("id") or r.get("case_id") or "?"
                qtype = r.get("type") or "?"
                qtxt = _kb_case_question(r)
                qtxt_short = qtxt[:120] + ("…" if len(qtxt) > 120 else "")
                reason = _kb_case_reason(r)
                lines.append(f"- **{qid}** ({qtype})")
                if qtxt_short:
                    lines.append(f"  - 题面：{qtxt_short}")
                lines.append(f"  - 失分原因：{reason}")
            lines.append("")

    lines.append("---")
    lines.append("")

    # ── 第二部分：题库练习可靠性 ───────────────────────────────────────
    lines.append("## 二、题库练习可靠性（v1 多维评测）")
    lines.append("")
    if not quiz:
        lines.append("> ⚠ 缺少 Quiz 评测结果文件，跳过本节。")
        lines.append("")
    else:
        meta = quiz.get("meta") or {}
        s = quiz.get("summary") or {}
        lines.append(f"- 评测 case 数：**{meta.get('n_cases_run', '—')}** / 题目数：**{s.get('n_questions', '—')}**")
        lines.append(f"- 墙钟：{meta.get('wall_time_s', '—')} 秒（judge 思考={meta.get('judge_thinking')}, judge 并发={meta.get('concurrency_judge')}）")
        lines.append("")

        # 2.1 总体六维
        lines.append("### 2.1 六维总体指标")
        lines.append("")
        lines.append("| 维度 | 含义 | 关键指标 |")
        lines.append("|---|---|---|")
        a_unknown = s.get("A_unknown_pct")
        a_unknown_str = f" / unknown {_pct(a_unknown)}" if a_unknown else ""
        lines.append(f"| **A** 答案接地 | 标准答案能在原文找到吗 | grounded **{_pct(s.get('A_answer_grounded_pct'))}** / partial {_pct(s.get('A_partial_pct'))} / **fabricated {_pct(s.get('A_fabricated_pct'))}**{a_unknown_str} |")
        b_unknown = s.get("B_keypoint_unknown_pct")
        b_unknown_str = f" / unknown {_pct(b_unknown)}" if b_unknown else ""
        lines.append(f"| **B** 要点接地 | key_points 在原文找到吗 | grounded **{_pct(s.get('B_keypoint_grounded_pct'))}** / ungrounded {_pct(s.get('B_keypoint_ungrounded_pct'))}{b_unknown_str}（{s.get('B_keypoint_total','—')} 个要点）|")
        c_unknown = s.get("C_unknown_pct")
        c_unknown_str = f" / unknown {_pct(c_unknown)}" if c_unknown else ""
        lines.append(f"| **C** 引用相关性 | source_idx 引用的片段是否真用上 | used **{_pct(s.get('C_used_pct'))}** / loose {_pct(s.get('C_loose_pct'))} / unused {_pct(s.get('C_unused_pct'))}{c_unknown_str}（{s.get('C_total_refs','—')} 个引用）|")
        if s.get("D_correct_total") or s.get("D_distractor_total"):
            corr_n = s.get("D_correct_total", 0)
            dist_n = s.get("D_distractor_total", 0)
            lines.append(
                f"| **D-correct** 正确选项接地（mcq）| 标为正确的选项确实在原文里 | true_correct **{_pct(s.get('D_correct_grounded_pct'))}** / 误判 {_pct(s.get('D_correct_misverdict_pct'))}（{corr_n} 个正确选项）|"
            )
            redflag_pct = s.get("D_distractor_redflag_pct")
            redflag_warn = " ⚠" if (redflag_pct or 0) > 0 else ""
            lines.append(
                f"| **D-distractor** 干扰项纯度（mcq）| 唯一红旗：原文事实被标错 | safe {_pct(s.get('D_distractor_safe_pct'))} / **redflag {_pct(redflag_pct)}**{redflag_warn} / fabricated {_pct(s.get('D_distractor_fabricated_pct'))}（{dist_n} 个干扰项）|"
            )
        else:
            lines.append("| **D** 干扰项纯度（mcq）| — | （无 mcq 题）|")
        lines.append(f"| **E** 判分一致性 | 注入 gold/wrong/partial 后判分是否符合预期 | **{_pct(s.get('E_grading_ok_pct'))}**（{s.get('E_total_grades','—')} 次判分）|")
        f_overall = s.get('F_quality_overall_avg')
        lines.append(f"| **F** 出题质量 | 5 轴 1-5 分；先题内均分再题间均分 | 综合 **{f_overall}**/5 |")
        lines.append("")
        lines.append("> 说明：")
        lines.append("> - **D-distractor 的 fabricated** 是 mcq 正常造干扰行为（编一个原文没有的合理错误选项），不是问题；只有 **redflag**（把原文真事实标成错误选项）才是真问题。")
        lines.append("> - 各维度的 `unknown` 来自 judge LLM 漏判 / 加判，已纳入分母不会被静默吞掉。")
        lines.append("")

        # F 5 轴
        f_axes = (s.get("F_quality_axes_avg") or {})
        if f_axes:
            lines.append("**F 出题质量 5 轴明细**：")
            lines.append("")
            lines.append("| 维度 | 平均分（满分 5）|")
            lines.append("|---|---:|")
            axis_label = {
                "clarity": "题面清晰度",
                "difficulty_match": "难度匹配",
                "knowledge_value": "知识价值",
                "answer_uniqueness": "答案唯一性",
                "qtype_fit": "题型契合度",
            }
            for k, v in f_axes.items():
                lines.append(f"| {axis_label.get(k, k)} | {v} |")
            lines.append("")

        # 2.2 分难度切片
        bd = quiz.get("by_difficulty") or {}
        if bd:
            lines.append("### 2.2 分难度对比")
            lines.append("")
            lines.append("| 难度 | 题数 | 平均备料块 | 答案接地率 | 判分一致率 | 出题质量(F) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for d in ("easy", "medium", "hard"):
                if d not in bd: continue
                v = bd[d]
                lines.append(
                    f"| {d} | {v.get('n_questions','—')} | {v.get('avg_refs_per_q','—')} | "
                    f"{_pct(v.get('A_answer_grounded_pct'))} | {_pct(v.get('E_grading_ok_pct'))} | "
                    f"{v.get('F_quality_avg','—')} |"
                )
            lines.append("")

        # 2.3 分 qtype / mode
        bq = quiz.get("by_qtype") or {}
        bm = quiz.get("by_mode") or {}
        if bq or bm:
            lines.append("### 2.3 分题型与模式对比")
            lines.append("")
            if bq:
                lines.append("**按题型**：")
                lines.append("")
                lines.append("| qtype | 题数 | 答案接地 | 判分一致 | 出题质量 |")
                lines.append("|---|---:|---:|---:|---:|")
                for k in ("mcq", "short"):
                    if k not in bq: continue
                    v = bq[k]
                    lines.append(
                        f"| {k} | {v.get('n_questions','—')} | "
                        f"{_pct(v.get('A_answer_grounded_pct'))} | "
                        f"{_pct(v.get('E_grading_ok_pct'))} | "
                        f"{v.get('F_quality_avg','—')} |"
                    )
                lines.append("")
            if bm:
                lines.append("**按出题模式**：")
                lines.append("")
                lines.append("| mode | 题数 | 答案接地 | 判分一致 | 出题质量 |")
                lines.append("|---|---:|---:|---:|---:|")
                for k in ("chapter", "instruction"):
                    if k not in bm: continue
                    v = bm[k]
                    lines.append(
                        f"| {k} | {v.get('n_questions','—')} | "
                        f"{_pct(v.get('A_answer_grounded_pct'))} | "
                        f"{_pct(v.get('E_grading_ok_pct'))} | "
                        f"{v.get('F_quality_avg','—')} |"
                    )
                lines.append("")

        # 2.4 Top-10 可疑 case
        suspects = quiz.get("top_suspects") or []
        lines.append(f"### 2.4 Top-{min(10, len(suspects))} 可疑题目（按风险分排序）")
        lines.append("")
        if not suspects:
            lines.append("> 全部 case 通过，无可疑题目。")
            lines.append("")
        else:
            for i, sus in enumerate(suspects[:10], 1):
                qid = sus.get("case_id", "?") + "/" + sus.get("qid", "?")
                flags = ", ".join(sus.get("flags") or [])
                qtxt = (sus.get("question") or "")[:120]
                ans = (sus.get("answer") or "")[:80]
                comm = sus.get("judge_quality_comments") or ""
                lines.append(f"**{i}. [{qid}]** 风险分 {sus.get('score')} · 难度 {sus.get('difficulty')} · qtype {sus.get('qtype')}")
                lines.append(f"  - 旗标：`{flags}`")
                lines.append(f"  - 题面：{qtxt}…")
                lines.append(f"  - 标准答案：{ans}")
                if comm:
                    lines.append(f"  - 评审备注：{comm}")
                lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("## 三、综合结论")
    lines.append("")
    if kb and quiz:
        s_kb = kb.get("summary") or {}
        s_qz = quiz.get("summary") or {}
        kb_score = s_kb.get("overall_score_avg")
        qz_a = s_qz.get("A_answer_grounded_pct")
        qz_e = s_qz.get("E_grading_ok_pct")
        qz_f = s_qz.get("F_quality_overall_avg")
        lines.append(f"- **知识库问答**（既有功能）：整体平均分 **{kb_score}%**，整体合规 **{s_kb.get('overall_compliant')}/{s_kb.get('total_cases')}**。")
        lines.append(f"- **题库练习**（新功能）：")
        lines.append(f"  - 答案接地率（A）**{_pct(qz_a)}** —— 模型给出的标准答案在原文有依据的比例")
        lines.append(f"  - 判分一致率（E）**{_pct(qz_e)}** —— 模拟正确/错误/部分答案后判分是否符合预期")
        lines.append(f"  - 出题质量（F）**{qz_f}/5** —— 5 轴综合（清晰度/难度匹配/知识价值/答案唯一/题型契合）")
        lines.append("")
    lines.append("> 如需重跑：")
    lines.append("> ```bash")
    lines.append("> docker exec scbook bash -c 'cd /data/scbook/search && set -a && source .env && set +a && python3 eval/run_quiz_eval.py --concurrency 5'")
    lines.append("> docker exec scbook bash -c 'cd /data/scbook/search && python3 eval/build_combined_report.py'")
    lines.append("> ```")
    lines.append("")
    return "\n".join(lines)


def _pct(v):
    if v is None: return "—"
    return f"{v}%"


if __name__ == "__main__":
    md = render()
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"report written: {args.out}")
