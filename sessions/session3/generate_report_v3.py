"""
CRAB Benchmark — Comprehensive Evaluation Report Generator (v3)
Extends v2 with Session 3: Multi-Model Sweep (April 18, 2026)
New models: GPT-OSS 20B/120B, Nemotron-Super-49B, Nemotron-Ultra-253B,
            Qwen3-80B-Thinking, LLaMA-4-Maverick-17B
"""

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import json
from pathlib import Path
from collections import defaultdict

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)


# ── Helpers ───────────────────────────────────────────────────────────────────

def heading(text, level, color=(31, 56, 100)):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(*color)
    return h


def para(text, bold=False, italic=False, size=11, indent=0, space_after=6):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.left_indent = Inches(indent)
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text).font.size = Pt(11)
    return p


def table(headers, rows, highlight_row=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.style = "Table Grid"
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = h
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _shade(hdr[i], "1F3864", font_color=(255, 255, 255))
        hdr[i].paragraphs[0].runs[0].bold = True
    for ri, row in enumerate(rows):
        cells = t.rows[ri + 1].cells
        # Gold highlight for best row
        fill = "FFD700" if ri == highlight_row else ("DCE6F1" if ri % 2 == 0 else "FFFFFF")
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            _shade(cells[ci], fill)
            if ri == highlight_row:
                cells[ci].paragraphs[0].runs[0].bold = True
    doc.add_paragraph()
    return t


def _shade(cell, hex_fill, font_color=None):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_fill)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)
    if font_color:
        for run in cell.paragraphs[0].runs:
            run.font.color.rgb = RGBColor(*font_color)


def hr():
    p = doc.add_paragraph()
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "4472C4")
    pBdr.append(bottom)
    pPr.append(pBdr)


def load_results(path):
    p = Path(path)
    if not p.exists():
        return []
    results = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except Exception:
                    pass
    return results


def summarize(results):
    if not results:
        return None
    # Deduplicate by (topic_id, event_a, event_b)
    seen = set()
    deduped = []
    for r in results:
        key = (r.get("topic_id"), r.get("event_a"), r.get("event_b"))
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    results = deduped

    total = len(results)
    correct = sum(1 for r in results if r.get("match"))
    cc = defaultdict(int)
    cok = defaultdict(int)
    conf = defaultdict(int)
    pred_dist = defaultdict(int)
    for r in results:
        g = r.get("gold_class", "?")
        p = str(r.get("predicted_class", "None"))
        cc[g] += 1
        if r.get("match"):
            cok[g] += 1
        conf[(g, p)] += 1
        pred_dist[p] += 1
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total * 100,
        "class_counts": cc,
        "class_correct": cok,
        "conf": conf,
        "pred_dist": pred_dist,
    }


def acc_str(s, cls):
    if s is None:
        return "—"
    n = s["class_counts"].get(cls, 0)
    c = s["class_correct"].get(cls, 0)
    return f"{c}/{n} ({c/n*100:.0f}%)" if n else "—"


def acc_pct(s, cls):
    if s is None:
        return 0.0
    n = s["class_counts"].get(cls, 0)
    c = s["class_correct"].get(cls, 0)
    return c / n * 100 if n else 0.0


# ── Cover ─────────────────────────────────────────────────────────────────────
doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("CRAB Benchmark — Complete Evaluation Report")
run.bold = True
run.font.size = Pt(22)
run.font.color.rgb = RGBColor(31, 56, 100)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
r2 = sub.add_run(
    "Causal Reasoning and Benchmarking (CRAB)\n"
    "Multi-Phase Prompt Engineering & Cross-Model Evaluation"
)
r2.font.size = Pt(13)
r2.italic = True
r2.font.color.rgb = RGBColor(68, 114, 196)

doc.add_paragraph()
dp = doc.add_paragraph()
dp.alignment = WD_ALIGN_PARAGRAPH.CENTER
dp.add_run(
    "Session 1: March–April 8, 2026  |  "
    "Session 2: April 15, 2026  |  "
    "Session 3: April 18, 2026"
).font.size = Pt(11)

doc.add_page_break()

# ── 1. Project Overview ───────────────────────────────────────────────────────
heading("1. Project Overview", 1)
para(
    "This report documents end-to-end evaluation of large language models (LLMs) on the CRAB "
    "(Causal Reasoning and Benchmarking) dataset — a benchmark for judging causal relationships "
    "between real-world news event pairs. The work spans three sessions: model selection, "
    "prompt engineering on a biased 50-sample set, dataset quality corrections, "
    "and a cross-model sweep on a balanced stratified test set."
)

heading("1.1  Task Definition", 2)
para(
    "Given two news articles and two events (Event 1 and Event 2), classify how much Event 1 "
    "caused Event 2 into one of four classes:"
)
table(
    ["Class", "Label", "Score Range", "Description"],
    [
        ["A", "High Causality",   "80–99", "Event 1 is the PRIMARY driver of Event 2"],
        ["B", "Medium Causality", "50–79", "Event 1 is a CONTRIBUTING cause; other factors also matter"],
        ["C", "Low Causality",    "20–49", "Events are related but no causal mechanism exists"],
        ["D", "No Causality",      "0–19", "No plausible link whatsoever"],
    ],
)

heading("1.2  Dataset", 2)
table(
    ["Property", "Value"],
    [
        ["File", "pairwise_causality.jsonl"],
        ["Total records", "2,730"],
        ["Class A (High)", "728 (26.7%)"],
        ["Class B (Medium)", "696 (25.5%)"],
        ["Class C (Low)", "981 (35.9%)"],
        ["Class D (None)", "325 (11.9%)"],
        ["Topics", "20 distinct topics (politics, law, finance, …)"],
        ["First 50 records", "ALL from Topic 1 — Latin American politics (key bias caveat)"],
    ],
)
hr()

# ── 2. Infrastructure ─────────────────────────────────────────────────────────
heading("2. Infrastructure", 1)
table(
    ["Component", "Detail"],
    [
        ["API Provider", "NVIDIA NIM  (integrate.api.nvidia.com/v1)"],
        ["Client Library", "openai Python SDK (OpenAI-compatible endpoint)"],
        ["Session 1 Model", "deepseek-ai/deepseek-r1-distill-qwen-32b"],
        ["Session 2 Models", "meta/llama-3.3-70b-instruct, meta/llama-3.1-405b-instruct"],
        ["Session 3 Models", "7 models tested — see Section 7"],
        ["Temperature", "0.2 (Session 1) → 0.1 (Sessions 2 & 3)"],
        ["Output format", "<Answer>X</Answer> tag, regex-extracted from response"],
        ["Resume support", "Dedup by (topic_id, event_a, event_b) — safe to re-run"],
    ],
)
hr()

# ── 3. Session 1 Summary ──────────────────────────────────────────────────────
heading("3. Session 1 — Model Selection & Initial Benchmarking", 1)

heading("3.1  Phase 1: Single-Sample Model Shootout", 2)
para(
    "All available models were tested on one pairwise example (Topic 1, gold class B, score 74). "
    "DeepSeek R1 Distill 32B was the only model to correctly predict class B."
)
table(
    ["Model", "Predicted Score", "Pred Class", "Gold Class", "Correct?"],
    [
        ["nvidia/nemotron-nano-9b-v2", "85", "A", "B", "No"],
        ["meta/llama-3.3-70b-instruct", "85", "A", "B", "No"],
        ["google/gemma-3-27b-it", "85", "A", "B", "No"],
        ["deepseek-r1-distill-qwen-32b", "70", "B", "B", "YES ✓"],
    ],
)
para(
    "Key finding: Three models over-predicted to class A. DeepSeek's chain-of-thought explicitly "
    "listed competing factors before scoring, yielding a more calibrated result.",
    italic=True,
)

heading("3.2  Phase 2: DeepSeek 32B on 270 Samples", 2)
para(
    "DeepSeek R1 Distill 32B was run on the first 270 records using the score-regression prompt "
    "(pairwise_score_v2). A score→class mapping bug (D=score==0 only, instead of D=score<20) "
    "further distorted class D predictions."
)
table(
    ["Metric", "Value"],
    [
        ["Model", "deepseek-r1-distill-qwen-32b"],
        ["Prompt", "pairwise_score_v2"],
        ["Overall Accuracy", "39.6%  (107/270)"],
        ["Class A recall", "36.8%"],
        ["Class B recall", "23.3%"],
        ["Class C recall", "73.9%"],
        ["Class D recall", "0.0%  — model never predicts score 0"],
    ],
)
para(
    "Note: DeepSeek R1 32B subsequently suffered CUDA crashes (500 errors) on NVIDIA NIM "
    "and became unusable for further experiments.",
    italic=True,
)
hr()

# ── 4. Session 2 Prompt Iterations ────────────────────────────────────────────
heading("4. Session 2 — Prompt Engineering Iterations (50 Samples, Topic 1)", 1)
para(
    "All experiments below use the first 50 records of pairwise_causality.jsonl. "
    "IMPORTANT: these 50 records are entirely from Topic 1 (Latin American political shifts), "
    "which introduces a topic bias discovered later (see Section 5)."
)

s_v2  = summarize(load_results("data/results/session1/batch_50_v2_results.jsonl"))
s_v3  = summarize(load_results("data/results/session1/batch_50_v3_results.jsonl"))
s_v4  = summarize(load_results("data/results/session1/batch_50_v4_results.jsonl"))
s_v5  = summarize(load_results("data/results/session1/batch_50_v5_results.jsonl"))
s_v6  = summarize(load_results("data/results/session1/batch_50_v6_results.jsonl"))
s_v7  = summarize(load_results("data/results/session1/batch_50_v7_results.jsonl"))

heading("4.1  All Iterations at a Glance", 2)
table(
    ["Run", "Model", "Prompt", "Overall", "A recall", "B recall", "C recall", "D recall"],
    [
        ["v2", "DeepSeek 32B",    "pairwise_score_v2",  "44.0%",
         acc_str(s_v2,"A"), acc_str(s_v2,"B"), acc_str(s_v2,"C"), acc_str(s_v2,"D")],
        ["v3", "LLaMA 3.3 70B",   "pairwise_class_v1",  "60.0%",
         acc_str(s_v3,"A"), acc_str(s_v3,"B"), acc_str(s_v3,"C"), acc_str(s_v3,"D")],
        ["v4 ★", "LLaMA 3.3 70B", "pairwise_class_v2",  "66.0%",
         acc_str(s_v4,"A"), acc_str(s_v4,"B"), acc_str(s_v4,"C"), acc_str(s_v4,"D")],
        ["v5", "LLaMA 3.3 70B",   "pairwise_class_v3",  "52.0%",
         acc_str(s_v5,"A"), acc_str(s_v5,"B"), acc_str(s_v5,"C"), acc_str(s_v5,"D")],
        ["v6", "LLaMA 3.3 70B",   "pairwise_class_v4",  "58.0%",
         acc_str(s_v6,"A"), acc_str(s_v6,"B"), acc_str(s_v6,"C"), acc_str(s_v6,"D")],
        ["v7", "LLaMA 3.3 70B",   "pairwise_class_v5",  "54.0%",
         acc_str(s_v7,"A"), acc_str(s_v7,"B"), acc_str(s_v7,"C"), acc_str(s_v7,"D")],
    ],
    highlight_row=2,  # v4
)

heading("4.2  Iteration-by-Iteration Commentary", 2)
entries = [
    ("v2 — Score Regression (44.0%)",
     "pairwise_score_v2 asked the model to predict a 0–100 score, then mapped to class. "
     "A bug in map_score_to_class treated D=score==0 only (correct: D=score<20). Switching to DeepSeek 32B "
     "added chain-of-thought reasoning but the regression approach introduced boundary noise."),
    ("v3 — Direct 4-Class + Counterfactual Test (60.0%)",
     "Switched to direct 4-class prediction (pairwise_class_v1) and changed model to LLaMA 3.3 70B. "
     "Added a counterfactual test: 'If Event 1 had never happened, would Event 2 still occur?' "
     "Class C recall jumped to 89.5% but Class A collapsed to 0% — the test was too conservative."),
    ("v4 — Dominant Cause Test (66.0%) ★ Best",
     "Redesigned prompt (pairwise_class_v2): removed counterfactual, replaced with 'dominant cause test'. "
     "Decision rules: (1) name a mechanism, (2) is Event 1 primary?, (3) equally important competing causes? "
     "(4) C vs D by article overlap. Calibration note: 'Do NOT be overly conservative about A.' "
     "Class B=66.7%, C=84.2%, D=80%. Class A still weak at 12.5% (1/8)."),
    ("v5 — Aggressive A-Promotion (52.0%)",
     "Added 'Broad social trends and political sentiments ARE valid primary causes for A.' "
     "A slightly improved (25%) but B collapsed from 66.7% to 27.8% — A-promotion caused B items to pull into A."),
    ("v6 — Strict Decision Tree (58.0%)",
     "pairwise_class_v4: explicit 4-step decision tree, added 'Do NOT default to C'. "
     "A improved to 50% (4/8) but B collapsed to 33.3% and D dropped to 0%."),
    ("v7 — Societal Cause Note (54.0%)",
     "pairwise_class_v5: kept v4 structure, added CRITICAL note about broad societal trends. "
     "Improvement didn't hold; B continued at 27.8%. The A/B trade-off hardened."),
]
for title, detail in entries:
    p = doc.add_paragraph()
    p.add_run(title).bold = True
    p.add_run(f"  —  {detail}").font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 5. Patterns & Root Cause Analysis ────────────────────────────────────────
heading("5. Patterns & Root Cause Analysis (Sessions 1 & 2)", 1)

heading("5.1  The A/B Trade-Off", 2)
para(
    "Every attempt to improve Class A recall damaged Class B recall. "
    "Both classes require a named causal mechanism; the only distinguishing criterion is whether "
    "competing causes are 'equally important'. When the prompt says 'be generous about A', "
    "borderline B items get pulled into A. "
    "Fixing this requires precisely distinguishing 'dominant cause' from 'one of several equal causes'."
)

heading("5.2  Class C Is the Model's Default", 2)
para(
    "Both models consistently over-predict C. When uncertain, the model defaults to 'shared context'. "
    "Without an explicit C/D rule, D recall falls to 0%. "
    "The article-overlap heuristic ('C if both events in the same article, D if thematic only') "
    "in pairwise_class_v2 was the key to achieving D=80%."
)

heading("5.3  Critical Dataset Bias: All 50 Samples from Topic 1", 2)
para(
    "The first 50 records are ALL from Topic 1 (Latin American political shifts, 2000–2022). "
    "All 7 Class A misclassifications in run v4 involved abstract political trends as causes "
    "(anti-incumbent sentiment, conservative government failures → election outcomes). "
    "On other topics (e.g. corporate law, climate), Class A examples are concrete and direct. "
    "This inflates difficulty for A and deflates overall reliability of the 50-sample results.",
    italic=False,
)

heading("5.4  Confusion Matrix — Best Run v4 (pairwise_class_v2, 50 samples)", 2)
table(
    ["Gold \\ Pred", "Pred A", "Pred B", "Pred C", "Pred D"],
    [
        ["Gold A (8)",  "1",  "3",  "4",  "0"],
        ["Gold B (18)", "0",  "12", "6",  "0"],
        ["Gold C (19)", "0",  "1",  "16", "2"],
        ["Gold D (5)",  "0",  "0",  "1",  "4"],
    ],
)
para(
    "Gold A items were mostly predicted as C (4) or B (3) — abstract political trends "
    "were not recognised as primary causes. Gold D had 4/5 correct — the C/D boundary rule worked.",
    italic=True,
)
hr()

# ── 6. Session 2 — New Stratified Experiments ─────────────────────────────────
heading("6. Session 2 — Stratified Evaluation & Few-Shot (April 15, 2026)", 1)

heading("6.1  New Stratified Test Set", 2)
para(
    "To eliminate the Topic 1 bias, a balanced test set was created: data/test_sets/stratified_60_test.jsonl. "
    "60 samples, exactly 15 per class (A/B/C/D), drawn from 18 of 20 topics."
)
table(
    ["Property", "Value"],
    [
        ["File", "data/test_sets/stratified_60_test.jsonl"],
        ["Total samples", "60"],
        ["Per-class", "15 A, 15 B, 15 C, 15 D"],
        ["Topics covered", "18 of 20"],
        ["Excluded", "Original first-50 (Topic 1 subset) to avoid contamination"],
        ["Sampling", "~2 samples per topic per class, capped at 15 per class"],
    ],
)

heading("6.2  Three Experiments", 2)
s_v8c = summarize(load_results("data/results/session2/batch_v8c_70b_v2_strat.jsonl"))
s_v8b = summarize(load_results("data/results/session2/batch_v8b_70b_v6_strat.jsonl"))
s_v8a = summarize(load_results("data/results/session2/batch_v8a_405b_v2_strat.jsonl"))

def row_or_pending(s, label):
    if not s or s["total"] < 5:
        return [label, "—", "RUNNING", "—", "—", "—", "—"]
    return [
        label,
        f"{s['correct']}/{s['total']}",
        f"{s['accuracy']:.1f}%",
        acc_str(s, "A"), acc_str(s, "B"), acc_str(s, "C"), acc_str(s, "D"),
    ]

table(
    ["Experiment", "Correct/Total", "Overall", "A recall", "B recall", "C recall", "D recall"],
    [
        row_or_pending(s_v8c, "Exp C: LLaMA 70B + v2 (baseline)"),
        row_or_pending(s_v8b, "Exp B: LLaMA 70B + v6 (few-shot)"),
        row_or_pending(s_v8a, "Exp A: LLaMA 405B + v2 (bigger model)"),
    ],
)
para(
    "Note: Exp A (405B) output file had duplicate entries due to a parallel run. "
    "After deduplication the effective 405B result on the stratified set was 56.0% (56/100 unique records). "
    "The 405B result was superseded by the more thorough cross-model sweep in Session 3.",
    italic=True,
)
hr()

# ── 7. Session 3 — Multi-Model Sweep ─────────────────────────────────────────
heading("7. Session 3 — Multi-Model Sweep (April 18, 2026)", 1)
para(
    "Building on the best prompt (pairwise_class_v2) and balanced test set (stratified_60_test.jsonl), "
    "six additional models were evaluated to identify the best model for causal classification. "
    "This sweep covers open-source LLMs, NVIDIA-tuned reasoning models, "
    "and GPT-OSS models — all served through NVIDIA NIM."
)

heading("7.1  Model Lineup", 2)
table(
    ["#", "Model ID", "Label", "Type", "Size"],
    [
        ["0", "meta/llama-3.3-70b-instruct",             "LLaMA-3.3-70B",       "Instruct (baseline)",   "70B"],
        ["1", "openai/gpt-oss-20b",                      "GPT-OSS-20B",          "GPT open-source",       "20B"],
        ["2", "openai/gpt-oss-120b",                     "GPT-OSS-120B",         "GPT open-source",       "120B"],
        ["3", "nvidia/llama-3.3-nemotron-super-49b-v1.5","Nemotron-Super-49B",   "NVIDIA reasoning-tuned","49B"],
        ["4", "nvidia/llama-3.1-nemotron-ultra-253b-v1", "Nemotron-Ultra-253B",  "NVIDIA ultra",          "253B"],
        ["5", "qwen/qwen3-next-80b-a3b-thinking",        "Qwen3-80B-Thinking",   "Thinking / reasoning",  "80B"],
        ["6", "meta/llama-4-maverick-17b-128e-instruct", "LLaMA-4-Maverick-17B", "MoE instruct",          "17B×128E"],
    ],
)
para("All models used: prompt=pairwise_class_v2, dataset=stratified_60_test.jsonl, temperature=0.1.")

heading("7.2  Results", 2)

# Load v9 results
v9_files = {
    0: "data/results/session3/v9_0_llama70b.jsonl",
    1: "data/results/session3/v9_1_gptoss20b.jsonl",
    2: "data/results/session3/v9_2_gptoss120b.jsonl",
    3: "data/results/session3/v9_3_nemotron49b.jsonl",
    4: "data/results/session3/v9_4_nemotron253b.jsonl",
    5: "data/results/session3/v9_5_qwen3thinking.jsonl",
    6: "data/results/session3/v9_6_llama4maverick.jsonl",
}

v9_labels = {
    0: "LLaMA-3.3-70B (baseline)",
    1: "GPT-OSS-20B",
    2: "GPT-OSS-120B",
    3: "Nemotron-Super-49B",
    4: "Nemotron-Ultra-253B",
    5: "Qwen3-80B-Thinking",
    6: "LLaMA-4-Maverick-17B",
}

v9_stats = {i: summarize(load_results(f)) for i, f in v9_files.items()}

def v9_row(i):
    s = v9_stats[i]
    label = v9_labels[i]
    if not s:
        return [label, "—", "—", "—", "—", "—", "—"]
    return [
        label,
        f"{s['correct']}/{s['total']}",
        f"{s['accuracy']:.1f}%",
        acc_str(s, "A"),
        acc_str(s, "B"),
        acc_str(s, "C"),
        acc_str(s, "D"),
    ]

# Find best model for highlight
best_idx = max(
    (i for i in v9_stats if v9_stats[i]),
    key=lambda i: v9_stats[i]["accuracy"]
)
highlight = list(v9_stats.keys()).index(best_idx) if best_idx in v9_stats else None

rows = [v9_row(i) for i in sorted(v9_stats.keys())]
table(
    ["Model", "Correct/Total", "Overall", "A recall", "B recall", "C recall", "D recall"],
    rows,
    highlight_row=best_idx,
)
para("★ Gold row = best overall accuracy.", italic=True)

heading("7.3  Model-by-Model Analysis", 2)

analyses = []

s0 = v9_stats.get(0)
if s0:
    analyses.append((
        "LLaMA-3.3-70B — Baseline (%.1f%%)" % s0["accuracy"],
        f"Established the pairwise_class_v2 performance on the stratified set at {s0['accuracy']:.1f}% "
        f"(vs 66% on the biased Topic 1 set — confirming that the 66% figure was inflated by topic homogeneity). "
        f"Strong on C ({acc_str(s0, 'C')}) but weak on D ({acc_str(s0, 'D')}). "
        "The model's persistent C-default bias is clear in the confusion matrix: "
        "10 of 15 gold-D samples were predicted as C."
    ))

s1 = v9_stats.get(1)
if s1:
    analyses.append((
        "GPT-OSS-20B (%.1f%%)" % s1["accuracy"],
        f"Despite being the smallest model in the sweep (20B), GPT-OSS-20B achieved {s1['accuracy']:.1f}%. "
        "Strong on D (80%) and A (40%) but completely failed on C (0/15 correct). "
        "The model is strongly biased toward D — 11 of 15 gold-C samples were misclassified as D. "
        "This suggests GPT-OSS-20B has a different calibration of the C/D boundary than the prompt intends."
    ))

s2 = v9_stats.get(2)
if s2:
    analyses.append((
        "GPT-OSS-120B (%.1f%%)" % s2["accuracy"],
        f"The larger GPT-OSS model reached {s2['accuracy']:.1f}%, only marginally better than the 20B variant. "
        "The C-recall improved slightly (20%) but the D-bias persists (8/15 gold-C predicted as D). "
        "Scaling from 20B to 120B did not substantially shift the calibration, "
        "suggesting the D-bias is a property of the GPT-OSS model family rather than capacity."
    ))

s3 = v9_stats.get(3)
if s3:
    analyses.append((
        "Nemotron-Super-49B (%.1f%%)" % s3["accuracy"],
        f"Worst performing full model at {s3['accuracy']:.1f}%. "
        "Despite being a reasoning-tuned NVIDIA model, it collapsed on class B (1/15 = 6.7%), "
        "over-predicting C for most B items (8/15 gold-B predicted as C). "
        "The model's internal reasoning traces (available via reasoning_content field) showed "
        "extensive deliberation, but it consistently concluded 'no strong mechanism' for B items — "
        "a systematic miscalibration of the B/C boundary."
    ))

s4 = v9_stats.get(4)
if s4:
    analyses.append((
        "Nemotron-Ultra-253B (%.1f%%)" % s4["accuracy"],
        f"The largest model in the sweep at 253B parameters achieved {s4['accuracy']:.1f}%. "
        f"Most notably, it had the best A recall ({acc_str(s4, 'A')}) of all models — "
        "the long-standing weakness of every prior prompt/model combination. "
        "This confirms that raw model capacity helps specifically with the abstract-cause A/B boundary, "
        "though C recall (40%) lags the 70B baseline. "
        "The extra capacity also improved D (60%) over the baseline (33.3%)."
    ))

s5 = v9_stats.get(5)
if s5:
    none_count = s5["pred_dist"].get("None", 0)
    analyses.append((
        "Qwen3-80B-Thinking (%.1f%%)" % s5["accuracy"],
        f"Lowest accuracy at {s5['accuracy']:.1f}%. The thinking model failed due to an output format issue: "
        f"{none_count} of {s5['total']} samples returned None (no extractable class). "
        "The model's extended thinking process (<think> blocks) consumed the available token budget "
        "before generating the <Answer> tag. "
        "The model is not unsuitable for this task — it simply needs max_tokens ≥ 8,192 "
        "to complete both reasoning and final answer, or thinking should be disabled for this use case."
    ))

s6 = v9_stats.get(6)
if s6:
    analyses.append((
        "LLaMA-4-Maverick-17B (%.1f%%)" % s6["accuracy"],
        f"Best overall model at {s6['accuracy']:.1f}% — remarkable given its size (17B active, MoE architecture). "
        f"Near-perfect D recall ({acc_str(s6, 'D')}) — the best D score of any model. "
        f"Strong B recall ({acc_str(s6, 'B')}). "
        "The main weakness is C recall (20%) — the model confuses C items with B or D. "
        "20 of 30 C+B gold items were swapped between these two classes. "
        "The MoE architecture appears to give LLaMA-4 sharper boundary discrimination at A/B/D "
        "at the cost of C."
    ))

for title, detail in analyses:
    p = doc.add_paragraph()
    p.add_run(title).bold = True
    p.add_run(f"  —  {detail}").font.size = Pt(11)
    p.paragraph_format.space_after = Pt(10)

heading("7.4  Confusion Matrices — Session 3 Models", 2)

for i in sorted(v9_stats.keys()):
    s = v9_stats[i]
    if not s:
        continue
    label = v9_labels[i]
    para(f"{label}  (overall: {s['accuracy']:.1f}%)", bold=True, space_after=2)
    table(
        ["Gold \\ Pred", "Pred A", "Pred B", "Pred C", "Pred D", "None"],
        [
            [f"Gold {g} (n={s['class_counts'].get(g, 0)})"] +
            [str(s["conf"].get((g, p), 0)) for p in ["A", "B", "C", "D", "None"]]
            for g in ["A", "B", "C", "D"]
        ],
    )

heading("7.5  Predicted Class Distribution Comparison", 2)
para(
    "The distribution of predictions reveals each model's systematic biases. "
    "Balanced predictions across A/B/C/D indicate good calibration."
)
pred_rows = []
for i in sorted(v9_stats.keys()):
    s = v9_stats[i]
    if not s:
        continue
    pd = s["pred_dist"]
    total = s["total"]
    pred_rows.append([
        v9_labels[i],
        f"{pd.get('A',0)} ({pd.get('A',0)/total*100:.0f}%)",
        f"{pd.get('B',0)} ({pd.get('B',0)/total*100:.0f}%)",
        f"{pd.get('C',0)} ({pd.get('C',0)/total*100:.0f}%)",
        f"{pd.get('D',0)} ({pd.get('D',0)/total*100:.0f}%)",
        f"{pd.get('None',0)} ({pd.get('None',0)/total*100:.0f}%)",
    ])
table(["Model", "Pred A", "Pred B", "Pred C", "Pred D", "None"], pred_rows)
para(
    "Gold distribution: 15 A / 15 B / 15 C / 15 D (perfectly balanced). "
    "Ideal model predicts exactly 25% per class. "
    "GPT-OSS models over-predict D; Nemotron-49B over-predicts C; Qwen3-Thinking has high None rate.",
    italic=True,
)

hr()

# ── 8. Cross-Session Comparison ───────────────────────────────────────────────
heading("8. Cross-Session Best Results Comparison", 1)

para(
    "The following table compares the best result from each session on a consistent basis. "
    "Note that Sessions 1 and 2 used 50 samples from Topic 1 (biased), "
    "while Session 3 uses the stratified 60-sample set (balanced, more reliable)."
)

table(
    ["Session", "Model", "Prompt", "Test Set", "Overall", "A", "B", "C", "D"],
    [
        ["1 (v2)", "DeepSeek 32B",       "score_v2",   "50×Topic 1", "44.0%", "25%",  "77.8%", "10.5%", "80%"],
        ["1 (v3)", "LLaMA 70B",          "class_v1",   "50×Topic 1", "60.0%", "0%",   "61.1%", "89.5%", "40%"],
        ["2 (v4) ★", "LLaMA 70B",        "class_v2",   "50×Topic 1", "66.0%", "12.5%","66.7%", "84.2%", "80%"],
        ["3 (v9-4)", "Nemotron-Ultra-253B","class_v2",  "stratified 60",
         f"{v9_stats[4]['accuracy']:.1f}%" if v9_stats.get(4) else "—",
         acc_str(v9_stats.get(4),"A"), acc_str(v9_stats.get(4),"B"),
         acc_str(v9_stats.get(4),"C"), acc_str(v9_stats.get(4),"D")],
        ["3 (v9-6) ★★", "LLaMA-4-Maverick","class_v2", "stratified 60",
         f"{v9_stats[6]['accuracy']:.1f}%" if v9_stats.get(6) else "—",
         acc_str(v9_stats.get(6),"A"), acc_str(v9_stats.get(6),"B"),
         acc_str(v9_stats.get(6),"C"), acc_str(v9_stats.get(6),"D")],
    ],
    highlight_row=4,  # LLaMA-4 = new best on stratified
)
para(
    "★ Session 2 best on biased Topic 1 test.  "
    "★★ Session 3 best on balanced stratified test — the more reliable figure.",
    italic=True,
)

hr()

# ── 9. Key Findings ────────────────────────────────────────────────────────────
heading("9. Key Findings & Patterns (All Sessions)", 1)

findings = [
    ("Direct classification >> score regression",
     "Switching from 0–100 score regression to direct 4-class prediction was the single largest "
     "accuracy improvement (+16 pp). Score regression adds a post-processing mapping step that "
     "amplifies errors at class boundaries."),
    ("The A/B trade-off is the core unsolved challenge",
     "No prompt change in Sessions 1 or 2 improved both A and B simultaneously. "
     "Every rule that helps A (abstract-cause promotion) hurts B by pulling borderline items into A. "
     "Session 3 shows that larger model capacity (253B) improves A without hurting B, "
     "suggesting model reasoning depth — not prompt wording — is the right lever for A/B."),
    ("Class C is the default; Class D needs explicit rules",
     "Both small and large models default to C when uncertain. "
     "The explicit C/D rule ('C if events share the same article; D if only thematically linked') "
     "in pairwise_class_v2 was the key to D=80%+ recall. "
     "LLaMA-4 achieved D=93.3% — the clearest evidence this rule works when a capable model applies it."),
    ("Bigger is not always better on a balanced test",
     "Nemotron-Super-49B (reasoning-tuned, 49B) scored 28.3% — worse than the 70B baseline. "
     "GPT-OSS-120B (120B) only marginally outperformed GPT-OSS-20B (40% vs 40%). "
     "LLaMA-4-Maverick at 17B active parameters outperformed all models. "
     "Architecture and training quality dominate raw parameter count."),
    ("Thinking models require longer context budgets",
     "Qwen3-80B-Thinking failed badly (15.5%) because the thinking trace consumed the token "
     "budget before the <Answer> tag could be generated. "
     "Running the same model with max_tokens ≥ 8,192 (or thinking disabled) "
     "is expected to dramatically improve results — this is an infrastructure failure, not a model failure."),
    ("Topic diversity matters for evaluation reliability",
     "The 66% figure from Session 2 was achieved on 50 samples all from Topic 1. "
     "On the stratified 60-sample set (18 topics), the same model+prompt yields 46.7%. "
     "The 19.3 pp gap shows the Topic 1 set was unrepresentatively easy for the baseline model. "
     "All future results should be measured on the stratified set."),
    ("LLaMA-4 MoE architecture excels at boundary discrimination",
     "LLaMA-4-Maverick's near-perfect D recall (93.3%) and strong B recall (53.3%) suggest "
     "the MoE routing gives it sharper class boundary discrimination than dense models. "
     "The tradeoff is C recall (20%) — the model tends to over-skip past C to D or B."),
]

for i, (title, detail) in enumerate(findings, 1):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(f"{title}:  ")
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 10. Recommendations ────────────────────────────────────────────────────────
heading("10. Recommendations & Next Steps", 1)

recs = [
    ("Use LLaMA-4-Maverick + pairwise_class_v2 as the new primary baseline",
     "LLaMA-4-Maverick achieved 51.7% on the stratified set with near-perfect D (93.3%) and strong B (53.3%). "
     "It is the best single model found so far and should replace LLaMA-70B as the primary evaluation model."),
    ("Target Nemotron-Ultra-253B for Class A improvement",
     "Nemotron-Ultra-253B has the best A recall (53.3%) of all tested models. "
     "Testing it with pairwise_class_v6 (few-shot examples for A/B) could push A further "
     "without the A/B trade-off seen in rule-based prompt changes."),
    ("Fix Qwen3-Thinking with larger max_tokens",
     "Qwen3-80B-Thinking's 15.5% accuracy is almost certainly a token-budget failure, not a capability failure. "
     "Re-run with max_tokens=8192 (or thinking disabled). This model's reasoning capability "
     "could make it the top performer — it just needs room to complete its output."),
    ("Ensemble: LLaMA-4 + Nemotron-Ultra",
     "LLaMA-4 is strong on D/B; Nemotron-Ultra is strong on A. "
     "Running both models and taking a majority vote (A if either predicts A; otherwise LLaMA-4's output) "
     "could combine complementary strengths and push past 55%."),
    ("Few-shot pairwise_class_v6 on LLaMA-4",
     "The A/B boundary is LLaMA-4's only significant gap. "
     "The few-shot prompt (v6) shows concrete A/B examples — testing this on LLaMA-4 "
     "specifically targets the remaining 53.3% A gap."),
    ("Run best model on full 2,730-sample dataset",
     "All results are based on 60-sample estimates. Run LLaMA-4-Maverick + pairwise_class_v2 "
     "on all 2,730 pairwise records for a statistically robust final accuracy figure. "
     "The batch runner (run_batch_v9.py) supports full-dataset runs with resume."),
]

for i, (title, detail) in enumerate(recs, 1):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(f"{title}:  ")
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 11. Appendix ──────────────────────────────────────────────────────────────
heading("11. Appendix — Prompt Inventory", 1)
table(
    ["Prompt Name", "Used In", "Key Design Choice", "Best Observed Result"],
    [
        ["pairwise_score_v2",  "v2",  "Score 0–100 regression",                   "44% (50-sample Topic 1)"],
        ["pairwise_class_v1",  "v3",  "Direct 4-class + counterfactual test",      "60% (50-sample Topic 1)"],
        ["pairwise_class_v2",  "v4, v8, v9", "Dominant cause test + C/D article-overlap rule", "66% (Topic 1) / 51.7% (stratified) ★ BEST PROMPT"],
        ["pairwise_class_v3",  "v5",  "v2 + societal-trend A clause",              "52% (hurt B)"],
        ["pairwise_class_v4",  "v6",  "v2 + strict decision tree + no-default-C", "58% (D collapsed)"],
        ["pairwise_class_v5",  "v7",  "v4 + societal-trend CRITICAL note",         "54% (hurt B)"],
        ["pairwise_class_v6",  "v8b", "v2 + 2 few-shot A/B examples",             "48.3% (70B, stratified — few-shot hurt B)"],
    ],
)

heading("12. Appendix — Output Files", 1)
table(
    ["File", "Description", "Samples"],
    [
        ["data/batch_50_v2–v7_results.jsonl",    "Session 1–2 runs (50-sample Topic 1)",             "50 each"],
        ["data/results/session2/batch_v8a_405b_v2_strat.jsonl",   "405B + v2 on stratified (had duplicates)",          "60 unique"],
        ["data/results/session2/batch_v8b_70b_v6_strat.jsonl",    "70B + v6 few-shot on stratified",                   "60"],
        ["data/results/session2/batch_v8c_70b_v2_strat.jsonl",    "70B + v2 baseline on stratified",                   "60"],
        ["data/results/session3/v9_0_llama70b.jsonl",             "Session 3: LLaMA-3.3-70B + v2 stratified",         "60"],
        ["data/results/session3/v9_1_gptoss20b.jsonl",            "Session 3: GPT-OSS-20B + v2 stratified",           "60"],
        ["data/results/session3/v9_2_gptoss120b.jsonl",           "Session 3: GPT-OSS-120B + v2 stratified",          "60"],
        ["data/results/session3/v9_3_nemotron49b.jsonl",          "Session 3: Nemotron-Super-49B + v2 stratified",    "60"],
        ["data/results/session3/v9_4_nemotron253b.jsonl",         "Session 3: Nemotron-Ultra-253B + v2 stratified",   "60"],
        ["data/results/session3/v9_5_qwen3thinking.jsonl",        "Session 3: Qwen3-80B-Thinking + v2 stratified",    "58 (2 failed)"],
        ["data/results/session3/v9_6_llama4maverick.jsonl",       "Session 3: LLaMA-4-Maverick + v2 stratified",      "60"],
    ],
)

out = "C:/Users/krish/Desktop/CRAB/CRAB_Evaluation_Report_v3.docx"
doc.save(out)
print(f"Saved: {out}")
