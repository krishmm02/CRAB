"""
CRAB Benchmark — Comprehensive Evaluation Report Generator (v2)
Covers all phases from initial single-sample testing through prompt engineering iterations
and the new stratified evaluation in Session 2 (April 15, 2026).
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


def table(headers, rows, col_widths=None):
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
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if ri % 2 == 0:
                _shade(cells[ci], "DCE6F1")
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
    n = s["class_counts"].get(cls, 0)
    c = s["class_correct"].get(cls, 0)
    return f"{c}/{n} ({c/n*100:.0f}%)" if n else "—"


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
    "Multi-Phase Prompt Engineering & Model Evaluation"
)
r2.font.size = Pt(13)
r2.italic = True
r2.font.color.rgb = RGBColor(68, 114, 196)

doc.add_paragraph()
dp = doc.add_paragraph()
dp.alignment = WD_ALIGN_PARAGRAPH.CENTER
dp.add_run("Session 1: March–April 8, 2026  |  Session 2: April 15, 2026").font.size = Pt(11)

doc.add_page_break()

# ── 1. Project Overview ───────────────────────────────────────────────────────
heading("1. Project Overview", 1)
para(
    "This report documents end-to-end evaluation of large language models (LLMs) on the CRAB "
    "(Causal Reasoning and Benchmarking) dataset — a benchmark for judging causal relationships "
    "between real-world news event pairs. The work spans two sessions covering model selection, "
    "prompt design, iterative refinement, error diagnosis, and dataset quality analysis."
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
        ["First 50 records", "ALL from Topic 1 — Latin American politics (important caveat)"],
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
        ["Primary Model", "meta/llama-3.3-70b-instruct"],
        ["Larger Model", "meta/llama-3.1-405b-instruct  (tested Session 2)"],
        ["Earlier Model", "deepseek-ai/deepseek-r1-distill-qwen-32b  (Session 1)"],
        ["Temperature", "0.2  (Session 1) → 0.1  (Session 2 — more deterministic)"],
        ["Max Tokens", "2,048"],
        ["Output format", "<Answer>X</Answer> tag extracted with regex"],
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
    "which introduces a topic bias that was only discovered later (see Section 5)."
)

# Load all 50-sample results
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
        ["v2 (run_batch_50_v2)", "DeepSeek 32B",    "pairwise_score_v2",  "44.0%",
         acc_str(s_v2,"A"), acc_str(s_v2,"B"), acc_str(s_v2,"C"), acc_str(s_v2,"D")],
        ["v3 (class_v1)",        "LLaMA 3.3 70B",   "pairwise_class_v1",  "60.0%",
         acc_str(s_v3,"A"), acc_str(s_v3,"B"), acc_str(s_v3,"C"), acc_str(s_v3,"D")],
        ["v4 (class_v2) ★ BEST", "LLaMA 3.3 70B",   "pairwise_class_v2",  "66.0%",
         acc_str(s_v4,"A"), acc_str(s_v4,"B"), acc_str(s_v4,"C"), acc_str(s_v4,"D")],
        ["v5 (class_v3)",        "LLaMA 3.3 70B",   "pairwise_class_v3",  "52.0%",
         acc_str(s_v5,"A"), acc_str(s_v5,"B"), acc_str(s_v5,"C"), acc_str(s_v5,"D")],
        ["v6 (class_v4)",        "LLaMA 3.3 70B",   "pairwise_class_v4",  "58.0%",
         acc_str(s_v6,"A"), acc_str(s_v6,"B"), acc_str(s_v6,"C"), acc_str(s_v6,"D")],
        ["v7 (class_v5)",        "LLaMA 3.3 70B",   "pairwise_class_v5",  "54.0%",
         acc_str(s_v7,"A"), acc_str(s_v7,"B"), acc_str(s_v7,"C"), acc_str(s_v7,"D")],
    ],
)

heading("4.2  Iteration-by-Iteration Commentary", 2)

entries = [
    ("v2 — Score Regression (44.0%)",
     "pairwise_score_v2 asked the model to predict a 0–100 score, then mapped to class. "
     "A critical bug existed: the map_score_to_class function mapped D=score==0 only, "
     "but the dataset defines D=scores 0–19. Scores of 1–19 were misclassified as C, "
     "inflating C recall (but class D was still accidentally predicted 80% of the time "
     "because DeepSeek often scored near-zero pairs as exactly 0)."),
    ("v3 — Direct 4-Class with Counterfactual Reasoning (60.0%)",
     "Switched from score regression to direct 4-class prediction (pairwise_class_v1). "
     "Also switched from DeepSeek 32B (now unavailable) to LLaMA 3.3 70B. "
     "Added counterfactual test: 'If Event 1 had never happened, would Event 2 still occur?' "
     "Class C recall jumped to 89.5%, but Class A collapsed to 0% — "
     "the counterfactual rule was too conservative, always finding alternative explanations."),
    ("v4 — Balanced 4-Class with Dominant Cause Test (66.0%) ★ Best",
     "Redesigned prompt (pairwise_class_v2): removed counterfactual, replaced with "
     "'dominant cause test'. Added decision rules: (1) name a mechanism, (2) is E1 primary?, "
     "(3) competing causes of equal weight?, (4) C vs D by article overlap. "
     "Calibration note: 'Do NOT be overly conservative about A.' "
     "Class B improved to 66.7%, C=84.2%, D=80%. Class A still weak at 12.5% (1/8)."),
    ("v5 — Aggressive A-Promotion via Abstract Cause Clause (52.0%)",
     "Added explicit rule to pairwise_class_v3: 'Broad social trends and political sentiments "
     "ARE valid primary causes for A (e.g. anti-incumbent sentiment driving elections).' "
     "Class A improved slightly (25%), but Class B collapsed from 66.7% to 27.8%. "
     "The A-promotion language caused B items to be pulled into A — a calibration swing."),
    ("v6 — Strict Decision Tree with No-Default-C Warning (58.0%)",
     "pairwise_class_v4: explicit decision tree (4 steps), added 'Do NOT default to C'. "
     "Competing cause definition tightened: must be of equal or greater importance. "
     "Class A improved to 50% (4/8), but B collapsed further to 33.3%, "
     "and D dropped to 0% — the model stopped predicting D at all."),
    ("v7 — Further A-Fix with Societal Cause Note (54.0%)",
     "pairwise_class_v5: kept class_v4 structure, added dedicated CRITICAL note about "
     "broad societal trends. Slight A improvement didn't hold across the full 50 samples. "
     "B recall continued to suffer (27.8%). The A/B trade-off became clear: "
     "every prompt adjustment that helped A hurt B."),
]

for title, detail in entries:
    p = doc.add_paragraph()
    p.add_run(title).bold = True
    p.add_run(f"  —  {detail}").font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 5. Patterns & Root Cause Analysis ────────────────────────────────────────
heading("5. Patterns & Root Cause Analysis", 1)

heading("5.1  The A/B Trade-Off", 2)
para(
    "Every attempt to improve Class A recall damaged Class B recall. "
    "This is because both classes require a causal mechanism to exist. "
    "The only distinguishing criterion is whether competing causes are 'equally important'. "
    "When the prompt says 'be generous about A', the model re-labels borderline B items as A. "
    "Fixing this requires the model to precisely distinguish 'dominant cause' from 'one of several equal causes' — "
    "a genuinely hard inference problem."
)

heading("5.2  Class D is Structurally Under-Predicted", 2)
para(
    "The model consistently avoids predicting D unless explicitly instructed. "
    "Both models (DeepSeek and LLaMA) show the same bias: when no mechanism exists, "
    "they default to C (shared context) rather than D (no link). "
    "In pairwise_class_v2, D recall was 80% because the decision rule (C=shared article, D=none) "
    "was very clear. Subsequent prompt changes that relaxed C/D boundaries caused D recall to drop to 0%."
)

heading("5.3  Critical Dataset Bias: All 50 Test Samples from One Topic", 2)
para(
    "The most important finding of Session 2: the first 50 records in pairwise_causality.jsonl "
    "are ALL from Topic 1 (Latin American political shifts, 2000–2022). "
    "The full dataset has 20 distinct topics (law, finance, climate, elections, corporate, etc.). "
    "This means every A/B/C/D accuracy figure reported above is Topic 1-specific "
    "and may not reflect general model performance."
)
para(
    "Specific impact on Class A: all 7 Class A misclassifications in run v4 (the best run) "
    "involved abstract political trends as causes: 'anti-incumbent sentiment', "
    "'conservative government failures', 'mass protests' → election outcomes. "
    "On other topics (e.g. Topic 3: Gwyneth Paltrow ski lawsuit), Class A events are "
    "concrete and direct ('lawsuit dismissed → refiled for more money') and should be much easier.",
    italic=True,
)

heading("5.4  Confusion Matrix Patterns (Best Run: v4, pairwise_class_v2)", 2)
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
    "Gold A items were mostly predicted as C (4) or B (3) — the model couldn't classify "
    "abstract political trends as primary causes. "
    "Gold B had 6 items predicted as C — the model saw no mechanism where humans did. "
    "Gold D had 4/5 correct — the C/D boundary rule ('shared article coverage → C; thematic only → D') worked.",
    italic=True,
)
hr()

# ── 6. Session 2 New Experiments ──────────────────────────────────────────────
heading("6. Session 2 — New Experiments (April 15, 2026)", 1)

heading("6.1  Stratified Evaluation Dataset", 2)
para(
    "To address the Topic 1 bias, a new stratified test set was created: "
    "data/test_sets/stratified_60_test.jsonl. This dataset contains 60 samples across 18 distinct topics "
    "with exactly 15 examples per class (A, B, C, D)."
)
table(
    ["Property", "Value"],
    [
        ["File", "data/test_sets/stratified_60_test.jsonl"],
        ["Total samples", "60"],
        ["Per-class", "15 A, 15 B, 15 C, 15 D"],
        ["Topics covered", "18 of 20 (all topics with enough samples per class)"],
        ["Excluded from test", "Original first-50 (Topic 1 subset) to avoid data contamination"],
        ["Sampling method", "Random 2 per topic per class, capped at 15 per class total"],
    ],
)

heading("6.2  New Prompt: pairwise_class_v6 (Few-Shot)", 2)
para(
    "A new prompt was created based on pairwise_class_v2 (best historical performer) with two targeted additions:"
)
bullet("CRITICAL section explicitly stating that societal/political trends are valid mechanisms for A")
bullet("Two concrete few-shot examples embedded in the system prompt:")
bullet("  Example A: 'Anti-incumbent sentiment → voters rejected incumbents → leftist president elected' = Class A", level=1)
bullet("  Example B: 'Factory strike + supply chain disruption, CEO cites both equally' = Class B", level=1)
para(
    "The goal: fix A-class recall without repeating the mistake of v5/v7 "
    "(which broke B by relaxing the A/B boundary too broadly). "
    "Examples show the model exactly where A ends and B begins.",
    italic=True,
)

heading("6.3  Three Parallel Experiments (Results Pending)", 2)

s_v8c = summarize(load_results("data/results/session2/batch_v8c_70b_v2_strat.jsonl"))
s_v8b = summarize(load_results("data/results/session2/batch_v8b_70b_v6_strat.jsonl"))
s_v8a = summarize(load_results("data/results/session2/batch_v8a_405b_v2_strat.jsonl"))

def result_or_pending(s, label):
    if not s or s["total"] < 5:
        return [label, "—", "RUNNING", "—", "—", "—", "—"]
    return [
        label,
        f"{s['correct']}/{s['total']}",
        f"{s['accuracy']:.1f}%",
        acc_str(s, "A"),
        acc_str(s, "B"),
        acc_str(s, "C"),
        acc_str(s, "D"),
    ]

table(
    ["Experiment", "Correct/Total", "Overall %", "A recall", "B recall", "C recall", "D recall"],
    [
        result_or_pending(s_v8c, "Exp C: 70B + v2 (baseline)"),
        result_or_pending(s_v8b, "Exp B: 70B + v6 (few-shot)"),
        result_or_pending(s_v8a, "Exp A: 405B + v2 (big model)"),
    ],
)
para(
    "Results marked RUNNING are still in progress. "
    "This table will auto-populate when the report is regenerated after jobs complete. "
    "Exp C (baseline) establishes the pairwise_class_v2 performance on the new stratified set. "
    "Exp B tests whether few-shot examples fix A without hurting B. "
    "Exp A tests whether a 5.8× larger model alone improves causal reasoning.",
    italic=True,
)
hr()

# ── 7. Key Findings & Patterns ────────────────────────────────────────────────
heading("7. Key Findings & Patterns", 1)

findings = [
    ("Direct classification outperforms score regression",
     "Switching from a 0–100 score regression task (pairwise_score_v2, 44%) to direct "
     "4-class prediction (pairwise_class_v1, 60%+) was the single biggest accuracy jump. "
     "Score regression adds a post-processing mapping step that amplifies errors at class boundaries. "
     "The map_score_to_class bug (D=score==0 instead of D=score<20) was also a source of noise."),
    ("The A/B trade-off is the primary unsolved challenge",
     "No prompt variant successfully improved both A and B recall simultaneously. "
     "v4 (66%) is the best balance: A=12.5%, B=66.7%. Attempts to fix A (v5, v6, v7) "
     "consistently hurt B — the model cannot distinguish 'primary cause' from "
     "'one of several equally important causes' without explicit, concrete examples."),
    ("Class C is the model's default — it over-predicts 'shared context'",
     "Across all runs, C is over-predicted. The model defaults to C whenever uncertain. "
     "The predicted class distribution in v4 was: C=27, B=16, D=6, A=1 (out of 50). "
     "Without explicit rules distinguishing C from D, D recall collapses to 0%."),
    ("Topic diversity matters enormously for evaluation reliability",
     "The first 50 dataset records are all from one topic (Latin American politics). "
     "All Class A failures in v4 were the same event type: abstract political trend → election outcome. "
     "Conclusions drawn from this sample likely under-estimate A recall on other topics "
     "where A examples are concrete and direct (e.g. 'lawsuit dismissed → refiled')."),
    ("C/D boundary requires article-overlap rule",
     "pairwise_class_v2's explicit rule ('C if both events appear in the same article, "
     "D if only thematically related') was the key to achieving 80% D recall. "
     "Later prompts that changed this rule caused D recall to fall to 0%."),
    ("Decision rules must be tightly scoped",
     "Every rule added to help one class created unintended effects on others. "
     "Adding 'broad social trends count as A' caused B→A misclassifications. "
     "Adding 'do not default to C' caused C→A/B misclassifications that hurt D. "
     "The most effective prompt (v2) has the fewest but most precisely worded rules."),
]

for i, (title, detail) in enumerate(findings, 1):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(f"{title}:  ")
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 8. Recommendations ────────────────────────────────────────────────────────
heading("8. Recommendations & Next Steps", 1)

recs = [
    ("Adopt stratified_60_test.jsonl as the standard test set",
     "The single-topic 50-sample set gives noisy and potentially misleading results. "
     "The stratified 60-sample set (15 per class, 18 topics) provides a much more "
     "reliable evaluation signal for all future prompt/model experiments."),
    ("Evaluate pairwise_class_v2 + 405B as the expected ceiling",
     "LLaMA 3.1 405B is available on NVIDIA NIM. Using the best current prompt (v2) "
     "with the largest available model should establish an upper bound on current achievability "
     "without further prompt engineering."),
    ("Use few-shot examples for the A/B trade-off — not rule changes",
     "The evidence strongly suggests rule-based fixes create zero-sum calibration swings. "
     "Few-shot examples (pairwise_class_v6) teach the model by demonstration rather than "
     "abstract instruction — this approach should be evaluated on the stratified set."),
    ("Fix Class D with explicit article-overlap rule",
     "The C/D distinction ('same article → C; thematic only → D') was highly effective in v2 "
     "and should be preserved in all future prompts. Any prompt that removes or softens this "
     "rule should be expected to lose D recall."),
    ("Run final evaluation on the full 2,730-sample dataset",
     "All 50-sample results are noisy estimates. The batch runner (run_batch_v8.py) supports "
     "full-dataset runs with resume. Run the best-performing prompt+model combination on all "
     "2,730 records for a statistically meaningful final accuracy figure."),
    ("Consider ensemble: run two prompts, take majority vote",
     "v4 (pairwise_class_v2) is strong on B/C/D. A prompt that's better on A "
     "could be run in parallel, with a 2-vs-1 vote deciding the final class. "
     "This would avoid the single-prompt A/B trade-off entirely."),
]

for i, (title, detail) in enumerate(recs, 1):
    p = doc.add_paragraph(style="List Number")
    run = p.add_run(f"{title}:  ")
    run.bold = True
    run.font.size = Pt(11)
    p.add_run(detail).font.size = Pt(11)
    p.paragraph_format.space_after = Pt(8)

hr()

# ── 9. Appendix: All Prompt Names ────────────────────────────────────────────
heading("9. Appendix — Prompt Inventory", 1)
table(
    ["Prompt Name", "Version", "Key Design Choice", "Best Result On"],
    [
        ["pairwise_score_v2",   "v2", "Score 0–100 regression → class mapping", "44% (50-sample, Topic 1)"],
        ["pairwise_class_v1",   "v3", "Direct 4-class + counterfactual test", "60% (50-sample, Topic 1)"],
        ["pairwise_class_v2",   "v4", "Dominant cause test, article-overlap D rule", "66% ★ BEST"],
        ["pairwise_class_v3",   "v5", "v2 + societal-trend A clause", "52% (hurt B)"],
        ["pairwise_class_v4",   "v6", "v2 + strict decision tree + no-default-C", "58% (D collapsed)"],
        ["pairwise_class_v5",   "v7", "v4 + societal-trend CRITICAL note", "54% (hurt B)"],
        ["pairwise_class_v6",  "v8b", "v2 + 2 few-shot examples (A/B demos)", "Running on stratified set"],
    ],
)

out = "C:/Users/krish/Desktop/CRAB/CRAB_Evaluation_Report_v2.docx"
doc.save(out)
print(f"Saved: {out}")
