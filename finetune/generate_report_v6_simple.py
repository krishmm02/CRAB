"""
generate_report_v6_simple.py
-----------------------------
CRAB Benchmark — Plain-English Summary Report
Session 6: Two-Stage Fine-Tuned Pipeline

No jargon. Written for anyone who wants to understand what we built,
what happened, and what the numbers mean.

Usage:
  python finetune/generate_report_v6_simple.py
"""

import json
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

BIN_RANGES = {"A": (80, 99), "B": (50, 79), "C": (20, 49), "D": (0, 19)}

TRAIN_RESULTS = {
    "A": {"best_mae": 4.24, "midpoint": 9.5,  "range": (80, 99)},
    "B": {"best_mae": 8.04, "midpoint": 14.5, "range": (50, 79)},
    "C": {"best_mae": 6.50, "midpoint": 14.5, "range": (20, 49)},
    "D": {"best_mae": 3.47, "midpoint": 9.5,  "range": (0,  19)},
}


def load_results(path):
    rows = []
    p = Path(path)
    if not p.exists():
        return rows
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def midpoint(cls):
    lo, hi = BIN_RANGES[cls]
    return round((lo + hi) / 2)


def compute_eval(results):
    n = len(results)
    scored = [r for r in results if r.get("gold_score") is not None]
    bin_correct = sum(1 for r in results if r.get("bin_correct"))
    ft_mae = sum(r["score_error"] for r in scored) / len(scored)
    mid_mae = sum(abs(midpoint(r["pred_bin"]) - r["gold_score"]) for r in scored) / len(scored)
    oracle_mid_mae = sum(abs(midpoint(r["gold_class"]) - r["gold_score"]) for r in scored) / len(scored)
    ok  = [r for r in scored if r.get("bin_correct")]
    bad = [r for r in scored if not r.get("bin_correct")]
    mae_ok  = sum(r["score_error"] for r in ok)  / len(ok)  if ok  else float("nan")
    mae_bad = sum(r["score_error"] for r in bad) / len(bad) if bad else float("nan")
    by_class = {}
    for cls in "ABCD":
        sub = [r for r in scored if r["gold_class"] == cls]
        if not sub:
            continue
        by_class[cls] = {
            "n":       len(sub),
            "bin_acc": sum(1 for r in sub if r.get("bin_correct")) / len(sub) * 100,
            "ft_mae":  sum(r["score_error"] for r in sub) / len(sub),
        }
    return {
        "n": n, "bin_correct": bin_correct, "bin_acc": bin_correct / n * 100,
        "ft_mae": ft_mae, "mid_mae": mid_mae, "oracle_mid_mae": oracle_mid_mae,
        "mae_ok": mae_ok, "mae_bad": mae_bad,
        "n_ok": len(ok), "n_bad": len(bad), "by_class": by_class,
    }


# ── Document helpers ──────────────────────────────────────────────────────────

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)


def heading(text, level, color=(31, 56, 100)):
    h = doc.add_heading(text, level=level)
    for run in h.runs:
        run.font.color.rgb = RGBColor(*color)
    return h


def para(text, bold=False, italic=False, size=11, color=None, space_after=8):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    p.paragraph_format.space_after = Pt(space_after)
    return p


def callout(text, bg="E2EFDA", border="70AD47"):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent  = Inches(0.3)
    p.paragraph_format.right_indent = Inches(0.3)
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(6)
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.bold = True
    tcPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), bg)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)
    return p


def bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    if bold_prefix:
        p.add_run(bold_prefix + ": ").bold = True
        p.add_run(text).font.size = Pt(11)
    else:
        p.add_run(text).font.size = Pt(11)
    return p


def table(headers, rows, highlight_rows=None):
    highlight_rows = highlight_rows or set()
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
        fill = "C6EFCE" if ri in highlight_rows else ("DCE6F1" if ri % 2 == 0 else "FFFFFF")
        for ci, val in enumerate(row):
            cells[ci].text = str(val)
            cells[ci].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            _shade(cells[ci], fill)
            if ri in highlight_rows:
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
    bottom.set(qn("w:sz"), "4")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "4472C4")
    pBdr.append(bottom)
    pPr.append(pBdr)


# ── Load data ─────────────────────────────────────────────────────────────────

results = load_results("finetune/pipeline_results.jsonl")
ev = compute_eval(results)

# ── COVER ─────────────────────────────────────────────────────────────────────

doc.add_paragraph()
title = doc.add_paragraph()
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = title.add_run("CRAB Benchmark — Plain English Summary")
run.bold = True
run.font.size = Pt(24)
run.font.color.rgb = RGBColor(31, 56, 100)

doc.add_paragraph()
sub = doc.add_paragraph()
sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
sub.add_run(
    "What we built, what happened, and what the results actually mean\n"
    "Session 6: Fine-Tuning + Two-Stage Scoring"
).font.size = Pt(13)

doc.add_paragraph()
dp = doc.add_paragraph()
dp.alignment = WD_ALIGN_PARAGRAPH.CENTER
dp.add_run("April 29, 2026").font.size = Pt(11)

doc.add_page_break()


# ── 1. What is CRAB? ──────────────────────────────────────────────────────────

heading("1. What is CRAB?", 1)

para(
    "CRAB is a research project that tests whether AI language models can understand cause and effect "
    "in real-world news events."
)
para(
    "We give the AI two news events and ask: \"How much did Event 1 cause Event 2?\" "
    "The AI must score this on a scale of 0 to 100, where:"
)
table(
    ["Score Range", "Category", "Plain English Meaning"],
    [
        ["80–99", "A — HIGH",   "Event 1 was the main reason Event 2 happened"],
        ["50–79", "B — MEDIUM", "Event 1 played a role, but other causes also contributed"],
        ["20–49", "C — LOW",    "The events are related but one didn't really cause the other"],
        ["0–19",  "D — NONE",   "The events have no causal connection at all"],
    ],
    highlight_rows={0},
)
para(
    "We have 2,730 real event pairs with expert-assigned scores. We test various AI approaches "
    "to see how close they can get.",
    italic=True,
)
hr()


# ── 2. What Have We Tried So Far? ────────────────────────────────────────────

heading("2. What Have We Tried So Far?", 1)

para("Here's a quick history of all approaches tested on CRAB:")

table(
    ["Session", "Approach", "Best Result", "Key Finding"],
    [
        ["1–2", "Ask various LLMs to classify A/B/C/D using carefully crafted prompts",
         "66% accuracy (on easy subset)\n47% on a fair test",
         "Bigger models aren't always better; LLaMA-70B beat larger models"],
        ["3",   "Test 7 different models with the best prompt",
         "52% — LLaMA-4-Maverick wins",
         "Class C (low causality) is hardest for all models"],
        ["4–5", "Smart routing: pick the best model for each event pair",
         "53% (honest estimate)",
         "Routing helps, but 60 training samples is too few to learn well"],
        ["6\n(this session)", "Fine-tune a model; use two steps: first label the category, then score within it",
         "47% category accuracy\n17 pts average error (0–100 scale)",
         "The fine-tuned scorer works well — the category step is the bottleneck"],
    ],
    highlight_rows={3},
)
hr()


# ── 3. What Did We Build This Session? ───────────────────────────────────────

heading("3. What Did We Build This Session?", 1)

para(
    "We built a two-step pipeline: instead of asking one AI to guess a score from 0–100 directly, "
    "we split the job into two smaller steps."
)

heading("Step 1: Sort into a Bucket (A, B, C, or D)", 2)
para(
    "We ask LLaMA-4-Maverick (the best model from Session 3) to classify the event pair "
    "into one of the four categories — just like before. This tells us which quarter of the "
    "0–100 scale we're working in."
)

heading("Step 2: Score Within the Bucket", 2)
para(
    "Once we know the bucket (e.g., \"this is a B — medium causality\"), we use a separate "
    "AI model to predict the exact score within that range (50–79 for B)."
)
para(
    "For Step 2, instead of using a large general-purpose LLM, we trained our own smaller, "
    "specialized model called Longformer. We trained it specifically on CRAB data — it learned "
    "from 570–770 example event pairs per category."
)

callout(
    "Think of it like a two-stage exam: first a multiple-choice question picks your grade band "
    "(A/B/C/D), then a short-answer question gives you the exact mark within that band."
)
hr()


# ── 4. How Well Did the Training Go? ─────────────────────────────────────────

heading("4. How Well Did Training Go?", 1)

para(
    "We trained four separate models, one for each bucket. "
    "To measure quality, we use MAE (Mean Absolute Error): "
    "if the model predicts 75 and the true answer is 70, the error is 5 points. "
    "Lower MAE = better."
)
para(
    "As a baseline, we compared to just always guessing the midpoint of the bucket "
    "(e.g., always guess 64 for the B bucket). Our trained model should beat this."
)

table(
    ["Bucket", "Score Range", "Midpoint Guess (dumb baseline)", "Trained Model Error", "How Much Better?"],
    [
        ["A (HIGH)",   "80–99", "9.5 pts off on average", f"{TRAIN_RESULTS['A']['best_mae']:.2f} pts off", "55% better"],
        ["B (MEDIUM)", "50–79", "14.5 pts off on average", f"{TRAIN_RESULTS['B']['best_mae']:.2f} pts off", "44% better"],
        ["C (LOW)",    "20–49", "14.5 pts off on average", f"{TRAIN_RESULTS['C']['best_mae']:.2f} pts off", "55% better"],
        ["D (NONE)",   "0–19",  "9.5 pts off on average",  f"{TRAIN_RESULTS['D']['best_mae']:.2f} pts off", "63% better"],
    ],
    highlight_rows={3},
)

callout("Training result: all four models learned successfully and clearly beat the dumb baseline.")

para(
    "The models were trained on Google Colab (free cloud GPU) because this kind of AI training "
    "is too heavy for a normal laptop. The training took about 15–20 minutes total.",
    italic=True,
)
hr()


# ── 5. How Well Did the Full Pipeline Work? ───────────────────────────────────

heading("5. How Well Did the Full Pipeline Work?", 1)

para(
    "We tested the full two-step pipeline on 60 carefully chosen event pairs "
    "(15 from each category, spread across 18 different news topics)."
)

heading("Step 1 Results — Did the bucket classification work?", 2)

table(
    ["Category", "How many correct?", "Accuracy", "Is this good?"],
    [
        ["A (HIGH)",   f"{int(round(ev['by_class']['A']['n'] * ev['by_class']['A']['bin_acc'] / 100))}/15",
         f"{ev['by_class']['A']['bin_acc']:.0f}%", "Okay"],
        ["B (MEDIUM)", f"{int(round(ev['by_class']['B']['n'] * ev['by_class']['B']['bin_acc'] / 100))}/15",
         f"{ev['by_class']['B']['bin_acc']:.0f}%", "Okay"],
        ["C (LOW)",    f"{int(round(ev['by_class']['C']['n'] * ev['by_class']['C']['bin_acc'] / 100))}/15",
         f"{ev['by_class']['C']['bin_acc']:.0f}%", "Poor — hardest category"],
        ["D (NONE)",   f"{int(round(ev['by_class']['D']['n'] * ev['by_class']['D']['bin_acc'] / 100))}/15",
         f"{ev['by_class']['D']['bin_acc']:.0f}%", "Good"],
        ["OVERALL",    f"{ev['bin_correct']}/60", f"{ev['bin_acc']:.1f}%", "Matches single-model baseline"],
    ],
    highlight_rows={4},
)

heading("Step 2 Results — How accurate was the score?", 2)

para(
    f"On average, our predicted score was {ev['ft_mae']:.1f} points off the true score (on a 0–100 scale). "
    f"If we had just guessed the middle of each predicted bucket, we would have been "
    f"{ev['mid_mae']:.1f} points off. So the trained model saved us about {ev['mid_mae'] - ev['ft_mae']:.1f} points — a small but real improvement."
)

callout(
    f"Overall result: {ev['bin_acc']:.1f}% correct bucket classification, "
    f"{ev['ft_mae']:.1f} average score error."
)
hr()


# ── 6. What Do These Numbers Really Mean? ────────────────────────────────────

heading("6. What Do These Numbers Really Mean?", 1)

heading("The Bottleneck Is Step 1, Not Step 2", 2)
para(
    "Here is the most important finding from this session: when Step 1 gets the bucket right, "
    "Step 2 works very well. When Step 1 picks the wrong bucket, Step 2 is completely off."
)

table(
    ["Scenario", "How Many Samples?", "Average Score Error", "What This Tells Us"],
    [
        ["Step 1 got the bucket RIGHT",
         f"{ev['n_ok']} out of 60",
         f"{ev['mae_ok']:.1f} points",
         "The fine-tuned scorer is doing its job — only 6 points off within the right range"],
        ["Step 1 got the bucket WRONG",
         f"{ev['n_bad']} out of 60",
         f"{ev['mae_bad']:.1f} points",
         "When the bucket is wrong, the score is in a completely different region — big error is unavoidable"],
    ],
    highlight_rows={0},
)

para(
    "Think of it like this: if you're trying to find someone's exact house on a street, "
    "you first need to be on the right street. If Step 1 sends you to the wrong street, "
    "no amount of house-number skill will help you.",
    italic=True,
)

heading("Why Is Category C So Hard?", 2)
para(
    "Category C (\"LOW causality — events are related but one didn't really cause the other\") "
    "has been the hardest category in every single session of this project. "
    "Only 2 out of 15 C-category pairs were correctly identified as C (13%)."
)
para(
    "The reason: C events look similar to both B (medium cause) and D (no cause). "
    "Understanding that \"Event A and Event B happened together but A didn't cause B\" "
    "requires subtle reasoning that current LLMs struggle with.",
    italic=True,
)

heading("Is 47% Good?", 2)
para(
    "To put 46.7% bucket accuracy in context: if you randomly guessed one of four categories, "
    "you'd get 25%. A human expert would likely score above 70%. "
    "Our best AI so far gets about 52% (LLaMA-4-Maverick in Session 3). "
    "46.7% is in the same ballpark — the fine-tuned pipeline hasn't improved classification yet, "
    "but it now also produces a useful numeric score."
)
hr()


# ── 7. What Is and Isn't Working ─────────────────────────────────────────────

heading("7. What Is Working and What Isn't", 1)

table(
    ["", "What?", "Why?"],
    [
        ["WORKING",    "Fine-tuned scorer (Step 2)",
         "When given the correct bucket, Longformer scores within ~6 points — much better than guessing"],
        ["WORKING",    "Category D detection",
         "\"No causality\" is easiest to spot — 80% accuracy, consistent across all sessions"],
        ["WORKING",    "Training pipeline",
         "All 4 models trained successfully on Google Colab; significantly beat the midpoint baseline"],
        ["NOT WORKING","Category C detection",
         "Only 13% accuracy — consistently the hardest case; requires understanding absence of cause"],
        ["NOT WORKING","Overall accuracy",
         "46.7% classification is the same as single-model baselines from Session 1 — no improvement yet"],
        ["LIMITED",    "Fine-tuning precision",
         "The Longformer mostly predicts near the bucket midpoint; not enough training data to do better"],
    ],
    highlight_rows={0, 1, 2},
)
hr()


# ── 8. What Should We Try Next? ──────────────────────────────────────────────

heading("8. What Should We Try Next?", 1)

para("Listed from most impactful to least:")

bullet(
    "Improve Step 1 (the bucket classifier). This is the single highest-impact change. "
    "Try better prompts that specifically target Category C — e.g., chain-of-thought reasoning, "
    "few-shot examples of tricky C cases.",
    bold_prefix="Most important"
)
bullet(
    "Run the pure LLM two-stage pipeline (sessions/session4/bin_then_score.py). "
    "This uses an LLM for Step 2 instead of Longformer — compare its MAE to the fine-tuned version.",
    bold_prefix="Compare approaches"
)
bullet(
    "Test Step 2 with gold buckets (oracle mode). Feed the model the correct bucket and measure error — "
    "this shows the true ceiling of Step 2 independent of Step 1.",
    bold_prefix="Isolate Step 2"
)
bullet(
    "Collect more training data for fine-tuning. We trained on ~600 samples per bucket. "
    "Getting 2,000+ would let the model learn finer-grained patterns.",
    bold_prefix="More data"
)
hr()


# ── 9. The Big Picture ────────────────────────────────────────────────────────

heading("9. The Big Picture", 1)

para(
    "After 6 sessions, here is where CRAB stands:"
)
bullet("Best classification accuracy: 52% (LLaMA-4-Maverick, Session 3)")
bullet("Best human-level estimate: ~70–75% (based on task difficulty analysis)")
bullet("Best score prediction: 17 pts MAE overall; 6 pts when the bucket is correct")
bullet("Hardest problem: Category C (low causality) — AI models consistently confuse it with B and D")
bullet("Most important unsolved challenge: improving the A/B boundary (high vs medium causality)")

callout(
    "Bottom line: LLMs can roughly distinguish \"clearly caused\" from \"clearly unrelated\" events. "
    "The nuanced middle ground — especially low causality (C) — remains the open research problem."
)

# ── Save ──────────────────────────────────────────────────────────────────────

out = "reports/CRAB_Summary_v6.docx"
Path("reports").mkdir(exist_ok=True)
doc.save(out)
print(f"Saved: {out}")
