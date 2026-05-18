"""
bin_then_score.py — Two-stage causality scoring pipeline
---------------------------------------------------------
Stage 1 (Binning):  LLaMA-4-Maverick classifies each event pair into A/B/C/D
                    using pairwise_class_v2 (best prompt from sessions 1-3).

Stage 2 (Scoring):  Per-bin specialist predicts exact integer score in bin range.
  Bin A (80-99) → Nemotron-Ultra-253B  [best class-A accuracy: 53.3%]
  Bin B (50-79) → LLaMA-4-Maverick     [best class-B accuracy: 53.3%]
  Bin C (20-49) → LLaMA-3.3-70B        [best class-C accuracy: 66.7%]
  Bin D (0-19)  → LLaMA-4-Maverick     [best class-D accuracy: 93.3%]

Evaluation:
  - Stage 1 accuracy vs gold_class (A/B/C/D)
  - Stage 2 MAE vs gold_score (0-100 integer)
  - MAE split: when Stage 1 was correct vs wrong

Usage:
  python sessions/session4/bin_then_score.py            # full 60 samples
  python sessions/session4/bin_then_score.py --limit 5  # quick smoke test
  python sessions/session4/bin_then_score.py --summary  # print summary of saved results
"""

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from openai import OpenAI

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))

# ── Config ─────────────────────────────────────────────────────────────────────

API_KEY  = os.environ.get("NVIDIA_API_KEY", "")
BASE_URL = "https://integrate.api.nvidia.com/v1"

TEST_PATH   = "data/test_sets/stratified_60_test.jsonl"
OUTPUT_PATH = "data/results/session4/bin_then_score.jsonl"

BIN_RANGES = {"A": (80, 99), "B": (50, 79), "C": (20, 49), "D": (0, 19)}
CLASSES    = ["A", "B", "C", "D"]

# Stage 1: best overall single-model classifier (session 3: 51.7% overall, 93.3% on D)
BINNER_MODEL = "meta/llama-4-maverick-17b-128e-instruct"

# Stage 2: per-bin specialist chosen by per-class accuracy from session 3
SCORER_MODELS = {
    "A": "nvidia/llama-3.1-nemotron-ultra-253b-v1",    # 53.3% class-A accuracy
    "B": "meta/llama-4-maverick-17b-128e-instruct",    # 53.3% class-B accuracy
    "C": "meta/llama-3.3-70b-instruct",                # 66.7% class-C accuracy
    "D": "meta/llama-4-maverick-17b-128e-instruct",    # 93.3% class-D accuracy
}

TEMPERATURE = 0.1

BIN_LABELS = {
    "A": "A (HIGH causality — Event 1 is the primary driver of Event 2)",
    "B": "B (MEDIUM causality — Event 1 is a contributing cause among others)",
    "C": "C (LOW causality — events share context but no direct causal mechanism)",
    "D": "D (NO causality — events are unrelated or only thematically linked)",
}

# ── Prompts ────────────────────────────────────────────────────────────────────

def load_class_prompt():
    with open("prompts.json") as f:
        raw = json.load(f)
    for p in raw:
        if p["prompt_name"] == "pairwise_class_v2":
            return p["prompt_template"]
    raise ValueError("pairwise_class_v2 not found in prompts.json")


def build_bin_messages(sample, prompt):
    return [
        {"role": "system", "content": prompt["instructions"]},
        {"role": "user",   "content": prompt["question"].format(
            sample["article_a"], sample["article_b"],
            sample["event_a"],   sample["event_b"],
        )},
    ]


_SCORE_SYS = (
    "You are a causality scoring expert.\n"
    "The causal relationship between two events has already been classified as {label}.\n\n"
    "Scores within this category range from {lo} to {hi}:\n"
    "  {lo} = weakest possible {cls} causality\n"
    "  {hi} = strongest possible {cls} causality\n\n"
    "Your task: read the events and articles below, then assign a precise integer score "
    "between {lo} and {hi} reflecting exactly how strong the causal link is within this category."
)

_SCORE_USR = (
    "Article 1:\n{art_a}\n\n"
    "Article 2:\n{art_b}\n\n"
    "Event 1: {ev_a}\n"
    "Event 2: {ev_b}\n\n"
    "Causal class: {label}\n\n"
    "Step-by-step scoring:\n"
    "1. Causal mechanism: Describe the specific pathway from Event 1 to Event 2.\n"
    "2. Strength factors: What makes this link stronger or weaker within {cls}?\n"
    "3. Score: Choose an integer from {lo} to {hi}.\n\n"
    "Provide your score inside tags: <Score>NUMBER</Score>"
)


def build_score_messages(sample, bin_cls):
    lo, hi = BIN_RANGES[bin_cls]
    label  = BIN_LABELS[bin_cls]
    return [
        {"role": "system", "content": _SCORE_SYS.format(
            label=label, cls=bin_cls, lo=lo, hi=hi)},
        {"role": "user",   "content": _SCORE_USR.format(
            art_a=sample["article_a"], art_b=sample["article_b"],
            ev_a=sample["event_a"],    ev_b=sample["event_b"],
            label=label, cls=bin_cls, lo=lo, hi=hi)},
    ]


# ── API helpers ────────────────────────────────────────────────────────────────

def call_api(client, model, messages, max_tokens=1024, retries=3):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=TEMPERATURE,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < retries - 1:
                wait = 15 * (attempt + 1)
                print(f"    API error: {e} — retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise


def parse_bin(text):
    m = re.search(r"<Answer>\s*([ABCD])\s*</Answer>", text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([ABCD])\b", text[-200:].upper())
    return m.group(1) if m else None


def parse_score(text, lo, hi):
    m = re.search(r"<Score>\s*(\d+)\s*</Score>", text, re.IGNORECASE)
    if m:
        return max(lo, min(hi, int(m.group(1))))
    nums = re.findall(r"\b(\d+)\b", text)
    for n in nums:
        n = int(n)
        if lo <= n <= hi:
            return n
    return (lo + hi) // 2   # midpoint fallback


# ── Summary printer ────────────────────────────────────────────────────────────

def print_summary(results):
    n = len(results)
    if n == 0:
        print("No results.")
        return

    bin_acc   = sum(r["bin_correct"] for r in results) / n * 100
    total_mae = sum(r["score_mae"]   for r in results) / n

    correct = [r for r in results if r["bin_correct"]]
    wrong   = [r for r in results if not r["bin_correct"]]
    mae_c   = sum(r["score_mae"] for r in correct) / len(correct) if correct else float("nan")
    mae_w   = sum(r["score_mae"] for r in wrong)   / len(wrong)   if wrong   else float("nan")

    print(f"\n{'='*62}")
    print(f"  TWO-STAGE RESULTS  (n={n})")
    print(f"{'='*62}")
    print(f"  Stage 1 bin accuracy : {bin_acc:.1f}%")
    print(f"  Stage 2 score MAE    : {total_mae:.1f} pts  (0-100 scale)")
    print(f"    Correct bin ({len(correct):>2} samples): MAE = {mae_c:.1f}")
    print(f"    Wrong bin   ({len(wrong):>2} samples): MAE = {mae_w:.1f}")

    # Per gold-class breakdown
    print(f"\n  Per gold-class breakdown:")
    print(f"  {'Class':>6}  {'N':>3}  {'Bin Acc':>8}  {'Score MAE':>10}  Scorer")
    print("  " + "-"*65)
    for cls in CLASSES:
        cls_r = [r for r in results if r["gold_class"] == cls]
        if not cls_r:
            continue
        c_acc   = sum(r["bin_correct"] for r in cls_r) / len(cls_r) * 100
        c_mae   = sum(r["score_mae"]   for r in cls_r) / len(cls_r)
        scorer  = SCORER_MODELS[cls].split("/")[-1]
        lo, hi  = BIN_RANGES[cls]
        print(f"  {cls:>6}  {len(cls_r):>3}  {c_acc:>7.1f}%  {c_mae:>9.1f}  {scorer}")

    # Confusion matrix for stage 1
    print(f"\n  Stage 1 confusion matrix (rows=gold, cols=predicted):")
    print(f"  {'':>6}", end="")
    for c in CLASSES:
        print(f"  {c:>5}", end="")
    print()
    for true_cls in CLASSES:
        print(f"  {true_cls:>6}", end="")
        for pred_cls in CLASSES:
            count = sum(
                1 for r in results
                if r["gold_class"] == true_cls and r["pred_bin"] == pred_cls
            )
            print(f"  {count:>5}", end="")
        print()

    print(f"\n  Output: {OUTPUT_PATH}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit",   type=int, default=None,
                        help="Process only first N samples (for testing)")
    parser.add_argument("--summary", action="store_true",
                        help="Print summary of already-saved results and exit")
    args = parser.parse_args()

    # --summary mode: load saved results and print
    if args.summary:
        output = Path(OUTPUT_PATH)
        if not output.exists():
            print(f"No results file at {OUTPUT_PATH}")
            return
        with open(output) as f:
            results = [json.loads(l) for l in f if l.strip()]
        print_summary(results)
        return

    client      = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    bin_prompt  = load_class_prompt()

    with open(TEST_PATH) as f:
        samples = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        samples = samples[:args.limit]

    # Resume from where we left off
    output = Path(OUTPUT_PATH)
    output.parent.mkdir(parents=True, exist_ok=True)
    done_keys = set()
    existing  = []
    if output.exists():
        with open(output) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done_keys.add((r["topic_id"], r["event_a"], r["event_b"]))
                    existing.append(r)
    remaining = [s for s in samples
                 if (s["topic_id"], s["event_a"], s["event_b"]) not in done_keys]

    print(f"Two-stage pipeline on {len(samples)} samples")
    print(f"  Already done : {len(existing)}")
    print(f"  Remaining    : {len(remaining)}")
    print(f"  Stage 1      : {BINNER_MODEL}")
    print(f"  Stage 2      : per-bin specialists (A=Nemotron-253B, B=LLaMA-4, C=LLaMA-70B, D=LLaMA-4)")
    print()

    results = list(existing)
    total   = len(existing) + len(remaining)

    for s in remaining:
        idx = len(results) + 1
        gold_class = s["class"]
        gold_score = s["score"]

        print(f"[{idx:>2}/{total}] gold={gold_class}/{gold_score:>2}", end="  ", flush=True)

        # Stage 1: bin classification
        bin_msgs = build_bin_messages(s, bin_prompt)
        bin_raw  = call_api(client, BINNER_MODEL, bin_msgs, max_tokens=1024)
        pred_bin = parse_bin(bin_raw)
        if pred_bin is None:
            pred_bin = "C"
            print("[bin-parse-fail]", end=" ", flush=True)

        bin_correct = (pred_bin == gold_class)
        print(f"bin={pred_bin}({'ok' if bin_correct else 'X'})", end="  ", flush=True)

        # Stage 2: score within predicted bin
        lo, hi       = BIN_RANGES[pred_bin]
        score_model  = SCORER_MODELS[pred_bin]
        score_msgs   = build_score_messages(s, pred_bin)
        score_raw    = call_api(client, score_model, score_msgs, max_tokens=512)
        pred_score   = parse_score(score_raw, lo, hi)
        score_mae    = abs(pred_score - gold_score)

        print(f"score={pred_score} (MAE={score_mae})")

        record = {
            "topic_id":     s["topic_id"],
            "event_a":      s["event_a"],
            "event_b":      s["event_b"],
            "gold_class":   gold_class,
            "gold_score":   gold_score,
            "pred_bin":     pred_bin,
            "bin_correct":  bin_correct,
            "scorer_model": score_model,
            "pred_score":   pred_score,
            "score_mae":    score_mae,
            "bin_raw":      bin_raw,
            "score_raw":    score_raw,
        }
        results.append(record)
        with open(output, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    print_summary(results)


if __name__ == "__main__":
    main()
