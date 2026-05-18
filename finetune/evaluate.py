"""
evaluate.py
-----------
Evaluates two-stage pipeline results.

Metrics:
  Stage 1 — bin accuracy (overall + per class)
  Stage 2 — score MAE (fine-tuned vs. midpoint baseline)
  Combined — MAE split by bin-correct / bin-wrong
  Per-class breakdown

Usage:
  python evaluate.py
  python evaluate.py --results finetune/pipeline_results.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

BIN_RANGES = {"A": (80, 99), "B": (50, 79), "C": (20, 49), "D": (0, 19)}


def midpoint(bin_cls):
    lo, hi = BIN_RANGES[bin_cls]
    return round((lo + hi) / 2)


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate(results):
    N = len(results)
    if N == 0:
        print("No results.")
        return

    scored = [r for r in results if r.get("gold_score") is not None]

    # ── Stage 1: Bin accuracy ──────────────────────────────────────────────
    bin_correct = sum(1 for r in results if r.get("bin_correct"))
    print(f"\n{'='*60}")
    print("STAGE 1  —  BIN ACCURACY")
    print(f"{'='*60}")
    print(f"  Overall : {bin_correct}/{N} = {bin_correct/N*100:.1f}%\n")

    by_gold = defaultdict(lambda: {"n": 0, "ok": 0})
    for r in results:
        g = r["gold_class"]
        by_gold[g]["n"]  += 1
        by_gold[g]["ok"] += int(r.get("bin_correct", False))

    print(f"  {'Class':<8} {'Correct/N':>12}  {'Acc':>7}")
    print("  " + "-" * 32)
    for cls in ["A", "B", "C", "D"]:
        d = by_gold[cls]
        acc = d["ok"] / d["n"] * 100 if d["n"] else 0
        print(f"  {cls:<8} {d['ok']:>5}/{d['n']:<5}  {acc:>6.1f}%")

    # ── Stage 2: Score MAE ────────────────────────────────────────────────
    ft_errs      = [r["score_error"]                                         for r in scored]
    pred_mid_errs= [abs(midpoint(r["pred_bin"])  - r["gold_score"])          for r in scored]
    gold_mid_errs= [abs(midpoint(r["gold_class"])- r["gold_score"])          for r in scored]

    ft_mae       = sum(ft_errs)       / len(ft_errs)
    pred_mid_mae = sum(pred_mid_errs) / len(pred_mid_errs)
    gold_mid_mae = sum(gold_mid_errs) / len(gold_mid_errs)

    print(f"\n{'='*60}")
    print("STAGE 2  —  SCORE MAE (mean absolute error, integer points)")
    print(f"{'='*60}")
    print(f"  Fine-tuned scorer MAE         : {ft_mae:.2f} pts")
    print(f"  Midpoint baseline MAE         : {pred_mid_mae:.2f} pts  (using predicted bin)")
    print(f"  Oracle-bin midpoint MAE       : {gold_mid_mae:.2f} pts  (gold bin, midpoint score)")
    delta = pred_mid_mae - ft_mae
    print(f"  Improvement vs midpoint       : {delta:+.2f} pts  ({'better' if delta > 0 else 'worse'})")

    # ── Breakdown by bin correctness ───────────────────────────────────────
    ok_bin   = [r for r in scored if r.get("bin_correct")]
    bad_bin  = [r for r in scored if not r.get("bin_correct")]

    print(f"\n  When bin correct  ({len(ok_bin):>2} samples):  "
          f"MAE = {sum(r['score_error'] for r in ok_bin)/len(ok_bin):.2f}" if ok_bin else "  No correct-bin samples")
    print(f"  When bin wrong    ({len(bad_bin):>2} samples):  "
          f"MAE = {sum(r['score_error'] for r in bad_bin)/len(bad_bin):.2f}" if bad_bin else "  No wrong-bin samples")

    # ── Per-class breakdown ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("PER-CLASS BREAKDOWN")
    print(f"{'='*60}")
    print(f"  {'Class':<8} {'N':>4}  {'FT MAE':>8}  {'Mid MAE':>9}  {'Delta':>8}  {'Bin Acc':>8}")
    print("  " + "-" * 52)
    for cls in ["A", "B", "C", "D"]:
        sub = [r for r in scored if r["gold_class"] == cls]
        if not sub:
            continue
        ft_m   = sum(r["score_error"] for r in sub) / len(sub)
        mid_m  = sum(abs(midpoint(r["pred_bin"]) - r["gold_score"]) for r in sub) / len(sub)
        b_acc  = sum(1 for r in sub if r.get("bin_correct")) / len(sub) * 100
        print(f"  {cls:<8} {len(sub):>4}  {ft_m:>7.2f}  {mid_m:>8.2f}  {mid_m-ft_m:>+7.2f}  {b_acc:>7.1f}%")

    # ── Distribution check ─────────────────────────────────────────────────
    preds = [r["pred_score"] for r in scored]
    golds = [r["gold_score"] for r in scored]
    print(f"\n  Score distribution:")
    print(f"    Predicted  min={min(preds):>3}  max={max(preds):>3}  mean={sum(preds)/len(preds):>5.1f}")
    print(f"    Gold       min={min(golds):>3}  max={max(golds):>3}  mean={sum(golds)/len(golds):>5.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="finetune/pipeline_results.jsonl")
    args = parser.parse_args()

    if not Path(args.results).exists():
        print(f"Not found: {args.results}\nRun predict.py first.")
        return

    results = load(args.results)
    print(f"Loaded {len(results)} results from {args.results}")
    evaluate(results)


if __name__ == "__main__":
    main()
