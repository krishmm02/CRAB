"""
prep_data.py
------------
Prepares per-bin training and validation datasets for Stage 2 fine-tuning.

Steps:
  1. Load full pairwise_causality.jsonl (2,730 records)
  2. Exclude stratified_60_test.jsonl (held-out test set — never seen during training)
  3. Group by gold class (A/B/C/D)
  4. 80/20 stratified train/val split per class
  5. Save to finetune/data/

Full article text is preserved — no truncation at this stage.

Score ranges:
  A: 80-99  |  B: 50-79  |  C: 20-49  |  D: 0-19
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

FULL_DATASET = "pairwise_causality.jsonl"
EXCLUDE_PATH = "data/test_sets/stratified_60_test.jsonl"
OUTPUT_DIR   = "finetune/data"
SEED         = 42
VAL_SPLIT    = 0.20

BIN_RANGES = {
    "A": (80, 99),
    "B": (50, 79),
    "C": (20, 49),
    "D": (0,  19),
}


def normalize(score, bin_cls):
    lo, hi = BIN_RANGES[bin_cls]
    return (score - lo) / (hi - lo)


def build_input(ex):
    """Full text input — no truncation. Longformer handles the full length."""
    return (
        f"Event 1: {ex['event_a']} "
        f"Event 2: {ex['event_b']} "
        f"Article 1: {ex['article_a']} "
        f"Article 2: {ex['article_b']}"
    )


def main():
    random.seed(SEED)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Load exclusion set (test set — never train on this)
    exclude = set()
    with open(EXCLUDE_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            exclude.add((r["topic_id"], r["event_a"], r["event_b"]))
    print(f"Held-out test samples: {len(exclude)}")

    # Load full dataset
    with open(FULL_DATASET, encoding="utf-8") as f:
        full = [json.loads(l) for l in f if l.strip()]

    available = [
        r for r in full
        if (r["topic_id"], r["event_a"], r["event_b"]) not in exclude
    ]
    print(f"Available for training: {len(available)}  ({len(full) - len(available)} excluded)\n")

    by_class = defaultdict(list)
    for r in available:
        by_class[r["class"]].append(r)

    total_train = 0
    total_val   = 0

    for cls in ["A", "B", "C", "D"]:
        samples = by_class[cls]
        random.shuffle(samples)

        lo, hi  = BIN_RANGES[cls]
        n_val   = max(1, int(len(samples) * VAL_SPLIT))
        val     = samples[:n_val]
        train   = samples[n_val:]

        def to_record(ex):
            score = max(lo, min(hi, ex["score"]))   # clamp to bin (safety)
            return {
                "topic_id":   ex["topic_id"],
                "event_a":    ex["event_a"],
                "event_b":    ex["event_b"],
                "gold_score": score,
                "norm_score": normalize(score, cls),
                "input_text": build_input(ex),
            }

        train_records = [to_record(e) for e in train]
        val_records   = [to_record(e) for e in val]

        with open(f"{OUTPUT_DIR}/bin_{cls}_train.jsonl", "w", encoding="utf-8") as f:
            for r in train_records:
                f.write(json.dumps(r) + "\n")
        with open(f"{OUTPUT_DIR}/bin_{cls}_val.jsonl", "w", encoding="utf-8") as f:
            for r in val_records:
                f.write(json.dumps(r) + "\n")

        scores = [e["score"] for e in samples]
        total_train += len(train_records)
        total_val   += len(val_records)
        print(f"  Bin {cls} ({lo}-{hi}):  {len(train_records)} train / {len(val_records)} val  "
              f"score min={min(scores)} max={max(scores)} mean={sum(scores)/len(scores):.1f}")

    print(f"\nTotal: {total_train} train / {total_val} val")
    print(f"Saved to {OUTPUT_DIR}/")

    # Save metadata for train.py to read
    meta = {
        "bin_ranges": BIN_RANGES,
        "exclude_path": EXCLUDE_PATH,
        "seed": SEED,
    }
    with open(f"{OUTPUT_DIR}/meta.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
