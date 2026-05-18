"""
collect_router_data.py
----------------------
Runs the 3 key expert models on a larger stratified sample to build
meaningful router training data.

Why this is needed:
  - 60 samples → router can't learn (45/60 are LLaMA-4 by default)
  - We need ~300-500 labeled samples to train a real routing classifier
  - This script runs only the 3 models that matter:
      LLaMA-4-Maverick  (best overall, D+B expert)
      Nemotron-Ultra-253B (A expert)
      LLaMA-70B          (C expert)
  - 3 models × 300 samples = 900 API calls (vs 7×300=2100 for all models)

Sample strategy:
  - Draw from pairwise_causality.jsonl (full 2730 records)
  - Stratified: N_PER_CLASS samples per class × 20 topics
  - Exclude the original stratified_60_test.jsonl (test set contamination)
  - Target: 300 samples total (75 per class)

Usage:
  python collect_router_data.py               # run all 3 models
  python collect_router_data.py --model 6     # run only LLaMA-4
  python collect_router_data.py --model 4     # run only Nemotron-253B
  python collect_router_data.py --model 0     # run only LLaMA-70B
  python collect_router_data.py --n 150       # smaller run (50 per class)
"""

import argparse
import json
import re
import time
import random
from pathlib import Path
from collections import defaultdict
from openai import OpenAI
import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

# ── Config ────────────────────────────────────────────────────────────────────

API_KEY      = os.environ.get("NVIDIA_API_KEY", "")
BASE_URL     = "https://integrate.api.nvidia.com/v1"
PROMPT_NAME  = "pairwise_class_v2"
FULL_DATASET = "pairwise_causality.jsonl"
EXCLUDE_PATH = "data/test_sets/stratified_60_test.jsonl"
OUTPUT_DIR   = "data/results/router"
TEMPERATURE  = 0.1

EXPERT_MODELS = {
    0: {"id": "meta/llama-3.3-70b-instruct",             "label": "LLaMA-70B",      "max_tokens": 1024, "outfile": "router_llama70b.jsonl"},
    4: {"id": "nvidia/llama-3.1-nemotron-ultra-253b-v1", "label": "Nemotron-253B",   "max_tokens": 2048, "outfile": "router_nemotron253b.jsonl"},
    6: {"id": "meta/llama-4-maverick-17b-128e-instruct", "label": "LLaMA-4-Maverick","max_tokens": 1024, "outfile": "router_llama4.jsonl"},
}

N_PER_CLASS_DEFAULT = 75   # 75 × 4 classes = 300 total


# ── Helpers (same as run_batch_v9) ────────────────────────────────────────────

def load_prompts(path="prompts.json"):
    with open(path) as f:
        return json.load(f)


def build_prompt(template_question, ex):
    try:
        return template_question.format(
            ex["article_a"], ex["article_b"],
            ex["event_a"],   ex["event_b"]
        )
    except (IndexError, KeyError):
        return None


def run_prompt(client, model_id, max_tokens, prompt_text, system_prompt, retries=6):
    wait = 10
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt_text},
                ],
                max_tokens=max_tokens,
                temperature=TEMPERATURE,
            )
            msg = response.choices[0].message
            if msg.content and msg.content.strip():
                return msg.content
            extra = getattr(msg, "model_extra", {}) or {}
            return extra.get("reasoning_content") or extra.get("reasoning") or ""
        except Exception as e:
            short = str(e).split("\n")[0][:120]
            print(f"  Attempt {attempt+1}/{retries} failed: {short}")
            if attempt < retries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 180)
    return None


def extract_class(text):
    if not text:
        return None
    tag = re.search(r"<Answer>\s*([A-D])\s*</Answer>", text, re.I)
    if tag:
        return tag.group(1).upper()
    last = text[-500:]
    matches = re.findall(r"\b([A-D])\b", last)
    return matches[-1].upper() if matches else None


def already_done(path):
    done = set()
    p = Path(path)
    if not p.exists():
        return done
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((r["topic_id"], r["event_a"], r["event_b"]))
            except Exception:
                pass
    return done


def write_result(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ── Sample builder ────────────────────────────────────────────────────────────

def build_router_training_sample(n_per_class, seed=42):
    """
    Draw n_per_class samples per class (A/B/C/D) from the full dataset,
    excluding the existing test set to avoid contamination.
    """
    random.seed(seed)

    # Load exclusion set
    exclude = set()
    with open(EXCLUDE_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            exclude.add((r["topic_id"], r["event_a"], r["event_b"]))

    # Load full dataset
    with open(FULL_DATASET, encoding="utf-8") as f:
        full = [json.loads(l) for l in f if l.strip()]

    # Filter out excluded
    available = [
        r for r in full
        if (r["topic_id"], r["event_a"], r["event_b"]) not in exclude
    ]

    # Stratified sample: n_per_class per class
    by_class = defaultdict(list)
    for r in available:
        by_class[r["class"]].append(r)

    sampled = []
    for cls in ["A", "B", "C", "D"]:
        pool = by_class[cls]
        random.shuffle(pool)
        take = min(n_per_class, len(pool))
        sampled.extend(pool[:take])
        print(f"  Class {cls}: {take}/{len(pool)} available selected")

    random.shuffle(sampled)
    return sampled


# ── Runner ────────────────────────────────────────────────────────────────────

def run_model(model_idx, dataset, prompts):
    cfg = EXPERT_MODELS[model_idx]
    outpath = Path(OUTPUT_DIR) / cfg["outfile"]

    selected_prompt = next(p for p in prompts if p["prompt_name"] == PROMPT_NAME)
    system_prompt     = selected_prompt["prompt_template"]["instructions"]
    question_template = selected_prompt["prompt_template"]["question"]

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
    done   = already_done(str(outpath))

    print(f"\n>>> {cfg['label']}  ({cfg['id']})")
    print(f"    Output: {outpath}")
    print(f"    Already done: {len(done)}/{len(dataset)}")

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        gold_class = ex.get("class") or ex.get("gold_class")
        print(f"  [{i+1:>3}/{len(dataset)}] topic={ex['topic_id']}  gold={ex['score']}({gold_class})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP")
            continue

        raw = run_prompt(client, cfg["id"], cfg["max_tokens"], prompt_text, system_prompt)
        pred = extract_class(raw)
        match = (pred == gold_class)
        print(f"pred={pred}  {'OK' if match else 'FAIL'}")

        write_result(str(outpath), {
            "topic_id":        ex["topic_id"],
            "article_a":       ex["article_a"],
            "article_b":       ex["article_b"],
            "event_a":         ex["event_a"],
            "event_b":         ex["event_b"],
            "gold_score":      ex["score"],
            "gold_class":      gold_class,
            "model_idx":       model_idx,
            "predicted_class": pred,
            "match":           match,
        })
        done.add(key)

    # Print per-model accuracy
    records = [json.loads(l) for l in open(str(outpath)) if l.strip()]
    total   = len(records)
    correct = sum(1 for r in records if r["match"])
    by_cls  = defaultdict(list)
    for r in records:
        by_cls[r["gold_class"]].append(r["match"])
    print(f"\n  {cfg['label']}: {correct}/{total} = {correct/total*100:.1f}%")
    for cls in "ABCD":
        ms = by_cls[cls]
        if ms:
            print(f"    {cls}: {sum(ms)}/{len(ms)} = {sum(ms)/len(ms)*100:.1f}%")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=int, choices=[0, 4, 6],
                        help="Run only this model index (0=LLaMA-70B, 4=Nemotron-253B, 6=LLaMA-4)")
    parser.add_argument("--n", type=int, default=N_PER_CLASS_DEFAULT,
                        help=f"Samples per class (default: {N_PER_CLASS_DEFAULT})")
    args = parser.parse_args()

    Path(OUTPUT_DIR).mkdir(exist_ok=True)

    print(f"Building router training sample ({args.n} per class)...")
    dataset = build_router_training_sample(args.n)
    print(f"Total samples to run: {len(dataset)}")

    prompts = load_prompts()

    models_to_run = [args.model] if args.model is not None else list(EXPERT_MODELS.keys())
    for idx in models_to_run:
        run_model(idx, dataset, prompts)

    print("\n\nAll done. Run router_train.py --extended to train on the larger dataset.")


if __name__ == "__main__":
    main()
