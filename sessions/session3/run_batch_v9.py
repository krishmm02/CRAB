"""
run_batch_v9.py — Multi-model sweep with pairwise_class_v2 on stratified_60_test.jsonl

Models tested:
  [0] meta/llama-3.3-70b-instruct          — our established baseline
  [1] openai/gpt-oss-20b                   — GPT-OSS small (fast)
  [2] openai/gpt-oss-120b                  — GPT-OSS large
  [3] nvidia/llama-3.3-nemotron-super-49b-v1.5  — NVIDIA reasoning-tuned
  [4] nvidia/llama-3.1-nemotron-ultra-253b-v1   — NVIDIA ultra (253B)
  [5] qwen/qwen3-next-80b-a3b-thinking     — Qwen3 with reasoning/thinking
  [6] meta/llama-4-maverick-17b-128e-instruct   — LLaMA 4

Usage:
  # Run ALL models in sequence:
  python run_batch_v9.py

  # Run only specific model indices (space-separated):
  python run_batch_v9.py --models 1 2 5

  # Run single model:
  python run_batch_v9.py --models 3

  # Print summary of all completed results only:
  python run_batch_v9.py --summary
"""

import os
import argparse
import json
import re
import time
from pathlib import Path
from collections import defaultdict
from openai import OpenAI

# ---------------------------------------------------------
# Global settings
# ---------------------------------------------------------

API_KEY      = os.environ.get("NVIDIA_API_KEY", "")
BASE_URL     = "https://integrate.api.nvidia.com/v1"
PROMPT_NAME  = "pairwise_class_v2"
DATASET_PATH = "data/test_sets/stratified_60_test.jsonl"
MAX_TOKENS   = 2048
TEMPERATURE  = 0.1

# ---------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------

MODELS = [
    {
        "idx":    0,
        "id":     "meta/llama-3.3-70b-instruct",
        "label":  "LLaMA-3.3-70B (baseline)",
        "output": "data/results/session3/v9_0_llama70b.jsonl",
        "max_tokens": 1024,
    },
    {
        "idx":    1,
        "id":     "openai/gpt-oss-20b",
        "label":  "GPT-OSS-20B",
        "output": "data/results/session3/v9_1_gptoss20b.jsonl",
        "max_tokens": 1024,
    },
    {
        "idx":    2,
        "id":     "openai/gpt-oss-120b",
        "label":  "GPT-OSS-120B",
        "output": "data/results/session3/v9_2_gptoss120b.jsonl",
        "max_tokens": 1024,
    },
    {
        "idx":    3,
        "id":     "nvidia/llama-3.3-nemotron-super-49b-v1.5",
        "label":  "Nemotron-Super-49B",
        "output": "data/results/session3/v9_3_nemotron49b.jsonl",
        "max_tokens": 2048,
    },
    {
        "idx":    4,
        "id":     "nvidia/llama-3.1-nemotron-ultra-253b-v1",
        "label":  "Nemotron-Ultra-253B",
        "output": "data/results/session3/v9_4_nemotron253b.jsonl",
        "max_tokens": 2048,
    },
    {
        "idx":    5,
        "id":     "qwen/qwen3-next-80b-a3b-thinking",
        "label":  "Qwen3-80B-Thinking",
        "output": "data/results/session3/v9_5_qwen3thinking.jsonl",
        "max_tokens": 4096,   # thinking models need more tokens
    },
    {
        "idx":    6,
        "id":     "meta/llama-4-maverick-17b-128e-instruct",
        "label":  "LLaMA-4-Maverick-17B",
        "output": "data/results/session3/v9_6_llama4maverick.jsonl",
        "max_tokens": 1024,
    },
]

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def load_prompts(path="prompts.json"):
    with open(path) as f:
        return json.load(f)


def build_prompt(template_question, ex):
    try:
        return template_question.format(
            ex["article_a"],
            ex["article_b"],
            ex["event_a"],
            ex["event_b"]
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
                    {"role": "user",   "content": prompt_text}
                ],
                max_tokens=max_tokens,
                temperature=TEMPERATURE
            )
            msg = response.choices[0].message

            # Standard content
            if msg.content and msg.content.strip():
                return msg.content

            # Reasoning-model fallback (DeepSeek R1 style)
            extra = getattr(msg, "model_extra", {}) or {}
            reasoning = extra.get("reasoning_content") or extra.get("reasoning")
            if reasoning:
                return reasoning

            return ""

        except Exception as e:
            err_str = str(e)
            short_err = err_str.split("\n")[0][:120]
            print(f"  Attempt {attempt + 1}/{retries} failed: {short_err}")
            if attempt < retries - 1:
                print(f"  Waiting {wait}s before retry...")
                time.sleep(wait)
                wait = min(wait * 2, 180)
    return None


def extract_class(text):
    """Extract A/B/C/D from model output.

    Priority:
      1. <Answer>X</Answer> tag (explicit)
      2. Last standalone A/B/C/D letter in the final 500 chars
         (handles thinking models where answer comes after <think> block)
    """
    if not text:
        return None
    tag_match = re.search(r"<Answer>\s*([A-D])\s*</Answer>", text, re.I)
    if tag_match:
        return tag_match.group(1).upper()
    last_500 = text[-500:]
    matches = re.findall(r"\b([A-D])\b", last_500)
    if matches:
        return matches[-1].upper()
    return None


def write_result(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def already_done(output_path):
    """Return set of (topic_id, event_a, event_b) already in file."""
    done = set()
    p = Path(output_path)
    if not p.exists():
        return done
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
                done.add((rec["topic_id"], rec["event_a"], rec["event_b"]))
            except Exception:
                pass
    return done


def load_results(output_path):
    """Load all records from a completed output file."""
    results = []
    p = Path(output_path)
    if not p.exists():
        return results
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    results.append(json.loads(line))
                except Exception:
                    pass
    return results


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def compute_metrics(results, model_cfg):
    total = len(results)
    if total == 0:
        print("  No results yet.")
        return None

    correct = sum(1 for r in results if r["match"])
    overall = correct / total * 100

    class_counts  = defaultdict(int)
    class_correct = defaultdict(int)

    for r in results:
        g = r["gold_class"]
        class_counts[g] += 1
        if r["match"]:
            class_correct[g] += 1

    print(f"\n{'='*60}")
    print(f"RESULTS: {model_cfg['label']}")
    print(f"{'='*60}")
    print(f"  Model  : {model_cfg['id']}")
    print(f"  Prompt : {PROMPT_NAME}")
    print(f"  Samples: {total}")
    print(f"  Correct: {correct}  ({overall:.1f}%)")
    print()
    print(f"  {'Class':<8} {'Gold N':<9} {'Correct':<10} {'Acc':>6}")
    print("  " + "-" * 38)
    per_class = {}
    for cls in ["A", "B", "C", "D"]:
        n  = class_counts[cls]
        c  = class_correct[cls]
        acc = c / n * 100 if n else 0.0
        acc_s = f"{acc:.1f}%" if n else "---"
        per_class[cls] = acc
        print(f"  {cls:<8} {n:<9} {c:<10} {acc_s:>6}")

    # Confusion matrix
    print()
    print("  Confusion matrix (rows = gold, cols = predicted):")
    conf = defaultdict(int)
    for r in results:
        conf[(r["gold_class"], str(r["predicted_class"]))] += 1
    print("           pred A   pred B   pred C   pred D   None")
    for g in ["A", "B", "C", "D"]:
        row = f"  gold {g}:  "
        for p in ["A", "B", "C", "D", "None"]:
            row += f"  {conf[(g,p)]:5d}  "
        print(row)

    return {"overall": overall, "per_class": per_class, "n": total}


# ---------------------------------------------------------
# Summary table across all models
# ---------------------------------------------------------

def print_summary_table(all_stats):
    print("\n" + "=" * 80)
    print("CROSS-MODEL COMPARISON SUMMARY")
    print(f"Prompt: {PROMPT_NAME}  |  Dataset: {DATASET_PATH}")
    print("=" * 80)
    header = f"{'Model':<40} {'N':>4}  {'Overall':>8}  {'A':>7}  {'B':>7}  {'C':>7}  {'D':>7}"
    print(header)
    print("-" * 80)
    for label, stats in all_stats:
        if stats is None:
            print(f"{label:<40}  (no results)")
            continue
        pc = stats["per_class"]
        row = (
            f"{label:<40} {stats['n']:>4}  "
            f"{stats['overall']:>7.1f}%  "
            f"{pc.get('A', 0):>6.1f}%  "
            f"{pc.get('B', 0):>6.1f}%  "
            f"{pc.get('C', 0):>6.1f}%  "
            f"{pc.get('D', 0):>6.1f}%"
        )
        print(row)
    print("=" * 80)


# ---------------------------------------------------------
# Runner
# ---------------------------------------------------------

def run_model(model_cfg, dataset, prompts):
    selected_prompt = next(
        (p for p in prompts if p["prompt_name"] == PROMPT_NAME), None
    )
    if not selected_prompt:
        raise ValueError(f"Prompt '{PROMPT_NAME}' not found in prompts.json")

    system_prompt     = selected_prompt["prompt_template"]["instructions"]
    question_template = selected_prompt["prompt_template"]["question"]

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    output_path = model_cfg["output"]
    max_tokens  = model_cfg.get("max_tokens", MAX_TOKENS)

    done = already_done(output_path)
    print(f"\n>>> Running: {model_cfg['label']}")
    print(f"    Model  : {model_cfg['id']}")
    print(f"    Output : {output_path}")
    print(f"    Already done: {len(done)}/{len(dataset)}")

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        gold_class = ex.get("gold_class") or ex.get("class")
        print(f"  [{i+1:>2}/{len(dataset)}] topic={ex['topic_id']}  gold={ex['score']}({gold_class})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP (bad prompt)")
            continue

        raw_output = run_prompt(client, model_cfg["id"], max_tokens, prompt_text, system_prompt)
        pred_class = extract_class(raw_output)
        match = (pred_class == gold_class)
        print(f"pred={pred_class}  {'OK' if match else 'FAIL'}")

        record = {
            "topic_id":        ex["topic_id"],
            "event_a":         ex["event_a"],
            "event_b":         ex["event_b"],
            "gold_score":      ex["score"],
            "gold_class":      gold_class,
            "predicted_class": pred_class,
            "match":           match,
            "raw_output":      raw_output,
        }
        write_result(output_path, record)
        done.add(key)

    results = load_results(output_path)
    stats = compute_metrics(results, model_cfg)
    return stats


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-model CRAB eval with pairwise_class_v2")
    parser.add_argument(
        "--models", nargs="+", type=int,
        help="Model indices to run (0-6). Omit to run all."
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="Only print summary table for completed results, no new inference."
    )
    args = parser.parse_args()

    Path("data").mkdir(exist_ok=True)
    prompts = load_prompts()

    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    print(f"Dataset: {DATASET_PATH}  ({len(dataset)} samples)")

    selected = args.models if args.models else list(range(len(MODELS)))
    model_cfgs = [m for m in MODELS if m["idx"] in selected]

    all_stats = []

    for model_cfg in model_cfgs:
        if args.summary:
            results = load_results(model_cfg["output"])
            if results:
                stats = compute_metrics(results, model_cfg)
            else:
                stats = None
                print(f"\n  {model_cfg['label']}: no results at {model_cfg['output']}")
        else:
            stats = run_model(model_cfg, dataset, prompts)

        all_stats.append((model_cfg["label"], stats))

    print_summary_table(all_stats)


if __name__ == "__main__":
    main()
