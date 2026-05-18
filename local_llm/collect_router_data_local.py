"""
collect_router_data_local.py
-----------------------------
Same logic as moe/collect_router_data.py but runs against a LOCAL LLM
via Ollama instead of the NVIDIA NIM cloud API.

Why this exists:
  - The NIM API has rate limits (too many calls error)
  - 300 samples × 3 models = 900 API calls → guaranteed rate-limit
  - Ollama runs entirely on your machine, no limits, no cost

How it works:
  - Ollama exposes an OpenAI-compatible API at http://localhost:11434/v1
  - We swap the base_url and api_key — everything else is identical
  - Default model: llama3.2 (3B, fast) or llama3.1:8b (better quality)
  - For serious router training, use mistral or llama3.1:8b

Usage:
  python collect_router_data_local.py                    # 75 per class (300 total)
  python collect_router_data_local.py --n 25             # quick test (100 total)
  python collect_router_data_local.py --model llama3.1:8b
  python collect_router_data_local.py --model mistral

Output:
  ../data/results/router_local/router_local_<modelname>.jsonl

After running, merge with moe/router_train.py --extended to retrain the router.
"""

import argparse
import json
import re
import time
import random
import sys
import os
from pathlib import Path
from collections import defaultdict

# Set working directory to project root so all relative paths work
os.chdir(Path(__file__).parent.parent)

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed. Run: pip install openai")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────

OLLAMA_BASE_URL  = "http://localhost:11434/v1"
OLLAMA_API_KEY   = "ollama"          # Ollama ignores this but OpenAI client requires it
DEFAULT_MODEL    = "llama3.2"        # Change to llama3.1:8b for better quality
PROMPT_NAME      = "pairwise_class_v2"
FULL_DATASET     = "pairwise_causality.jsonl"
EXCLUDE_PATH     = "data/test_sets/stratified_60_test.jsonl"
OUTPUT_DIR       = "data/results/router_local"
TEMPERATURE      = 0.1
MAX_TOKENS       = 1024
N_PER_CLASS_DEFAULT = 75             # 75 × 4 = 300 samples


# ── Helpers ───────────────────────────────────────────────────────────────────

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


def run_prompt(client, model_id, prompt_text, system_prompt, retries=4):
    wait = 5
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt_text},
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
            )
            msg = response.choices[0].message
            if msg.content and msg.content.strip():
                return msg.content
            return ""
        except Exception as e:
            short = str(e).split("\n")[0][:100]
            print(f"  Attempt {attempt+1}/{retries} failed: {short}")
            if attempt < retries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 60)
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

def build_sample(n_per_class, seed=42):
    random.seed(seed)

    exclude = set()
    with open(EXCLUDE_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            exclude.add((r["topic_id"], r["event_a"], r["event_b"]))

    with open(FULL_DATASET, encoding="utf-8") as f:
        full = [json.loads(l) for l in f if l.strip()]

    available = [r for r in full if (r["topic_id"], r["event_a"], r["event_b"]) not in exclude]

    by_class = defaultdict(list)
    for r in available:
        by_class[r["class"]].append(r)

    sampled = []
    for cls in ["A", "B", "C", "D"]:
        pool = by_class[cls]
        random.shuffle(pool)
        take = min(n_per_class, len(pool))
        sampled.extend(pool[:take])
        print(f"  Class {cls}: {take}/{len(pool)} selected")

    random.shuffle(sampled)
    return sampled


# ── Check Ollama is running ───────────────────────────────────────────────────

def check_ollama(client, model_id):
    print(f"\nChecking Ollama connection (model: {model_id})...")
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Reply with the single letter A."}],
            max_tokens=10,
            temperature=0,
        )
        reply = resp.choices[0].message.content.strip()
        print(f"  Ollama responding: '{reply}' — OK")
        return True
    except Exception as e:
        print(f"\nERROR: Cannot connect to Ollama.")
        print(f"  {str(e)[:120]}")
        print("\nMake sure Ollama is running:")
        print("  1. Download from https://ollama.com")
        print(f"  2. Run: ollama pull {model_id}")
        print("  3. Ollama starts automatically — check with: ollama list")
        return False


# ── Main runner ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_PER_CLASS_DEFAULT,
                        help=f"Samples per class (default: {N_PER_CLASS_DEFAULT})")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help=f"Ollama model name (default: {DEFAULT_MODEL})")
    parser.add_argument("--skip-check", action="store_true",
                        help="Skip Ollama connection check")
    args = parser.parse_args()

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # Sanitize model name for filename
    safe_name = args.model.replace(":", "_").replace("/", "_")
    outpath = Path(OUTPUT_DIR) / f"router_local_{safe_name}.jsonl"

    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

    if not args.skip_check:
        if not check_ollama(client, args.model):
            sys.exit(1)

    print(f"\nBuilding sample ({args.n} per class)...")
    dataset = build_sample(args.n)
    print(f"Total: {len(dataset)} samples")

    prompts = load_prompts()
    selected = next(p for p in prompts if p["prompt_name"] == PROMPT_NAME)
    system_prompt     = selected["prompt_template"]["instructions"]
    question_template = selected["prompt_template"]["question"]

    done = already_done(str(outpath))
    print(f"Output: {outpath}")
    print(f"Already done: {len(done)}/{len(dataset)}")
    print()

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        gold_class = ex.get("class") or ex.get("gold_class")
        print(f"[{i+1:>3}/{len(dataset)}] topic={ex['topic_id']}  gold={ex['score']}({gold_class})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP (prompt build failed)")
            continue

        raw = run_prompt(client, args.model, prompt_text, system_prompt)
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
            "model_name":      args.model,
            "predicted_class": pred,
            "match":           match,
        })
        done.add(key)

    # Summary
    if outpath.exists():
        records = [json.loads(l) for l in open(str(outpath)) if l.strip()]
        total   = len(records)
        if total:
            correct = sum(1 for r in records if r["match"])
            by_cls  = defaultdict(list)
            for r in records:
                by_cls[r["gold_class"]].append(r["match"])
            print(f"\n{'='*55}")
            print(f"  Model: {args.model}")
            print(f"  Overall: {correct}/{total} = {correct/total*100:.1f}%")
            for cls in "ABCD":
                ms = by_cls[cls]
                if ms:
                    print(f"    {cls}: {sum(ms)}/{len(ms)} = {sum(ms)/len(ms)*100:.1f}%")
            print(f"\nOutput saved to: {outpath}")
            print("\nNext: run moe/router_train.py --extended to retrain with this data")


if __name__ == "__main__":
    main()
