import os
import json
import re
import time
from pathlib import Path
from collections import defaultdict
from openai import OpenAI

# ---------------------------------------------------------
# Config — edit these to run different experiments
# ---------------------------------------------------------

API_KEY = os.environ.get("NVIDIA_API_KEY", "")

# Experiment A: 405B + best prompt on stratified set
# MODEL_NAME  = "meta/llama-3.1-405b-instruct"
# PROMPT_NAME = "pairwise_class_v2"
# DATASET_PATH = "data/test_sets/stratified_60_test.jsonl"
# OUTPUT_PATH  = "data/results/session2/batch_v8a_405b_v2_strat.jsonl"

# Experiment B: 70B + new few-shot prompt on stratified set
MODEL_NAME   = "meta/llama-3.3-70b-instruct"
PROMPT_NAME  = "pairwise_class_v6"
DATASET_PATH = "data/test_sets/stratified_60_test.jsonl"
OUTPUT_PATH  = "data/results/session2/batch_v8b_70b_v6_strat.jsonl"

# Experiment C: 70B + best old prompt on stratified set (baseline comparison)
# MODEL_NAME   = "meta/llama-3.3-70b-instruct"
# PROMPT_NAME  = "pairwise_class_v2"
# DATASET_PATH = "data/test_sets/stratified_60_test.jsonl"
# OUTPUT_PATH  = "data/results/session2/batch_v8c_70b_v2_strat.jsonl"

N_SAMPLES    = None   # None = use all in file
MAX_TOKENS   = 2048
TEMPERATURE  = 0.1    # slightly lower = more deterministic

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=API_KEY
)

# ---------------------------------------------------------
# Helpers (identical to v7)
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


def run_prompt(prompt_text, system_prompt, retries=6):
    wait = 10
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt_text}
                ],
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE
            )
            msg = response.choices[0].message
            if msg.content:
                return msg.content
            extra = getattr(msg, "model_extra", {}) or {}
            return extra.get("reasoning_content") or extra.get("reasoning") or ""
        except Exception as e:
            err_str = str(e)
            short_err = err_str.split("\\n")[0][:120]
            print(f"  Attempt {attempt + 1}/{retries} failed: {short_err}")
            if attempt < retries - 1:
                print(f"  Waiting {wait}s before retry...")
                time.sleep(wait)
                wait = min(wait * 2, 180)
    return None


def extract_class(text):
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


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def compute_metrics(results):
    total = len(results)
    if total == 0:
        return

    correct = sum(1 for r in results if r["match"])

    class_counts  = defaultdict(int)
    class_correct = defaultdict(int)

    for r in results:
        g = r["gold_class"]
        class_counts[g] += 1
        if r["match"]:
            class_correct[g] += 1

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Model         : {MODEL_NAME}")
    print(f"  Prompt        : {PROMPT_NAME}")
    print(f"  Dataset       : {DATASET_PATH}")
    print(f"  Samples       : {total}")
    print(f"  Correct       : {correct}  ({correct/total*100:.1f}%)")
    print()

    print(f"  {'Class':<8} {'Gold N':<9} {'Correct':<10} {'Acc':>6}")
    print("  " + "-" * 38)
    for cls in ["A", "B", "C", "D"]:
        n  = class_counts[cls]
        c  = class_correct[cls]
        acc_s = f"{c/n*100:.1f}%" if n else "---"
        print(f"  {cls:<8} {n:<9} {c:<10} {acc_s:>6}")

    # Confusion matrix
    print()
    print("  Confusion matrix  (rows = gold class, cols = predicted class):")
    conf = defaultdict(int)
    for r in results:
        conf[(r["gold_class"], str(r["predicted_class"]))] += 1
    print("           pred A   pred B   pred C   pred D   None")
    for g in ["A", "B", "C", "D"]:
        row = f"  gold {g}:  "
        for p in ["A", "B", "C", "D", "None"]:
            row += f"  {conf[(g,p)]:5d}  "
        print(row)

    # Predicted class distribution
    pred_dist = defaultdict(int)
    for r in results:
        pred_dist[str(r["predicted_class"])] += 1
    print()
    print("  Predicted class distribution:")
    for k in ["A", "B", "C", "D", "None"]:
        v = pred_dist.get(k, 0)
        if v:
            print(f"    {k}: {v}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    Path("data").mkdir(exist_ok=True)

    prompts = load_prompts()
    selected_prompt = next(
        (p for p in prompts if p["prompt_name"] == PROMPT_NAME), None
    )
    if not selected_prompt:
        raise ValueError(f"Prompt '{PROMPT_NAME}' not found in prompts.json")

    system_prompt     = selected_prompt["prompt_template"]["instructions"]
    question_template = selected_prompt["prompt_template"]["question"]

    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f]

    if N_SAMPLES is not None:
        dataset = dataset[:N_SAMPLES]

    print(f"Loaded {len(dataset)} samples from {DATASET_PATH}")
    print(f"Using prompt: {PROMPT_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Temperature: {TEMPERATURE}")

    done = already_done(OUTPUT_PATH)
    print(f"Already processed: {len(done)} records — resuming")

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        print(f"[{i+1}/{len(dataset)}] topic={ex['topic_id']}  gold={ex['score']} ({ex['class']})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP")
            continue

        raw_output = run_prompt(prompt_text, system_prompt)
        pred_class = extract_class(raw_output)

        gold_class = ex.get("gold_class") or ex.get("class")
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
        write_result(OUTPUT_PATH, record)

    results = []
    with open(OUTPUT_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))

    compute_metrics(results)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
