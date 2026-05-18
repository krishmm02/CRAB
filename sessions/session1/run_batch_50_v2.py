import os
import json
import re
import time
import math
from pathlib import Path
from collections import defaultdict
from openai import OpenAI

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------

API_KEY = os.environ.get("NVIDIA_API_KEY", "")
MODEL_NAME = "deepseek-ai/deepseek-r1-distill-qwen-32b"
PROMPT_NAME = "pairwise_score_v2"
DATASET_PATH = "pairwise_causality.jsonl"
OUTPUT_PATH = "data/results/session1/batch_50_v2_results.jsonl"
N_SAMPLES = 50
MAX_TOKENS = 2048
TEMPERATURE = 0.2

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=API_KEY
)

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


def run_prompt(prompt_text, system_prompt, retries=6):
    # Exponential backoff: 10s, 20s, 40s, 80s, 160s between retries.
    # NVIDIA NIM 500 errors are transient GPU crashes that need time to recover.
    wait = 10
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text}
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
            # Surface just the first line of the error — the CUDA stack trace is noise
            short_err = err_str.split("\\n")[0][:120]
            print(f"  Attempt {attempt + 1}/{retries} failed: {short_err}")
            if attempt < retries - 1:
                print(f"  Waiting {wait}s before retry...")
                time.sleep(wait)
                wait = min(wait * 2, 180)   # cap at 3 minutes
    return None


def extract_answer(text):
    if not text:
        return None
    tag_match = re.search(r"<Answer>(.*?)</Answer>", text, re.S)
    if tag_match:
        return tag_match.group(1).strip()
    if "yes" in text.lower():
        return "yes"
    if "no" in text.lower():
        return "no"
    letter_match = re.search(r"\b([A-D])\b", text)
    if letter_match:
        return letter_match.group(1)
    return None


def map_score_to_class(score):
    if score >= 80:
        return "A"
    elif score >= 50:
        return "B"
    elif score >= 1:
        return "C"
    else:
        return "D"


def write_result(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def already_done(output_path):
    done = set()
    p = Path(output_path)
    if not p.exists():
        return done
    with open(p) as f:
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

    score_errors = []
    class_counts  = defaultdict(int)
    class_correct = defaultdict(int)
    class_errors  = defaultdict(list)

    for r in results:
        g = r["gold_class"]
        class_counts[g] += 1
        if r["match"]:
            class_correct[g] += 1
        try:
            diff = int(r["predicted_raw"]) - r["gold_score"]
            score_errors.append(diff)
            class_errors[g].append(diff)
        except (ValueError, TypeError):
            pass

    mae  = sum(abs(e) for e in score_errors) / len(score_errors) if score_errors else float("nan")
    mse  = sum(e ** 2 for e in score_errors) / len(score_errors) if score_errors else float("nan")
    rmse = math.sqrt(mse) if score_errors else float("nan")
    bias = sum(score_errors) / len(score_errors) if score_errors else float("nan")

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Model         : {MODEL_NAME}")
    print(f"  Prompt        : {PROMPT_NAME}")
    print(f"  Samples       : {total}")
    print(f"  Correct       : {correct}  ({correct/total*100:.1f}%)")
    print()
    print(f"  Score Metrics (predicted vs gold continuous score):")
    print(f"    MAE   = {mae:.2f}   (mean absolute error)")
    print(f"    MSE   = {mse:.2f}   (mean squared error)")
    print(f"    RMSE  = {rmse:.2f}  (root MSE — same units as score)")
    print(f"    Bias  = {bias:+.2f}  (positive = over-predicts, negative = under-predicts)")
    print()

    print(f"  {'Class':<8} {'Gold N':<9} {'Correct':<10} {'Acc':>6}  {'MAE':>7}  {'RMSE':>7}  {'Bias':>7}")
    print("  " + "-" * 58)
    for cls in ["A", "B", "C", "D"]:
        n  = class_counts[cls]
        c  = class_correct[cls]
        errs = class_errors[cls]
        acc_s  = f"{c/n*100:.1f}%" if n else "—"
        mae_s  = f"{sum(abs(e) for e in errs)/len(errs):.2f}" if errs else "—"
        rmse_s = f"{math.sqrt(sum(e**2 for e in errs)/len(errs)):.2f}" if errs else "—"
        bias_s = f"{sum(errs)/len(errs):+.2f}" if errs else "—"
        print(f"  {cls:<8} {n:<9} {c:<10} {acc_s:>6}  {mae_s:>7}  {rmse_s:>7}  {bias_s:>7}")

    # Confusion matrix
    print()
    print("  Confusion matrix  (rows = gold class, cols = predicted class):")
    conf = defaultdict(int)
    for r in results:
        conf[(r["gold_class"], str(r["predicted_class"]))] += 1
    header = "           pred A   pred B   pred C   pred D"
    print("  " + header)
    for g in ["A", "B", "C", "D"]:
        row = f"  gold {g}:  "
        for p in ["A", "B", "C", "D"]:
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

    with open(DATASET_PATH) as f:
        dataset = [json.loads(line) for line in f]
    dataset = dataset[:N_SAMPLES]
    print(f"Loaded {len(dataset)} samples from {DATASET_PATH}")

    done = already_done(OUTPUT_PATH)
    print(f"Already processed: {len(done)} records — resuming")

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        print(f"[{i+1}/{N_SAMPLES}] topic={ex['topic_id']}  gold={ex['score']} ({ex['class']})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP")
            continue

        raw_output = run_prompt(prompt_text, system_prompt)
        predicted  = extract_answer(raw_output)

        pred_class = None
        if predicted is not None:
            try:
                pred_class = map_score_to_class(int(predicted))
            except ValueError:
                pred_class = predicted

        match = (pred_class == ex["class"])
        print(f"pred={predicted} ({pred_class})  {'✓' if match else '✗'}")

        record = {
            "topic_id":       ex["topic_id"],
            "event_a":        ex["event_a"],
            "event_b":        ex["event_b"],
            "gold_score":     ex["score"],
            "gold_class":     ex["class"],
            "predicted_raw":  predicted,
            "predicted_class": pred_class,
            "match":          match,
            "raw_output":     raw_output,
        }
        write_result(OUTPUT_PATH, record)

    # Load all results for metrics
    results = []
    with open(OUTPUT_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))

    compute_metrics(results)
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
