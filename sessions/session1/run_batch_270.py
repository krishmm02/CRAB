import os
import json
import re
import time
from pathlib import Path
from openai import OpenAI

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------

API_KEY = os.environ.get("NVIDIA_API_KEY", "")
MODEL_NAME = "deepseek-ai/deepseek-r1-distill-qwen-32b"
PROMPT_NAME = "pairwise_score_w_context"
DATASET_PATH = "pairwise_causality.jsonl"
OUTPUT_PATH = "data/results/session1/batch_270_results.jsonl"
N_SAMPLES = 270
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


def run_prompt(prompt_text, system_prompt, retries=3):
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
            print(f"  Attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(5)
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
    """Return set of topic_id+event combos already in the output file."""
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

    system_prompt = selected_prompt["prompt_template"]["instructions"]
    question_template = selected_prompt["prompt_template"]["question"]

    # Load dataset
    with open(DATASET_PATH) as f:
        dataset = [json.loads(line) for line in f]
    dataset = dataset[:N_SAMPLES]
    print(f"Loaded {len(dataset)} samples from {DATASET_PATH}")

    # Resume support: skip already-processed records
    done = already_done(OUTPUT_PATH)
    print(f"Already processed: {len(done)} records — resuming from there")

    correct = 0
    total = 0

    for i, ex in enumerate(dataset):
        key = (ex["topic_id"], ex["event_a"], ex["event_b"])
        if key in done:
            continue

        print(f"[{i+1}/{N_SAMPLES}] topic_id={ex['topic_id']}  gold={ex['score']} ({ex['class']})", end="  ")

        prompt_text = build_prompt(question_template, ex)
        if prompt_text is None:
            print("SKIP (incompatible fields)")
            continue

        raw_output = run_prompt(prompt_text, system_prompt)
        predicted = extract_answer(raw_output)

        # Map predicted score -> class
        pred_class = None
        if predicted is not None:
            try:
                pred_class = map_score_to_class(int(predicted))
            except ValueError:
                pred_class = predicted  # might already be A/B/C/D

        match = (pred_class == ex["class"])
        print(f"pred={predicted} ({pred_class})  match={'YES' if match else 'no'}")

        record = {
            "topic_id": ex["topic_id"],
            "event_a": ex["event_a"],
            "event_b": ex["event_b"],
            "gold_score": ex["score"],
            "gold_class": ex["class"],
            "predicted_raw": predicted,
            "predicted_class": pred_class,
            "match": match,
            "raw_output": raw_output
        }
        write_result(OUTPUT_PATH, record)

    # ---------------------------------------------------------
    # Evaluation summary
    # ---------------------------------------------------------
    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)

    class_counts = {"A": 0, "B": 0, "C": 0, "D": 0}
    class_correct = {"A": 0, "B": 0, "C": 0, "D": 0}

    with open(OUTPUT_PATH) as f:
        for line in f:
            rec = json.loads(line)
            gold = rec["gold_class"]
            if rec["match"]:
                correct += 1
                if gold in class_correct:
                    class_correct[gold] += 1
            if gold in class_counts:
                class_counts[gold] += 1
            total += 1

    print(f"Total samples evaluated : {total}")
    print(f"Correct predictions     : {correct}")
    print(f"Overall accuracy        : {correct/total:.3f}" if total else "N/A")
    print()
    print(f"{'Class':<8} {'Gold Count':<12} {'Correct':<10} {'Accuracy'}")
    print("-" * 45)
    for cls in ["A", "B", "C", "D"]:
        n = class_counts[cls]
        c = class_correct[cls]
        acc = f"{c/n:.3f}" if n else "—"
        print(f"{cls:<8} {n:<12} {c:<10} {acc}")

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
