"""
predict.py
----------
Full two-stage inference pipeline.

  Stage 1  →  LLaMA-4-Maverick via NVIDIA NIM  →  bin (A/B/C/D)
  Stage 2  →  Local fine-tuned Longformer      →  integer score within bin

Pass --reuse-bins to skip Stage 1 API calls and reuse existing classification
results (e.g. from session3/v9_6_llama4maverick.jsonl). This avoids API costs
when evaluating on the stratified test set which is already classified.

Usage:
  # Evaluate on stratified test set (reuse session3 Stage 1 results — no API calls)
  python predict.py

  # Run on any new file (Stage 1 calls NVIDIA NIM for new samples)
  python predict.py --input path/to/file.jsonl

  # Force fresh Stage 1 predictions for everything (ignores cache)
  python predict.py --no-reuse
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import LongformerTokenizer, LongformerModel, LongformerConfig

from openai import OpenAI

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

# ── Config ────────────────────────────────────────────────────────────────────

API_KEY       = os.environ.get("NVIDIA_API_KEY", "")
BASE_URL      = "https://integrate.api.nvidia.com/v1"
STAGE1_MODEL  = "meta/llama-4-maverick-17b-128e-instruct"
PROMPT_NAME   = "pairwise_class_v2"
PROMPTS_PATH  = "prompts.json"

ENCODER_NAME  = "allenai/longformer-base-4096"
MODEL_DIR     = "finetune/models"
MAX_LEN       = 1024

DEFAULT_INPUT    = "data/test_sets/stratified_60_test.jsonl"
DEFAULT_BINS     = "data/results/session3/v9_6_llama4maverick.jsonl"
DEFAULT_OUTPUT   = "finetune/pipeline_results.jsonl"

BIN_RANGES = {"A": (80, 99), "B": (50, 79), "C": (20, 49), "D": (0, 19)}

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()


CLASSIFIER_DIR = "finetune/models/classifier"
IDX2CLASS      = {0: "A", 1: "B", 2: "C", 3: "D"}

# ── Stage 2 model (must match train.py) ──────────────────────────────────────

class BinScorer(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, input_ids, attention_mask, global_attention_mask):
        out     = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_emb = out.last_hidden_state[:, 0, :]
        return self.head(cls_emb).squeeze(-1)


def load_bin_models():
    models = {}
    for cls in ["A", "B", "C", "D"]:
        d = Path(MODEL_DIR) / f"bin_{cls}"
        if not (d / "model.pt").exists():
            print(f"  [WARNING] No model for bin {cls} — run train.py first")
            continue
        tokenizer = LongformerTokenizer.from_pretrained(str(d))
        config    = LongformerConfig.from_pretrained(str(d))
        encoder   = LongformerModel(config)
        model     = BinScorer(encoder).to(DEVICE)
        model.load_state_dict(torch.load(d / "model.pt", map_location=DEVICE))
        model.eval()
        models[cls] = (model, tokenizer)
        print(f"  Loaded bin {cls} from {d}")
    return models


# ── Stage 1 local classifier (replaces API when --local-stage1 is set) ───────

class BinClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 4),
        )

    def forward(self, input_ids, attention_mask, global_attention_mask):
        out     = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_emb = out.last_hidden_state[:, 0, :]
        return self.head(cls_emb)


def load_classifier():
    d = Path(CLASSIFIER_DIR)
    if not (d / "model.pt").exists():
        raise FileNotFoundError(f"No classifier found at {CLASSIFIER_DIR} — run train_classifier.py first")
    tokenizer = LongformerTokenizer.from_pretrained(str(d))
    config    = LongformerConfig.from_pretrained(str(d))
    encoder   = LongformerModel(config)
    model     = BinClassifier(encoder).to(DEVICE)
    model.load_state_dict(torch.load(d / "model.pt", map_location=DEVICE))
    model.eval()
    print(f"  Loaded Stage 1 classifier from {CLASSIFIER_DIR}")
    return model, tokenizer


def classify_bin_local(model, tokenizer, ex):
    text = (
        f"Event 1: {ex['event_a']} "
        f"Event 2: {ex['event_b']} "
        f"Article 1: {ex['article_a']} "
        f"Article 2: {ex['article_b']}"
    )
    enc = tokenizer(
        text, max_length=MAX_LEN, truncation=True,
        padding="max_length", return_tensors="pt",
    )
    g_mask = torch.zeros_like(enc["attention_mask"])
    g_mask[0, 0] = 1
    with torch.no_grad():
        logits = model(
            enc["input_ids"].to(DEVICE),
            enc["attention_mask"].to(DEVICE),
            g_mask.to(DEVICE),
        )
    return IDX2CLASS[logits.argmax(dim=-1).item()]


# ── Stage 2 inference ─────────────────────────────────────────────────────────

def score_within_bin(model, tokenizer, ex, bin_cls):
    text = (
        f"Event 1: {ex['event_a']} "
        f"Event 2: {ex['event_b']} "
        f"Article 1: {ex['article_a']} "
        f"Article 2: {ex['article_b']}"
    )
    enc = tokenizer(
        text,
        max_length=MAX_LEN,
        truncation=False,
        padding="max_length",
        return_tensors="pt",
    )
    g_mask = torch.zeros_like(enc["attention_mask"])
    g_mask[0, 0] = 1

    with torch.no_grad():
        pred = model(
            enc["input_ids"].to(DEVICE),
            enc["attention_mask"].to(DEVICE),
            g_mask.to(DEVICE),
        ).item()

    lo, hi = BIN_RANGES[bin_cls]
    return int(round(pred * (hi - lo) + lo))


# ── Stage 1: LLaMA-4 via NVIDIA NIM ──────────────────────────────────────────

def load_stage1_prompt():
    with open(PROMPTS_PATH) as f:
        prompts = json.load(f)
    p = next(x for x in prompts if x["prompt_name"] == PROMPT_NAME)
    return p["prompt_template"]["instructions"], p["prompt_template"]["question"]


def classify_bin_api(client, sys_p, q_tmpl, ex, retries=5):
    question = q_tmpl.format(
        ex["article_a"], ex["article_b"], ex["event_a"], ex["event_b"]
    )
    wait = 10
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=STAGE1_MODEL,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user",   "content": question},
                ],
                max_tokens=1024,
                temperature=0.1,
            )
            text = resp.choices[0].message.content or ""
            tag  = re.search(r"<Answer>\s*([A-D])\s*</Answer>", text, re.I)
            if tag:
                return tag.group(1).upper()
            matches = re.findall(r"\b([A-D])\b", text[-500:])
            return matches[-1].upper() if matches else None
        except Exception as e:
            print(f"    Stage 1 attempt {attempt+1} failed: {str(e)[:80]}")
            if attempt < retries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 120)
    return None


def load_existing_bins(path):
    bins = {}
    if not path or not Path(path).exists():
        return bins
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["event_a"], r["event_b"])
            bins[key] = r.get("predicted_class")
    print(f"  Loaded {len(bins)} cached Stage 1 predictions from {path}")
    return bins


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(input_path, reuse_bins_path, output_path, force_api=False, local_stage1=False):
    print(f"\nLoading Stage 2 models...")
    bin_models = load_bin_models()

    # Stage 1 setup
    clf_model = clf_tokenizer = None
    client = sys_p = q_tmpl = None

    if local_stage1:
        print("Loading Stage 1 local classifier...")
        clf_model, clf_tokenizer = load_classifier()
        cached_bins = {}   # local classifier runs on every sample; no cache needed
    else:
        cached_bins = {} if force_api else load_existing_bins(reuse_bins_path)

    with open(input_path, encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    print(f"\nRunning pipeline on {len(samples)} samples from {input_path}")
    print(f"Stage 1 mode: {'local classifier' if local_stage1 else 'LLM API (with cache)'}")

    # Resume support
    done = set()
    if Path(output_path).exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["event_a"], r["event_b"]))
    if done:
        print(f"Resuming — {len(done)} already done")

    for i, s in enumerate(samples):
        key = (s["event_a"], s["event_b"])
        if key in done:
            continue

        gold_class = s.get("class") or s.get("gold_class")
        gold_score = s.get("score") or s.get("gold_score")

        # Stage 1: get bin
        if local_stage1:
            pred_bin      = classify_bin_local(clf_model, clf_tokenizer, s)
            stage1_source = "classifier"
        elif key in cached_bins and cached_bins[key] in ("A", "B", "C", "D"):
            pred_bin      = cached_bins[key]
            stage1_source = "cached"
        else:
            if client is None:
                client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
                sys_p, q_tmpl = load_stage1_prompt()
            pred_bin      = classify_bin_api(client, sys_p, q_tmpl, s)
            stage1_source = "api"

        if pred_bin not in bin_models:
            print(f"  [{i+1:>2}/{len(samples)}] SKIP — no Stage 2 model for bin {pred_bin}")
            continue

        # Stage 2: get score within bin
        model, tokenizer = bin_models[pred_bin]
        pred_score = score_within_bin(model, tokenizer, s, pred_bin)

        bin_ok    = (pred_bin == gold_class)
        score_err = abs(pred_score - gold_score) if gold_score is not None else None

        print(f"  [{i+1:>2}/{len(samples)}]  gold={gold_class}({gold_score})  "
              f"bin={pred_bin}({'OK' if bin_ok else 'FAIL'},{stage1_source})  "
              f"score={pred_score}  |err|={score_err}")

        record = {
            "topic_id":      s.get("topic_id"),
            "event_a":       s["event_a"],
            "event_b":       s["event_b"],
            "gold_class":    gold_class,
            "gold_score":    gold_score,
            "pred_bin":      pred_bin,
            "bin_correct":   bin_ok,
            "pred_score":    pred_score,
            "score_error":   score_err,
            "stage1_source": stage1_source,
        }
        done.add(key)
        with open(output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    print(f"\nDone. Results → {output_path}")
    return output_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",     default=DEFAULT_INPUT,
                        help="Input JSONL dataset")
    parser.add_argument("--reuse-bins",default=DEFAULT_BINS,
                        help="Cached Stage 1 predictions (skips API calls for known samples)")
    parser.add_argument("--output",    default=DEFAULT_OUTPUT)
    parser.add_argument("--no-reuse",     action="store_true",
                        help="Force fresh Stage 1 API calls for all samples")
    parser.add_argument("--local-stage1", action="store_true",
                        help="Use fine-tuned local classifier for Stage 1 (no API calls)")
    args = parser.parse_args()

    reuse = None if (args.no_reuse or args.local_stage1) else args.reuse_bins
    run(args.input, reuse, args.output,
        force_api=args.no_reuse, local_stage1=args.local_stage1)
    print("Run evaluate.py to see metrics.")


if __name__ == "__main__":
    main()
