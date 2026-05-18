"""
moe_pipeline.py
---------------
Full MoE inference pipeline:
  1. Extract features from a new sample (no LLM needed)
  2. Router decides which expert model to query
  3. Call that expert, get the causal class prediction

Also supports:
  - Batch evaluation on any dataset
  - Rule-based router (no ML training required) for comparison
  - Oracle mode (cheat — shows theoretical ceiling)

Usage:
  # Evaluate on stratified test set using trained router:
  python moe_pipeline.py --eval

  # Evaluate with rule-based router (no models/router_model.pkl needed):
  python moe_pipeline.py --eval --router rules

  # Single sample:
  python moe_pipeline.py --single data/test_sets/stratified_60_test.jsonl 0

  # Show oracle ceiling on test set:
  python moe_pipeline.py --oracle
"""

import argparse
import json
import pickle
import re
import time
from pathlib import Path
from collections import defaultdict

from openai import OpenAI
from feature_extractor import extract_features, features_to_vector
import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


# ── Config ────────────────────────────────────────────────────────────────────

API_KEY  = os.environ.get("NVIDIA_API_KEY", "")
BASE_URL = "https://integrate.api.nvidia.com/v1"

EXPERT_CONFIGS = {
    0: {"id": "meta/llama-3.3-70b-instruct",             "label": "LLaMA-70B",      "max_tokens": 1024},
    4: {"id": "nvidia/llama-3.1-nemotron-ultra-253b-v1", "label": "Nemotron-253B",   "max_tokens": 2048},
    6: {"id": "meta/llama-4-maverick-17b-128e-instruct", "label": "LLaMA-4-Maverick","max_tokens": 1024},
}

# Mapping from expert index to the classes it's best at (from our sweep results)
EXPERT_CLASS_STRENGTHS = {
    0: {"C": 0.667, "A": 0.400, "B": 0.467, "D": 0.333},   # LLaMA-70B: C-expert
    4: {"A": 0.533, "B": 0.467, "C": 0.400, "D": 0.600},   # Nemotron: A-expert
    6: {"D": 0.933, "B": 0.533, "A": 0.400, "C": 0.200},   # LLaMA-4: D+B expert
}


# ── Rule-based router ─────────────────────────────────────────────────────────

def rule_based_router(feats: dict) -> int:
    """
    Deterministic routing using interpretable feature thresholds.
    Based on findings from Sessions 2 and 3.

    Decision tree:
      1. HIGH article overlap (art_jaccard > 0.12 AND tfidf > 0.6)
         → shared article coverage → likely C
         → route to LLaMA-70B (C-expert: 66.7%)

      2. LOW entity density in event_a (< 0.10 entities/word)
         AND low cross-mention (event_a_in_art_b < 0.15)
         → abstract cause — no specific actor/org driving event_a
         → "anti-incumbent sentiment", "market uncertainty", "social pressure"
         → route to Nemotron-253B (A-expert: 53.3% on abstract causes)

      3. DEFAULT
         → concrete, specific events → LLaMA-4-Maverick (best overall)
    """
    art_j       = feats["art_jaccard"]
    tfidf_s     = feats["art_tfidf_sim"]
    ent_density = feats["event_a_entity_density"]   # KEY: replaces broken abstract score
    cross       = feats["event_a_in_art_b"]
    ent_count   = feats["event_a_entity_count"]

    # Rule 1: High article overlap → C territory → LLaMA-70B
    if art_j > 0.12 and tfidf_s > 0.60:
        return 0   # LLaMA-70B

    # Rule 2: Low entity density → abstract cause → Nemotron-253B
    # event_a describes a broad trend/sentiment with no specific named actor
    if ent_density < 0.10 and ent_count == 0 and cross < 0.15:
        return 4   # Nemotron-253B

    # Default: LLaMA-4-Maverick
    return 6


# ── ML-based router ───────────────────────────────────────────────────────────

def load_ml_router(path="moe/models/router_model.pkl"):
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Router model not found at {path}. "
            "Run router_train.py first."
        )
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["clf"]


def ml_router(clf, feats: dict) -> int:
    vec = [features_to_vector(feats)]
    pred = int(clf.predict(vec)[0])
    # Router was trained on all 6 models; pipeline only has 3 callable experts.
    # Map unsupported indices to the best available alternative:
    #   1 (GPT-OSS-20B)  → 6 (LLaMA-4-Maverick, similar overall strength)
    #   2 (GPT-OSS-120B) → 6 (LLaMA-4-Maverick, best default)
    #   3 (Nemotron-49B) → 0 (LLaMA-70B, comparable tier)
    _fallback = {1: 6, 2: 6, 3: 0}
    return _fallback.get(pred, pred)


# ── LLM inference ─────────────────────────────────────────────────────────────

def load_prompts(path="prompts.json"):
    with open(path) as f:
        return json.load(f)


def build_prompt(template, ex):
    try:
        return template.format(
            ex["article_a"], ex["article_b"],
            ex["event_a"],   ex["event_b"]
        )
    except (IndexError, KeyError):
        return None


def call_model(client, model_idx, prompt_text, system_prompt, retries=5):
    cfg  = EXPERT_CONFIGS[model_idx]
    wait = 10
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=cfg["id"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": prompt_text},
                ],
                max_tokens=cfg["max_tokens"],
                temperature=0.1,
            )
            msg = resp.choices[0].message
            if msg.content and msg.content.strip():
                return msg.content
            extra = getattr(msg, "model_extra", {}) or {}
            return extra.get("reasoning_content") or ""
        except Exception as e:
            print(f"  Attempt {attempt+1}/{retries} failed: {str(e)[:80]}")
            if attempt < retries - 1:
                time.sleep(wait)
                wait = min(wait * 2, 120)
    return None


def extract_class(text):
    if not text:
        return None
    tag = re.search(r"<Answer>\s*([A-D])\s*</Answer>", text, re.I)
    if tag:
        return tag.group(1).upper()
    matches = re.findall(r"\b([A-D])\b", text[-500:])
    return matches[-1].upper() if matches else None


# ── Oracle evaluation (theoretical ceiling) ───────────────────────────────────

def oracle_eval(dataset_path, v9_result_files):
    """
    Shows the theoretical ceiling: for each sample, the best possible
    answer from any available model.
    """
    preds = defaultdict(dict)
    for idx, fpath in v9_result_files.items():
        if not Path(fpath).exists():
            continue
        with open(fpath, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["event_a"], r["event_b"])
                if key not in preds[key] or idx not in preds[key]:
                    preds[key][idx] = r

    with open(dataset_path) as f:
        samples = [json.loads(l) for l in f if l.strip()]

    correct = 0
    class_ceiling = defaultdict(lambda: {"correct": 0, "total": 0})

    for s in samples:
        key = (s["event_a"], s["event_b"])
        gold = s.get("class") or s.get("gold_class")
        model_results = preds.get(key, {})
        any_correct = any(r.get("match") for r in model_results.values())
        if any_correct:
            correct += 1
            class_ceiling[gold]["correct"] += 1
        class_ceiling[gold]["total"] += 1

    N = len(samples)
    print(f"\nOracle ceiling (best possible with current model pool):")
    print(f"  Overall: {correct}/{N} = {correct/N*100:.1f}%")
    for cls in "ABCD":
        c = class_ceiling[cls]
        if c["total"]:
            print(f"  {cls}: {c['correct']}/{c['total']} = {c['correct']/c['total']*100:.1f}%")


# ── Batch evaluation ──────────────────────────────────────────────────────────

def batch_eval(dataset_path, router_type="ml", output_path=None):
    """
    Run the MoE pipeline on a full dataset file.
    Records per-sample: which expert was chosen, what it predicted, was it right.
    """
    prompts = load_prompts()
    selected = next(p for p in prompts if p["prompt_name"] == "pairwise_class_v2")
    sys_p  = selected["prompt_template"]["instructions"]
    q_tmpl = selected["prompt_template"]["question"]

    client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

    if router_type == "ml":
        clf = load_ml_router()
        router_fn = lambda feats: ml_router(clf, feats)
        router_label = "ML Router (Random Forest)"
    else:
        router_fn = rule_based_router
        router_label = "Rule-based Router"

    if output_path is None:
        output_path = f"data/moe_results_{router_type}.jsonl"

    done = set()
    if Path(output_path).exists():
        with open(output_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["event_a"], r["event_b"]))

    with open(dataset_path) as f:
        samples = [json.loads(l) for l in f if l.strip()]

    print(f"\nMoE Pipeline — {router_label}")
    print(f"Dataset: {dataset_path}  ({len(samples)} samples)")
    print(f"Already done: {len(done)}")

    results = []
    route_counts = defaultdict(int)

    for i, s in enumerate(samples):
        key = (s["event_a"], s["event_b"])
        gold = s.get("class") or s.get("gold_class")

        if key in done:
            continue

        # Step 1: Extract features (no LLM)
        feats = extract_features(s)

        # Step 2: Route
        expert_idx = router_fn(feats)
        route_counts[EXPERT_CONFIGS[expert_idx]["label"]] += 1

        # Step 3: Call expert
        prompt_text = build_prompt(q_tmpl, s)
        print(f"  [{i+1:>2}/{len(samples)}] topic={s['topic_id']}  gold={gold}  "
              f"-> {EXPERT_CONFIGS[expert_idx]['label']}", end="  ")

        raw = call_model(client, expert_idx, prompt_text, sys_p)
        pred = extract_class(raw)
        match = (pred == gold)
        print(f"pred={pred}  {'OK' if match else 'FAIL'}")

        record = {
            "topic_id":     s["topic_id"],
            "event_a":      s["event_a"],
            "event_b":      s["event_b"],
            "gold_class":   gold,
            "gold_score":   s.get("score") or s.get("gold_score"),
            "routed_to":    expert_idx,
            "expert_label": EXPERT_CONFIGS[expert_idx]["label"],
            "predicted":    pred,
            "match":        match,
            "features":     feats,
        }
        results.append(record)
        done.add(key)

        if output_path:
            with open(output_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    # Load all results (including previously done)
    all_results = []
    with open(output_path) as f:
        for line in f:
            if line.strip():
                all_results.append(json.loads(line))

    # Summary
    N = len(all_results)
    correct = sum(1 for r in all_results if r["match"])
    by_class = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in all_results:
        gc = r["gold_class"]
        by_class[gc]["total"] += 1
        if r["match"]:
            by_class[gc]["correct"] += 1

    print(f"\n{'='*60}")
    print(f"MoE FINAL RESULTS — {router_label}")
    print(f"{'='*60}")
    print(f"  Overall: {correct}/{N} = {correct/N*100:.1f}%")
    print()
    for cls in "ABCD":
        c = by_class[cls]
        if c["total"]:
            print(f"  {cls}: {c['correct']}/{c['total']} = {c['correct']/c['total']*100:.1f}%")
    print()
    print("  Routing decisions:")
    for label, count in sorted(route_counts.items(), key=lambda x: -x[1]):
        print(f"    {label:<25} {count}")

    return correct / N * 100


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true",
                        help="Run batch evaluation on stratified_60_test.jsonl")
    parser.add_argument("--router", choices=["ml", "rules"], default="rules",
                        help="Router type: ml (needs models/router_model.pkl) or rules (no training)")
    parser.add_argument("--oracle", action="store_true",
                        help="Show oracle ceiling on test set")
    parser.add_argument("--single", nargs=2, metavar=("FILE", "IDX"),
                        help="Run on single sample: --single data/file.jsonl 5")
    args = parser.parse_args()

    if args.oracle:
        v9_files = {
            0: "data/results/session3/v9_0_llama70b.jsonl",
            4: "data/results/session3/v9_4_nemotron253b.jsonl",
            6: "data/results/session3/v9_6_llama4maverick.jsonl",
        }
        oracle_eval("data/test_sets/stratified_60_test.jsonl", v9_files)
        return

    if args.single:
        fpath, idx = args.single
        with open(fpath) as f:
            samples = [json.loads(l) for l in f if l.strip()]
        s = samples[int(idx)]
        print(f"\nSample {idx}: topic={s['topic_id']}  gold={s.get('class','?')}")
        print(f"Event A: {s['event_a']}")
        print(f"Event B: {s['event_b']}")
        feats = extract_features(s)
        if args.router == "rules":
            expert_idx = rule_based_router(feats)
        else:
            clf = load_ml_router()
            expert_idx = ml_router(clf, feats)
        print(f"\nRouter chose: {EXPERT_CONFIGS[expert_idx]['label']}")
        print(f"Key routing signals:")
        for name in ["art_jaccard", "art_tfidf_sim", "event_a_abstract", "event_a_concrete",
                     "event_a_in_art_b", "causal_score_a", "topic_id"]:
            print(f"  {name:<30} {feats[name]:.4f}")
        return

    if args.eval:
        batch_eval("data/test_sets/stratified_60_test.jsonl", router_type=args.router)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
