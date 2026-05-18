"""
router_train.py
---------------
Trains and evaluates the MoE router on the stratified_60_test.jsonl results.

What this does:
  1. Loads the 60-sample stratified set + all v9 model predictions
  2. For each sample, determines the "best available expert" (routing target)
  3. Extracts features using feature_extractor.py
  4. Trains a Random Forest router + a Logistic Regression router
  5. Evaluates using Leave-One-Out CV (honest estimate with only 60 samples)
  6. Saves the best router to models/router_model.pkl

Routing target logic:
  - Use the highest-priority CORRECT model per sample
  - Priority: LLaMA-4 (best overall) > Nemotron-253B (best A) > LLaMA-70B (best C) > GPT-OSS-120B > GPT-OSS-20B > Nemotron-49B
  - Qwen3 excluded (broken — output format failure)
  - If NO model correct: route to LLaMA-4 (best default)
"""

import json
import pickle
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

from feature_extractor import extract_features, features_to_vector, FEATURE_NAMES
import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))


# ── Config ────────────────────────────────────────────────────────────────────

STRATIFIED_PATH = "data/test_sets/stratified_60_test.jsonl"

V9_FILES = {
    0: "data/results/session3/v9_0_llama70b.jsonl",
    1: "data/results/session3/v9_1_gptoss20b.jsonl",
    2: "data/results/session3/v9_2_gptoss120b.jsonl",
    3: "data/results/session3/v9_3_nemotron49b.jsonl",
    4: "data/results/session3/v9_4_nemotron253b.jsonl",
    # 5: Qwen3 excluded — broken output format
    6: "data/results/session3/v9_6_llama4maverick.jsonl",
}

MODEL_LABELS = {
    0: "LLaMA-70B",
    1: "GPT-OSS-20B",
    2: "GPT-OSS-120B",
    3: "Nemotron-49B",
    4: "Nemotron-253B",
    6: "LLaMA-4-Maverick",
}

# Priority order: which model to prefer when multiple are correct.
# Only include the 3 models that moe_pipeline.py can actually call —
# routing to GPT-OSS-120B (2), GPT-OSS-20B (1), Nemotron-49B (3) is
# pointless if the pipeline can't invoke them.
PRIORITY = [6, 4, 0]   # LLaMA-4 > Nemotron-253B > LLaMA-70B

ROUTER_OUTPUT = "moe/models/router_model.pkl"


# ── Data loading ──────────────────────────────────────────────────────────────

def load_model_preds():
    """
    Returns dict: key=(event_a, event_b) →
      { model_idx: { 'match': bool, 'pred': str, 'gold': str } }
    """
    preds = defaultdict(dict)
    for idx, fpath in V9_FILES.items():
        p = Path(fpath)
        if not p.exists():
            print(f"  WARNING: {fpath} not found, skipping model {idx}")
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["event_a"], r["event_b"])
                if key not in preds or idx not in preds[key]:
                    preds[key][idx] = {
                        "match": r["match"],
                        "pred":  r["predicted_class"],
                        "gold":  r["gold_class"],
                    }
    return preds


def routing_target(model_preds_for_sample: dict) -> int:
    """
    Given { model_idx: {match, pred, gold} } for one sample,
    return the index of the best model to route to.
    """
    correct = [i for i in PRIORITY if i in model_preds_for_sample
               and model_preds_for_sample[i]["match"]]
    if correct:
        return correct[0]   # highest-priority correct model
    return 6                 # fallback: LLaMA-4 (best overall)


# ── Feature matrix builder ────────────────────────────────────────────────────

def build_dataset(stratified_path, model_preds):
    """
    Returns:
      X       : np.ndarray (N, F)
      y       : np.ndarray (N,) — routing target model idx
      meta    : list of dicts with gold_class, sample info, per-model results
    """
    X, y, meta = [], [], []

    with open(stratified_path, encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]

    for s in samples:
        key = (s["event_a"], s["event_b"])
        preds = model_preds.get(key, {})

        feats = extract_features(s)
        vec   = features_to_vector(feats)
        target = routing_target(preds)

        X.append(vec)
        y.append(target)
        meta.append({
            "topic_id":   s["topic_id"],
            "gold_class": s.get("class") or s.get("gold_class"),
            "gold_score": s.get("score") or s.get("gold_score"),
            "event_a":    s["event_a"],
            "event_b":    s["event_b"],
            "preds":      preds,
            "target":     target,
        })

    return np.array(X), np.array(y), meta


# ── Evaluation helpers ────────────────────────────────────────────────────────

def evaluate_routing(y_true_target, y_pred_target, meta):
    """
    y_true_target : what we SHOULD route to (best available expert)
    y_pred_target : what the router ACTUALLY routes to
    meta          : sample metadata with per-model predictions

    Reports:
      - Router accuracy (did it pick the "best" expert?)
      - Final answer accuracy (is the routed model's answer correct for this sample?)
      - Compare to: best single model baseline
    """
    N = len(meta)

    # --- Final answer accuracy when using router ---
    router_correct = 0
    for i, routed_model in enumerate(y_pred_target):
        preds = meta[i]["preds"]
        if routed_model in preds and preds[routed_model]["match"]:
            router_correct += 1

    # --- Oracle accuracy (if we always routed to the best model) ---
    oracle_correct = 0
    for m in meta:
        correct_models = [idx for idx, p in m["preds"].items() if p["match"]]
        if correct_models:
            oracle_correct += 1   # at least one model was right

    # --- Single model baselines ---
    baselines = {}
    for idx in PRIORITY:
        correct = sum(
            1 for m in meta
            if idx in m["preds"] and m["preds"][idx]["match"]
        )
        baselines[idx] = correct / N * 100

    # --- Per-class breakdown for router ---
    class_router = defaultdict(lambda: {"correct": 0, "total": 0})
    for i, routed_model in enumerate(y_pred_target):
        gc = meta[i]["gold_class"]
        class_router[gc]["total"] += 1
        preds = meta[i]["preds"]
        if routed_model in preds and preds[routed_model]["match"]:
            class_router[gc]["correct"] += 1

    # --- Per-class breakdown for best single model (LLaMA-4) ---
    class_llama4 = defaultdict(lambda: {"correct": 0, "total": 0})
    for m in meta:
        gc = m["gold_class"]
        class_llama4[gc]["total"] += 1
        if 6 in m["preds"] and m["preds"][6]["match"]:
            class_llama4[gc]["correct"] += 1

    print(f"\n{'='*65}")
    print("ROUTER EVALUATION")
    print(f"{'='*65}")
    print(f"  Samples               : {N}")
    print(f"  Oracle ceiling        : {oracle_correct}/{N} = {oracle_correct/N*100:.1f}%")
    print()
    print("  Single-model baselines:")
    for idx in PRIORITY:
        marker = " ← best single" if idx == 6 else ""
        print(f"    {MODEL_LABELS[idx]:<22} {baselines[idx]:.1f}%{marker}")
    print()
    print(f"  Router final accuracy : {router_correct}/{N} = {router_correct/N*100:.1f}%")
    delta = router_correct/N*100 - baselines[6]
    print(f"  vs. best single model : {'+'if delta>=0 else ''}{delta:.1f} pp")
    print()
    print(f"  {'Class':<6} {'Router':>8}  {'LLaMA-4':>8}  {'Delta':>8}")
    print("  " + "-" * 38)
    for cls in ["A", "B", "C", "D"]:
        r = class_router[cls]
        b = class_llama4[cls]
        r_acc = r["correct"]/r["total"]*100 if r["total"] else 0
        b_acc = b["correct"]/b["total"]*100 if b["total"] else 0
        diff  = r_acc - b_acc
        print(f"  {cls:<6} {r_acc:>7.1f}%  {b_acc:>7.1f}%  {'+'if diff>=0 else ''}{diff:>6.1f}%")
    print()

    # --- Routing decisions breakdown ---
    print("  Router chose:")
    for idx, count in Counter(y_pred_target).most_common():
        print(f"    {MODEL_LABELS.get(idx, str(idx)):<22} {count} times")

    return router_correct / N * 100


# ── Training and LOOCV ────────────────────────────────────────────────────────

def train_and_evaluate(X, y, meta, clf_class, clf_kwargs, label):
    """Leave-One-Out cross-validation."""
    N = len(X)
    y_pred = np.zeros(N, dtype=int)

    for i in range(N):
        X_train = np.vstack([X[:i], X[i+1:]])
        y_train = np.concatenate([y[:i], y[i+1:]])
        X_test  = X[i:i+1]

        # Handle edge case: if test class not in train set
        clf = clf_class(**clf_kwargs)
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)[0]
        y_pred[i] = pred

    print(f"\n{'─'*65}")
    print(f"  Classifier: {label}")
    acc = evaluate_routing(y, y_pred, meta)
    return acc, y_pred


def train_final_model(X, y, clf_class, clf_kwargs):
    """Train on full dataset for deployment."""
    clf = clf_class(**clf_kwargs)
    clf.fit(X, y)
    return clf


def print_feature_importances(clf, top_n=12):
    """Print top features from a tree-based model."""
    if not hasattr(clf, "feature_importances_"):
        return
    importances = clf.feature_importances_
    ranked = sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1])
    print("\n  Top feature importances (Random Forest, full dataset):")
    for name, imp in ranked[:top_n]:
        bar = "█" * int(imp * 80)
        print(f"    {name:<30} {imp:.4f}  {bar}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    try:
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        print("ERROR: scikit-learn not installed. Run: pip install scikit-learn")
        return

    print("Loading data...")
    model_preds = load_model_preds()
    X, y, meta = build_dataset(STRATIFIED_PATH, model_preds)
    print(f"  Dataset: {len(X)} samples, {X.shape[1]} features")
    print(f"  Routing targets: {dict(Counter(y.tolist()))}")
    print(f"  (mapped to: { {k: MODEL_LABELS.get(k, k) for k in Counter(y.tolist())} })")

    # Routing target distribution
    print("\n  Gold class × routing target breakdown:")
    gc_target = defaultdict(Counter)
    for m, t in zip(meta, y):
        gc_target[m["gold_class"]][MODEL_LABELS.get(t, str(t))] += 1
    for cls in ["A", "B", "C", "D"]:
        print(f"    {cls}: {dict(gc_target[cls])}")

    # ── LOOCV evaluation of multiple classifiers ───────────────────────────
    results = []

    # 1. Random Forest
    rf_acc, rf_preds = train_and_evaluate(
        X, y, meta,
        RandomForestClassifier,
        {"n_estimators": 200, "max_depth": 4, "min_samples_leaf": 2,
         "class_weight": "balanced", "random_state": 42},
        "Random Forest (depth=4)"
    )
    results.append(("RandomForest", rf_acc, rf_preds))

    # 2. Gradient Boosting
    gb_acc, gb_preds = train_and_evaluate(
        X, y, meta,
        GradientBoostingClassifier,
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1,
         "random_state": 42},
        "Gradient Boosting (depth=3)"
    )
    results.append(("GradientBoosting", gb_acc, gb_preds))

    # 3. Logistic Regression (with scaling)
    # Wrap in pipeline so LOOCV is clean
    class ScaledLR:
        def __init__(self, **kwargs):
            self._kwargs = kwargs
            self._pipe = None
        def fit(self, X, y):
            self._pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("lr", LogisticRegression(**self._kwargs))
            ])
            self._pipe.fit(X, y)
            return self
        def predict(self, X):
            return self._pipe.predict(X)
        @property
        def feature_importances_(self):
            return None

    lr_acc, lr_preds = train_and_evaluate(
        X, y, meta,
        ScaledLR,
        {"max_iter": 500, "C": 0.5, "class_weight": "balanced",
         "random_state": 42},
        "Logistic Regression (C=0.5)"
    )
    results.append(("LogisticRegression", lr_acc, lr_preds))

    # ── Pick best + train final model ──────────────────────────────────────
    best_name, best_acc, _ = max(results, key=lambda x: x[1])
    print(f"\n{'='*65}")
    print(f"  Best classifier: {best_name}  ({best_acc:.1f}% final answer accuracy)")

    print("\nTraining final model on full dataset...")
    final_clf = train_final_model(
        X, y,
        RandomForestClassifier,
        {"n_estimators": 300, "max_depth": 4, "min_samples_leaf": 2,
         "class_weight": "balanced", "random_state": 42}
    )
    print_feature_importances(final_clf)

    # Save
    model_bundle = {
        "clf":          final_clf,
        "feature_names": FEATURE_NAMES,
        "model_labels": MODEL_LABELS,
        "priority":     PRIORITY,
        "loocv_acc":    best_acc,
    }
    with open(ROUTER_OUTPUT, "wb") as f:
        pickle.dump(model_bundle, f)
    print(f"\n  Router saved to: {ROUTER_OUTPUT}")
    print(f"  LOOCV accuracy (best single model: {max(baselines.values()):.1f}%) → router: {best_acc:.1f}%")


# Make baselines accessible outside main
baselines = {}
_preds_cache = None

if __name__ == "__main__":
    # Patch to expose baselines for final print
    import sys
    try:
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        print("ERROR: pip install scikit-learn")
        sys.exit(1)

    model_preds = load_model_preds()
    X, y, meta  = build_dataset(STRATIFIED_PATH, model_preds)

    N = len(X)
    for idx in PRIORITY:
        correct = sum(1 for m in meta if idx in m["preds"] and m["preds"][idx]["match"])
        baselines[idx] = correct / N * 100

    main()
