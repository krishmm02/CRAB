"""
classify.py
-----------
Can the features ALONE predict the causal class (A/B/C/D)?
No LLM is called. This is a pure ML classification experiment.

Pipeline:
  1. Load 300 labeled samples from the router dataset (articles + gold_class)
  2. Extract features via feature_extractor.py (same features the MoE router uses)
  3. Train multiple classifiers to predict A/B/C/D directly
  4. Evaluate with stratified 5-fold CV
  5. Print per-class and overall accuracy, feature importances

Dataset: data/results/router/router_llama70b.jsonl
  - 300 samples, perfectly balanced (75 per class)
  - Same features as MoE router, but target = gold_class instead of which model to call

Baseline: random guess = 25% (balanced classes)
"""

import json
import sys
import os
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path

# Allow importing feature_extractor from ../moe
sys.path.insert(0, str(Path(__file__).parent.parent / "moe"))
os.chdir(Path(__file__).parent.parent)

from feature_extractor import extract_features, features_to_vector, FEATURE_NAMES


# ── Config ─────────────────────────────────────────────────────────────────────

DATA_PATH   = "data/results/router/router_llama70b.jsonl"
CV_FOLDS    = 5
CLASSES     = ["A", "B", "C", "D"]
RANDOM_SEED = 42


# ── Data loading ───────────────────────────────────────────────────────────────

def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        samples = [json.loads(l) for l in f if l.strip()]
    X, y = [], []
    for s in samples:
        feats = extract_features(s)
        X.append(features_to_vector(feats))
        y.append(s["gold_class"])
    return np.array(X), np.array(y), samples


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def per_class_accuracy(y_true, y_pred):
    results = {}
    for cls in CLASSES:
        mask = y_true == cls
        if mask.sum() == 0:
            results[cls] = (0, 0)
            continue
        correct = (y_pred[mask] == cls).sum()
        results[cls] = (int(correct), int(mask.sum()))
    return results


def print_results(label, y_true, y_pred, feature_importances=None):
    N = len(y_true)
    correct = (y_true == y_pred).sum()
    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    print(f"  Overall accuracy : {correct}/{N} = {correct/N*100:.1f}%")
    print(f"  Baseline (random): 25.0%  |  Baseline (majority): 25.0%")
    print()
    print(f"  {'Class':<8} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("  " + "-" * 38)
    cls_acc = per_class_accuracy(y_true, y_pred)
    for cls in CLASSES:
        c, t = cls_acc[cls]
        acc = c/t*100 if t else 0
        print(f"  {cls:<8} {c:>8} {t:>8} {acc:>9.1f}%")

    # Confusion matrix
    print()
    print("  Confusion matrix (rows=true, cols=pred):")
    print(f"  {'':>6}", end="")
    for c in CLASSES:
        print(f"  {c:>5}", end="")
    print()
    for true_cls in CLASSES:
        print(f"  {true_cls:>6}", end="")
        for pred_cls in CLASSES:
            mask = y_true == true_cls
            count = ((y_true == true_cls) & (y_pred == pred_cls)).sum()
            print(f"  {count:>5}", end="")
        print()

    if feature_importances is not None:
        print()
        print("  Top 12 feature importances:")
        ranked = sorted(zip(FEATURE_NAMES, feature_importances), key=lambda x: -x[1])
        for name, imp in ranked[:12]:
            bar = "#" * int(imp * 60)
            print(f"    {name:<30} {imp:.4f}  {bar}")


# ── Cross-validation ───────────────────────────────────────────────────────────

def cross_validate(X, y, clf_factory, label, n_folds=CV_FOLDS):
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    y_pred_all = np.empty(len(y), dtype=object)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        clf = clf_factory()
        clf.fit(X[train_idx], y[train_idx])
        y_pred_all[val_idx] = clf.predict(X[val_idx])

    # Train final model on full data for feature importances
    final_clf = clf_factory()
    final_clf.fit(X, y)
    fi = getattr(final_clf, "feature_importances_", None)

    print_results(f"{label}  [{n_folds}-fold stratified CV]", y, y_pred_all, fi)
    return (y_pred_all == y).mean() * 100


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    try:
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        print("ERROR: scikit-learn not installed. Run: pip install scikit-learn")
        sys.exit(1)

    print("Loading dataset...")
    X, y, samples = load_dataset(DATA_PATH)
    print(f"  Samples  : {len(X)}")
    print(f"  Features : {X.shape[1]}")
    print(f"  Classes  : {dict(Counter(y))}")
    print(f"  Baseline : 25.0% (balanced dataset, random guess)")

    results = []

    # 1. Random Forest
    acc = cross_validate(
        X, y,
        lambda: RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_SEED
        ),
        "Random Forest (depth=6)"
    )
    results.append(("Random Forest", acc))

    # 2. Gradient Boosting
    acc = cross_validate(
        X, y,
        lambda: GradientBoostingClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            random_state=RANDOM_SEED
        ),
        "Gradient Boosting (depth=4)"
    )
    results.append(("Gradient Boosting", acc))

    # 3. Logistic Regression
    acc = cross_validate(
        X, y,
        lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                max_iter=1000, C=1.0, class_weight="balanced",
                random_state=RANDOM_SEED
            ))
        ]),
        "Logistic Regression (C=1.0)"
    )
    results.append(("Logistic Regression", acc))

    # 4. SVM (RBF kernel)
    acc = cross_validate(
        X, y,
        lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=1.0, class_weight="balanced",
                        random_state=RANDOM_SEED))
        ]),
        "SVM (RBF kernel, C=1.0)"
    )
    results.append(("SVM", acc))

    # Summary
    print(f"\n{'='*65}")
    print("  SUMMARY — direct class prediction from features only")
    print(f"{'='*65}")
    print(f"  {'Classifier':<25} {'CV Accuracy':>12}")
    print("  " + "-" * 40)
    for name, acc in sorted(results, key=lambda x: -x[1]):
        marker = " <-- best" if acc == max(a for _, a in results) else ""
        print(f"  {name:<25} {acc:>11.1f}%{marker}")
    print(f"\n  Baseline (random guess) :  25.0%")
    print(f"  LLaMA-70B on same data  :  ~53.3%  (from session3 results)")
    print(f"  Best LLM (LLaMA-4)      :  ~53.3%  (from session3 results)")


if __name__ == "__main__":
    main()
