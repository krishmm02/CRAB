"""
train_classifier.py
--------------------
Fine-tunes Longformer-large as a 4-class classifier (A/B/C/D) for Stage 1.

Why: The NVIDIA NIM LLM API gets 46.7% bin accuracy. A fine-tuned classifier
trained on all 2,670 labelled samples should generalize better and costs nothing
at inference time.

Training:
  - 5-fold stratified CV → honest accuracy estimate
  - Final model: trained on all 2,670 samples, saved to finetune/models/classifier/

Usage:
  python finetune/train_classifier.py            # full CV + final model
  python finetune/train_classifier.py --no-cv    # skip CV, just train final model
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import LongformerTokenizer, LongformerModel, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

# ── Config ────────────────────────────────────────────────────────────────────

ENCODER_NAME  = "allenai/longformer-large-4096"
FULL_DATASET  = "pairwise_causality.jsonl"
EXCLUDE_PATH  = "data/test_sets/stratified_60_test.jsonl"
MODEL_DIR     = "finetune/models/classifier"
MAX_LEN       = 1024
BATCH_SIZE    = 2
GRAD_ACCUM    = 4       # effective batch = 8
LR_ENCODER    = 1e-5
LR_HEAD       = 5e-4
EPOCHS        = 10
PATIENCE      = 3
SEED          = 42
N_FOLDS       = 5

CLASS2IDX = {"A": 0, "B": 1, "C": 2, "D": 3}
IDX2CLASS = {0: "A", 1: "B", 2: "C", 3: "D"}

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Dataset ───────────────────────────────────────────────────────────────────

def build_input(ex):
    return (
        f"Event 1: {ex['event_a']} "
        f"Event 2: {ex['event_b']} "
        f"Article 1: {ex['article_a']} "
        f"Article 2: {ex['article_b']}"
    )


class ClassifierDataset(Dataset):
    def __init__(self, records, tokenizer):
        self.records   = records
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r   = self.records[idx]
        enc = self.tokenizer(
            build_input(r),
            max_length=MAX_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        g_mask = torch.zeros_like(enc["attention_mask"])
        g_mask[0, 0] = 1   # global attention on CLS

        return {
            "input_ids":             enc["input_ids"].squeeze(0),
            "attention_mask":        enc["attention_mask"].squeeze(0),
            "global_attention_mask": g_mask.squeeze(0),
            "label":                 torch.tensor(CLASS2IDX[r["class"]], dtype=torch.long),
        }


# ── Model ─────────────────────────────────────────────────────────────────────

class BinClassifier(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.gradient_checkpointing_enable()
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


# ── Training ──────────────────────────────────────────────────────────────────

def train_one_fold(records_train, records_val, tokenizer, epochs, fold_label=""):
    set_seed(SEED)
    encoder = LongformerModel.from_pretrained(ENCODER_NAME)
    model   = BinClassifier(encoder).to(DEVICE)

    train_ds = ClassifierDataset(records_train, tokenizer)
    val_ds   = ClassifierDataset(records_val,   tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": LR_ENCODER},
        {"params": model.head.parameters(),    "lr": LR_HEAD},
    ], weight_decay=0.01)

    total_steps = (len(train_dl) // GRAD_ACCUM) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps  = max(1, total_steps // 10),
        num_training_steps= total_steps,
    )

    criterion    = nn.CrossEntropyLoss()
    scaler       = GradScaler('cuda', enabled=USE_FP16)
    best_acc     = 0.0
    patience_cnt = 0
    best_preds   = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_dl):
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            g_mask = batch["global_attention_mask"].to(DEVICE)
            lbl    = batch["label"].to(DEVICE)

            with autocast('cuda', enabled=USE_FP16):
                logits = model(ids, mask, g_mask)
                loss   = criterion(logits, lbl) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_dl):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            train_loss += loss.item() * GRAD_ACCUM

        # Validate
        model.eval()
        preds_all, golds_all = [], []
        with torch.no_grad():
            for batch in val_dl:
                ids    = batch["input_ids"].to(DEVICE)
                mask   = batch["attention_mask"].to(DEVICE)
                g_mask = batch["global_attention_mask"].to(DEVICE)
                lbl    = batch["label"]

                with autocast('cuda', enabled=USE_FP16):
                    logits = model(ids, mask, g_mask)

                preds = logits.argmax(dim=-1).cpu().tolist()
                preds_all.extend(preds)
                golds_all.extend(lbl.tolist())

        acc    = sum(p == g for p, g in zip(preds_all, golds_all)) / len(golds_all) * 100
        marker = ""
        if acc > best_acc:
            best_acc     = acc
            patience_cnt = 0
            best_preds   = preds_all[:]
            marker = "  ★"
        else:
            patience_cnt += 1

        avg_loss = train_loss / len(train_dl)
        print(f"  {fold_label}Epoch {epoch:>2}/{epochs}  loss={avg_loss:.4f}  val_acc={acc:.1f}%{marker}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stopping")
            break

    return best_acc, best_preds, golds_all, model


def save_model(model, tokenizer, encoder):
    out = Path(MODEL_DIR)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    tokenizer.save_pretrained(str(out))
    encoder.config.save_pretrained(str(out))
    print(f"\n  Classifier saved to {MODEL_DIR}/")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cv", action="store_true",
                        help="Skip cross-validation, only train final model")
    args = parser.parse_args()

    set_seed(SEED)

    # Load data
    exclude = set()
    with open(EXCLUDE_PATH, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            exclude.add((r["topic_id"], r["event_a"], r["event_b"]))
    print(f"Held-out test: {len(exclude)} samples")

    with open(FULL_DATASET, encoding="utf-8") as f:
        all_records = [json.loads(l) for l in f if l.strip()]

    records = [
        r for r in all_records
        if (r["topic_id"], r["event_a"], r["event_b"]) not in exclude
    ]
    print(f"Training pool: {len(records)} samples")

    by_class = defaultdict(int)
    for r in records:
        by_class[r["class"]] += 1
    for cls in "ABCD":
        print(f"  Class {cls}: {by_class[cls]}")

    tokenizer = LongformerTokenizer.from_pretrained(ENCODER_NAME)
    labels    = [CLASS2IDX[r["class"]] for r in records]

    print(f"\nEncoder  : {ENCODER_NAME}")
    print(f"Device   : {DEVICE}  |  fp16: {USE_FP16}")
    print(f"Eff batch: {BATCH_SIZE * GRAD_ACCUM}")

    # ── 5-Fold CV ──────────────────────────────────────────────────────────────
    if not args.no_cv:
        print(f"\n{'='*60}")
        print(f"5-Fold Stratified Cross-Validation")
        print(f"{'='*60}")

        skf          = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        all_preds    = [None] * len(records)
        all_golds    = labels[:]
        fold_accs    = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(records, labels), 1):
            print(f"\n--- Fold {fold}/{N_FOLDS} ---")
            train_recs = [records[i] for i in train_idx]
            val_recs   = [records[i] for i in val_idx]

            fold_acc, fold_preds, fold_golds, _ = train_one_fold(
                train_recs, val_recs, tokenizer, EPOCHS,
                fold_label=f"[Fold {fold}] "
            )
            fold_accs.append(fold_acc)
            for i, pred in zip(val_idx, fold_preds):
                all_preds[i] = pred

            print(f"  Fold {fold} best val acc: {fold_acc:.1f}%")

        cv_acc = sum(fold_accs) / len(fold_accs)
        print(f"\n{'='*60}")
        print(f"CV RESULTS ({N_FOLDS}-fold)")
        print(f"{'='*60}")
        print(f"  Per-fold accuracy: {[f'{a:.1f}%' for a in fold_accs]}")
        print(f"  Mean CV accuracy : {cv_acc:.1f}%  (honest generalisation estimate)")
        print(f"\n  Per-class breakdown:")
        target_names = ["A", "B", "C", "D"]
        print(classification_report(all_golds, all_preds, target_names=target_names, digits=3))

    # ── Final model on all data ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Training Final Model on ALL {len(records)} samples")
    print(f"{'='*60}")

    encoder   = LongformerModel.from_pretrained(ENCODER_NAME)
    model     = BinClassifier(encoder).to(DEVICE)
    full_ds   = ClassifierDataset(records, tokenizer)
    full_dl   = DataLoader(full_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": LR_ENCODER},
        {"params": model.head.parameters(),    "lr": LR_HEAD},
    ], weight_decay=0.01)

    total_steps = (len(full_dl) // GRAD_ACCUM) * EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps  = max(1, total_steps // 10),
        num_training_steps= total_steps,
    )

    criterion = nn.CrossEntropyLoss()
    scaler    = GradScaler('cuda', enabled=USE_FP16)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(full_dl):
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            g_mask = batch["global_attention_mask"].to(DEVICE)
            lbl    = batch["label"].to(DEVICE)

            with autocast('cuda', enabled=USE_FP16):
                logits = model(ids, mask, g_mask)
                loss   = criterion(logits, lbl) / GRAD_ACCUM

            scaler.scale(loss).backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(full_dl):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            total_loss += loss.item() * GRAD_ACCUM

        print(f"  Epoch {epoch:>2}/{EPOCHS}  loss={total_loss/len(full_dl):.4f}")

    save_model(model, tokenizer, encoder)
    print("\nDone. Run predict.py --local-stage1 to use this classifier for Stage 1.")


if __name__ == "__main__":
    main()
