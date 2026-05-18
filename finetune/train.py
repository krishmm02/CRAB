"""
train.py
--------
Fine-tunes allenai/longformer-base-4096 + regression head per bin (A/B/C/D).

Why Longformer: articles + events total ~700 tokens. Standard BERT (512 max)
would truncate. Longformer handles 4096 tokens with sparse attention — no data loss.

Architecture:
  LongformerModel (148M params)
    → CLS token pooling (global attention on [CLS])
    → Linear(768 → 128) → GELU → Dropout(0.1) → Linear(128 → 1) → Sigmoid
  Loss: MSE on normalized score (0–1 within each bin)

Training: fp16 mixed precision, gradient checkpointing — fits GTX 1650 (4GB VRAM)

Usage:
  python train.py                        # train all 4 bins
  python train.py --bins A B             # specific bins only
  python train.py --bins D --epochs 30   # override epochs for one bin
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import LongformerTokenizer, LongformerModel, get_linear_schedule_with_warmup

import os as _os
_os.chdir(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

# ── Config ────────────────────────────────────────────────────────────────────

ENCODER_NAME  = "allenai/longformer-large-4096"   # 435M params, hidden=1024
DATA_DIR      = "finetune/data"
MODEL_DIR     = "finetune/models"
MAX_LEN       = 1024
BATCH_SIZE    = 2       # smaller batch for large model
GRAD_ACCUM    = 4       # effective batch = 8
LR_ENCODER    = 1e-5   # lower LR for larger model
LR_HEAD       = 5e-4
EPOCHS        = 20
PATIENCE      = 5
SEED          = 42

BIN_RANGES = {"A": (80, 99), "B": (50, 79), "C": (20, 49), "D": (0, 19)}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_FP16 = torch.cuda.is_available()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Dataset ───────────────────────────────────────────────────────────────────

class BinDataset(Dataset):
    def __init__(self, path, tokenizer):
        self.records = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r   = self.records[idx]
        enc = self.tokenizer(
            r["input_text"],
            max_length=MAX_LEN,
            truncation=False,      # no truncation — Longformer handles full length
            padding="max_length",
            return_tensors="pt",
        )
        # Longformer: set global attention on CLS token (position 0)
        global_attn = torch.zeros_like(enc["attention_mask"])
        global_attn[0, 0] = 1

        return {
            "input_ids":            enc["input_ids"].squeeze(0),
            "attention_mask":       enc["attention_mask"].squeeze(0),
            "global_attention_mask":global_attn.squeeze(0),
            "label":                torch.tensor(r["norm_score"], dtype=torch.float32),
        }


# ── Model ─────────────────────────────────────────────────────────────────────

class BinScorer(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.gradient_checkpointing_enable()   # saves VRAM
        hidden = encoder.config.hidden_size            # 768 for longformer-base
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, input_ids, attention_mask, global_attention_mask):
        out = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
        )
        cls_emb = out.last_hidden_state[:, 0, :]   # CLS token
        return self.head(cls_emb).squeeze(-1)


# ── Training loop ──────────────────────────────────────────────────────────────

def train_bin(bin_cls: str, epochs: int):
    set_seed(SEED)
    lo, hi = BIN_RANGES[bin_cls]

    print(f"\n{'='*60}")
    print(f"Training Bin {bin_cls}  (score range {lo}–{hi})")
    print(f"  Device : {DEVICE}  |  fp16 : {USE_FP16}")
    print(f"  Encoder: {ENCODER_NAME}")
    print(f"{'='*60}")

    tokenizer = LongformerTokenizer.from_pretrained(ENCODER_NAME)
    encoder   = LongformerModel.from_pretrained(ENCODER_NAME)
    model     = BinScorer(encoder).to(DEVICE)

    train_path = f"{DATA_DIR}/bin_{bin_cls}_train.jsonl"
    val_path   = f"{DATA_DIR}/bin_{bin_cls}_val.jsonl"

    if not Path(train_path).exists():
        raise FileNotFoundError(f"{train_path} not found — run prep_data.py first")

    train_ds = BinDataset(train_path, tokenizer)
    val_ds   = BinDataset(val_path,   tokenizer)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    print(f"  Train : {len(train_ds)} samples  ({len(train_dl)} batches)")
    print(f"  Val   : {len(val_ds)} samples")

    optimizer = AdamW([
        {"params": model.encoder.parameters(), "lr": LR_ENCODER},
        {"params": model.head.parameters(),    "lr": LR_HEAD},
    ], weight_decay=0.01)

    effective_batch = BATCH_SIZE * GRAD_ACCUM
    total_steps = (len(train_dl) // GRAD_ACCUM) * epochs
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps  = max(1, total_steps // 10),
        num_training_steps= total_steps,
    )

    criterion   = nn.MSELoss()
    scaler      = GradScaler("cuda", enabled=USE_FP16)
    score_range = hi - lo

    out_dir = Path(MODEL_DIR) / f"bin_{bin_cls}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Effective batch : {effective_batch}  (batch={BATCH_SIZE} × accum={GRAD_ACCUM})")

    best_val_mae = float("inf")
    patience_cnt = 0

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()
        for step, batch in enumerate(train_dl):
            ids    = batch["input_ids"].to(DEVICE)
            mask   = batch["attention_mask"].to(DEVICE)
            g_mask = batch["global_attention_mask"].to(DEVICE)
            lbl    = batch["label"].to(DEVICE)

            with autocast("cuda", enabled=USE_FP16):
                pred = model(ids, mask, g_mask)
                loss = criterion(pred, lbl) / GRAD_ACCUM

            scaler.scale(loss).backward()

            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(train_dl):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            train_loss += loss.item() * GRAD_ACCUM

        # ── Validate ──
        model.eval()
        abs_errors = []
        with torch.no_grad():
            for batch in val_dl:
                ids    = batch["input_ids"].to(DEVICE)
                mask   = batch["attention_mask"].to(DEVICE)
                g_mask = batch["global_attention_mask"].to(DEVICE)
                lbl    = batch["label"].to(DEVICE)

                with autocast("cuda", enabled=USE_FP16):
                    pred = model(ids, mask, g_mask)

                pred_scores = torch.round(pred.float() * score_range + lo)
                gold_scores = torch.round(lbl.float()  * score_range + lo)
                abs_errors.extend((pred_scores - gold_scores).abs().cpu().tolist())

        val_mae    = sum(abs_errors) / len(abs_errors)
        train_loss /= len(train_dl)
        marker = ""

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_cnt = 0
            torch.save(model.state_dict(), out_dir / "model.pt")
            tokenizer.save_pretrained(str(out_dir))
            encoder.config.save_pretrained(str(out_dir))
            marker = "  ★ saved"

        else:
            patience_cnt += 1

        print(f"  Epoch {epoch:>2}/{epochs}  loss={train_loss:.4f}  val_MAE={val_mae:.2f}{marker}")

        if patience_cnt >= PATIENCE:
            print(f"  Early stopping ({PATIENCE} epochs without improvement)")
            break

    print(f"\n  Bin {bin_cls} — best val MAE: {best_val_mae:.2f} pts  "
          f"(midpoint baseline: {score_range / 2:.1f} pts)")
    return best_val_mae


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bins",   nargs="+", choices=["A", "B", "C", "D"],
                        default=["A", "B", "C", "D"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    Path(MODEL_DIR).mkdir(parents=True, exist_ok=True)

    if not Path(f"{DATA_DIR}/bin_A_train.jsonl").exists():
        print("Data not found — running prep_data.py first...\n")
        import prep_data
        prep_data.main()

    results = {}
    for b in args.bins:
        results[b] = train_bin(b, args.epochs)

    print(f"\n{'='*60}")
    print("ALL BINS COMPLETE")
    print(f"{'='*60}")
    for b, mae in results.items():
        lo, hi = BIN_RANGES[b]
        mid_baseline = (hi - lo) / 2
        print(f"  Bin {b} ({lo:>2}–{hi:>2}):  val MAE = {mae:.2f}  "
              f"vs midpoint baseline = {mid_baseline:.1f}  "
              f"({'better' if mae < mid_baseline else 'worse'})")


if __name__ == "__main__":
    main()
