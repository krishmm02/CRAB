"""
CRAB_Training.py  —  HPC/SLURM version (converted from CRAB_Training.ipynb)
Removed: Colab drive mount, !pip install, JS keep-alive
Changed: BASE_DIR reads from env var CRAB_DIR (set in SLURM script)
"""

import os

# ── Cell 3: Config ────────────────────────────────────────────────────────────
BASE_DIR       = os.environ.get('CRAB_DIR', '/umbc/scratch/k384/CRAB')
PAIRWISE_FILE  = f'{BASE_DIR}/pairwise_causality.jsonl'
TEST_FILE      = f'{BASE_DIR}/data/test_sets/stratified_60_test.jsonl'
CKPT_DIR       = f'{BASE_DIR}/outputs/moe_classifier'
SAVE_DIR       = f'{BASE_DIR}/outputs/moe_classifier_final'

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(SAVE_DIR,  exist_ok=True)

MODEL_NAME  = 'mistralai/Mistral-7B-v0.1'
MAX_LENGTH  = 768

LORA_R      = 16
LORA_ALPHA  = 32
LORA_DROPOUT= 0.05

NUM_EPOCHS  = 8
LR          = 2e-4
WARMUP_RATIO= 0.06
TRAIN_BATCH = 2
EVAL_BATCH  = 4
GRAD_ACCUM  = 8
SEED        = 42

NVIDIA_API_KEY = os.environ.get("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL= 'https://integrate.api.nvidia.com/v1'

STAGE2_MODELS = {
    'A': 'nvidia/llama-3.1-nemotron-ultra-253b-v1',
    'B': 'meta/llama-4-maverick-17b-128e-instruct',
    'C': 'meta/llama-3.3-70b-instruct',
    'D': 'meta/llama-4-maverick-17b-128e-instruct',
}
BIN_RANGES = {'A': (80,99), 'B': (50,79), 'C': (20,49), 'D': (0,19)}

CLASS2IDX = {'A':0, 'B':1, 'C':2, 'D':3}
IDX2CLASS = {0:'A', 1:'B', 2:'C', 3:'D'}

for f in [PAIRWISE_FILE]:
    assert os.path.exists(f), f'NOT FOUND: {f}'
    print(f'  OK: {os.path.basename(f)}')
print('Config ready.')

# ── Cell 4: Imports + helpers ─────────────────────────────────────────────────
import json, math, random, re, time
from dataclasses import dataclass
from typing import Any, Dict, List
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error

from transformers import (
    AutoTokenizer, AutoModel,
    TrainingArguments, Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType

random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

import torch
assert torch.cuda.is_available(), 'No GPU found — check SLURM --gres=gpu request'
print(f'GPU  : {torch.cuda.get_device_name(0)}')
print(f'VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')

def clean(text: str, max_chars: int = 900) -> str:
    text = str(text).strip().replace('\\\\n', ' ').replace('\\n', ' ')
    text = ' '.join(text.split())
    if len(text) > max_chars:
        cut = text.rfind('. ', 0, max_chars)
        text = text[:cut+1] if cut > max_chars//2 else text[:max_chars] + '…'
    return text

def build_prompt(row: dict) -> str:
    oa = row.get('event_order_a', 0)
    ob = row.get('event_order_b', 0)
    direction = (
        'Event A occurred BEFORE Event B.'
        if (oa and ob and oa < ob) else
        'Event B occurred BEFORE Event A.'
        if (oa and ob and ob < oa) else
        'Temporal order not specified.'
    )
    return (
        '### Causal Relationship Classification\n'
        'Classify how much Event A caused Event B.\n'
        '[A] HIGH causality — Event A is the primary driver of Event B.\n'
        '[B] MEDIUM causality — Event A is a contributing cause among others.\n'
        '[C] LOW causality — Events share context but no causal mechanism.\n'
        '[D] NO causality — Events are thematically unrelated.\n'
        f'{direction}\n\n'
        f'### Event A\n{row["event_a"]}\n\n'
        f'### Article A\n{clean(row["article_a"])}\n\n'
        f'### Event B\n{row["event_b"]}\n\n'
        f'### Article B\n{clean(row["article_b"])}\n\n'
        '### Classification (A/B/C/D):'
    )

print('Imports OK')

# ── Cell 5: Load pairwise data + split ───────────────────────────────────────
def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]

test_keys = set()
if os.path.exists(TEST_FILE):
    for r in read_jsonl(TEST_FILE):
        test_keys.add((r['event_a'], r['event_b']))
    print(f'Held-out test keys : {len(test_keys)}')

all_rows = read_jsonl(PAIRWISE_FILE)
print(f'Total pairwise rows: {len(all_rows)}')

dist = Counter(r['class'] for r in all_rows)
print('Distribution:', dict(sorted(dist.items())))

train_pool = [r for r in all_rows
              if (r['event_a'], r['event_b']) not in test_keys]
print(f'Available for training: {len(train_pool)}')

all_topics = sorted({r['topic_id'] for r in train_pool})
n_val      = max(1, round(len(all_topics) * 0.15))
val_topics = set(all_topics[-n_val:])

val_rows   = [r for r in train_pool if     r['topic_id'] in val_topics]
train_rows = [r for r in train_pool if not r['topic_id'] in val_topics]

print(f'\nSplit: {len(train_rows)} train / {len(val_rows)} val')
print(f'  Train classes: {dict(sorted(Counter(r["class"] for r in train_rows).items()))}')
print(f'  Val   classes: {dict(sorted(Counter(r["class"] for r in val_rows).items()))}')

# ── Cell 6: Tokenizer + Dataset + Collator ────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'left'

class ClassificationDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.rows       = rows
        self.tok        = tokenizer
        self.max_length = max_length

    def __len__(self): return len(self.rows)

    def __getitem__(self, idx):
        r   = self.rows[idx]
        enc = self.tok(
            build_prompt(r),
            truncation=True, max_length=self.max_length,
            padding=False, return_tensors=None,
        )
        return {
            'input_ids':      enc['input_ids'],
            'attention_mask': enc['attention_mask'],
            'labels':         CLASS2IDX[r['class']],
            'score_raw':      float(r['score']),
        }

@dataclass
class ClassificationCollator:
    tokenizer: Any
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            [{'input_ids': f['input_ids'], 'attention_mask': f['attention_mask']}
             for f in features],
            padding=True, return_tensors='pt',
        )
        batch['labels']    = torch.tensor([f['labels']    for f in features], dtype=torch.long)
        batch['score_raw'] = torch.tensor([f['score_raw'] for f in features], dtype=torch.float32)
        return batch

train_ds = ClassificationDataset(train_rows, tokenizer, MAX_LENGTH)
val_ds   = ClassificationDataset(val_rows,   tokenizer, MAX_LENGTH)
collator = ClassificationCollator(tokenizer)

print(f'Datasets: train={len(train_ds)}, val={len(val_ds)}')

# ── Cell 7: MoE Classifier model ─────────────────────────────────────────────
class MoEClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        base = AutoModel.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            device_map='auto',
            trust_remote_code=True,
        )
        base.config.use_cache = False
        base.enable_input_require_grads()
        base.gradient_checkpointing_enable()

        lora_cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                             'gate_proj', 'up_proj', 'down_proj'],
            lora_dropout=LORA_DROPOUT, bias='none',
            task_type=TaskType.FEATURE_EXTRACTION,
        )
        self.backbone = get_peft_model(base, lora_cfg)
        self.backbone.print_trainable_parameters()

        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 4),
        ).to(torch.bfloat16)

    def _last_token_pool(self, hidden_states, attention_mask):
        seq_len   = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
        return hidden_states[batch_idx, seq_len]

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        out    = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                               return_dict=True)
        pooled = self._last_token_pool(out.last_hidden_state, attention_mask)
        logits = self.head(pooled.float())

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)

        return {'loss': loss, 'logits': logits}

model = MoEClassifier()
print('\nMoE Classifier ready')

# ── Cell 8: Metrics ───────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids
    preds  = np.argmax(logits, axis=-1)

    overall_acc = (preds == labels).mean()

    per_class = {}
    for i, cls in enumerate(['A','B','C','D']):
        mask = (labels == i)
        if mask.sum() > 0:
            per_class[f'acc_{cls}'] = float((preds[mask] == i).mean())

    return {'accuracy': float(overall_acc), **per_class}

print('Metrics ready')

# ── Cell 9: Train ─────────────────────────────────────────────────────────────
import glob

training_args = TrainingArguments(
    output_dir                  = CKPT_DIR,
    num_train_epochs            = NUM_EPOCHS,
    per_device_train_batch_size = TRAIN_BATCH,
    per_device_eval_batch_size  = EVAL_BATCH,
    gradient_accumulation_steps = GRAD_ACCUM,
    learning_rate               = LR,
    warmup_ratio                = WARMUP_RATIO,
    lr_scheduler_type           = 'cosine',
    logging_steps               = 50,
    eval_strategy               = 'epoch',
    save_strategy               = 'epoch',
    save_total_limit            = 3,
    load_best_model_at_end      = True,
    metric_for_best_model       = 'accuracy',
    greater_is_better           = True,
    bf16                        = True,
    fp16                        = False,
    report_to                   = 'none',
    remove_unused_columns       = False,
    dataloader_num_workers      = 2,
    group_by_length             = True,
)

trainer = Trainer(
    model           = model,
    args            = training_args,
    train_dataset   = train_ds,
    eval_dataset    = val_ds,
    data_collator   = collator,
    compute_metrics = compute_metrics,
    callbacks       = [EarlyStoppingCallback(early_stopping_patience=3)],
)

existing = sorted(glob.glob(f'{CKPT_DIR}/checkpoint-*'))
resume   = existing[-1] if existing else None
print(f'Resuming from: {resume}' if resume else 'Starting fresh')

trainer.train(resume_from_checkpoint=resume)
print('\nStage 1 training complete.')

# ── Cell 10: Evaluate Stage 1 ────────────────────────────────────────────────
assert os.path.exists(TEST_FILE), f'Test file not found: {TEST_FILE}'
test_rows = read_jsonl(TEST_FILE)
print(f'Evaluating Stage 1 on {len(test_rows)} CRAB test samples...')

model.eval()
dev       = next(model.backbone.parameters()).device
all_preds = []
all_gold  = [r['class'] for r in test_rows]

for i in range(0, len(test_rows), 4):
    batch = test_rows[i:i+4]
    texts = [build_prompt(r) for r in batch]
    enc   = tokenizer(texts, truncation=True, max_length=MAX_LENGTH,
                      padding=True, return_tensors='pt').to(dev)
    with torch.no_grad():
        out = model(**enc)
    preds = out['logits'].argmax(dim=-1).cpu().tolist()
    all_preds.extend([IDX2CLASS[p] for p in preds])

correct = sum(p == g for p, g in zip(all_preds, all_gold))
print(f'\nStage 1 overall accuracy: {correct}/{len(all_gold)} = {correct/len(all_gold)*100:.1f}%')
print('\nPer-class accuracy:')
for cls in ['A','B','C','D']:
    idx = [i for i, g in enumerate(all_gold) if g == cls]
    acc = sum(all_preds[i] == cls for i in idx) / len(idx) * 100
    print(f'  Class {cls} ({len(idx):2d} samples): {acc:.1f}%')

print('\nClassification report:')
print(classification_report(all_gold, all_preds, labels=['A','B','C','D'], digits=3))

print('Confusion matrix (rows=gold, cols=predicted):')
cm = confusion_matrix(all_gold, all_preds, labels=['A','B','C','D'])
print(pd.DataFrame(cm, index=['A','B','C','D'], columns=['A','B','C','D']))

# ── Cell 11: Stage 2 helpers ──────────────────────────────────────────────────
from openai import OpenAI

nim_client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL)

BIN_LABELS = {
    'A': 'A (HIGH causality — Event A is the primary driver of Event B)',
    'B': 'B (MEDIUM causality — Event A is a contributing cause among others)',
    'C': 'C (LOW causality — events share context but no direct causal mechanism)',
    'D': 'D (NO causality — events are unrelated or only thematically linked)',
}

def build_scoring_prompt(row: dict, bin_cls: str) -> tuple:
    lo, hi    = BIN_RANGES[bin_cls]
    label     = BIN_LABELS[bin_cls]
    system_msg = (
        f'You are a causality scoring expert.\n'
        f'The causal relationship has already been classified as {label}.\n'
        f'Score range within this class: {lo} (weakest) to {hi} (strongest).\n'
        f'Assign a precise integer between {lo} and {hi}.'
    )
    user_msg = (
        f'Article A:\n{clean(row["article_a"])}\n\n'
        f'Article B:\n{clean(row["article_b"])}\n\n'
        f'Event A: {row["event_a"]}\n'
        f'Event B: {row["event_b"]}\n\n'
        f'Causal class: {label}\n\n'
        'Step-by-step:\n'
        '1. Causal mechanism: describe the pathway from Event A to Event B.\n'
        f'2. Strength factors: what makes this link stronger or weaker within class {bin_cls}?\n'
        f'3. Score: integer from {lo} to {hi}.\n\n'
        'Provide your score inside tags: <Score>NUMBER</Score>'
    )
    return system_msg, user_msg

def call_stage2(row: dict, bin_cls: str, retries: int = 3) -> int:
    lo, hi     = BIN_RANGES[bin_cls]
    model_id   = STAGE2_MODELS[bin_cls]
    sys_msg, usr_msg = build_scoring_prompt(row, bin_cls)

    for attempt in range(retries):
        try:
            resp = nim_client.chat.completions.create(
                model=model_id,
                messages=[{'role':'system','content':sys_msg},
                           {'role':'user',  'content':usr_msg}],
                max_tokens=512,
                temperature=0.1,
            )
            text = resp.choices[0].message.content or ''
            m = re.search(r'<Score>\s*(\d+)\s*</Score>', text, re.I)
            if m:
                return max(lo, min(hi, int(m.group(1))))
            nums = [int(x) for x in re.findall(r'\b(\d+)\b', text)
                    if lo <= int(x) <= hi]
            if nums:
                return nums[-1]
            return (lo + hi) // 2
        except Exception as e:
            wait = 15 * (attempt + 1)
            print(f'    API error: {str(e)[:60]} — retry in {wait}s')
            time.sleep(wait)
    return (lo + hi) // 2

print('Stage 2 helpers ready')

# ── Cell 12: Full pipeline evaluation ────────────────────────────────────────
OUTPUT_FILE = f'{BASE_DIR}/outputs/pipeline_results_mistral_moe.jsonl'
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

done_keys = set()
results   = []
if os.path.exists(OUTPUT_FILE):
    with open(OUTPUT_FILE) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                done_keys.add((r['event_a'], r['event_b']))
                results.append(r)
    print(f'Resuming — {len(done_keys)} already done')

model.eval()
dev = next(model.backbone.parameters()).device

remaining = [r for r in test_rows if (r['event_a'], r['event_b']) not in done_keys]
print(f'Running pipeline on {len(remaining)} remaining samples...\n')

for idx, row in enumerate(remaining):
    gold_class = row['class']
    gold_score = int(row['score'])

    enc = tokenizer(
        build_prompt(row), truncation=True, max_length=MAX_LENGTH,
        padding=False, return_tensors='pt'
    ).to(dev)
    with torch.no_grad():
        out = model(**enc)
    pred_bin = IDX2CLASS[out['logits'].argmax(dim=-1).item()]
    bin_ok   = (pred_bin == gold_class)

    pred_score = call_stage2(row, pred_bin)
    score_err  = abs(pred_score - gold_score)

    print(f'[{idx+1:>3}/{len(remaining)}]  '
          f'gold={gold_class}({gold_score:>2})  '
          f'pred_bin={pred_bin}({"ok" if bin_ok else "X"})  '
          f'pred_score={pred_score:>2}  err={score_err}')

    record = {
        'topic_id':    row.get('topic_id'),
        'event_a':     row['event_a'],
        'event_b':     row['event_b'],
        'gold_class':  gold_class,
        'gold_score':  gold_score,
        'pred_bin':    pred_bin,
        'bin_correct': bin_ok,
        'pred_score':  pred_score,
        'score_error': score_err,
        'stage2_model':STAGE2_MODELS[pred_bin],
    }
    results.append(record)
    with open(OUTPUT_FILE, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record) + '\n')

print(f'\nResults saved to {OUTPUT_FILE}')

# ── Cell 13: Final metrics summary ───────────────────────────────────────────
from sklearn.metrics import mean_absolute_error as mae_fn

n = len(results)
bin_acc   = sum(r['bin_correct'] for r in results) / n
total_mae = sum(r['score_error'] for r in results) / n

gold_scores = [r['gold_score'] for r in results]
pred_scores = [r['pred_score'] for r in results]
pear  = pearsonr(gold_scores,  pred_scores)[0]
spear = spearmanr(gold_scores, pred_scores)[0]

correct = [r for r in results if r['bin_correct']]
wrong   = [r for r in results if not r['bin_correct']]
mae_c   = sum(r['score_error'] for r in correct) / len(correct) if correct else float('nan')
mae_w   = sum(r['score_error'] for r in wrong)   / len(wrong)   if wrong   else float('nan')

print('=' * 62)
print(f'  CRAB PIPELINE RESULTS  (n={n})')
print('=' * 62)
print(f'  Stage 1 bin accuracy     : {bin_acc*100:.1f}%')
print(f'  Stage 2 score MAE        : {total_mae:.2f} pts')
print(f'    When bin correct ({len(correct):>2}): MAE = {mae_c:.2f}')
print(f'    When bin wrong   ({len(wrong):>2}): MAE = {mae_w:.2f}')
print(f'  Pearson  (score)         : {pear:.4f}')
print(f'  Spearman (score)         : {spear:.4f}')

print(f'\n  Per gold-class breakdown:')
print(f'  {"Class":>6}  {"N":>3}  {"BinAcc":>8}  {"MAE":>8}  Stage2 Model')
print('  ' + '-'*65)
for cls in ['A','B','C','D']:
    cls_r  = [r for r in results if r['gold_class'] == cls]
    if not cls_r: continue
    c_acc  = sum(r['bin_correct'] for r in cls_r) / len(cls_r) * 100
    c_mae  = sum(r['score_error'] for r in cls_r) / len(cls_r)
    model_name = STAGE2_MODELS[cls].split('/')[-1][:30]
    print(f'  {cls:>6}  {len(cls_r):>3}  {c_acc:>7.1f}%  {c_mae:>7.2f}  {model_name}')

print(f'\n  Confusion matrix (rows=gold, cols=predicted):')
conf = Counter((r['gold_class'], r['pred_bin']) for r in results)
print(f'  {"":>6}', end='')
for pc in ['A','B','C','D']: print(f'  {pc:>4}', end='')
print()
for gc in ['A','B','C','D']:
    print(f'  {gc:>6}', end='')
    for pc in ['A','B','C','D']:
        print(f'  {conf[(gc,pc)]:>4}', end='')
    print()

print(f'\n  Comparison with prior baselines (stratified-60):')
baselines = [
    ('LLaMA-70B (session 3)',       46.7),
    ('Nemotron-253B (session 3)',    50.0),
    ('LLaMA-4-Maverick (session 3)',51.7),
    ('MoE rule-based (session 3)',   66.7),
    ('THIS: Fine-tuned MoE + LLM',  bin_acc*100),
]
for name, acc in baselines:
    marker = ' ◄' if 'THIS' in name else ''
    print(f'  {acc:>5.1f}%  {name}{marker}')

# ── Cell 14: Save model ───────────────────────────────────────────────────────
print(f'Saving MoE classifier to {SAVE_DIR} ...')

trainer.model.backbone.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
torch.save(
    trainer.model.head.state_dict(),
    os.path.join(SAVE_DIR, 'classification_head.pt')
)
with open(os.path.join(SAVE_DIR, 'config.json'), 'w') as f:
    json.dump({
        'model_name': MODEL_NAME, 'lora_r': LORA_R,
        'lora_alpha': LORA_ALPHA, 'max_length': MAX_LENGTH,
        'class2idx': CLASS2IDX, 'idx2class': IDX2CLASS,
        'stage2_models': STAGE2_MODELS,
    }, f, indent=2)

print('Saved. Contents:')
for fname in sorted(os.listdir(SAVE_DIR)):
    size = os.path.getsize(os.path.join(SAVE_DIR, fname)) / 1e6
    print(f'  {fname:<40} {size:>8.1f} MB')
