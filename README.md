# CRAB — Causality Reasoning and Assessment Benchmark

Evaluation framework for benchmarking large language models on causal reasoning tasks.
CRAB tests models on two complementary tasks:

- **Graded causality** — 4-choice MCQ: given an effect article, rank which of four cause articles is the true cause
- **Pairwise causality** — given two events with supporting articles, predict the causal direction score

**Best result:** LLaMA-3.3-70B with `pairwise_class_v2` prompt — **66% accuracy** on the stratified test set.

---

## Repository Structure

```
CRAB/
├── graded_causality.py          # Run Mistral inference on graded task
├── pairwise_causality.py        # Run Mistral inference on pairwise task
├── prompts.json                 # All prompt templates (graded + pairwise variants)
│
├── data/
│   ├── test_sets/               # Stratified test sets (50 and 60 samples)
│   ├── legacy/                  # Early small result files (OpenRouter models)
│   └── moe_results_ml.jsonl     # MoE router results (ML-based routing)
│
├── moe/                         # Mixture-of-Experts router pipeline
│   ├── collect_router_data.py   # Gather training data via NVIDIA NIM API
│   ├── router_train.py          # Train the ML router (RandomForest)
│   ├── moe_pipeline.py          # End-to-end MoE evaluation
│   ├── feature_extractor.py     # Linguistic features for routing
│   └── generate_report_v4/v5   # Report generation scripts
│
├── local_llm/                   # Local-model alternative for router data collection
│   ├── collect_router_data_local.py  # Uses Ollama instead of NVIDIA NIM
│   └── README.md
│
├── router_direct_classify/      # Direct classification baseline (no router)
│   ├── classify.py
│   └── generate_report.py
│
├── finetune/                    # Longformer fine-tuning pipeline
│   ├── train.py                 # Fine-tune regression head per bin (A/B/C/D)
│   ├── train_classifier.py      # Fine-tune bin classifier
│   ├── predict.py               # Inference with fine-tuned models
│   ├── prep_data.py             # Prepare training data
│   ├── evaluate.py              # Evaluate fine-tuned model
│   ├── CRAB_Training.py         # Full training + NIM-scoring pipeline
│   └── requirements.txt
│
├── sessions/                    # Historical batch inference scripts (session logs)
│   ├── session1/                # Initial 270-sample and 50-sample runs
│   ├── session2/                # Prompt variant v8
│   ├── session3/                # Prompt variant v9 + report v3
│   └── session4/                # Bin-then-score pipeline
│
└── reports/
    ├── final_report.tex         # LaTeX source of the evaluation report
    └── references.bib
```

---

## Setup

### Prerequisites

- Python 3.9+
- API keys set as environment variables:

```bash
export MISTRAL_API_KEY="your-mistral-api-key"
export NVIDIA_API_KEY="your-nvidia-nim-api-key"   # for NIM-based scripts
```

### Install dependencies

```bash
# Core evaluation scripts
pip install mistralai pandas

# Fine-tuning pipeline
cd finetune && pip install -r requirements.txt
```

---

## Data

The full datasets (`graded_causality.jsonl`, `pairwise_causality.jsonl`) are not tracked in this repo due to size (~40 MB combined). Contact the authors or refer to the original CRAB dataset release to obtain them.

Stratified test subsets are included in `data/test_sets/`.

---

## Running Evaluations

### Graded causality (Mistral)

```bash
python graded_causality.py \
  --model mistral-large \
  --prompt-name mcq_w_context \
  --data-path graded_causality.jsonl
```

### Pairwise causality (Mistral)

```bash
python pairwise_causality.py \
  --model mistral-large \
  --prompt-name pairwise_score_w_context \
  --data-path pairwise_causality.jsonl
```

### MoE pipeline (NVIDIA NIM)

```bash
# 1. Collect router training data
python moe/collect_router_data.py

# 2. Train the ML router
python moe/router_train.py

# 3. Run MoE evaluation
python moe/moe_pipeline.py --eval --router ml
```

### Fine-tuning (Longformer)

```bash
cd finetune
python prep_data.py          # prepare bin splits
python train.py              # fine-tune regression per bin
python train_classifier.py   # fine-tune bin classifier
python predict.py            # run inference
```

For local model data collection (no API key required):

```bash
cd local_llm
# See local_llm/README.md for Ollama setup
python collect_router_data_local.py
```

---

## Key Results

| Model | Task | Prompt | Accuracy |
|---|---|---|---|
| LLaMA-3.3-70B | Pairwise | pairwise_class_v2 | **66%** |
| LLaMA-4-Maverick | Pairwise | pairwise_class_v2 | 62% |
| Nemotron-253B | Pairwise | pairwise_class_v2 | 58% |
| MoE Router (ML) | Pairwise | mixed | 64% |

---

## Citation

If you use this evaluation framework, please cite the original CRAB dataset paper.
