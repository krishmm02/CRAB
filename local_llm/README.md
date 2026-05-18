# Local LLM Router Data Collection

Run `collect_router_data_local.py` to gather 300 router training samples
using a **local Ollama model** — no API keys, no rate limits.

---

## Why this folder exists

`moe/collect_router_data.py` hits the NVIDIA NIM API for 900 calls
(3 models × 300 samples). NIM rate-limits that volume. This folder
replaces the cloud calls with a locally-running model via Ollama.

---

## Setup (one time)

### 1. Install Ollama
Download and install from: https://ollama.com/download

Ollama runs as a background service automatically after install.

### 2. Pull a model

Recommended models (pick one based on your hardware):

| Model | RAM needed | Quality | Speed |
|---|---|---|---|
| `llama3.2` | 4 GB | Good | Fast |
| `llama3.1:8b` | 8 GB | Better | Medium |
| `mistral` | 8 GB | Better | Medium |
| `llama3.3:70b` | 48 GB | Best | Slow |

```
ollama pull llama3.2
```

### 3. Install Python dependency

```
pip install openai
```

---

## Running

All commands run from the `local_llm/` folder:

```bash
# Full run (300 samples) — takes 30-60 min depending on model/hardware
python collect_router_data_local.py

# Quick test run (40 samples)
python collect_router_data_local.py --n 10

# Use a specific model
python collect_router_data_local.py --model llama3.1:8b

# Resume interrupted run (auto-skips already-done samples)
python collect_router_data_local.py
```

Output goes to: `../data/results/router_local/router_local_<modelname>.jsonl`

---

## After collecting data

Once the run finishes, retrain the router with the expanded dataset:

```bash
cd ../moe
PYTHONUTF8=1 python router_train.py --extended
```

Then re-evaluate:

```bash
python moe_pipeline.py --eval --router ml
```

---

## Troubleshooting

**"Cannot connect to Ollama"**
- Make sure Ollama is installed and running: open a terminal and run `ollama list`
- If it's not running, start it: `ollama serve`

**Slow responses**
- Smaller models are faster: use `llama3.2` (3B) instead of 8B/70B
- Close other apps to free RAM

**Bad predictions (all same class)**
- The local model may be weaker than NIM models — this is expected
- Use `llama3.1:8b` or `mistral` for better quality
- Even noisy labels help the router learn; run all 300 samples

**"Model not found"**
- Run `ollama pull <modelname>` first
