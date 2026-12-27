# Backfill

An LLM serving engine built from scratch in Python and PyTorch, to learn how serving engines work. It runs locally on Apple Silicon (MPS), with a configurable device for NVIDIA GPUs later. The first model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).

**Status:** setup is done. Only a Hugging Face baseline exists so far; milestone 1 is next.

## Roadmap

- [ ] **1. Own forward pass:** generate text with my own forward pass and sampling loop, matching Hugging Face greedy output
- [ ] **2. KV cache:** stop recomputing earlier tokens at every step
- [ ] **3. Streaming API and request queue**
- [ ] **4. Continuous batching:** let requests join and leave a running batch
- [ ] **5. Load testing**, then paged cache memory and prefix caching

## Setup

Requires Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python generate.py    # the first run downloads the model (about 1.5 GB) to .cache/
pytest
```
