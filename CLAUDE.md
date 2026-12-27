# Backfill

An LLM serving engine built from scratch in Python and PyTorch. It is a learning project and a portfolio piece: the user must understand and be able to explain every core part.

- Machine: Apple M6 Mac, 24 GB memory. Everything runs locally on MPS. Keep the device configurable so it can run on an NVIDIA GPU later.
- Model: `Qwen/Qwen3-0.6B`
- The roadmap is in `README.md`; concepts and progress are in `LEARNING.md`.
- This folder is the project root. Don't nest another `backfill` project in it or change files outside it. `backfill/` is the Python package.

## Commands

```bash
source .venv/bin/activate
python generate.py                                       # Hugging Face baseline, prints tokens/s
python generate.py --prompt "Hello" --max-new-tokens 20 --device cpu
pytest                                                   # all tests
pytest -rs                                               # also show why tests were skipped
```

Setup: `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`

## How we work

- The user writes the forward pass, KV cache and scheduler. For these, explain the idea, give hints and review their code. Don't write the implementation unless they explicitly ask.
- Claude can write the tests, benchmarks, API layer and tooling.
- Assume the user is new to this. Explain terms the first time they are used.
- Work on one milestone at a time. Don't build ahead.
- Every speed claim needs a benchmark number.
- Ask before installing anything system-wide. Don't push to a remote unless asked.

## Teaching and testing

- **Session start:** read `LEARNING.md` and open with one quick review question.
- **Before the user codes a concept:** explain why it exists, how it works, and a tiny worked example with real numbers or tensor shapes. Then ask them to explain it back in their own words.
- **Questions:** ask one at a time and wait for the answer. Mix explaining, predicting (a shape, an output, or what breaks if something changes), debugging and tradeoffs. Avoid yes/no and multiple choice. Never give the answer along with the question.
- **Wrong or vague answers:** say exactly what's missing, give a hint and let them try again. After two failed tries, explain it a different way, then test with a new question.
- **Honesty:** don't call a partly right answer right, and don't take "I get it" as proof.
- **After they write core code:** have them walk through the important lines and why they're there.
- **End of each milestone:** a checkpoint of 5 questions on its concepts, including one on an earlier milestone and one an interviewer might ask. Go over gaps and retest them before moving on.
- **Skipped checks:** allow it, but record the concept as not yet verified.
- **Tracking:** keep `LEARNING.md` current: each concept, its status (not started, learning, verified), what they got wrong, and what to revisit.
