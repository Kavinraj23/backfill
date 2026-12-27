"""Baseline: greedy generation with the Hugging Face model and no KV cache.

Every step re-runs the model on the whole sequence so far. That is wasteful on
purpose: it is the starting point later milestones are measured against.
"""

import argparse
import time

import torch

from backfill.config import MODEL_ID, pick_device  # before transformers: sets HF_HOME
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_hf(device: torch.device, dtype: torch.dtype = torch.float32):
    """Return the Hugging Face tokenizer and model, ready for inference."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype)
    return tokenizer, model.to(device).eval()


def get_eos_ids(model) -> set[int]:
    """Return the token ids that mean "stop generating"."""
    eos = model.generation_config.eos_token_id
    return set(eos) if isinstance(eos, list) else {eos}


@torch.inference_mode()
def greedy_generate(model, input_ids, max_new_tokens: int, eos_ids: set[int]) -> list[int]:
    """Generate one token at a time. input_ids has shape (1, prompt_length)."""
    new_ids = []
    for _ in range(max_new_tokens):
        # Shape (1, sequence_length, vocab_size): a score for every vocabulary
        # token at every position.
        logits = model(input_ids, use_cache=False).logits

        # Only the last position predicts the token that comes next.
        # .item() also waits for the GPU to finish, so timings are real.
        next_id = logits[0, -1].argmax().item()
        new_ids.append(next_id)
        if next_id in eos_ids:
            break

        # Append the token, so the next step processes a longer sequence.
        next_column = torch.tensor([[next_id]], device=input_ids.device)
        input_ids = torch.cat([input_ids, next_column], dim=1)
    return new_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

    device = pick_device(args.device)
    tokenizer, model = load_hf(device)
    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids.to(device)
    eos_ids = get_eos_ids(model)

    # The first run includes one-time GPU setup, so do a short one untimed.
    greedy_generate(model, input_ids, 2, eos_ids)

    start = time.perf_counter()
    new_ids = greedy_generate(model, input_ids, args.max_new_tokens, eos_ids)
    seconds = time.perf_counter() - start

    print(args.prompt + tokenizer.decode(new_ids, skip_special_tokens=True))
    print(
        f"\n{len(new_ids)} tokens in {seconds:.2f} s = {len(new_ids) / seconds:.1f} tokens/s"
        f" ({device}, {model.dtype}, {input_ids.shape[1]} prompt tokens, no KV cache)"
    )


if __name__ == "__main__":
    main()
