"""Check generation against Hugging Face.

The baseline test runs now. The other two skip until backfill/model.py defines:

    load_model(device, dtype) -> model
        model(input_ids) returns logits of shape (1, sequence_length, vocab_size)
    generate(model, input_ids, max_new_tokens, eos_ids) -> list[int]
        greedy generation, returning only the new token ids

Each test skips only while its function is missing. If model.py exists but is
broken, the tests fail.
"""

import importlib
import importlib.util

import pytest
import torch

from backfill.config import pick_device
from generate import get_eos_ids, greedy_generate, load_hf

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village by the sea,",
]
NEW_TOKENS = 20
DTYPE = torch.float32


def require(name: str):
    """Return a function from backfill/model.py, or skip if it isn't written yet."""
    if importlib.util.find_spec("backfill.model") is None:
        pytest.skip("backfill/model.py does not exist yet")
    module = importlib.import_module("backfill.model")
    if not hasattr(module, name):
        pytest.skip(f"backfill/model.py does not define {name}() yet")
    return getattr(module, name)


@pytest.fixture(scope="module")
def device():
    return pick_device()


@pytest.fixture(scope="module")
def hf(device):
    return load_hf(device, DTYPE)


@pytest.fixture(scope="module")
def my_model(device):
    return require("load_model")(device, DTYPE)


@pytest.fixture(params=PROMPTS)
def input_ids(request, hf, device):
    tokenizer, _ = hf
    return tokenizer(request.param, return_tensors="pt").input_ids.to(device)


def test_baseline_matches_hf_generate(hf, input_ids):
    """The loop in generate.py agrees with Hugging Face's own generate()."""
    _, model = hf
    output = model.generate(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        max_new_tokens=NEW_TOKENS,
        do_sample=False,
    )
    expected = output[0, input_ids.shape[1] :].tolist()
    assert greedy_generate(model, input_ids, NEW_TOKENS, get_eos_ids(model)) == expected


def test_my_logits_match_hf(my_model, hf, input_ids):
    _, model = hf
    with torch.inference_mode():
        expected = model(input_ids, use_cache=False).logits
        actual = my_model(input_ids)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-3)


def test_my_greedy_tokens_match_hf(my_model, hf, input_ids):
    generate = require("generate")
    _, model = hf
    eos_ids = get_eos_ids(model)
    expected = greedy_generate(model, input_ids, NEW_TOKENS, eos_ids)
    assert generate(my_model, input_ids, NEW_TOKENS, eos_ids) == expected
