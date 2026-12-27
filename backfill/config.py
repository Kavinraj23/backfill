"""Shared settings: which model, where its files live, and which device to use.

Import this before `transformers`, which reads HF_HOME when it is imported.
"""

import os
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen3-0.6B"

# Keep model downloads inside the project, unless HF_HOME is already set.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))


def pick_device(name: str | None = None) -> torch.device:
    """Use the named device, or the best one available: cuda, then mps, then cpu."""
    if name is None:
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    return torch.device(name)
