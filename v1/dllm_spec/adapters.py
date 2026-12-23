"""Model/tokenizer loaders for the Fast-dLLM v1 backbones.

``v1/llada`` and ``v1/dream`` each ship a top-level ``model`` package, so the
two backbones must live in different processes (the benchmark runner launches
one model per process anyway).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

V1_ROOT = Path(__file__).resolve().parents[1]

LLADA_MASK_ID = 126336
DREAM_MASK_ID = 126336


def _prepend(path: Path) -> None:
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def load_llada(model_path: str, device: str = "cuda:0"):
    _prepend(V1_ROOT / "llada")
    from transformers import AutoTokenizer
    from model.modeling_llada import LLaDAModelLM

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = (
        LLaDAModelLM.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    return model, tokenizer


def load_dream(model_path: str, device: str = "cuda:0"):
    _prepend(V1_ROOT / "dream")
    from transformers import AutoTokenizer
    from model.modeling_dream import DreamModel

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = (
        DreamModel.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    return model, tokenizer


def load_model(kind: str, model_path: str, device: str = "cuda:0"):
    if kind == "llada":
        return load_llada(model_path, device)
    if kind in ("dream", "dream_base"):
        return load_dream(model_path, device)
    raise ValueError(f"unknown model kind {kind!r}")
