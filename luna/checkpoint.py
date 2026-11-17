"""Saving and loading models.

A checkpoint is a plain .npz of weight arrays plus one `__meta__` entry: a JSON
string holding the model config and the tokenizer. Checkpoints written by the
original scripts have no `__meta__`; for those the config is read off the
array shapes and the tiny-Shakespeare character vocabulary is assumed.
"""

import json
import os
import re

import numpy as np

from .config import Config
from .model import GPT
from .tokenizer import CharTokenizer, tokenizer_from_dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(ROOT, "model", "weights.npz")
META_KEY = "__meta__"


def save_checkpoint(path, state, config, tokenizer, extra=None):
    """state: name -> array (GPT.state_dict() or the torch backend's)."""
    meta = {"config": config.to_dict(), "tokenizer": tokenizer.to_dict(), **(extra or {})}
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    tmp = path + ".tmp.npz"
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in state.items()}
    np.savez(tmp, **arrays, **{META_KEY: np.array(json.dumps(meta))})
    os.replace(tmp, path)  # never leave a half-written checkpoint behind


def _infer_config(data):
    vocab_size, n_embd = data["embedding"].shape
    n_layer = 1 + max(int(m.group(1)) for m in (re.match(r"b(\d+)_w1$", k) for k in data.files) if m)
    heads = [int(m.group(1)) for m in (re.match(r"b0_h(\d+)_wq$", k) for k in data.files) if m]
    n_head = 1 + max(heads) if heads else Config().n_head
    return Config(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head, n_layer=n_layer)


def _merge_heads(state, config):
    """The original scripts stored every attention head on its own
    (b0_h0_wq, b0_h1_wq, ...); the model keeps one matrix per projection."""
    for i in range(config.n_layer):
        for kind in ("wq", "wk", "wv"):
            heads = [f"b{i}_h{j}_{kind}" for j in range(config.n_head)]
            if all(h in state for h in heads):
                merged = np.concatenate([state.pop(h) for h in heads], axis=1)
                state.setdefault(f"b{i}_{kind}", merged)
    return state


def read_checkpoint(path=DEFAULT_WEIGHTS):
    """-> (state dict of arrays, Config, tokenizer, meta dict)"""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No weights at '{path}'. Train a model first, e.g.  python -m luna train --preset tiny"
        )
    with np.load(path) as data:
        if META_KEY in data.files:
            meta = json.loads(str(data[META_KEY]))
            config = Config(**meta["config"])
            tokenizer = tokenizer_from_dict(meta["tokenizer"])
        else:
            meta = {}
            config = _infer_config(data)
            tokenizer = CharTokenizer()
            if tokenizer.vocab_size != config.vocab_size:
                raise ValueError(
                    f"'{path}' has a vocabulary of {config.vocab_size} tokens but stores no tokenizer; "
                    "it was not trained on tiny Shakespeare characters"
                )
        state = {k: data[k] for k in data.files if k != META_KEY}
    return _merge_heads(state, config), config, tokenizer, meta


def load_checkpoint(path=DEFAULT_WEIGHTS, dtype=np.float32):
    """-> (GPT in eval mode, tokenizer)"""
    state, config, tokenizer, _ = read_checkpoint(path)
    model = GPT(config, dtype=dtype)
    model.load_state_dict(state)
    return model.eval(), tokenizer
