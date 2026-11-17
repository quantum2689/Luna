"""Training loop shared by the NumPy backend (from scratch, CPU) and the
optional PyTorch backend (same model, GPU)."""

import os
import time

import numpy as np

from .checkpoint import ROOT, read_checkpoint, save_checkpoint
from .config import PRESETS
from .generate import generate_text
from .model import GPT, cross_entropy
from .optim import AdamW, clip_grad_norm, lr_at
from .tokenizer import BPETokenizer, CharTokenizer

DEFAULT_DATA = os.path.join(ROOT, "input.txt")


class NumpyBackend:
    name = "numpy"

    def __init__(self, config, seed=None, weight_decay=1e-2, state=None):
        self.model = GPT(config, seed=seed)
        if state is not None:
            self.model.load_state_dict(state)
        self.params = self.model.named_parameters()
        self.optimizer = AdamW(self.params, weight_decay=weight_decay)
        self.device = "cpu"

    def train_step(self, x, y, lr, clip):
        self.model.train()
        loss, dlogits = cross_entropy(self.model.forward(x), y)
        self.model.backward(dlogits)
        clip_grad_norm(self.params, clip)
        self.optimizer.step(lr)
        return loss

    def eval_loss(self, x, y):
        self.model.eval()
        return cross_entropy(self.model.forward(x), y)[0]

    def state_dict(self):
        return self.model.state_dict()

    def num_parameters(self):
        return self.model.num_parameters()


def make_backend(name, config, seed=None, weight_decay=1e-2, state=None):
    if name == "numpy":
        return NumpyBackend(config, seed, weight_decay, state)
    if name == "torch":
        try:
            from .torch_backend import TorchBackend
        except ImportError as e:
            raise SystemExit(f"The torch backend needs PyTorch ({e}). Use --backend numpy or install torch.")
        return TorchBackend(config, seed, weight_decay, state)
    raise ValueError(f"unknown backend: {name!r}")


def get_batch(data, batch_size, block_size, rng):
    """Random windows of the token stream; targets are the inputs shifted by one."""
    ix = rng.integers(0, len(data) - block_size - 1, size=batch_size)
    window = ix[:, None] + np.arange(block_size + 1)
    chunk = data[window]
    return chunk[:, :-1], chunk[:, 1:]


def train(
    data_path=DEFAULT_DATA,
    out=None,
    preset="tiny",
    config=None,
    backend="numpy",
    tokenizer="char",
    vocab_size=512,
    steps=500,
    batch_size=32,
    lr=3e-4,
    warmup=None,
    weight_decay=1e-2,
    clip=1.0,
    eval_interval=100,
    eval_batches=8,
    log_interval=10,
    init_from=None,
    seed=1337,
    sample_tokens=200,
    log=print,
):
    """Train a model and write a checkpoint. Returns (path, final val loss)."""
    out = out or os.path.join(ROOT, "model", f"{preset}.npz")
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()

    state = None
    if init_from:
        state, config, tok, _ = read_checkpoint(init_from)
        log(f"continuing from {init_from}")
    else:
        if tokenizer == "bpe":
            log(f"learning a BPE vocabulary of {vocab_size} tokens...")
            tok = BPETokenizer.train(text, vocab_size, verbose=True)
        else:
            tok = CharTokenizer.from_text(text)
        config = (config or PRESETS[preset]).replace(vocab_size=tok.vocab_size)

    data = np.array(tok.encode(text), dtype=np.int32)
    split = int(0.9 * len(data))  # first 90% is train, the rest validation
    splits = {"train": data[:split], "val": data[split:]}
    if len(splits["val"]) <= config.block_size + 1:
        raise SystemExit(f"'{data_path}' is too short for a context of {config.block_size} tokens")

    rng = np.random.default_rng(seed)
    be = make_backend(backend, config, seed, weight_decay, state)
    warmup = min(100, steps // 10) if warmup is None else warmup
    log(
        f"{be.num_parameters() / 1e6:.2f}M parameters | {be.name} on {be.device} | "
        f"{len(data):,} tokens, vocab {tok.vocab_size} | "
        f"{config.n_layer} layers, {config.n_head} heads, width {config.n_embd}, context {config.block_size}"
    )

    def estimate(split_name):
        losses = [be.eval_loss(*get_batch(splits[split_name], batch_size, config.block_size, rng))
                  for _ in range(eval_batches)]
        return float(np.mean(losses))

    def checkpoint(step, val_loss):
        save_checkpoint(out, be.state_dict(), config, tok,
                        {"step": step, "val_loss": val_loss, "backend": be.name})

    val_loss = None
    start = last = time.perf_counter()
    last_step = 0
    for step in range(steps):
        if eval_interval and step % eval_interval == 0 and step > 0:
            val_loss = estimate("val")
            log(f"step {step:5d} | train loss {estimate('train'):.4f} | val loss {val_loss:.4f} | saved {os.path.relpath(out)}")
            checkpoint(step, val_loss)
            last, last_step = time.perf_counter(), step
        x, y = get_batch(splits["train"], batch_size, config.block_size, rng)
        step_lr = lr_at(step, steps, lr, warmup)
        loss = be.train_step(x, y, step_lr, clip)
        if not np.isfinite(loss):
            raise SystemExit(f"loss became {loss} at step {step}; try a lower --lr")
        if log_interval and (step % log_interval == 0 or step == steps - 1):
            now = time.perf_counter()
            per_step = (now - last) / max(1, step + 1 - last_step)
            last, last_step = now, step + 1
            log(f"step {step:5d} | loss {loss:.4f} | lr {step_lr:.2e} | {per_step * 1000:.0f} ms/step")

    val_loss = estimate("val")
    checkpoint(steps, val_loss)
    log(f"done in {time.perf_counter() - start:.0f}s | val loss {val_loss:.4f} | saved {os.path.relpath(out)}")

    if sample_tokens:
        model = GPT(config)
        model.load_state_dict(be.state_dict())
        log("--- sample ---")
        log(generate_text(model.eval(), tok, "\n", sample_tokens, seed=seed).strip("\n"))
    return out, val_loss
