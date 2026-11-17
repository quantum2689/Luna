"""Optional PyTorch twin of the NumPy model.

Same architecture, same checkpoint format: train here on a GPU, generate with
the NumPy model (or the other way round). NumPy stores linear weights as
(in, out) and computes x @ W; torch.nn.Linear stores (out, in), hence the
transposes below.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import positional_encoding


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        C = config.n_embd
        self.n_head = config.n_head
        self.q_proj = nn.Linear(C, C, bias=False)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)
        self.c_proj = nn.Linear(C, C, bias=False)
        self.dropout = config.dropout

    def forward(self, x):
        B, T, C = x.shape
        split = lambda t: t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x)),
            dropout_p=self.dropout if self.training else 0.0, is_causal=True,
        )
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.relu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.ma = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.ffwd = FeedForward(config)

    def forward(self, x):
        x = x + self.ma(self.ln1(x))
        return x + self.ffwd(self.ln2(x))


class TorchGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.register_buffer("pe", torch.from_numpy(positional_encoding(config.block_size, config.n_embd)))
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        x = self.tok_emb(idx) + self.pe[: idx.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.lm_head(x)

    def _tensors(self):
        """checkpoint name -> (tensor, stored transposed?)"""
        t = {"embedding": (self.tok_emb.weight, False), "lm_head": (self.lm_head.weight, True)}
        for i, b in enumerate(self.blocks):
            t.update({
                f"b{i}_w1": (b.ffwd.fc1.weight, True), f"b{i}_b1": (b.ffwd.fc1.bias, False),
                f"b{i}_w2": (b.ffwd.fc2.weight, True), f"b{i}_b2": (b.ffwd.fc2.bias, False),
                f"b{i}_wo": (b.ma.c_proj.weight, True),
                f"b{i}_wq": (b.ma.q_proj.weight, True),
                f"b{i}_wk": (b.ma.k_proj.weight, True),
                f"b{i}_wv": (b.ma.v_proj.weight, True),
                f"b{i}_ln1_gamma": (b.ln1.weight, False), f"b{i}_ln1_beta": (b.ln1.bias, False),
                f"b{i}_ln2_gamma": (b.ln2.weight, False), f"b{i}_ln2_beta": (b.ln2.bias, False),
            })
        return t

    def numpy_state(self):
        """Weights in the layout of luna.GPT.state_dict()."""
        return {
            name: (w.detach().T if transposed else w.detach()).cpu().numpy().astype(np.float32)
            for name, (w, transposed) in self._tensors().items()
        }

    @torch.no_grad()
    def load_numpy_state(self, state):
        for name, (w, transposed) in self._tensors().items():
            value = torch.from_numpy(np.ascontiguousarray(state[name], dtype=np.float32))
            w.copy_(value.T if transposed else value)


class TorchBackend:
    name = "torch"

    def __init__(self, config, seed=None, weight_decay=1e-2, state=None):
        if seed is not None:
            torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = TorchGPT(config).to(self.device)
        if state is not None:
            self.model.load_numpy_state(state)
        decay = [p for p in self.model.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.model.parameters() if p.dim() < 2]
        self.optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=3e-4, betas=(0.9, 0.999), eps=1e-8,
        )

    def _loss(self, x, y):
        x = torch.from_numpy(np.ascontiguousarray(x)).long().to(self.device)
        y = torch.from_numpy(np.ascontiguousarray(y)).long().to(self.device)
        logits = self.model(x)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    def train_step(self, x, y, lr, clip):
        self.model.train()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        loss = self._loss(x, y)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def eval_loss(self, x, y):
        self.model.eval()
        return self._loss(x, y).item()

    def state_dict(self):
        return self.model.numpy_state()

    def num_parameters(self):
        return sum(p.numel() for p in self.model.parameters())
