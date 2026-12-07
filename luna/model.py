"""The Luna GPT, in NumPy, with hand-written backward passes.

Architecture (decoder-only transformer, pre-norm):

    tokens -> embedding + fixed sinusoidal positions
           -> n_layer x [ x + attention(layernorm(x)) ; x + mlp(layernorm(x)) ]
           -> linear head -> logits

Every layer has `forward` and `backward`. `forward` remembers what `backward`
needs; `backward` takes the gradient of the loss with respect to the layer's
output, stores the gradients of its parameters in `Param.grad` and returns the
gradient with respect to its input.

For text generation there is a second, stateless path: `GPT.step` feeds only
the new tokens and reuses the keys and values of earlier tokens from a
`KVCache`, so producing a token costs O(context) instead of O(context^2).
"""

import numpy as np

from .config import Config


class Param:
    """A trainable array and its gradient."""

    __slots__ = ("data", "grad", "decay")

    def __init__(self, data, decay=True):
        self.data = data
        self.grad = None
        self.decay = decay  # weight decay applies to matrices, not biases / norms


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)  # numerical stability
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def softmax_backward(y, dy):
    """Gradient through y = softmax(x) along the last axis."""
    return y * (dy - np.sum(dy * y, axis=-1, keepdims=True))


def cross_entropy(logits, targets):
    """Mean cross-entropy over all positions, and its gradient w.r.t. logits."""
    V = logits.shape[-1]
    flat = logits.reshape(-1, V)
    t = targets.reshape(-1)
    n = np.arange(t.size)
    shifted = flat - flat.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    loss = -log_probs[n, t].mean()
    dlogits = np.exp(log_probs)
    dlogits[n, t] -= 1.0
    dlogits /= t.size
    return float(loss), dlogits.reshape(logits.shape)


def positional_encoding(block_size, n_embd, step=1.0491, dtype=np.float32):
    """Luna's fixed sinusoidal positions: slot pairs (sin, cos) whose
    wavelength grows by `step` from one pair to the next."""
    pos = np.arange(block_size, dtype=np.float64)[:, None]
    slot = np.arange(n_embd)
    angle = pos / step ** (slot // 2)
    return np.where(slot % 2 == 0, np.sin(angle), np.cos(angle)).astype(dtype)


def _layernorm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * ((x - mean) / np.sqrt(var + eps)) + beta


class Embedding:
    def __init__(self, config, rng, dtype):
        self.weight = Param((rng.standard_normal((config.vocab_size, config.n_embd)) * 0.02).astype(dtype))
        self.pe = positional_encoding(config.block_size, config.n_embd, dtype=dtype)

    def forward(self, idx):
        self.idx = idx
        return self.weight.data[idx] + self.pe[: idx.shape[-1]]

    def backward(self, dout):
        grad = np.zeros_like(self.weight.data)
        np.add.at(grad, self.idx, dout)
        self.weight.grad = grad


class Dropout:
    def __init__(self, p):
        self.p = p
        self.mask = None

    def forward(self, x, training, rng):
        if not training or self.p == 0.0:
            self.mask = None
            return x
        self.mask = ((rng.random(x.shape) >= self.p) / (1.0 - self.p)).astype(x.dtype)
        return x * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class LayerNorm:
    def __init__(self, n_embd, dtype):
        self.eps = 1e-5
        self.gamma = Param(np.ones(n_embd, dtype=dtype), decay=False)
        self.beta = Param(np.zeros(n_embd, dtype=dtype), decay=False)

    def forward(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt(var + self.eps)
        self.xhat = (x - mean) * self.inv_std
        return self.gamma.data * self.xhat + self.beta.data

    def backward(self, dout):
        N = self.xhat.shape[-1]
        self.gamma.grad = (dout * self.xhat).reshape(-1, N).sum(0)
        self.beta.grad = dout.reshape(-1, N).sum(0)
        dxhat = dout * self.gamma.data
        return (self.inv_std / N) * (
            N * dxhat
            - dxhat.sum(-1, keepdims=True)
            - self.xhat * (dxhat * self.xhat).sum(-1, keepdims=True)
        )


class MultiHeadAttention:
    """Causal self-attention. All heads live in one (n_embd, n_embd) matrix
    per projection; head h owns columns [h*head_size, (h+1)*head_size)."""

    def __init__(self, config, rng, dtype):
        C = config.n_embd
        self.n_head = config.n_head
        self.head_size = C // config.n_head
        self.scale = self.head_size ** -0.5  # a Python float, so float32 stays float32
        init = lambda: Param((rng.standard_normal((C, C)) * 0.02).astype(dtype))
        self.wq, self.wk, self.wv, self.wo = init(), init(), init(), init()
        self.dropout = Dropout(config.dropout)
        # 0 where a position may look, -inf where it would see the future
        self.mask = np.triu(np.full((config.block_size, config.block_size), -np.inf, dtype=dtype), k=1)

    def _split(self, x):  # (B, T, C) -> (B, n_head, T, head_size)
        B, T, _ = x.shape
        return x.reshape(B, T, self.n_head, self.head_size).transpose(0, 2, 1, 3)

    def _join(self, x):  # (B, n_head, T, head_size) -> (B, T, C)
        B, _, T, _ = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, -1)

    def forward(self, x, training, rng):
        T = x.shape[1]
        q = self._split(x @ self.wq.data)
        k = self._split(x @ self.wk.data)
        v = self._split(x @ self.wv.data)
        att = softmax(q @ k.swapaxes(-2, -1) * self.scale + self.mask[:T, :T])
        att_d = self.dropout.forward(att, training, rng)
        y = self._join(att_d @ v)
        self.cache = (x, q, k, v, att, att_d, y)
        return y @ self.wo.data

    def backward(self, dout):
        x, q, k, v, att, att_d, y = self.cache
        C = x.shape[-1]
        x2 = x.reshape(-1, C)
        self.wo.grad = y.reshape(-1, C).T @ dout.reshape(-1, C)
        dy = self._split(dout @ self.wo.data.T)
        dv = att_d.swapaxes(-2, -1) @ dy
        datt = self.dropout.backward(dy @ v.swapaxes(-2, -1))
        dscore = softmax_backward(att, datt) * self.scale
        dq = self._join(dscore @ k).reshape(-1, C)
        dk = self._join(dscore.swapaxes(-2, -1) @ q).reshape(-1, C)
        dv = self._join(dv).reshape(-1, C)
        self.wq.grad = x2.T @ dq
        self.wk.grad = x2.T @ dk
        self.wv.grad = x2.T @ dv
        dx = dq @ self.wq.data.T + dk @ self.wk.data.T + dv @ self.wv.data.T
        return dx.reshape(x.shape)


class FeedForward:
    def __init__(self, config, rng, dtype):
        C = config.n_embd
        self.w1 = Param((rng.standard_normal((C, 4 * C)) * 0.02).astype(dtype))
        self.b1 = Param(np.zeros(4 * C, dtype=dtype), decay=False)
        self.w2 = Param((rng.standard_normal((4 * C, C)) * 0.02).astype(dtype))
        self.b2 = Param(np.zeros(C, dtype=dtype), decay=False)
        self.dropout = Dropout(config.dropout)

    def forward(self, x, training, rng):
        self.x = x
        self.a = np.maximum(0, x @ self.w1.data + self.b1.data)  # ReLU
        return self.dropout.forward(self.a @ self.w2.data + self.b2.data, training, rng)

    def backward(self, dout):
        C, F = self.w1.data.shape
        dz = self.dropout.backward(dout).reshape(-1, C)
        a = self.a.reshape(-1, F)
        self.w2.grad = a.T @ dz
        self.b2.grad = dz.sum(0)
        da = (dz @ self.w2.data.T) * (a > 0)
        self.w1.grad = self.x.reshape(-1, C).T @ da
        self.b1.grad = da.sum(0)
        return (da @ self.w1.data.T).reshape(self.x.shape)


class Block:
    def __init__(self, config, rng, dtype):
        self.ln1 = LayerNorm(config.n_embd, dtype)
        self.ma = MultiHeadAttention(config, rng, dtype)
        self.ln2 = LayerNorm(config.n_embd, dtype)
        self.ffwd = FeedForward(config, rng, dtype)

    def forward(self, x, training, rng):
        x = x + self.ma.forward(self.ln1.forward(x), training, rng)
        return x + self.ffwd.forward(self.ln2.forward(x), training, rng)

    def backward(self, dout):
        dx = dout + self.ln2.backward(self.ffwd.backward(dout))
        return dx + self.ln1.backward(self.ma.backward(dx))


class KVCache:
    """Keys and values of the tokens seen so far, one pair of arrays per block."""

    def __init__(self, config, dtype=np.float32):
        shape = (config.n_layer, config.n_head, config.block_size, config.n_embd // config.n_head)
        self.k = np.zeros(shape, dtype=dtype)
        self.v = np.zeros(shape, dtype=dtype)
        self.length = 0

    def reset(self):
        self.length = 0


class GPT:
    def __init__(self, config=None, seed=None, dtype=np.float32):
        self.config = config = config or Config()
        self.dtype = np.dtype(dtype)
        self.rng = np.random.default_rng(seed)
        self.training = False
        self.embedding = Embedding(config, self.rng, self.dtype)
        self.blocks = [Block(config, self.rng, self.dtype) for _ in range(config.n_layer)]
        self.lm_head = Param((self.rng.standard_normal((config.n_embd, config.vocab_size)) * 0.02).astype(self.dtype))

    # ---- parameters ------------------------------------------------------

    def named_parameters(self):
        """name -> Param. The names are the keys of the .npz checkpoint."""
        params = {"embedding": self.embedding.weight, "lm_head": self.lm_head}
        for i, b in enumerate(self.blocks):
            params.update({
                f"b{i}_w1": b.ffwd.w1, f"b{i}_b1": b.ffwd.b1,
                f"b{i}_w2": b.ffwd.w2, f"b{i}_b2": b.ffwd.b2,
                f"b{i}_wo": b.ma.wo,
                f"b{i}_wq": b.ma.wq, f"b{i}_wk": b.ma.wk, f"b{i}_wv": b.ma.wv,
                f"b{i}_ln1_gamma": b.ln1.gamma, f"b{i}_ln1_beta": b.ln1.beta,
                f"b{i}_ln2_gamma": b.ln2.gamma, f"b{i}_ln2_beta": b.ln2.beta,
            })
        return params

    def num_parameters(self):
        return sum(p.data.size for p in self.named_parameters().values())

    def state_dict(self):
        return {name: p.data for name, p in self.named_parameters().items()}

    def load_state_dict(self, state):
        params = self.named_parameters()
        missing = sorted(params.keys() - state.keys())
        if missing:
            raise KeyError(f"checkpoint has no weights for: {', '.join(missing)}")
        for name, p in params.items():
            value = state[name]
            if value.shape != p.data.shape:
                raise ValueError(f"shape mismatch for '{name}': checkpoint {value.shape}, model {p.data.shape}")
            p.data = np.ascontiguousarray(value, dtype=self.dtype)

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    # ---- training path ---------------------------------------------------

    def forward(self, idx):
        """idx: int array (B, T) -> logits (B, T, vocab_size)."""
        idx = np.asarray(idx)
        if idx.shape[-1] > self.config.block_size:
            raise ValueError(f"sequence length {idx.shape[-1]} exceeds block_size {self.config.block_size}")
        x = self.embedding.forward(idx)
        for block in self.blocks:
            x = block.forward(x, self.training, self.rng)
        self.x = x
        return x @ self.lm_head.data

    def backward(self, dlogits):
        """Backpropagate d(loss)/d(logits); fills Param.grad everywhere."""
        C = self.config.n_embd
        self.lm_head.grad = self.x.reshape(-1, C).T @ dlogits.reshape(-1, dlogits.shape[-1])
        dx = dlogits @ self.lm_head.data.T
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.embedding.backward(dx)

    # ---- generation path -------------------------------------------------

    def new_cache(self):
        return KVCache(self.config, self.dtype)

    def step(self, ids, cache, return_attention=False):
        """Feed new token ids (1-D) after the `cache.length` tokens already
        seen; returns the logits for what follows the last of them.

        With return_attention=True also returns, for that last position, the
        attention weights over the whole context as (n_layer, n_head, T).
        """
        ids = np.asarray(ids).reshape(-1)
        t0, n = cache.length, ids.size
        T = t0 + n
        if T > self.config.block_size:
            raise ValueError(f"context of {T} tokens exceeds block_size {self.config.block_size}")
        attention = []
        x = self.embedding.weight.data[ids] + self.embedding.pe[t0:T]
        for li, b in enumerate(self.blocks):
            ma, H, hs = b.ma, b.ma.n_head, b.ma.head_size
            h = _layernorm(x, b.ln1.gamma.data, b.ln1.beta.data)
            q = (h @ ma.wq.data).reshape(n, H, hs).transpose(1, 0, 2)
            cache.k[li, :, t0:T] = (h @ ma.wk.data).reshape(n, H, hs).transpose(1, 0, 2)
            cache.v[li, :, t0:T] = (h @ ma.wv.data).reshape(n, H, hs).transpose(1, 0, 2)
            att = q @ cache.k[li, :, :T].transpose(0, 2, 1) * ma.scale  # (H, n, T)
            if n > 1:
                att = att + ma.mask[t0:T, :T]
            att = softmax(att)
            if return_attention:
                attention.append(att[:, -1, :])
            x = x + (att @ cache.v[li, :, :T]).transpose(1, 0, 2).reshape(n, -1) @ ma.wo.data
            h = _layernorm(x, b.ln2.gamma.data, b.ln2.beta.data)
            x = x + np.maximum(0, h @ b.ffwd.w1.data + b.ffwd.b1.data) @ b.ffwd.w2.data + b.ffwd.b2.data
        cache.length = T
        logits = x[-1] @ self.lm_head.data
        if return_attention:
            return logits, np.stack(attention)
        return logits
