"""AdamW, gradient clipping and the learning-rate schedule."""

import math

import numpy as np


class AdamW:
    def __init__(self, params, lr=3e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=1e-2):
        self.params = params  # name -> Param
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {name: np.zeros_like(p.data) for name, p in params.items()}
        self.v = {name: np.zeros_like(p.data) for name, p in params.items()}
        self.t = 0

    def step(self, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        # bias-corrected step size
        lr_t = lr * math.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t)
        for name, p in self.params.items():
            g = p.grad
            m, v = self.m[name], self.v[name]
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)
            # decoupled weight decay: matrices only, not biases / norms
            if p.decay and self.weight_decay > 0:
                p.data -= lr * self.weight_decay * p.data
            p.data -= lr_t * m / (np.sqrt(v) + self.eps)


def clip_grad_norm(params, max_norm):
    """Scale all gradients so their global L2 norm is at most max_norm."""
    total = math.sqrt(sum(float(np.vdot(p.grad, p.grad)) for p in params.values()))
    if max_norm and total > max_norm:
        for p in params.values():
            p.grad *= max_norm / total
    return total


def lr_at(step, total_steps, base_lr, warmup=0, min_ratio=0.1):
    """Linear warmup, then cosine decay down to min_ratio * base_lr."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))
