"""Model hyperparameters."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    vocab_size: int = 65    # char-level tiny Shakespeare
    block_size: int = 256   # maximum context length
    n_embd: int = 384       # embedding width
    n_head: int = 6         # attention heads per block
    n_layer: int = 6        # transformer blocks
    dropout: float = 0.2

    def __post_init__(self):
        if self.n_embd % self.n_head:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")

    def to_dict(self):
        return asdict(self)

    def replace(self, **changes):
        return Config(**{**self.to_dict(), **changes})


# "luna" is the size of the shipped checkpoint (~10.7M parameters).
# "small" and "tiny" train on a laptop CPU with the pure NumPy backend.
PRESETS = {
    "luna": Config(),
    "small": Config(block_size=128, n_embd=128, n_head=4, n_layer=4, dropout=0.1),
    "tiny": Config(block_size=64, n_embd=64, n_head=4, n_layer=2, dropout=0.0),
}
