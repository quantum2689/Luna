"""Luna - a really tiny LLM, written from scratch in NumPy.

    from luna import load_checkpoint, generate
    model, tok = load_checkpoint()
    print(tok.decode(generate_ids(model, tok.encode("ROMEO:"), 200, seed=0)))
"""

from .config import PRESETS, Config
from .checkpoint import DEFAULT_WEIGHTS, load_checkpoint, save_checkpoint
from .generate import generate, generate_ids, generate_text
from .model import GPT, KVCache, cross_entropy, positional_encoding, softmax
from .optim import AdamW
from .tokenizer import BPETokenizer, CharTokenizer

__version__ = "0.2.0"

__all__ = [
    "AdamW",
    "BPETokenizer",
    "CharTokenizer",
    "Config",
    "DEFAULT_WEIGHTS",
    "GPT",
    "KVCache",
    "PRESETS",
    "cross_entropy",
    "generate",
    "generate_ids",
    "generate_text",
    "load_checkpoint",
    "positional_encoding",
    "save_checkpoint",
    "softmax",
]
