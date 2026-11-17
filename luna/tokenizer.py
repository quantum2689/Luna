"""Tokenizers: character level (what the shipped weights use) and byte-pair encoding.

The character tokenizer follows Andrej Karpathy's ng-video-lecture
(https://github.com/karpathy/ng-video-lecture). Both tokenizers serialise to a
small dict so a checkpoint can carry its own vocabulary.
"""

import string

import numpy as np

# The 65 characters of tiny Shakespeare, in sorted order. Having them here means
# generation does not need to re-read the 1 MB dataset just to rebuild the vocab.
DEFAULT_CHARS = "\n !$&',-.3:;?" + string.ascii_uppercase + string.ascii_lowercase


class CharTokenizer:
    kind = "char"

    def __init__(self, chars=DEFAULT_CHARS):
        self.chars = list(chars)
        if len(set(self.chars)) != len(self.chars):
            raise ValueError("duplicate characters in vocabulary")
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s, errors="skip"):
        """String -> list of ids. Characters outside the vocabulary are dropped
        (errors="skip") or raise ValueError (errors="strict")."""
        if errors == "strict":
            unknown = sorted(set(s) - self.stoi.keys())
            if unknown:
                raise ValueError(f"characters not in vocabulary: {unknown!r}")
        return [self.stoi[c] for c in s if c in self.stoi]

    def unknown(self, s):
        """Characters of `s` that encode() would drop."""
        return sorted(set(s) - self.stoi.keys())

    def decode(self, ids):
        return "".join(self.chars[int(i)] for i in ids)

    def token_text(self, i):
        return self.chars[int(i)]

    def to_dict(self):
        return {"kind": self.kind, "chars": "".join(self.chars)}


def merge_pair(ids, a, b, new):
    """Replace every occurrence of the adjacent pair (a, b) in `ids` with `new`.

    Matches are taken greedily left to right, so with a == b the run
    [a, a, a] becomes [new, a], exactly like the classic Python loop.
    """
    if len(ids) < 2:
        return ids
    idx = np.flatnonzero((ids[:-1] == a) & (ids[1:] == b))
    if idx.size == 0:
        return ids
    if a == b and idx.size > 1:
        # Overlapping matches form runs of consecutive indices; keep every
        # second match within each run.
        breaks = np.flatnonzero(np.diff(idx) != 1) + 1
        run_start = np.zeros(idx.size, dtype=np.int64)
        run_start[breaks] = breaks
        run_start = np.maximum.accumulate(run_start)
        idx = idx[(np.arange(idx.size) - run_start) % 2 == 0]
    out = ids.copy()
    out[idx] = new
    keep = np.ones(len(ids), dtype=bool)
    keep[idx + 1] = False
    return out[keep]


class BPETokenizer:
    """Byte-pair encoding on top of a character vocabulary.

    Token ids 0..len(chars)-1 are single characters; every merge adds one new
    id for the most frequent adjacent pair. Training and encoding are
    vectorised with NumPy, so learning a few hundred merges over tiny
    Shakespeare takes seconds.
    """

    kind = "bpe"

    def __init__(self, chars, merges=()):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.vocab = list(self.chars)
        for a, b in self.merges:
            self.vocab.append(self.vocab[a] + self.vocab[b])

    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        chars = sorted(set(text))
        base = len(chars)
        if vocab_size < base:
            raise ValueError(f"vocab_size must be at least the number of characters ({base})")
        stoi = {ch: i for i, ch in enumerate(chars)}
        ids = np.fromiter((stoi[c] for c in text), dtype=np.int32, count=len(text))
        merges = []
        for new in range(base, vocab_size):
            if len(ids) < 2:
                break
            # Count adjacent pairs by packing each pair into one integer.
            codes = ids[:-1].astype(np.int64) * new + ids[1:]
            if new * new <= 1 << 24:
                counts = np.bincount(codes, minlength=new * new)
                best = int(counts.argmax())
                count = int(counts[best])
            else:
                values, freq = np.unique(codes, return_counts=True)
                top = int(freq.argmax())
                best, count = int(values[top]), int(freq[top])
            if count < 2:
                break
            a, b = divmod(best, new)
            merges.append((a, b))
            ids = merge_pair(ids, a, b, new)
            if verbose and (len(merges) % 50 == 0 or new == vocab_size - 1):
                print(f"  bpe: {len(merges)} merges, {len(ids):,} tokens")
        return cls(chars, merges)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, s, errors="skip"):
        if errors == "strict":
            unknown = sorted(set(s) - self.stoi.keys())
            if unknown:
                raise ValueError(f"characters not in vocabulary: {unknown!r}")
        ids = np.array([self.stoi[c] for c in s if c in self.stoi], dtype=np.int32)
        present = set(ids.tolist())
        for n, (a, b) in enumerate(self.merges):
            # A merge can only fire if both of its halves occur in the text.
            if a in present and b in present:
                new = len(self.chars) + n
                merged = merge_pair(ids, a, b, new)
                if merged is not ids:
                    ids = merged
                    present.add(new)
        return ids.tolist()

    def unknown(self, s):
        return sorted(set(s) - self.stoi.keys())

    def decode(self, ids):
        return "".join(self.vocab[int(i)] for i in ids)

    def token_text(self, i):
        return self.vocab[int(i)]

    def to_dict(self):
        return {"kind": self.kind, "chars": "".join(self.chars), "merges": self.merges}


def tokenizer_from_dict(d):
    if d["kind"] == "char":
        return CharTokenizer(d["chars"])
    if d["kind"] == "bpe":
        return BPETokenizer(d["chars"], d["merges"])
    raise ValueError(f"unknown tokenizer kind: {d['kind']!r}")
