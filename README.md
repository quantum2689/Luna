# ☾ Luna

**A really tiny LLM, written from scratch in NumPy.**

Luna is a 10.7M-parameter GPT trained on
[tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
Every piece of it is written by hand in NumPy: attention, layer norm, the
backward passes, the AdamW optimizer. There is no deep-learning framework
underneath. She writes text that *sounds* like Shakespeare and means
nothing at all. Luna is to real language models what the moon is to the universe.

```
ROMEO:
What are the matter doed-but on it ill lose?

JULIET:
Come, my lord?

LADY GREY:
Nay, impatient faith, the gods was bethinking here.
```

## Quick start

All you need is Python 3.9+ and NumPy.

```bash
pip install numpy
```

```bash
python -m luna serve
```

That opens the **playground** in your browser. It has two modes:

* **Write** – give Luna a prompt and watch her continue it character by
  character. Hover any character to see the five tokens she considered
  most likely, and which earlier characters she was *attending to* when she
  chose it. Characters she was unsure about glow warmer.
* **Chat** – play a scene with her. You speak as one character (ROMEO by
  default) and Luna answers as another (JULIET), one speech at a time.

Or stay in the terminal:

```bash
python -m luna generate "KING RICHARD III:" --tokens 400 --seed 7
```

```bash
python -m luna chat --you HAMLET --luna OPHELIA
```

| command | what it does |
| --- | --- |
| `generate [prompt]` | continue a prompt (`--tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`) |
| `chat` | play a two-character scene in the terminal (`--you`, `--luna`) |
| `serve` | the web playground (`--port`, `--no-browser`) |
| `train` | train a model (see below) |
| `bench` | generation speed with and without the key/value cache |
| `info` | describe a checkpoint |

Every command takes `--weights path.npz` to use another checkpoint.
`pip install -e .` also installs a `luna` command, so you can type `luna serve`.

### How chat works

Luna was never taught to converse. She only ever learned to continue a play.
So chat writes the conversation as a play script:

```
ROMEO:
Fair lady, wilt thou walk with me tonight?

JULIET:
```

Then it lets her write until the blank line that ends every speech in
Shakespeare. The replies are in character, in period, and happily unhinged.

## Training

```bash
python -m luna train --preset tiny
```

| preset | parameters | context | where |
| --- | --- | --- | --- |
| `tiny` | 0.1M | 64 | pure NumPy on a laptop CPU, about 30 s per 200 steps |
| `small` | 0.8M | 128 | NumPy CPU, or seconds on a GPU |
| `luna` | 10.7M | 256 | the shipped model, really wants a GPU |

Training evaluates on the held-out 10% of the text, saves a checkpoint every
`--eval-interval` steps (to `model/<preset>.npz`, never over the shipped
weights unless you pass `--force`), and prints a sample when it finishes. It
uses linear warmup, cosine learning-rate decay and gradient clipping. Useful flags:

* `--backend torch` trains the *same* model on a GPU through PyTorch. The
  checkpoint it writes is identical in format, so the NumPy code can generate from it.
* `--tokenizer bpe --vocab-size 512` learns a byte-pair-encoding vocabulary
  instead of single characters. That is about 2× shorter sequences and
  takes a few seconds to learn.
* `--data my_text.txt` trains on any UTF-8 text.
* `--init-from model/small.npz` continues an earlier run.
* `--n-layer`, `--n-head`, `--n-embd`, `--block-size`, `--dropout` override the preset.

## How Luna works

```
characters ─► token embedding + sinusoidal position
           ─► 6 × [ x + attention(layernorm(x)) ; x + MLP(layernorm(x)) ]
           ─► linear head ─► next-character probabilities
```

* [`luna/model.py`](luna/model.py) holds the transformer. Every layer has a
  `forward` and a hand-derived `backward`. A gradient check in the tests
  compares each one against finite differences.
* Generation uses a **key/value cache**: each new character runs only
  through the new position, instead of re-reading the whole context. That is
  about 34× faster than recomputing everything (`python -m luna bench`).
  When the 256-character context fills up, the oldest half is dropped and the
  cache rebuilt, so generation can run for as long as you like.
* [`luna/tokenizer.py`](luna/tokenizer.py) has the character tokenizer
  (after Andrej Karpathy's
  [ng-video-lecture](https://github.com/karpathy/ng-video-lecture)) and a
  vectorised BPE tokenizer.
* [`luna/optim.py`](luna/optim.py) is AdamW with decoupled weight decay,
  gradient clipping and the learning-rate schedule.
* [`luna/torch_backend.py`](luna/torch_backend.py) is the PyTorch twin used for GPU training.
* [`luna/checkpoint.py`](luna/checkpoint.py) handles the `.npz` format. Each
  checkpoint carries its own config and tokenizer. Checkpoints from the original scripts still load.
* [`luna/server.py`](luna/server.py) and [`luna/web/index.html`](luna/web/index.html)
  are the playground: the standard library's HTTP server streaming
  server-sent events to one dependency-free page.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check gradients against finite differences, that cached
generation matches full forward passes, the tokenizers, checkpoint round
trips (including the original format), that training reduces the loss, the
web API, and, when PyTorch is installed, that the PyTorch twin matches the
NumPy model.

## History

Luna began as a set of standalone scripts (`gpt.py`, `train.py`,
`inference.py`, `pytorch_train.py`, ...), one per idea, in the order the
model was built. They are preserved in the git history of `main`. The
`luna` package reorganises the same model, with the same weights and the
same outputs to within float32 rounding.

[`samples/2050_more.txt`](samples/2050_more.txt) is a 2,050-character
sample from the shipped model.
