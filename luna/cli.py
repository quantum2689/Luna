"""Command line:  python -m luna <generate|chat|serve|train|bench|info> ..."""

import argparse
import os
import sys
import time

import numpy as np

from .checkpoint import DEFAULT_WEIGHTS, load_checkpoint, read_checkpoint
from .config import PRESETS
from .generate import generate


def _load(args):
    try:
        return load_checkpoint(args.weights)
    except (FileNotFoundError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")


def _encode_prompt(tokenizer, prompt):
    unknown = tokenizer.unknown(prompt)
    if unknown:
        print(f"(ignoring characters Luna never learned: {' '.join(map(repr, unknown))})", file=sys.stderr)
    return tokenizer.encode(prompt) or tokenizer.encode("\n") or [0]


def stream(model, tokenizer, prompt, args, max_new_tokens=None):
    """Print a continuation of `prompt` token by token; returns tokens/s."""
    ids = _encode_prompt(tokenizer, prompt)
    start, count = time.perf_counter(), 0
    try:
        for step in generate(model, ids, max_new_tokens or args.tokens, temperature=args.temperature,
                             top_k=args.top_k, top_p=args.top_p, seed=args.seed):
            print(tokenizer.token_text(step.token), end="", flush=True)
            count += 1
    except KeyboardInterrupt:
        pass
    print()
    return count / max(time.perf_counter() - start, 1e-9)


def cmd_generate(args):
    model, tokenizer = _load(args)
    print(args.prompt, end="", flush=True)
    rate = stream(model, tokenizer, args.prompt, args)
    if args.stats:
        print(f"[{rate:.0f} tokens/s]", file=sys.stderr)


def cmd_chat(args):
    from .generate import SPEECH_END, dialogue_prompt, until
    model, tokenizer = _load(args)
    you, luna = args.you.strip().upper(), args.luna.strip().upper()
    print(f"A scene for two. You are {you}; Luna plays {luna}.")
    print("Say a line and press Enter. '/new' starts a fresh scene, 'quit' leaves.\n")
    history = []
    while True:
        try:
            line = input(f"{you}: ")
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if line.strip().lower() in ("quit", "exit"):
            break
        if line.strip() == "/new":
            history = []
            print("(a new scene begins)\n")
            continue
        if not line.strip():
            continue
        history.append((you, line))
        ids = _encode_prompt(tokenizer, dialogue_prompt(history, you, luna))
        print(f"{luna}: ", end="", flush=True)
        said = []
        try:
            for _, text in until(generate(model, ids, args.tokens, temperature=args.temperature,
                                          top_k=args.top_k, top_p=args.top_p, seed=args.seed),
                                 tokenizer, [SPEECH_END]):
                said.append(text)
                print(text, end="", flush=True)
        except KeyboardInterrupt:
            pass
        raw = "".join(said)
        speech = raw.strip()
        if not speech:
            print("(Luna holds her tongue.)")
        # end every speech with exactly one blank line
        print("\n" * max(0, 2 - (len(raw) - len(raw.rstrip("\n")))), end="")
        history.append((luna, speech))
    print("Exeunt.")


def cmd_serve(args):
    from .server import serve
    model, tokenizer = _load(args)
    serve(model, tokenizer, args.host, args.port, os.path.basename(args.weights), not args.no_browser)


def cmd_train(args):
    from .train import train
    config = PRESETS[args.preset]
    overrides = {k: getattr(args, k) for k in ("block_size", "n_embd", "n_head", "n_layer", "dropout")
                 if getattr(args, k) is not None}
    out = args.out or os.path.join(os.path.dirname(DEFAULT_WEIGHTS), f"{args.preset}.npz")
    if os.path.abspath(out) == os.path.abspath(DEFAULT_WEIGHTS) and os.path.exists(out) and not args.force:
        raise SystemExit(f"error: refusing to overwrite the shipped weights at {out} (pass --force to do it anyway)")
    train(
        data_path=args.data, out=out, preset=args.preset, config=config.replace(**overrides),
        backend=args.backend, tokenizer=args.tokenizer, vocab_size=args.vocab_size,
        steps=args.steps, batch_size=args.batch_size, lr=args.lr, warmup=args.warmup,
        weight_decay=args.weight_decay, clip=args.clip, eval_interval=args.eval_interval,
        eval_batches=args.eval_batches, log_interval=args.log_interval, init_from=args.init_from, seed=args.seed,
        sample_tokens=args.sample,
    )


def cmd_bench(args):
    model, tokenizer = _load(args)
    ids = tokenizer.encode("First Citizen:\nBefore we proceed any further, hear me speak.\n")
    n = args.tokens

    start = time.perf_counter()
    for _ in generate(model, ids, n, seed=0):
        pass
    cached = n / (time.perf_counter() - start)

    # What generation costs without the cache: a full forward pass over the
    # whole context for every new token.
    naive_n = max(1, n // 10)
    context = list(ids)
    start = time.perf_counter()
    for _ in range(naive_n):
        logits = model.forward(np.array([context[-model.config.block_size:]]))[0, -1]
        context.append(int(logits.argmax()))
    naive = naive_n / (time.perf_counter() - start)

    print(f"with key/value cache : {cached:8.1f} tokens/s  ({n} tokens)")
    print(f"full forward per token: {naive:8.1f} tokens/s  ({naive_n} tokens)")
    print(f"speed-up              : {cached / naive:8.1f}x")


def cmd_info(args):
    try:
        state, config, tokenizer, meta = read_checkpoint(args.weights)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    print(f"weights    : {args.weights}")
    print(f"parameters : {sum(v.size for v in state.values()):,}")
    for key, value in config.to_dict().items():
        print(f"{key:<11}: {value}")
    print(f"tokenizer  : {tokenizer.kind}")
    for key in ("step", "val_loss", "backend"):
        if key in meta:
            print(f"{key:<11}: {meta[key]}")


def build_parser():
    parser = argparse.ArgumentParser(prog="luna", description="Luna - a really tiny LLM, from scratch in NumPy.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_weights(p):
        p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="checkpoint to load (default: model/weights.npz)")

    def add_sampling(p, tokens):
        p.add_argument("--tokens", type=int, default=tokens, help=f"tokens to generate (default {tokens})")
        p.add_argument("--temperature", type=float, default=0.8, help="0 = greedy; higher = wilder (default 0.8)")
        p.add_argument("--top-k", type=int, default=20, help="sample from the k likeliest tokens; 0 = off (default 20)")
        p.add_argument("--top-p", type=float, default=None, help="nucleus sampling threshold, e.g. 0.9 (default off)")
        p.add_argument("--seed", type=int, default=None, help="make the output reproducible")

    p = sub.add_parser("generate", help="continue a prompt")
    p.add_argument("prompt", nargs="?", default="ROMEO:", help="text to continue (default 'ROMEO:')")
    add_weights(p); add_sampling(p, 300)
    p.add_argument("--stats", action="store_true", help="print tokens/s when done")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("chat", help="play a scene with Luna in the terminal")
    add_weights(p); add_sampling(p, 300)
    p.add_argument("--you", default="ROMEO", help="your character (default ROMEO)")
    p.add_argument("--luna", default="JULIET", help="Luna's character (default JULIET)")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("serve", help="web playground with live token odds and attention")
    add_weights(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("train", help="train a model")
    p.add_argument("--preset", choices=sorted(PRESETS), default="tiny",
                   help="model size: tiny / small train on a CPU, luna is the shipped 10.7M model (default tiny)")
    p.add_argument("--backend", choices=("numpy", "torch"), default="numpy",
                   help="numpy = from scratch on CPU; torch = same model on GPU (default numpy)")
    from .train import DEFAULT_DATA
    p.add_argument("--data", default=DEFAULT_DATA, help="training text (default input.txt)")
    p.add_argument("--out", default=None, help="checkpoint to write (default model/<preset>.npz)")
    p.add_argument("--force", action="store_true", help="allow overwriting model/weights.npz")
    p.add_argument("--init-from", default=None, help="continue training this checkpoint")
    p.add_argument("--tokenizer", choices=("char", "bpe"), default="char")
    p.add_argument("--vocab-size", type=int, default=512, help="BPE vocabulary size (default 512)")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4, help="peak learning rate (default 3e-4)")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default: 10%% of steps, at most 100)")
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--clip", type=float, default=1.0, help="gradient norm clip; 0 = off (default 1.0)")
    p.add_argument("--eval-interval", type=int, default=100, help="evaluate + checkpoint every N steps")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--log-interval", type=int, default=10, help="print the loss every N steps")
    p.add_argument("--sample", type=int, default=200, help="tokens to sample when done; 0 = none")
    p.add_argument("--seed", type=int, default=1337)
    for name, kind in (("block-size", int), ("n-embd", int), ("n-head", int), ("n-layer", int), ("dropout", float)):
        p.add_argument(f"--{name}", type=kind, default=None, help="override the preset")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("bench", help="measure generation speed")
    add_weights(p)
    p.add_argument("--tokens", type=int, default=300)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("info", help="describe a checkpoint")
    add_weights(p)
    p.set_defaults(func=cmd_info)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "top_k", None) == 0:
        args.top_k = None
    args.func(args)


if __name__ == "__main__":
    main()
