"""Sampling text from a model."""

from dataclasses import dataclass, field

import numpy as np

from .model import softmax


@dataclass
class Step:
    """One generated token and, when asked for, how the model arrived at it."""

    token: int
    prob: float = 1.0                             # probability the sampler gave this token
    top: list = field(default_factory=list)       # [(token, raw model probability), ...]
    attention: list = field(default_factory=list)  # [(context position, weight), ...]


def sampling_distribution(logits, temperature=0.8, top_k=None, top_p=None):
    """Turn logits into the distribution the sampler draws from.

    temperature <= 0 means greedy: all mass on the best token. top_k keeps the
    k most likely tokens; top_p keeps the smallest set of tokens whose
    probability adds up to at least p.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        probs = np.zeros_like(logits)
        probs[int(logits.argmax())] = 1.0
        return probs
    logits = logits / temperature
    if top_k is not None and 0 < top_k < logits.size:
        cutoff = np.partition(logits, -top_k)[-top_k]
        logits = np.where(logits < cutoff, -np.inf, logits)
    probs = softmax(logits)
    if top_p is not None and 0 < top_p < 1:
        order = np.argsort(-probs)
        cumulative = np.cumsum(probs[order])
        keep = order[: int(np.searchsorted(cumulative, top_p)) + 1]
        nucleus = np.zeros_like(probs)
        nucleus[keep] = probs[keep]
        probs = nucleus / nucleus.sum()
    return probs


def generate(model, ids, max_new_tokens=200, temperature=0.8, top_k=20, top_p=None,
             seed=None, details=False, top_n=5, attention_n=12):
    """Yield `max_new_tokens` Steps continuing the token ids `ids`.

    Earlier tokens are never recomputed: each new token is one `model.step`
    against the key/value cache. Once the context is full, the oldest half is
    dropped and the cache rebuilt from the remaining half, which keeps the
    cost per token flat for arbitrarily long generations.

    details=True also fills Step.top (the model's `top_n` favourite next
    tokens before temperature / top-k / top-p) and Step.attention (the
    `attention_n` context positions attended to most, averaged over all layers
    and heads; positions index the full sequence, prompt included).
    """
    rng = np.random.default_rng(seed)
    block_size = model.config.block_size
    context = [int(i) for i in ids] or [0]
    context = context[-block_size:]
    offset = len(ids) - len(context) if len(ids) else 0  # sequence position of context[0]
    cache = model.new_cache()
    pending = context  # tokens the cache has not seen yet

    for _ in range(max_new_tokens):
        if cache.length + len(pending) > block_size:
            drop = len(context) - block_size // 2
            context, offset = context[drop:], offset + drop
            cache.reset()
            pending = context
        if details:
            logits, att = model.step(pending, cache, return_attention=True)
        else:
            logits = model.step(pending, cache)

        probs = sampling_distribution(logits, temperature, top_k, top_p)
        token = int(rng.choice(probs.size, p=probs))
        step = Step(token, float(probs[token]))
        if details:
            raw = softmax(logits.astype(np.float64))
            best = np.argsort(-raw)[:top_n]
            step.top = [(int(i), float(raw[i])) for i in best]
            mean_att = att.mean(axis=(0, 1))
            where = np.argsort(-mean_att)[:attention_n]
            step.attention = [(int(i) + offset, float(mean_att[i])) for i in where]
        yield step

        context.append(token)
        pending = [token]


def generate_ids(model, ids, max_new_tokens=200, **kwargs):
    """Prompt ids + generated ids, as one list."""
    return list(ids) + [s.token for s in generate(model, ids, max_new_tokens, **kwargs)]


def generate_text(model, tokenizer, prompt="", max_new_tokens=200, **kwargs):
    """Prompt + continuation, as a string."""
    return tokenizer.decode(generate_ids(model, tokenizer.encode(prompt), max_new_tokens, **kwargs))


def until(steps, tokenizer, stop=()):
    """Pass Steps through until the generated text ends with one of `stop`.

    Yields (step, text) pairs; the stop string itself is still yielded, so a
    caller that prints tokens as they come shows the full speech.
    """
    tail = ""
    longest = max((len(s) for s in stop), default=0)
    for step in steps:
        text = tokenizer.token_text(step.token)
        yield step, text
        if longest:
            tail = (tail + text)[-longest:]
            if any(tail.endswith(s) for s in stop):
                return


# ---- dialogue ---------------------------------------------------------------
# Luna only continues text, so "chat" is a play script: the user speaks as one
# character, Luna answers as another, and her turn ends at the blank line that
# closes every speech in tiny Shakespeare.

SPEECH_END = "\n\n"


def speaker_tag(name):
    return f"{name.strip()}:\n"


def dialogue_prompt(history, user_name, luna_name):
    """history: [(speaker name, text), ...] -> the script so far, ending with
    Luna's character name so that the model writes her line next."""
    script = "".join(speaker_tag(who) + said.strip() + SPEECH_END for who, said in history)
    return script + speaker_tag(luna_name)


def reply(model, tokenizer, history, user_name="ROMEO", luna_name="JULIET", max_new_tokens=300, **kwargs):
    """Luna's next speech in a dialogue, as a string (without the name tag)."""
    ids = tokenizer.encode(dialogue_prompt(history, user_name, luna_name))
    pieces = [text for _, text in until(generate(model, ids, max_new_tokens, **kwargs), tokenizer, [SPEECH_END])]
    return "".join(pieces).strip()
