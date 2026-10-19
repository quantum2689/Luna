import os
import numpy as np
from gpt import GPT, softmax, vocab_size, n_embd, n_head, n_layer, block_size
from tokenizer import encode, decode
from inference import load_model


# =====================================================================
# USER CONFIGURATION: Set your start word and token count here
# =====================================================================
START_WORD = "Augstus:"      # Starting word or prompt for generation
NUM_TOKENS = 200         # Number of tokens to generate
TEMPERATURE = 0.8        # Sampling temperature (lower = more conservative, higher = more creative)
TOP_K = 20               # Restrict sampling to top K probabilities (set to None to disable)
WEIGHTS_PATH = "model/weights.npz"
# =====================================================================


def generate_text(model, prompt=START_WORD, max_new_tokens=NUM_TOKENS, temperature=TEMPERATURE, top_k=TOP_K):
    """
    Generates text starting from a prompt for a specified number of tokens.
    Tokens are streamed directly to the terminal as they are generated.
    """
    tokens = encode(prompt)
    if len(tokens) == 0:
        tokens = [0]

    idx = np.array([tokens], dtype=np.int64)

    # Print the initial starting word/prompt
    print(prompt, end="", flush=True)

    for _ in range(max_new_tokens):
        # Crop context to the model's maximum context length
        idx_cond = idx[:, -block_size:]

        # Forward pass through the NumPy GPT model
        logits = model.forward(idx_cond)

        # Scale logits at the last position by temperature
        logits = logits[:, -1, :] / max(temperature, 1e-5)

        # Top-k filtering
        if top_k is not None and top_k > 0:
            top_k_val = min(top_k, logits.shape[-1])
            cutoff = np.partition(logits, -top_k_val, axis=-1)[:, -top_k_val]
            logits[logits < cutoff[:, None]] = -np.inf

        # Softmax to get probabilities
        probs = softmax(logits, axis=-1)[0]

        # Sample the next token
        next_token = np.random.choice(vocab_size, p=probs)

        # Append new token to sequence
        idx = np.concatenate([idx, [[next_token]]], axis=1)

        # Stream the decoded character live
        print(decode([next_token]), end="", flush=True)

    print("\n")
    return decode(idx[0].tolist())


if __name__ == "__main__":
    print(f"Loading Luna model (context window: {block_size}, layers: {n_layer}, heads: {n_head})...")
    
    # Initialize model in inference mode (training=False disables dropout)
    model = GPT(
        vocab_size=vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        training=False
    )

    # Load weights from .npz file
    load_model(model, filepath=WEIGHTS_PATH)

    print("=" * 60)
    print(f"Generating {NUM_TOKENS} tokens starting with: '{START_WORD}'")
    print("=" * 60 + "\n")

    generate_text(
        model=model,
        prompt=START_WORD,
        max_new_tokens=NUM_TOKENS,
        temperature=TEMPERATURE,
        top_k=TOP_K
    )
