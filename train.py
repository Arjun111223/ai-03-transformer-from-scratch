"""Train the from-scratch Transformer on a character-level corpus."""
import math
import time

import numpy as np

from transformer import GPT

CORPUS = (
    "the model learns to predict the next character in the sequence. "
    "attention lets every position look at every earlier position. "
    "the transformer stacks attention and feed forward layers. "
    "training minimises the cross entropy of the next character. "
    "a language model assigns probability to a sequence of characters. "
) * 12


def make_data(text, block):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=int)
    n = int(0.9 * len(data))
    return chars, stoi, data[:n], data[n:]


def batches(data, block, bs, rng):
    ix = rng.integers(0, len(data) - block - 1, bs)
    x = np.stack([data[i:i + block] for i in ix])
    y = np.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


def lr_at(step, total, peak=3e-3, warmup=40):
    if step < warmup:
        return peak * step / warmup
    p = (step - warmup) / max(1, total - warmup)
    return 0.1 * peak + 0.9 * peak * 0.5 * (1 + math.cos(math.pi * p))


def main():
    block, bs, steps = 32, 16, 400
    chars, stoi, train, val = make_data(CORPUS, block)
    itos = {i: c for c, i in stoi.items()}
    rng = np.random.default_rng(0)

    model = GPT(vocab=len(chars), d_model=64, n_heads=4, n_layers=2,
                d_ff=192, block_size=block, seed=1)
    print(f"vocab={len(chars)}  params={model.n_params():,}  "
          f"train_tokens={len(train)}  val_tokens={len(val)}")

    t0 = time.time()
    first = None
    for step in range(1, steps + 1):
        x, y = batches(train, block, bs, rng)
        _, loss = model.forward(x, y)
        if first is None:
            first = loss
        grads = model.backward()
        gnorm = model.adam_step(grads, lr_at(step, steps))
        if step % 50 == 0 or step == 1:
            xv, yv = batches(val, block, bs, np.random.default_rng(step))
            _, vloss = model.forward(xv, yv)
            print(f"step {step:4d}  train {loss:.4f}  val {vloss:.4f}  "
                  f"ppl {math.exp(vloss):7.2f}  |g| {gnorm:.2f}  "
                  f"lr {lr_at(step, steps):.2e}")

    _, final = model.forward(*batches(val, block, bs, np.random.default_rng(99)))
    print(f"\ntrained in {time.time()-t0:.1f}s")
    print(f"loss {first:.4f} -> {final:.4f}  "
          f"(perplexity {math.exp(first):.1f} -> {math.exp(final):.1f}, "
          f"random baseline {len(chars)})")

    prompt = "the transformer"
    out = model.generate([stoi[c] for c in prompt], max_new=140,
                         temperature=0.6, top_k=6, seed=5)
    print("\nsample:\n  " + "".join(itos[i] for i in out))


if __name__ == "__main__":
    main()
