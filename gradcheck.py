"""Verify every hand-derived gradient against central finite differences."""
import numpy as np
from transformer import GPT


def gradcheck(eps=1e-5, tol=2e-4):
    rng = np.random.default_rng(1)
    V, B, T = 11, 2, 6
    m = GPT(vocab=V, d_model=16, n_heads=2, n_layers=2, d_ff=32, block_size=T, seed=3)
    idx = rng.integers(0, V, (B, T))
    tgt = rng.integers(0, V, (B, T))

    m.forward(idx, tgt)
    grads = m.backward()

    worst = 0.0
    for name in m.names():
        P = m.get(name)
        flat = P.reshape(-1)
        picks = rng.choice(flat.size, size=min(5, flat.size), replace=False)
        for i in picks:
            orig = flat[i]
            flat[i] = orig + eps
            _, lp = m.forward(idx, tgt)
            flat[i] = orig - eps
            _, lm = m.forward(idx, tgt)
            flat[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[name].reshape(-1)[i]
            denom = max(1e-8, abs(num) + abs(ana))
            rel = abs(num - ana) / denom
            worst = max(worst, rel)
    return worst, tol


if __name__ == "__main__":
    worst, tol = gradcheck()
    print(f"max relative gradient error: {worst:.3e} (tolerance {tol:.0e})")
    print("GRADCHECK PASSED" if worst < tol else "GRADCHECK FAILED")
