"""
Decoder-only Transformer language model implemented from scratch in NumPy.

Every component is hand-written with explicit forward and backward passes:
  * Token + learned positional embeddings
  * Causal multi-head self-attention (scaled dot-product, masked)
  * Position-wise feed-forward network with GELU
  * Pre-norm residual blocks with LayerNorm
  * Weight-tied output projection
  * Cross-entropy loss, Adam optimiser with warmup + cosine decay, grad clipping
  * Temperature / top-k sampling for generation

No autograd, no deep-learning framework — the gradients are derived by hand and
verified against numerical finite differences (see gradcheck.py).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def dgelu(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    return 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * c * (1 + 3 * 0.044715 * x ** 2)


class LayerNorm:
    def __init__(self, dim: int, eps: float = 1e-5):
        self.g = np.ones(dim)
        self.b = np.zeros(dim)
        self.eps = eps
        self.cache = None

    def forward(self, x):
        mu = x.mean(-1, keepdims=True)
        var = x.var(-1, keepdims=True)
        inv = 1.0 / np.sqrt(var + self.eps)
        xhat = (x - mu) * inv
        self.cache = (xhat, inv)
        return self.g * xhat + self.b

    def backward(self, dout):
        xhat, inv = self.cache
        D = xhat.shape[-1]
        dg = (dout * xhat).reshape(-1, D).sum(0)
        db = dout.reshape(-1, D).sum(0)
        dxhat = dout * self.g
        dx = inv / D * (D * dxhat
                        - dxhat.sum(-1, keepdims=True)
                        - xhat * (dxhat * xhat).sum(-1, keepdims=True))
        return dx, dg, db


# --------------------------------------------------------------------------- #
# transformer block
# --------------------------------------------------------------------------- #
class Block:
    def __init__(self, d_model: int, n_heads: int, d_ff: int, rng: np.random.Generator):
        assert d_model % n_heads == 0
        self.d, self.h = d_model, n_heads
        self.dh = d_model // n_heads
        s = 1.0 / np.sqrt(d_model)
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.Wqkv = rng.normal(0, s, (d_model, 3 * d_model))
        self.Wo = rng.normal(0, s, (d_model, d_model))
        self.W1 = rng.normal(0, s, (d_model, d_ff))
        self.b1 = np.zeros(d_ff)
        self.W2 = rng.normal(0, 1.0 / np.sqrt(d_ff), (d_ff, d_model))
        self.b2 = np.zeros(d_model)
        self.cache = {}

    def params(self):
        return ["Wqkv", "Wo", "W1", "b1", "W2", "b2"]

    def forward(self, x):
        B, T, D = x.shape
        h1 = self.ln1.forward(x)
        qkv = h1 @ self.Wqkv                                  # (B,T,3D)
        q, k, v = np.split(qkv, 3, axis=-1)
        # (B, heads, T, dh)
        shape = (B, T, self.h, self.dh)
        q = q.reshape(shape).transpose(0, 2, 1, 3)
        k = k.reshape(shape).transpose(0, 2, 1, 3)
        v = v.reshape(shape).transpose(0, 2, 1, 3)

        att = q @ k.transpose(0, 1, 3, 2) / np.sqrt(self.dh)
        mask = np.triu(np.ones((T, T), dtype=bool), 1)
        att = np.where(mask, -1e9, att)
        p = softmax(att, -1)
        o = p @ v                                             # (B,h,T,dh)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, D)
        attn_out = o @ self.Wo
        x2 = x + attn_out

        h2 = self.ln2.forward(x2)
        f1 = h2 @ self.W1 + self.b1
        a = gelu(f1)
        f2 = a @ self.W2 + self.b2
        out = x2 + f2

        self.cache = dict(x=x, h1=h1, q=q, k=k, v=v, p=p, o=o, x2=x2,
                          h2=h2, f1=f1, a=a, B=B, T=T, D=D)
        return out

    def backward(self, dout):
        c = self.cache
        B, T, D = c["B"], c["T"], c["D"]
        g = {}

        # --- feed-forward branch
        dx2 = dout.copy()
        df2 = dout
        g["W2"] = c["a"].reshape(-1, c["a"].shape[-1]).T @ df2.reshape(-1, D)
        g["b2"] = df2.reshape(-1, D).sum(0)
        da = df2 @ self.W2.T
        df1 = da * dgelu(c["f1"])
        g["W1"] = c["h2"].reshape(-1, D).T @ df1.reshape(-1, df1.shape[-1])
        g["b1"] = df1.reshape(-1, df1.shape[-1]).sum(0)
        dh2 = df1 @ self.W1.T
        d_ln2, g["ln2_g"], g["ln2_b"] = self.ln2.backward(dh2)
        dx2 += d_ln2

        # --- attention branch
        dx = dx2.copy()
        dattn = dx2
        g["Wo"] = c["o"].reshape(-1, D).T @ dattn.reshape(-1, D)
        do = dattn @ self.Wo.T
        do = do.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)

        dp = do @ c["v"].transpose(0, 1, 3, 2)
        dv = c["p"].transpose(0, 1, 3, 2) @ do
        # softmax jacobian
        datt = c["p"] * (dp - (dp * c["p"]).sum(-1, keepdims=True))
        datt = datt / np.sqrt(self.dh)
        dq = datt @ c["k"]
        dk = datt.transpose(0, 1, 3, 2) @ c["q"]

        def merge(t):
            return t.transpose(0, 2, 1, 3).reshape(B, T, D)

        dqkv = np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)
        g["Wqkv"] = c["h1"].reshape(-1, D).T @ dqkv.reshape(-1, 3 * D)
        dh1 = dqkv @ self.Wqkv.T
        d_ln1, g["ln1_g"], g["ln1_b"] = self.ln1.backward(dh1)
        dx += d_ln1
        return dx, g


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class GPT:
    def __init__(self, vocab: int, d_model=64, n_heads=4, n_layers=2,
                 d_ff=256, block_size=32, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab, self.d, self.block_size = vocab, d_model, block_size
        self.wte = rng.normal(0, 0.02, (vocab, d_model))
        self.wpe = rng.normal(0, 0.02, (block_size, d_model))
        self.blocks = [Block(d_model, n_heads, d_ff, rng) for _ in range(n_layers)]
        self.lnf = LayerNorm(d_model)
        self._adam = {}
        self._t = 0

    # -- parameter plumbing ------------------------------------------------- #
    def _named(self):
        yield "wte", self
        yield "wpe", self
        for i, b in enumerate(self.blocks):
            for p in b.params():
                yield f"b{i}.{p}", b
            yield f"b{i}.ln1_g", b.ln1
            yield f"b{i}.ln1_b", b.ln1
            yield f"b{i}.ln2_g", b.ln2
            yield f"b{i}.ln2_b", b.ln2
        yield "lnf_g", self.lnf
        yield "lnf_b", self.lnf

    def get(self, name):
        if name in ("wte", "wpe"):
            return getattr(self, name)
        if name.startswith("lnf_"):
            return getattr(self.lnf, name.split("_")[1])
        bi, p = name.split(".")
        blk = self.blocks[int(bi[1:])]
        if p.startswith("ln1_"):
            return getattr(blk.ln1, p.split("_")[1])
        if p.startswith("ln2_"):
            return getattr(blk.ln2, p.split("_")[1])
        return getattr(blk, p)

    def set(self, name, val):
        if name in ("wte", "wpe"):
            setattr(self, name, val); return
        if name.startswith("lnf_"):
            setattr(self.lnf, name.split("_")[1], val); return
        bi, p = name.split(".")
        blk = self.blocks[int(bi[1:])]
        if p.startswith("ln1_"):
            setattr(blk.ln1, p.split("_")[1], val); return
        if p.startswith("ln2_"):
            setattr(blk.ln2, p.split("_")[1], val); return
        setattr(blk, p, val)

    def names(self):
        return [n for n, _ in self._named()]

    def n_params(self):
        return sum(self.get(n).size for n in self.names())

    # -- forward / loss ----------------------------------------------------- #
    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte[idx] + self.wpe[:T]
        self._idx = idx
        for b in self.blocks:
            x = b.forward(x)
        x = self.lnf.forward(x)
        logits = x @ self.wte.T                      # weight tying
        self._x_final = x
        if targets is None:
            return logits, None
        probs = softmax(logits, -1)
        n = B * T
        flat_p = probs.reshape(n, -1)
        loss = -np.log(np.clip(flat_p[np.arange(n), targets.reshape(-1)], 1e-12, None)).mean()
        self._probs = probs
        self._targets = targets
        return logits, loss

    def backward(self):
        B, T = self._idx.shape
        n = B * T
        dlogits = self._probs.reshape(n, -1).copy()
        dlogits[np.arange(n), self._targets.reshape(-1)] -= 1.0
        dlogits /= n
        dlogits = dlogits.reshape(B, T, self.vocab)

        grads = {k: np.zeros_like(self.get(k)) for k in self.names()}
        grads["wte"] += dlogits.reshape(-1, self.vocab).T @ self._x_final.reshape(-1, self.d)
        dx = dlogits @ self.wte

        d, grads["lnf_g"], grads["lnf_b"] = self.lnf.backward(dx)
        dx = d
        for i in reversed(range(len(self.blocks))):
            dx, g = self.blocks[i].backward(dx)
            for k, v in g.items():
                grads[f"b{i}.{k}"] += v
        # embeddings
        np.add.at(grads["wte"], self._idx.reshape(-1), dx.reshape(-1, self.d))
        grads["wpe"][:T] += dx.sum(0)
        return grads

    # -- optimisation ------------------------------------------------------- #
    def adam_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8,
                  weight_decay=0.01, clip=1.0):
        total = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
        scale = min(1.0, clip / (total + 1e-9))
        self._t += 1
        for k in self.names():
            g = grads[k] * scale
            st = self._adam.setdefault(k, {"m": np.zeros_like(g), "v": np.zeros_like(g)})
            st["m"] = beta1 * st["m"] + (1 - beta1) * g
            st["v"] = beta2 * st["v"] + (1 - beta2) * g * g
            mh = st["m"] / (1 - beta1 ** self._t)
            vh = st["v"] / (1 - beta2 ** self._t)
            p = self.get(k)
            if p.ndim > 1:
                p = p - lr * weight_decay * p
            self.set(k, p - lr * mh / (np.sqrt(vh) + eps))
        return total

    # -- sampling ----------------------------------------------------------- #
    def generate(self, idx, max_new=120, temperature=0.8, top_k=8, seed=0):
        rng = np.random.default_rng(seed)
        idx = np.array(idx, dtype=int).reshape(1, -1)
        for _ in range(max_new):
            ctx = idx[:, -self.block_size:]
            logits, _ = self.forward(ctx)
            logits = logits[0, -1] / max(temperature, 1e-6)
            if top_k:
                kth = np.partition(logits, -top_k)[-top_k]
                logits = np.where(logits < kth, -1e9, logits)
            p = softmax(logits)
            nxt = rng.choice(len(p), p=p)
            idx = np.concatenate([idx, [[nxt]]], axis=1)
        return idx[0]
