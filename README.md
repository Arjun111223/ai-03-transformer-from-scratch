# Decoder-Only Transformer — From Scratch in NumPy

A GPT-style language model with **no deep-learning framework**. Every forward and
backward pass is derived and implemented by hand.

## Implemented
- Token + learned positional embeddings, **weight-tied** output projection
- Causal **multi-head self-attention** (scaled dot-product, triangular mask)
- Pre-norm residual blocks, **LayerNorm** with analytic backward
- Position-wise FFN with **GELU** and its exact derivative
- Cross-entropy loss, **Adam** with decoupled weight decay, global grad clipping
- **Warmup + cosine** learning-rate schedule
- **Temperature / top-k** sampling

## Correctness
`gradcheck.py` validates every parameter's analytic gradient against central
finite differences:

```
max relative gradient error: 3.458e-06  (tolerance 2e-04)  -> PASSED
```

## Training result (86,784 params, CPU, 62 s)
| | Loss | Perplexity |
|---|---|---|
| Start | 3.27 | 26.4 |
| End | 0.10 | **1.1** (random baseline 26) |

Generated continuation of `"the transformer"`:
> the transformer stacks attention and feed forward layers. training minimises the cross entropy of the next character. a language model assigns probability

## Run
```
python gradcheck.py
python train.py
```
