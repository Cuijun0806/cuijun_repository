# Transformer from Scratch

A teaching implementation of the original encoder–decoder Transformer using PyTorch modules, rather than the bundled nn.Transformer.

## Structure

- dm01_input.py: token embeddings and sinusoidal positional encoding
- dm02_encoder_element.py: scaled dot-product attention, multi-head attention, FFN and LayerNorm
- dm03–dm07: residual sublayers, encoder and decoder stacks
- dm08–dm09: output generator and full encoder–decoder model
- dm10_use.py: Noam schedule, label smoothing, synthetic copy training and greedy decoding

## Run

From the repository root:

```bash
python -m pip install -r transformer/requirements.txt
python -m pytest transformer/tests -q
python transformer/dm09_transformer.py
python transformer/dm10_use.py
```

The final command runs a relatively large educational training configuration and writes a checkpoint in the working directory. The synthetic task copies source tokens, with PAD=0 and BOS=1. It is a sanity exercise, not a translation benchmark or LLM training result. No new performance claims are made before rerunning training.

## Attention convention

Boolean masks use True for allowed positions; 2-D masks are shared across batch and heads, 3-D masks are batch-specific, and 4-D masks are broadcast-compatible with (batch, heads, queries, keys). Fully masked attention rows produce zero weighted values before the output projection.

## Limitations and next steps

- The residual/normalization ordering in the existing educational architecture differs from the original paper; document and compare pre-norm and post-norm variants.
- Add a held-out copy-task benchmark and real translation data.
- Compare against PyTorch reference modules; add end-to-end overfit and numerical tests.
- Explore decoder-only models, RoPE, RMSNorm, GQA and KV cache in a separate project.
