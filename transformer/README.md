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

- Residual connections now use standard pre-norm: `x + dropout(sublayer(LayerNorm(x)))`,
  with a final stack normalization. The 2017 paper uses post-norm:
  `LayerNorm(x + dropout(sublayer(x)))`. This implementation intentionally chooses
  pre-norm for an identity gradient path; it is not an exact paper reproduction.
- Add a held-out copy-task benchmark and real translation data.
- Reference tests compare multi-head attention outputs and input gradients against
  `torch.nn.MultiheadAttention`, test pre-norm residuals against `layer_norm`, and
  check that changing future target tokens cannot change earlier decoder outputs.
- Run the independent copy-task benchmark before claiming end-to-end learning.
- Explore decoder-only models, RoPE, RMSNorm, GQA and KV cache in a separate project.
