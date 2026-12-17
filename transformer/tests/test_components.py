import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dm01_input import PositionalEncoding
from dm02_encoder_element import LayerNorm, MultiHeadAttention, dm04_attention
from dm10_use import build_transformer, data_gen, subsequent_mask, LabelSmoothing


def test_scaled_dot_product_matches_reference():
    torch.manual_seed(0)
    q = torch.randn(2, 3, 4, 8)
    k = torch.randn(2, 3, 5, 8)
    v = torch.randn(2, 3, 5, 8)
    actual, _ = dm04_attention(q, k, v)
    expected = F.scaled_dot_product_attention(q, k, v)
    torch.testing.assert_close(actual, expected)


def test_batch_specific_mask_and_fully_masked_row():
    module = MultiHeadAttention(16, 4, dropout=0).eval()
    x = torch.randn(3, 5, 16)
    mask = torch.ones(3, 5, 5, dtype=torch.bool)
    mask[0, 0, :] = False
    mask[1, :, -1] = False
    y = module(x, x, x, mask)
    assert y.shape == x.shape
    assert torch.count_nonzero(module.attention_weights[0, :, 0, :]) == 0
    assert torch.count_nonzero(module.attention_weights[1, :, :, -1]) == 0
    assert torch.isfinite(y).all()


def test_layer_norm_matches_reference():
    x = torch.randn(2, 3, 8)
    norm = LayerNorm(8)
    expected = F.layer_norm(x, (8,), eps=norm.eps)
    torch.testing.assert_close(norm(x), expected)


def test_odd_positional_encoding():
    p = PositionalEncoding(7, dropout=0, max_len=10)
    y = p(torch.zeros(2, 4, 7))
    assert y.shape == (2, 4, 7)
    torch.testing.assert_close(y[0, 0], torch.tensor([0., 1., 0., 1., 0., 1., 0.]))


def test_copy_task_and_backward():
    torch.manual_seed(1)
    src, tgt_input, tgt_y = next(data_gen(20, 3, 1, 5))
    assert torch.equal(src, tgt_y)
    assert torch.all(tgt_input[:, 0] == 1)
    model = build_transformer(20, 21, d_model=16, head=4, d_ff=32, N=1, dropout=0)
    src_mask = (src != 0).unsqueeze(-2)
    tgt_mask = subsequent_mask(tgt_input.size(1))
    out = model(src, tgt_input, src_mask, tgt_mask)
    assert out.shape == (*tgt_y.shape, 21)
    loss = LabelSmoothing(21, smoothing=0.1)(out, tgt_y)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
