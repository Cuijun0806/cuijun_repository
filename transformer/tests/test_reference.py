"""Reference parity includes independent weights, masks and input gradients."""
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dm02_encoder_element import MultiHeadAttention, dm04_attention
from dm03_encoder_sublayer import SublayerConnection
from dm10_use import build_transformer, subsequent_mask


def test_multihead_matches_torch_output_and_input_gradients():
    torch.manual_seed(19)
    custom = MultiHeadAttention(12, 3, dropout=0).double().eval()
    reference = nn.MultiheadAttention(12, 3, dropout=0, batch_first=True).double().eval()
    with torch.no_grad():
        for layer in custom.linears:
            nn.init.normal_(layer.weight, std=0.2)
            nn.init.normal_(layer.bias, std=0.1)
        reference.in_proj_weight.copy_(torch.cat([m.weight for m in custom.linears[:3]]))
        reference.in_proj_bias.copy_(torch.cat([m.bias for m in custom.linears[:3]]))
        reference.out_proj.load_state_dict(custom.linears[3].state_dict())
    x = torch.randn(2, 5, 12, dtype=torch.double, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    allowed = torch.ones(5, 5, dtype=torch.bool).tril()
    actual = custom(x, x, x, allowed)
    # nn.MultiheadAttention's bool convention is the opposite of our masks.
    expected, _ = reference(y, y, y, attn_mask=~allowed, need_weights=False)
    torch.testing.assert_close(actual, expected, rtol=1e-7, atol=1e-9)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, y.grad, rtol=1e-7, atol=1e-9)


def test_fully_masked_attention_has_zero_output_and_finite_gradients():
    q = torch.randn(2, 3, 4, requires_grad=True)
    allowed = torch.ones(3, 3, dtype=torch.bool)
    allowed[0] = False
    output, weights = dm04_attention(q, q, q, allowed)
    assert torch.count_nonzero(output[:, 0]) == 0
    assert torch.count_nonzero(weights[:, 0]) == 0
    output.square().sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_pre_norm_residual_matches_reference():
    torch.manual_seed(20)
    connection = SublayerConnection(8, dropout=0).double()
    layer = nn.Linear(8, 8).double()
    x = torch.randn(2, 4, 8, dtype=torch.double)
    normalized = nn.functional.layer_norm(
        x, (8,), connection.norm.a, connection.norm.b, connection.norm.eps)
    torch.testing.assert_close(connection(x, layer), x + layer(normalized))
    # A zero sublayer preserves the residual exactly, including gradients.
    x.requires_grad_()
    connection(x, lambda z: z * 0).sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_decoder_cannot_observe_future_target_tokens():
    torch.manual_seed(21)
    model = build_transformer(16, 16, d_model=16, head=4, d_ff=32, N=1, dropout=0).eval()
    src = torch.tensor([[3, 4, 5, 6]])
    first = torch.tensor([[1, 3, 4, 5]])
    changed = torch.tensor([[1, 3, 9, 10]])
    src_mask = src.ne(0).unsqueeze(1)
    mask = subsequent_mask(4)
    with torch.no_grad():
        a = model(src, first, src_mask, mask)
        b = model(src, changed, src_mask, mask)
    torch.testing.assert_close(a[:, :2], b[:, :2])
