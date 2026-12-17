import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from batched_translation import (
    PAD, EOS, UNK, Translator, encode, evaluate, make_loader,
    split_pairs, tokenize, vocabulary, metric_percent,
)


def test_unicode_tokenization_and_unknown():
    assert tokenize("Été, très bien!") == ["été", ",", "très", "bien", "!"]
    vocab = vocabulary([("été",)])
    assert encode(["inconnu"], vocab) == [UNK, EOS]


def test_source_groups_do_not_overlap():
    pairs = [(("a",), ("x",)), (("a",), ("y",)), (("b",), ("z",)), (("c",), ("w",))]
    partitions = split_pairs(pairs)
    groups = [{source for source, _ in part} for part in partitions]
    assert sum(map(len, groups)) == 3
    assert len(set.union(*groups)) == 3
    assert sum(map(len, partitions)) == len(pairs)
    assert split_pairs(pairs) == partitions


def test_padding_attention_and_backward():
    pairs = [(("a", "b"), ("x", "y")), (("a",), ("x",))]
    sv = vocabulary(s for s, _ in pairs)
    tv = vocabulary(t for _, t in pairs)
    src, tgt = next(iter(make_loader(pairs, sv, tv, 2)))
    model = Translator(len(sv), len(tv), hidden=8)
    outputs, hidden, mask = model.encode_source(src)
    _, _, attention = model.step(torch.ones(2, dtype=torch.long), hidden, outputs, mask)
    assert torch.count_nonzero(attention[~mask]) == 0
    torch.testing.assert_close(attention.sum(-1), torch.ones(2))
    logits = model(src, tgt)
    assert logits.shape == (2, tgt.shape[1], len(tv))
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten(), ignore_index=PAD)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_generation_and_multi_reference_metrics():
    pairs = [(("a",), ("x",)), (("a",), ("y",)), (("b",), ("x",))]
    sv = vocabulary(s for s, _ in pairs)
    tv = vocabulary(t for _, t in pairs)
    model = Translator(len(sv), len(tv), hidden=8)
    report = evaluate(model, pairs, sv, tv, torch.device("cpu"), max_steps=3)
    assert report["source_sentences"] == 2
    assert 0 <= report["bleu"] <= 100
    assert 0 <= report["chrf"] <= 100


def test_free_running_does_not_read_target_tokens():
    torch.manual_seed(22)
    model = Translator(12, 12, hidden=8).eval()
    src = torch.tensor([[4, 5, EOS]])
    first = torch.tensor([[6, 7, EOS]])
    changed = torch.tensor([[8, 9, EOS]])
    torch.testing.assert_close(model(src, first, teacher_forcing=0),
                               model(src, changed, teacher_forcing=0))
    # Teacher forcing consumes target[t-1], never target[t].
    a, b = model(src, first, 1), model(src, changed, 1)
    torch.testing.assert_close(a[:, 0], b[:, 0])
    assert not torch.allclose(a[:, 1], b[:, 1])


def test_no_attention_and_padding_preserve_encoder_state():
    torch.manual_seed(23)
    model = Translator(12, 12, hidden=8, use_attention=False).eval()
    src = torch.tensor([[4, 5, EOS]])
    padded = torch.tensor([[4, 5, EOS, PAD, PAD]])
    a, ha, ma = model.encode_source(src)
    b, hb, mb = model.encode_source(padded)
    torch.testing.assert_close(ha, hb)
    token = torch.ones(1, dtype=torch.long)
    la, _, wa = model.step(token, ha, a, ma)
    lb, _, wb = model.step(token, hb, b, mb)
    torch.testing.assert_close(la, lb)
    assert wa.count_nonzero() == wb.count_nonzero() == 0


def test_batched_evaluation_matches_single_sentence_evaluation():
    torch.manual_seed(24)
    pairs = [(("a",), ("x",)), (("a",), ("y",)), (("a", "b"), ("z",))]
    sv, tv = vocabulary(s for s, _ in pairs), vocabulary(t for _, t in pairs)
    model = Translator(len(sv), len(tv), hidden=8)
    one = evaluate(model, pairs, sv, tv, torch.device("cpu"), max_steps=3, batch_size=1)
    batch = evaluate(model, pairs, sv, tv, torch.device("cpu"), max_steps=3, batch_size=8)
    assert one == batch


def test_metric_boundaries_reject_real_errors_instead_of_clipping():
    assert metric_percent(100.00000000000004) == 100
    assert metric_percent(-1e-12) == 0
    assert metric_percent(73.25) == 73.25
    for invalid in [100.001, -0.01, float('nan'), float('inf')]:
        with pytest.raises(ValueError):
            metric_percent(invalid)


def test_perfect_multi_reference_translation_is_exactly_100(monkeypatch):
    pairs = [(("a",), ("x",)), (("a",), ("y",)), (("b",), ("x",))]
    sv, tv = vocabulary(s for s, _ in pairs), vocabulary(t for _, t in pairs)
    model = Translator(len(sv), len(tv), hidden=8)
    monkeypatch.setattr(model, 'generate', lambda src, steps: torch.tensor(
        [[tv['x'], EOS]] * src.size(0), device=src.device))
    report = evaluate(model, pairs, sv, tv, torch.device('cpu'), max_steps=3)
    assert report['bleu'] == report['chrf'] == 100
