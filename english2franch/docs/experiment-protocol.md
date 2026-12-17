# Translation experiment protocol

```bash
python -m pip install -r english2franch/requirements-experiments.txt
python english2franch/scripts/experiment.py --device cpu --output results/translation-smoke
# Full run requires compute approval:
python english2franch/scripts/experiment.py --device cuda --max-sources 0 --max-tokens 30 --hidden 128 --batch-size 64 --epochs 5 --purpose benchmark --output results/translation-benchmark
```

Normalize Unicode, tokenize, deduplicate pairs, then group alternative references
by source sentence before splitting. Fit vocabularies on training sentences only.
Pack source GRUs, mask source PAD and ignore target PAD in token-average NLL.
Teacher forcing feeds target t-1, never target t. Select checkpoints by validation
NLL before free-running test BLEU/chrF; preserve all references and metric signatures.

Additive attention: e(t,s)=vᵀ tanh(Wk hs+Wq d(t-1)), alpha=softmax(e),
context=sum(alpha*hs). The control sets context=0, retaining encoder final state,
decoder dimensions and initial seed. Unused attention parameters remain stored;
this isolates context rather than matching active parameter counts.
Training NLL uses scheduled teacher forcing; validation NLL uses full forcing.

The 2026-12-17 **smoke run** used 128 source groups, hidden=32, batch=32,
max_tokens=12, one epoch per arm. Both arms trained and evaluated on RTX 4060
Laptop: total runner time 3.57 s, peak allocated CUDA memory 26.82 MiB,
RSS about 1.13 GiB. These measurements do not establish full-corpus requirements
or translation quality. [Real report and examples](../results/smoke-2026-12-17/report.json).

The original corpus has 63,594 lines before filtering/deduplication. Full GPU
training was declined by the user in this session. Exact source separation does
not remove near-duplicate templates. Metrics use normalized/tokenized text.
Multiple seeds and corpus provenance/license remain unresolved. Historical
weights are preserved; smoke outputs are not advertised as full-training results.
