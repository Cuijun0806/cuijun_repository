# Bio-sequence Classification | 生物序列感染状态分类

This educational project compares logistic regression and random forest on FASTQ read features (GC content, base composition and 3-mer frequencies). The original coursework script is retained as historical material; its random read-level split is not valid evidence of generalization to unseen biological samples.

## Revised experiment

Use grouped_classification.py with a local manifest CSV (do not commit sensitive metadata):

```csv
path,sample_id,label
reads/control_a.fastq.gz,control_a,0
reads/control_b.fastq.gz,control_b,0
reads/case_a.fastq.gz,case_a,1
reads/case_b.fastq.gz,case_b,1
```

The paths and IDs above are illustrative. Supply the actual biological grouping: repeated files, technical replicates or sequencing reads from the same independent biological unit must share an ID. When multiple samples come from one donor, choose a donor-level split or adapt the protocol to the study design. This script requires one binary label per group and at least two groups per class.

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python grouped_classification.py /path/to/manifest.csv --max-reads 1000 --seed 42
```

The held-out split is stratified at group level. Scaling is fitted inside the logistic-regression pipeline on training reads only. The report includes a prior baseline, accuracy, F1 and ROC AUC at read level and after averaging probabilities within held-out groups.

## Mathematical model and measured status

The feature vector is GC fraction, four base fractions and 64 normalized 3-mer
frequencies. Logistic regression estimates `P(y=1|x)=sigmoid(wᵀx+b)` after
train-only standardization; random forests provide a nonlinear comparison and
the prior classifier estimates the training class frequency. Read probabilities
are averaged per held-out biological group before sample-level scoring.

Accuracy and F1 use threshold 0.5; ROC-AUC uses probabilities. A read inherits
its sample label, so a high read-level score does not establish cell-level
infection prediction. Sample independence is the statistical experimental unit.

On 2026-12-17, all five code regression tests passed. Their tiny artificial FASTQ
fixtures test logic only, not biological performance. The user confirmed that
the large original data were deleted and requested skipping real-data experiments.
No new real-data Accuracy/F1/AUC, ablation or clinical claim is reported.

## Remaining limitations

- FASTQ sequence labels are inherited from the sample; they do not establish the infection state of individual cells or reads.
- The original data and true sample/donor mapping were not available for this refactor. No new real-data accuracy or medical claim is made.
- First-N-read sampling, batch effects, sequencing depth, class imbalance and correlated reads can bias results. Validate the biological unit and dataset provenance; consider repeated group splits and group-level confidence intervals before reporting findings.
- For mixed labels within a donor, use a different group-aware protocol rather than assigning an artificial common label.
- This is an educational research prototype, not a clinical diagnostic system.
