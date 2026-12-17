# Independent project preparation (not published)

The six intended names and source mappings are tracked in configs/project-split.json.

| Proposed repository | Current source | Current evidence |
|---|---|---|
| Transformer-from-scratch | transformer | Numerical parity and tiny GPU copy smoke |
| Energy-Load-Forecasting | PowerPredict_project | Real rolling CV/holdout and ablations |
| TSP-Optimization-Solver | TSP-Optimization-Solver | Julia invariants and seeded synthetic benchmark |
| Bio-Sequence-Classification | biological project | Group-safe implementation; real data unavailable |
| Seq2Seq-Translation | english2franch | Batch/mask tests and attention-ablation smoke |
| AI-Learning-Notes | learning_code, DL_learning, NLP | Study code, not representative benchmark results |

```bash
python scripts/prepare_projects.py --output .portfolio-staging/review-01
```

The command prepares six local source layouts without creating public repositories,
copying raw data/models, altering remotes or rewriting any history. It refuses to
overwrite an existing destination. Potential credentials, student identifiers and
personal machine paths block individual source files, which are listed for review
without printing sensitive values. This heuristic is not a complete secret scanner.

## Publication gate and history

1. Review the local layouts and corpus/data licenses. Resolve all excluded files.
2. The historical TSP GUI contains a student ID. The present monorepo history is
   preserved; never blindly import its complete history into six public projects.
3. Prefer retaining applicable commit history using a **new disposable clone** and
   a reviewed path-filtering migration, after the user approves that history
   transformation. Never run filtering, reset or force-push on the original repo.
4. If privacy makes a clean initial snapshot preferable, obtain the user's choice;
   preserve the source repository and record its exact source revision either way.
5. Confirm each new repository's name, visibility, description, license and data
   inclusion before creating/publishing. No such approval has been obtained yet.

Source-only staging can omit datasets referenced by README defaults and images
from historical reports. It is a review candidate, not an already published or
fully self-contained distribution. Test entry points work without real datasets.

## Interview readiness

Lead with experimentally supported claims: temporal leakage prevention and simple
baselines for forecasting; masking, gradient/reference parity and pre/post-norm
for Transformer; teacher forcing versus generation for translation; biological
independence for classification; permutation operators and compute budgets for TSP.
Do not claim full-model quality from smoke runs or clinical validity from read-level
classification. Notes belong in the learning repository, not the project leaderboard.
