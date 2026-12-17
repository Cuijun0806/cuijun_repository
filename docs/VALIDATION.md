# Verified execution and reproduction

## Environment (2026-12-17)

CPU: Python 3.13.9, torch 2.12.0+cpu, NumPy 2.3.5, pandas 2.3.3,
scikit-learn 1.7.2, XGBoost 3.2.0, LightGBM 4.7.0, Biopython 1.87,
pytest 8.4.2, SacreBLEU 2.6.0. GPU smoke: Python 3.11.15,
torch 2.5.1+cu121, CUDA 12.1, RTX 4060 Laptop 8 GiB, driver 616.56.
Syslab 26.3.1.7499, Julia 1.10.10+4; solver requires standard Julia only.
CUDA toolkit compiler was not found on PATH; prebuilt PyTorch CUDA runtime works.

Do not install all dependencies merely to run one project. Use its requirements
file and select the intended CPU/CUDA PyTorch build. No large dependency changes,
paid API calls or full model training were performed in this session.

## Regression tests

```bash
python scripts/run_regression.py --output .local-results/tests
julia --startup-file=no TSP-Optimization-Solver/test/runtests.jl
```

The runner uses separate interpreters for project imports, reports each exit code
and retains stdout/stderr plus a summary JSON. No failing test is suppressed.
All 17 original regressions pass; after correctness/experiment additions, the
four Python suites have 32 tests. TSP has 127 passing Julia assertions.

CI additionally exposed SacreBLEU's perfect-score floating-point roundoff
(100.00000000000004). The metric boundary normalizes only 1e-10 boundary noise;
nonfinite or genuinely invalid values raise errors. Original strict assertions
remain, with a perfect multi-reference golden fixture and invalid-value tests.

On restricted Windows systems, pytest's existing default temp/cache directories
may be inaccessible. Use a new task-owned --basetemp and cache_dir (the runner
already does this). This is an environment failure, not a reason to skip a test.
Do not point --basetemp at a directory containing user data: pytest clears it.

## Experiment status

| Project | Evidence | Remaining limits |
|---|---|---|
| Load forecasting | Real chronological holdout, 3-fold rolling CV, five predictors, feature ablation | One held-out month; units, license and provenance unresolved |
| Transformer | Reference output/gradient parity and GPU copy smoke | Full learning benchmark deferred; no language-model claim |
| Translation | Padding/forcing/metric tests and GPU attention-ablation smoke | Full training deferred; tiny smoke is not quality evidence |
| Bio-sequence | Genuine group logic verified with synthetic test fixtures | Real data deleted; user requested skipping experiment |
| TSP | Permutation/invariant tests and ten seeded runs per heuristic | One synthetic instance, no certified optimum |

## Artifact policy

Checked-in JSON/CSV/PNG records describe actual runs and include configuration,
hashes, versions, fold boundaries or seeds. Full model files, raw predictions,
private FASTQ/sample manifests and unrelated local paths stay out of new commits.
Old tracked models and bytecode remain for history preservation, so set
PYTHONDONTWRITEBYTECODE=1 when validating locally.

Source hashes identify experiment code even when the run precedes its own Git
commit. Tiny smoke timings include startup/warmup and must not be extrapolated
as full-corpus performance claims. TSP timings exclude compilation warmup.

## Maintenance

One independent change per commit; no merge or force-push. Update TASKS.md with
new results and blockers. Keep raw-data licenses and privacy checks separate
from code availability. Historical TSP GUI contains a student ID: do not publish
copies or split its unreviewed history into new public repositories.
