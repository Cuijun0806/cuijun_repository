# Portfolio validation task log

## Java source synchronization (2026-12-17)

- User authorized importing the desktop Java learning code into main.
- Prepared 27 source files across five modules and 18 required game images.
- Kept desktop originals unchanged; backed up the previously tracked IDE workspace
  and removed only that generated file from the Git index.
- Added JDK 17-targeted build/run entry point, README and Java CI. Local validation:
  all 27 sources compile; 11 noninteractive console examples and 18 resource checks
  pass. Verify the branch CI before the user-authorized merge into main.
- GUI gameplay is not covered by console smoke checks; legacy puzzle behavior
  is retained and its known validation limits are documented.

## Baseline (2026-12-17)

- Branch: `refactor/portfolio-readme`; starting revision: `21d15fc`.
- Original checkout was clean on `main`; isolated linked worktree preserves it.
- GitHub PR #1: all four regression jobs succeeded at the starting revision.
- Hardware: RTX 4060 Laptop, 8 GiB VRAM; 16 GiB system RAM (about 5.7 GiB available).
- CPU environment: Python 3.13.9, PyTorch 2.12.0+cpu, pytest 8.4.2,
  pandas 2.3.3, sklearn 1.7.2, XGBoost 3.2.0, LightGBM 4.7.0, Biopython 1.87.
- GPU environment: Python 3.11.15, PyTorch 2.5.1+cu121; CUDA available.
- Complete local regression after P0 fixes: **24 passed** (Transformer 9,
  forecasting 6, translation 4, biological classification 5). This includes all
  17 existing tests plus seven new reference/temporal regressions.
- Test command: `python scripts/run_regression.py --output <local-output>`;
  optional `--extra-site <dependency-directory>` supports isolated small dependencies.

## Findings requiring verification

- Forecast CSVs overlap on 2015-07-31. Use only August as the untouched external test.
- Fixed nonstandard Transformer residual ordering to standard pre-norm, documenting
  the difference from the paper's post-norm architecture.
- Installed sacrebleu 2.6.0 in a task-local directory, appended after existing
  site-packages so its bundled NumPy does not override the working environment.
- Biological sample/patient metadata and real FASTQ files have not yet been found.
- Automatic approval service intermittently returned HTTP 403; explicit worktree
  write permission was granted to continue local work.

## Prioritized work

- [x] P0: run all 17 existing tests; fix timestamp parsing and residual ordering;
  add output/gradient reference parity, causal isolation and temporal regressions.
- [x] P1: load benchmark completed: 24 overlapping hours excluded; 744 untouched
  August observations; five models/baselines, three expanding folds and five
  feature sets. Linear regression selected by CV RMSE (91.8003); test MAE 57.4704.
- [ ] P1 SKIPPED BY USER: biological source data were deleted due to size.
  Retain code tests; do not fabricate real-data results or sample identifiers.
- [x] P2: GPU smoke training/evaluation completed for translation attention/no-attention
  and Transformer copy. Preserve measured low-quality outputs as smoke evidence.
- [x] P2: current Python suites: **32 passed** (9 + 9 + 9 + 5), including forcing
  isolation, padding invariance and batched metric parity.
- [ ] P2 DEFERRED BY USER: full GPU training declined on 2026-12-17.
  Do not launch it automatically; no full-training quality claims are made.
- [x] P3: inspected historical GUI algorithms; implemented a GUI-free Julia core
  (GA, permutation PSO, SA), exact evaluation budgets and seeded experiments.
  **127 Julia assertions passed**; 10 independent runs per algorithm completed.
  Only a synthetic instance is used; historical raw city data were not migrated.
- [x] P4: isolated regression runner, root/per-project dependencies, pytest config,
  reproducibility documentation and Julia CI job prepared. CI must still be
  observed at the new pushed revision; prior green checks are not current proof.
- [x] P5: six source mappings, unpublished staging exporter and history-preserving
  migration decision document prepared. Export excludes raw data, old weights and
  identifier/local-path matches; user approval remains required for publication.
- [x] P5 candidate validation: all four exported Python suites pass (30 tests),
  and the exported Julia project passes 127 assertions without the original
  monorepo import paths. Six local layouts prepared at source revision `79bce42`.
  Four personal-path learning scripts and one non-UTF-8 historical output were
  excluded for manual review. No new sensitive-value matches in this round's code.
- [ ] P5 PUBLICATION GATE: inspect candidate layouts and choose a reviewed history
  strategy before creating any independent public repository. No history rewritten.
- [x] P6 DESIGN: concrete CuiAgent component contracts, bounded loop, provider
  adapters, MCP lifecycle, permission/context/memory/usage invariants and an
  offline-first evaluation plan written after the existing-project validation.
- [ ] P6 IMPLEMENTATION: not yet implemented or benchmarked. Live/paid integration
  tests need separate approval; do not describe planned adapter support as tested.

## Authorization boundaries

Large dependency installs, long GPU training and paid API calls require explicit
confirmation. No merge, force-push, history rewrite, deletion of original assets,
new public repository, visibility change or raw-data publication is authorized.
Only reviewed source, tests, documentation and non-sensitive experiment summaries
may be committed to the existing branch/PR.

## Sensitive-material audit

- Historical TSP GUI source (in Git history and local backup) contains hardcoded
  name and student ID. User has been informed. Do not re-publish the unredacted
  backup or rewrite/delete original history without explicit authorization.
- The current branch retains tracked Python bytecode from history. Test runner
  should set `PYTHONDONTWRITEBYTECODE=1` so local validation does not churn it.

## CI-discovered regression

- At `91690a5`, four jobs passed; translation failed because SacreBLEU can return
  `100.00000000000004` for a perfect match. Kept the original strict [0,100] test.
- Added metric boundary normalization only within 1e-10, rejecting nonfinite or
  genuinely out-of-range values. Added a perfect multi-reference golden fixture
  and invalid-score tests. No broad clipping, deleted tests or relaxed assertions.

## Handoff

- Seven functional/documentation commits completed before the final portfolio
  summary; existing PR #1 remains draft and must not be merged automatically.
- P0, load P1, code-level P2, P3 and P4 local validation are complete.
- P1 biological experiment is skipped, and full P2 GPU training is deferred by user.
- P5 public repositories/history migration need approval; P6 is a design only.
- Check the exact pushed revision's GitHub Actions; do not substitute old green checks.
- SYNC RESOLVED: user completed GitHub login; normal fast-forward push from
  `21d15fc` to `6bae1ad` succeeded. No force push, merge or history rewrite occurred.
  The next documentation commit records that resolution. Check that final
  revision's five CI jobs (four Python projects and TSP) before claiming CI green.
