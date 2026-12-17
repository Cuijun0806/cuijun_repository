# TSP Optimization Solver

GUI-independent Julia implementations of genetic search, permutation particle
swarm optimization and simulated annealing. Inspired by the historical Syslab
coursework in Git commit `eddfcd2`; the original GUI/data remain untouched.
The new core contains no student identifiers and requires only Julia's standard
library. Headless plot export uses the existing Python matplotlib installation.

## Model and algorithms

For a permutation π of n cities, minimize
`L(π)=Σ_(i=1..n-1) D[π_i,π_(i+1)] + D[π_n,π_1]`.
The closing edge is added once. Inputs must be finite, symmetric, nonnegative
distance matrices with zero diagonals. Returned routes are city permutations,
rotated to a requested start without duplicating the first city.

- GA: tournament selection, order crossover, inversion mutation, steady-state elitism.
- PSO: swaps toward personal/global best permutations plus inversion mutation;
  this is discrete permutation PSO, not continuous position/velocity PSO.
- SA: inversion proposals, acceptance `min(1, exp(-ΔL/T))`, geometric cooling.

All solvers use a local RNG. One history entry is recorded per objective call;
the final evaluated proposal can update the best result. Equal evaluation budgets
avoid comparing unlike iteration counts, but do not guarantee equal wall time.

## Run and GUI boundary

```julia
include("src/TSPSolver.jl")
using .TSPSolver
D = euclidean_distances([0.0 0.0; 1.0 0.0; 1.0 1.0; 0.0 1.0])
result = solve_tsp(D; algorithm=:ga, seed=42, max_evaluations=5000, start=1)
```

```bash
julia --startup-file=no TSP-Optimization-Solver/test/runtests.jl
julia --startup-file=no TSP-Optimization-Solver/scripts/benchmark.jl results/tsp
python TSP-Optimization-Solver/scripts/plot_results.py results/tsp
```

A GUI callback should validate/import coordinates, construct D, invoke `solve_tsp`,
then display `result.route`, `result.distance` and `result.convergence`. Solver
functions do not import TyAppDesigner, open windows, write files or depend on
GUI state. Historical latitude/longitude data require great-circle distances;
do not interpret Euclidean coordinate units as kilometers.

## Verified experiment (2026-12-17)

Syslab Julia 1.10.10+4: **127 assertions passed**. Tests cover a square with exact
optimum 4, invalid inputs, permutation-preserving operators, seed reproducibility,
global-RNG isolation, returned distance and monotone best-so-far histories.

30 uniform random 2-D cities, coordinate seed 2026, run seeds 0–9,
5,000 objective calls per run, population 50; compile warmup excluded:

| Algorithm | Mean distance | SD | Best | Mean seconds |
|---|---:|---:|---:|---:|
| GA | 5.3223 | 0.2972 | 4.9164 | 0.0111 |
| Permutation PSO | 8.8110 | 0.6523 | 7.5096 | 0.0055 |
| SA | 6.2157 | 0.2482 | 5.8759 | 0.0019 |

See [measured records](results/benchmark-2026-12-17/manifest.toml).
These are one synthetic instance, not historical city routes or certified optima.
Hyperparameter tuning, larger instance suites, optimality gaps and confidence
intervals remain future work. Timing is hardware-specific.

TyPlot was tried first in the installed Syslab 26.3.1 environment, but its headless
initialization failed with `MethodError: pygui(::Symbol)`. The solver is unaffected.
Plotting therefore uses the already-installed matplotlib, without modifying the
vendor packages or requiring a graphical desktop.
