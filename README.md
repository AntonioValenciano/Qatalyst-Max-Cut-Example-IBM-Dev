# Max-Cut with QAOA on IBM Quantum — QCentroid Solver

QAOA solver for the **Maximum Cut** problem. The graph is mapped to an exact QUBO,
the QUBO is translated to the equivalent antiferromagnetic Ising cost Hamiltonian, and a
depth-limited QAOA circuit (Qiskit) is optimized by a classical optimizer. Execution runs
either on a **local statevector sampler** (default, no credentials needed) or on **IBM
Quantum hardware** through Qiskit Runtime `SamplerV2`.

## Problem

Given an undirected graph `G(V, E)` with adjacency matrix `A_ij` and edge weights `w_ij`,
partition the vertices into two subsets so that the total weight of the severed edges is
maximal.

- Decision variables: `x_i ∈ {0,1}` (1 → Partition A, 0 → Partition B)
- Cut value: `C(x) = Σ_(i,j)∈E w_ij (x_i + x_j − 2 x_i x_j)`
- QUBO (minimization): `Q(x) = 2 Σ_(i,j)∈E w_ij x_i x_j − Σ_i d_i x_i = −C(x)`
- Canonical matrix form: `Q_ii = −d_i`, `Q_ij = Q_ji = w_ij`, min `xᵀQx`
- Ising form used for the QAOA cost Hamiltonian: `H = ½ Σ w_ij Z_i Z_j − W/2`, so `⟨H⟩ = Q(x)`
- Constraints: none (pure QUBO). Optional symmetry breaking `x_1 = 0` is applied as a
  post-processing relabeling, since `C(x) = C(1−x)`.

Vertices are labeled **1..V**, consistent with the mathematical definition (row `0` of
`Aij` is vertex `1`).

## Files

| File | Purpose |
|---|---|
| `qcentroid.py` | Mandatory solver entry point (`run()`), deployed to the platform |
| `app.py` | Local test harness — static, never edited; loads `input.json` and calls `run()` |
| `input.json` | Local fixture: `{"data": ..., "solver_params": ...}` — edit this to try scenarios |
| `requirements.txt` | Pinned non-stdlib dependencies |
| `README.md` | This document |
| `pseudocode.txt` / `mermaid_flow_chart` | Walkthrough and flowchart of `run()` |
| `summary` | Short summary of the generated bundle |

## Input format (`input_data`)

```json
{
  "V": 5,
  "E": 6,
  "Aij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]],
  "wij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]]
}
```

- `V` (**required**): number of vertices.
- `Aij` (**required**): `V × V` symmetric 0/1 adjacency matrix with zero diagonal.
- `wij` (optional): `V × V` symmetric non-negative weight matrix. If omitted, unit weights
  `w_ij = A_ij` are assumed (unweighted Max-Cut) and that fallback is logged.
- `E` (optional): declared edge count; if it disagrees with `Aij`, the adjacency matrix wins
  and the discrepancy is logged.

Unrecognized keys raise a `ValueError` instead of being silently ignored.

## Solver parameters (`solver_params`)

| Key | Default | Description |
|---|---|---|
| `reps` | `2` | QAOA depth `p` (number of cost/mixer layers in `QAOAAnsatz`) |
| `optimizer` | `"COBYLA"` | Classical optimizer for the variational angles (`COBYLA`, `POWELL`, `NELDER-MEAD`) |
| `maxiter` | `150` | Maximum optimizer iterations (`scipy.optimize.minimize` option) |
| `shots` | `2048` | Shots per circuit evaluation |
| `seed` | `42` | RNG seed for the local sampler and random initial point (`null` → non-deterministic) |
| `backend_mode` | `"local"` | `"local"` = `StatevectorSampler`; `"ibm"` = IBM Quantum hardware via Qiskit Runtime |
| `backend_name` | `null` | Specific IBM backend (e.g. `"ibm_brisbane"`); `null` → `service.least_busy(...)` |
| `optimization_level` | `3` | Transpiler optimization level (0–3) |
| `enable_dynamical_decoupling` | `true` | Runtime `SamplerV2` dynamical-decoupling error suppression (hardware only) |
| `initial_point_strategy` | `"ramp"` | Initial angles: `"ramp"` (annealing-inspired schedule) or `"random"` |
| `break_symmetry` | `true` | Relabel the returned solution so that `x_1 = 0` (constraint 3; cut value unchanged) |
| `compute_exact_reference` | `true` | Brute-force the true maximum cut for comparison (only when `V ≤ 20`) |
| `generate_plots` | `true` | Write visualizations to `additional_output/` |

Unrecognized keys raise a `ValueError`. An omitted-but-known key still defaults, and that
fallback is logged to `qcentroid-user-log` — check Execution logs (or stdout locally) to
see which defaults a job actually used.

### IBM Quantum credentials

Credentials are **never** taken from `solver_params`. When `backend_mode = "ibm"`, the solver
reads them from `extra_arguments` (`ibm_token` / `token` / `IBM_QUANTUM_TOKEN`, plus optional
`channel` and `instance`) or from the environment variables `QISKIT_IBM_TOKEN` /
`IBM_QUANTUM_TOKEN` / `QISKIT_IBM_CHANNEL` / `QISKIT_IBM_INSTANCE`. If no token is given, the
saved Qiskit account on the machine is used. `extra_arguments` is never written to
`additional_output/`.

## Output (`run()` return value)

```json
{
  "x": [0, 1, 1, 0, 0],
  "V_A": [2, 3],
  "V_B": [1, 4, 5],
  "E_cut": [[1, 2], [1, 3], [2, 4], [3, 4], [3, 5]],
  "Q_x": -5.0,
  "CutSize": 5.0,
  "Efficiency": 0.8333333333333334
}
```

Matches the registered output schema exactly, key for key.

### Benchmark metrics

| Metric | Goal | Where to find it |
|---|---|---|
| `Q_x` | lower is better | `run()` output, `metadata.json → benchmark_metrics`, Execution log, `solution_summary.png` |
| `CutSize` | higher is better | same as above |
| `Efficiency` | higher is better | same as above (`CutSize / W`) |

`Q_x = −CutSize` by construction (the QUBO is exact, no penalty terms), and
`Efficiency = CutSize / W` where `W` is the total edge weight.

## Visualizations

With `generate_plots = true`, these land in `additional_output/` (Assets tab):

- `graph_partition.png` — node-link diagram of the partitioned graph, severed edges in red.
- `qubo_matrix.png` — heatmap of the QUBO matrix `Q`, for sanity-checking the mapping.
- `convergence.png` — expected `Q(x)` per objective evaluation and the best sampled `CutSize`,
  with the exact optimum as a reference line when available.
- `sample_distribution.png` — measured bitstring probabilities at the optimal angles, annotated
  with each bitstring's cut value.
- `solution_summary.png` — partition sizes, cut vs. uncut weight, and the three benchmark
  metrics `Q_x`, `CutSize`, `Efficiency`.

`metadata.json` (always written) holds everything outside the output schema: benchmark metrics,
graph statistics, the QUBO matrix, the exact reference and approximation ratio, optimal QAOA
angles, optimizer trace, transpiled depth, qubit count and timings. `input_used.json` records
the resolved `data` / `solver_params` for every job.

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Edit `input.json` to try a different graph or tuning — `app.py` itself never needs touching.
Set `"backend_mode": "ibm"` (and provide a token via `extra_arguments` in `input.json` or the
environment) to execute on real IBM Quantum hardware.

## Deploying to QCentroid

1. Register the use case with the input spec `{"V", "E", "Aij", "wij"}` and the output spec
   `{"x", "V_A", "V_B", "E_cut", "Q_x", "CutSize", "Efficiency"}`.
2. Push this repository to Git (do not rename `qcentroid.py`, do not change `run()`'s signature).
3. Connect the repo via the SSH deploy key, then pull and build on the platform.
4. Provide the IBM Quantum token through the platform's secret/`extra_arguments` mechanism when
   running with `backend_mode = "ibm"`.
5. Launch jobs and review Execution logs and the Assets tab.

## Caveats

- QAOA is a heuristic variational algorithm: with small `reps` or few `shots` the returned cut
  may be sub-optimal. Increase `reps`, `shots` and `maxiter` for better quality.
- On hardware, each objective evaluation is a queued circuit execution; `maxiter × shots` drives
  the total QPU time and cost. Start with the local mode to tune, then switch to `"ibm"`.
- Brute-force reference is only computed for `V ≤ 20`.
