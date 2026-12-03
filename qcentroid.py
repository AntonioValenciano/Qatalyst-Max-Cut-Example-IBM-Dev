"""QCentroid solver entry point - QAOA for Max-Cut on IBM Quantum.

This module implements the Maximum Cut problem formulated as a QUBO and
solved with a depth-limited QAOA circuit (Qiskit), executed either on a local
statevector sampler or on IBM Quantum hardware through Qiskit Runtime.

Do not rename this file and do not change the run() signature - the platform's
execution engine looks specifically for qcentroid.py::run().

Mathematical model implemented here
-----------------------------------
  Sets        : V = {1..V}, E = {(i,j) : A_ij = 1, i < j}
  Parameters  : A_ij (adjacency), w_ij (edge weights), d_i (weighted degree),
                W = sum of all edge weights
  Variables   : x_i in {0,1}  (1 -> Partition A, 0 -> Partition B)
  Objective   : min Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j - sum_i d_i x_i
                         = -C(x), with C(x) = sum w_ij (x_i + x_j - 2 x_i x_j)
  Constraints : none (pure QUBO); optional symmetry breaking x_1 = 0
  Ising form  : H = 0.5 * sum_{(i,j) in E} w_ij Z_i Z_j - W/2, so <H> = Q(x)
"""

import json
import logging
import os
import re
import time
from contextlib import ExitStack
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless platform: figures are files under additional_output/
import matplotlib.pyplot as plt
from scipy.optimize import minimize

from qiskit import transpile
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import StatevectorSampler
from qiskit.quantum_info import SparsePauliOp

logger = logging.getLogger("qcentroid-user-log")

ADDITIONAL_OUTPUT_DIR = "additional_output"

# --- Contract: the only accepted keys -------------------------------------
KNOWN_INPUT_DATA_KEYS = {"V", "E", "Aij", "wij"}
KNOWN_SOLVER_PARAMS = {
    "reps",
    "optimizer",
    "maxiter",
    "shots",
    "seed",
    "backend_mode",
    "backend_name",
    "optimization_level",
    "enable_dynamical_decoupling",
    "initial_point_strategy",
    "break_symmetry",
    "compute_exact_reference",
    "generate_plots",
}

ALLOWED_OPTIMIZERS = {"COBYLA", "POWELL", "NELDER-MEAD"}
ALLOWED_BACKEND_MODES = {"local", "ibm"}
ALLOWED_INIT_STRATEGIES = {"ramp", "random"}
BRUTE_FORCE_MAX_VERTICES = 20  # 2^20 configurations is the practical ceiling


# Catches typos (e.g. "Aij" -> "AIj") that .get(key, default) would otherwise
# silently ignore by falling back to a default with no error at all.
def validate_input_data_keys(input_data: dict) -> None:
    unknown = set(input_data) - KNOWN_INPUT_DATA_KEYS
    if unknown:
        raise ValueError(
            f"Unknown input_data key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_INPUT_DATA_KEYS)}."
        )


def validate_solver_params(solver_params: dict) -> None:
    unknown = set(solver_params) - KNOWN_SOLVER_PARAMS
    if unknown:
        raise ValueError(
            f"Unknown solver_params key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_SOLVER_PARAMS)}."
        )


# Like dict.get(key, default), but logs when the key is absent and the default
# is applied - so a caller who omitted a param can see it in the Execution logs
# instead of silently losing control over that value.
def get_with_default(source: dict, key: str, default, label: str):
    if key in source:
        return source[key]
    logger.info(f"{label}: '{key}' not provided, using default {default!r}")
    return default


# --- Problem data ----------------------------------------------------------

# Data extraction - maps V, A_ij, w_ij and the declared edge count E
def load_problem_data(input_data: dict) -> Tuple[int, np.ndarray, np.ndarray, Optional[int]]:
    validate_input_data_keys(input_data)
    missing = {"V", "Aij"} - set(input_data)
    if missing:
        raise ValueError(f"Missing mandatory input_data key(s): {sorted(missing)}.")

    V = int(input_data["V"])
    A = np.array(input_data["Aij"], dtype=int)

    # w_ij is optional: the unweighted Max-Cut uses w_ij = A_ij (all weights 1)
    wij_raw = get_with_default(input_data, "wij", None, "input_data")
    if wij_raw is None:
        Wm = A.astype(float)
        logger.info("No 'wij' supplied: assuming unit weights w_ij = A_ij (unweighted Max-Cut).")
    else:
        Wm = np.array(wij_raw, dtype=float)

    declared_E_raw = get_with_default(input_data, "E", None, "input_data")
    declared_E = int(declared_E_raw) if declared_E_raw is not None else None
    return V, A, Wm, declared_E


# Data validation - A must describe an undirected simple graph; w_ij must be a
# non-negative symmetric matrix supported on the edges of A
def validate_graph(V: int, A: np.ndarray, Wm: np.ndarray) -> None:
    if V < 2:
        raise ValueError(f"V must be at least 2 to define a cut; received V={V}.")
    if A.shape != (V, V):
        raise ValueError(f"Adjacency matrix shape {A.shape} does not match V={V}.")
    if not np.array_equal(A, A.T):
        raise ValueError("Adjacency matrix must be symmetric for an undirected graph.")
    if not np.all(np.diag(A) == 0):
        raise ValueError("Adjacency matrix diagonal must be zero; self-loops are not supported.")
    if not np.all((A == 0) | (A == 1)):
        raise ValueError("Adjacency matrix must contain only binary values 0 or 1.")
    if Wm.shape != (V, V):
        raise ValueError(f"Weight matrix shape {Wm.shape} does not match V={V}.")
    if not np.allclose(Wm, Wm.T):
        raise ValueError("Weight matrix w_ij must be symmetric.")
    if np.any(Wm < 0):
        raise ValueError("Weight matrix w_ij must be non-negative.")
    if np.any((A == 0) & (Wm != 0)):
        logger.info("w_ij has non-zero entries where A_ij = 0; those entries are ignored.")


# Edge construction - E = {(i,j) : A_ij = 1, i < j}; vertices labeled 1..V
def build_edge_set(V: int, A: np.ndarray, Wm: np.ndarray) -> List[Tuple[int, int, float]]:
    edges: List[Tuple[int, int, float]] = []
    for i in range(V):
        for j in range(i + 1, V):
            if A[i, j] == 1:
                weight = float(Wm[i, j]) if Wm[i, j] != 0 else 1.0
                if Wm[i, j] == 0:
                    logger.info(
                        f"Edge ({i + 1},{j + 1}) has A_ij=1 but w_ij=0; using default weight 1.0."
                    )
                edges.append((i + 1, j + 1, weight))
    if not edges:
        raise ValueError("The graph has no edges: the Max-Cut problem is undefined.")
    return edges


# Degree calculation - d_i = sum_{j in N(i)} w_ij
def compute_degrees(V: int, edges: List[Tuple[int, int, float]]) -> Dict[int, float]:
    degrees = {i: 0.0 for i in range(1, V + 1)}
    for i, j, w in edges:
        degrees[i] += w
        degrees[j] += w
    return degrees


# QUBO matrix - Q_ii = -d_i, Q_ij = Q_ji = w_ij (canonical form min x^T Q x)
def build_qubo_matrix(
    V: int, edges: List[Tuple[int, int, float]], degrees: Dict[int, float]
) -> np.ndarray:
    Q = np.zeros((V, V), dtype=float)
    for i in range(1, V + 1):
        Q[i - 1, i - 1] = -degrees[i]
    for i, j, w in edges:
        Q[i - 1, j - 1] += w
        Q[j - 1, i - 1] += w
    return Q


# Cost Hamiltonian - Ising form H = 0.5 * sum w_ij Z_i Z_j - W/2, so <H> = Q(x)
def build_cost_hamiltonian(V: int, edges: List[Tuple[int, int, float]], W_total: float) -> SparsePauliOp:
    sparse_terms = [("ZZ", [i - 1, j - 1], 0.5 * w) for i, j, w in edges]
    hamiltonian = SparsePauliOp.from_sparse_list(sparse_terms, num_qubits=V)
    identity = SparsePauliOp("I" * V, coeffs=np.array([-0.5 * W_total], dtype=complex))
    return (hamiltonian + identity).simplify()


# --- Solution evaluation ---------------------------------------------------

# Cut value - C(x) = sum_{(i,j) in E} w_ij (x_i + x_j - 2 x_i x_j)
def cut_value(x: np.ndarray, edges: List[Tuple[int, int, float]]) -> float:
    total = 0.0
    for i, j, w in edges:
        if x[i - 1] != x[j - 1]:
            total += w
    return total


# QUBO objective - Q(x) = -C(x) (exact, no penalty terms needed)
def qubo_value(x: np.ndarray, edges: List[Tuple[int, int, float]]) -> float:
    return -cut_value(x, edges)


# Severed edge set - E_cut = {(i,j) in E : x_i != x_j}
def build_cut_edges(x: np.ndarray, edges: List[Tuple[int, int, float]]) -> List[List[int]]:
    return [[int(i), int(j)] for i, j, _ in edges if x[i - 1] != x[j - 1]]


# Partition construction - V_A = {i : x_i = 1}, V_B = {i : x_i = 0}
def build_partitions(V: int, x: np.ndarray) -> Tuple[List[int], List[int]]:
    V_A = [i for i in range(1, V + 1) if x[i - 1] == 1]
    V_B = [i for i in range(1, V + 1) if x[i - 1] == 0]
    return V_A, V_B


# Qiskit bitstrings are little-endian: the rightmost character is qubit 0
def bitstring_to_x(bitstring: str, V: int) -> np.ndarray:
    reversed_bits = bitstring[::-1]
    if len(reversed_bits) < V:
        raise RuntimeError(
            f"Measured bitstring '{bitstring}' is shorter than the number of vertices V={V}."
        )
    return np.array([int(reversed_bits[i]) for i in range(V)], dtype=int)


# Optional symmetry breaking (constraint 3): C(x) = C(1-x), so we can always
# relabel the partitions so that vertex 1 sits in Partition B (x_1 = 0)
def apply_symmetry_breaking(x: np.ndarray) -> np.ndarray:
    if x[0] == 1:
        return 1 - x
    return x


# Exact reference by exhaustive enumeration of 2^(V-1) partitions (x_1 = 0)
def brute_force_optimum(V: int, edges: List[Tuple[int, int, float]]) -> Tuple[float, List[int]]:
    best_cut = -1.0
    best_x: List[int] = []
    for mask in range(2 ** (V - 1)):
        x = np.zeros(V, dtype=int)
        for bit in range(V - 1):
            x[bit + 1] = (mask >> bit) & 1
        value = cut_value(x, edges)
        if value > best_cut:
            best_cut = value
            best_x = [int(v) for v in x]
    return best_cut, best_x


# --- QAOA execution --------------------------------------------------------

# Initial variational point: either a linear ramp (gamma increasing, beta
# decreasing - the standard annealing-inspired schedule) or random
def build_initial_point(
    param_names: List[str], reps: int, strategy: str, rng: np.random.Generator
) -> np.ndarray:
    if strategy == "ramp":
        gammas = np.array([(k + 1) / (reps + 1) * (np.pi / 2) for k in range(reps)])
        betas = np.array([(1.0 - (k + 1) / (reps + 1)) * (np.pi / 2) for k in range(reps)])
    else:
        gammas = rng.uniform(0.0, np.pi, size=reps)
        betas = rng.uniform(0.0, np.pi, size=reps)

    values: List[float] = []
    for name in param_names:
        match = re.search(r"\[(\d+)\]", name)
        index = int(match.group(1)) if match else 0
        index = min(index, reps - 1)
        lowered = name.lower()
        is_beta = ("\u03b2" in name) or ("beta" in lowered)
        values.append(float(betas[index]) if is_beta else float(gammas[index]))
    return np.array(values, dtype=float)


# Resolve IBM Quantum credentials from extra_arguments or the environment.
# Never logged and never written to additional_output/.
def resolve_ibm_credentials(extra_arguments: dict) -> Dict[str, Optional[str]]:
    extra = extra_arguments or {}
    token = (
        extra.get("ibm_token")
        or extra.get("IBM_QUANTUM_TOKEN")
        or extra.get("token")
        or os.environ.get("QISKIT_IBM_TOKEN")
        or os.environ.get("IBM_QUANTUM_TOKEN")
    )
    channel = extra.get("channel") or os.environ.get("QISKIT_IBM_CHANNEL") or "ibm_quantum"
    instance = extra.get("instance") or os.environ.get("QISKIT_IBM_INSTANCE")
    return {"token": token, "channel": channel, "instance": instance}


# Expected QUBO energy of a measured distribution: sum_b p(b) * Q(x(b))
def expected_qubo_from_counts(
    counts: Dict[str, int], V: int, edges: List[Tuple[int, int, float]]
) -> Tuple[float, np.ndarray, float]:
    total_shots = sum(counts.values())
    if total_shots == 0:
        raise RuntimeError("The sampler returned zero shots; cannot evaluate the QAOA objective.")
    accumulated = 0.0
    best_cut = -np.inf
    best_x = None
    for bitstring, shots in counts.items():
        x = bitstring_to_x(bitstring, V)
        value = cut_value(x, edges)
        accumulated += shots * (-value)
        if value > best_cut:
            best_cut = value
            best_x = x
    return accumulated / total_shots, best_x, float(best_cut)


# Full QAOA workflow: ansatz -> transpile -> classical optimization loop over
# sampled expectation values -> final sampling at the optimal parameters
def execute_qaoa(
    V: int,
    edges: List[Tuple[int, int, float]],
    hamiltonian: SparsePauliOp,
    reps: int,
    optimizer: str,
    maxiter: int,
    shots: int,
    seed: Optional[int],
    backend_mode: str,
    backend_name: Optional[str],
    optimization_level: int,
    enable_dd: bool,
    initial_point_strategy: str,
    extra_arguments: dict,
) -> dict:
    # Variational circuit for the cost Hamiltonian (depth = reps)
    ansatz = QAOAAnsatz(cost_operator=hamiltonian, reps=reps)
    ansatz.measure_all()

    rng = np.random.default_rng(seed)
    history: List[Dict[str, float]] = []
    best_overall = {"x": None, "cut": -np.inf}

    with ExitStack() as stack:
        # --- Backend / primitive selection ---
        if backend_mode == "ibm":
            # Lazy import so purely local runs do not require the runtime client
            from qiskit_ibm_runtime import QiskitRuntimeService, Session
            from qiskit_ibm_runtime import SamplerV2 as RuntimeSampler
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

            creds = resolve_ibm_credentials(extra_arguments)
            service_kwargs = {"channel": creds["channel"]}
            if creds["token"]:
                service_kwargs["token"] = creds["token"]
            if creds["instance"]:
                service_kwargs["instance"] = creds["instance"]
            logger.info(
                f"Connecting to IBM Quantum (channel={creds['channel']}, "
                f"token_supplied={bool(creds['token'])})"
            )
            service = QiskitRuntimeService(**service_kwargs)

            if backend_name:
                backend = service.backend(backend_name)
            else:
                backend = service.least_busy(operational=True, simulator=False, min_num_qubits=V)
            logger.info(f"Selected IBM Quantum backend: {backend.name}")

            pass_manager = generate_preset_pass_manager(
                optimization_level=optimization_level, backend=backend
            )
            isa_circuit = pass_manager.run(ansatz)

            session = stack.enter_context(Session(backend=backend))
            sampler = RuntimeSampler(mode=session)
            sampler.options.default_shots = shots
            sampler.options.dynamical_decoupling.enable = enable_dd
            if enable_dd:
                sampler.options.dynamical_decoupling.sequence_type = "XY4"
            resolved_backend_name = backend.name
        else:
            # Local exact statevector sampling (shot noise only, no device noise)
            isa_circuit = transpile(
                ansatz,
                basis_gates=["h", "rx", "ry", "rz", "cx"],
                optimization_level=optimization_level,
            )
            sampler = StatevectorSampler(default_shots=shots, seed=seed)
            resolved_backend_name = "qiskit.primitives.StatevectorSampler"
            logger.info("Running QAOA on the local StatevectorSampler (no IBM credentials used).")

        param_names = [p.name for p in isa_circuit.parameters]
        if len(param_names) != 2 * reps:
            raise RuntimeError(
                f"Transpiled circuit exposes {len(param_names)} parameters, expected {2 * reps}."
            )
        x0 = build_initial_point(param_names, reps, initial_point_strategy, rng)

        # --- Sampling helper shared by the optimizer loop and the final run ---
        def sample_counts(values: np.ndarray) -> Dict[str, int]:
            job = sampler.run([(isa_circuit, np.asarray(values, dtype=float))], shots=shots)
            result = job.result()
            data = result[0].data
            bit_array = getattr(data, "meas", None)
            if bit_array is None:
                # Fall back to the first classical register present in the result
                register_names = list(data.keys()) if hasattr(data, "keys") else []
                if not register_names:
                    raise RuntimeError("Sampler result contains no classical register data.")
                bit_array = getattr(data, register_names[0])
            return bit_array.get_counts()

        # --- Classical objective: expected Q(x) over the measured distribution ---
        def objective(values: np.ndarray) -> float:
            counts = sample_counts(values)
            energy, best_x, best_cut = expected_qubo_from_counts(counts, V, edges)
            if best_cut > best_overall["cut"]:
                best_overall["cut"] = best_cut
                best_overall["x"] = best_x
            history.append(
                {
                    "iteration": len(history) + 1,
                    "expected_Q": float(energy),
                    "best_cut_so_far": float(best_overall["cut"]),
                }
            )
            return float(energy)

        logger.info(
            f"Starting QAOA optimization: reps={reps}, optimizer={optimizer}, "
            f"maxiter={maxiter}, shots={shots}, backend={resolved_backend_name}"
        )
        t_solver = time.time()
        opt_result = minimize(
            objective,
            x0,
            method=optimizer,
            options={"maxiter": maxiter, "disp": False},
        )
        solver_seconds = time.time() - t_solver
        logger.info(
            f"QAOA optimization finished in {solver_seconds:.3f}s "
            f"({len(history)} objective evaluations, final expected Q={opt_result.fun:.4f})"
        )

        # --- Final sampling at the optimized angles ---
        final_counts = sample_counts(np.asarray(opt_result.x, dtype=float))
        final_energy, final_best_x, final_best_cut = expected_qubo_from_counts(final_counts, V, edges)
        if final_best_cut > best_overall["cut"]:
            best_overall["cut"] = final_best_cut
            best_overall["x"] = final_best_x

    if best_overall["x"] is None:
        raise RuntimeError(
            "QAOA produced no measured bitstring; check the backend status, the number of "
            "shots and the credentials supplied in extra_arguments."
        )

    return {
        "best_x": best_overall["x"],
        "optimal_parameters": [float(v) for v in np.asarray(opt_result.x, dtype=float)],
        "parameter_names": param_names,
        "initial_point": [float(v) for v in x0],
        "final_expected_Q": float(final_energy),
        "optimizer_fun": float(opt_result.fun),
        "optimizer_nfev": int(getattr(opt_result, "nfev", len(history))),
        "optimizer_message": str(getattr(opt_result, "message", "")),
        "history": history,
        "final_counts": {str(k): int(v) for k, v in final_counts.items()},
        "backend_name": resolved_backend_name,
        "circuit_depth": int(isa_circuit.depth()),
        "num_qubits": int(isa_circuit.num_qubits),
        "solver_seconds": float(solver_seconds),
    }


# --- Visualization helpers -------------------------------------------------
# The platform is headless: plots are written as files under additional_output/
# and surfaced in the job's Assets tab. The selection matches this problem's
# structure: a graph (node-link), a matrix parameter (QUBO heatmap), an
# iterative variational solver (convergence), a shot distribution (histogram)
# and one plot of the Output Data / benchmark metrics themselves.

def circular_layout(V: int, radius: float = 1.0) -> Dict[int, Tuple[float, float]]:
    import math

    positions = {}
    for idx, vertex in enumerate(range(1, V + 1)):
        angle = 2.0 * math.pi * idx / V + math.pi / 2.0
        positions[vertex] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


def save_graph_partition_plot(
    out_dir: str,
    V: int,
    edges: List[Tuple[int, int, float]],
    x: np.ndarray,
    cut_size: float,
    efficiency: float,
) -> str:
    positions = circular_layout(V)
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, j, w in edges:
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        is_cut = x[i - 1] != x[j - 1]
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="crimson" if is_cut else "lightgray",
            linewidth=2.8 if is_cut else 1.2,
            linestyle="-" if is_cut else "--",
            alpha=0.95 if is_cut else 0.65,
            zorder=1,
        )
        ax.text(
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            f"{w:g}",
            fontsize=8,
            color="dimgray",
            ha="center",
            va="center",
            zorder=2,
        )
    for vertex in range(1, V + 1):
        px, py = positions[vertex]
        in_a = x[vertex - 1] == 1
        ax.scatter(
            px,
            py,
            s=900,
            color="royalblue" if in_a else "darkorange",
            edgecolor="black",
            linewidth=1.5,
            zorder=3,
        )
        ax.text(
            px,
            py,
            f"{vertex}\n{'A' if in_a else 'B'}",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )
    ax.set_title(
        f"QAOA Max-Cut partition\nCutSize = {cut_size:g}, Efficiency = {efficiency:.2%}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("equal")
    ax.axis("off")
    path = os.path.join(out_dir, "graph_partition.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_qubo_matrix_plot(out_dir: str, Q_matrix: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Q_matrix, cmap="coolwarm", interpolation="nearest")
    ax.set_title("QUBO matrix $Q$ (min $x^T Q x$)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Vertex")
    ax.set_ylabel("Vertex")
    n = Q_matrix.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(1, n + 1))
    ax.set_yticklabels(range(1, n + 1))
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{Q_matrix[i, j]:g}",
                ha="center",
                va="center",
                fontsize=8,
                color="black",
            )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Coefficient")
    path = os.path.join(out_dir, "qubo_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_convergence_plot(
    out_dir: str, history: List[Dict[str, float]], exact_optimum: Optional[float]
) -> str:
    iterations = [h["iteration"] for h in history]
    energies = [h["expected_Q"] for h in history]
    best_cuts = [h["best_cut_so_far"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(iterations, energies, marker="o", markersize=3, color="slateblue")
    axes[0].set_title("QAOA objective convergence", fontweight="bold")
    axes[0].set_xlabel("Objective evaluation")
    axes[0].set_ylabel(r"Expected $Q(x)$ (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(iterations, best_cuts, marker="o", markersize=3, color="seagreen")
    if exact_optimum is not None:
        axes[1].axhline(
            exact_optimum,
            color="crimson",
            linestyle="--",
            label=f"Exact optimum = {exact_optimum:g}",
        )
        axes[1].legend()
    axes[1].set_title("Best sampled CutSize", fontweight="bold")
    axes[1].set_xlabel("Objective evaluation")
    axes[1].set_ylabel("CutSize (higher is better)")
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "convergence.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_sample_distribution_plot(
    out_dir: str,
    counts: Dict[str, int],
    V: int,
    edges: List[Tuple[int, int, float]],
    top_n: int = 16,
) -> str:
    total = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    labels = [bs for bs, _ in ranked]
    probabilities = [c / total for _, c in ranked]
    cuts = [cut_value(bitstring_to_x(bs, V), edges) for bs in labels]
    max_cut_sampled = max(cuts) if cuts else 0.0
    colors = ["crimson" if c == max_cut_sampled else "steelblue" for c in cuts]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(range(len(labels)), probabilities, color=colors, edgecolor="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=70, fontsize=8, family="monospace")
    ax.set_ylabel("Measured probability")
    ax.set_xlabel("Bitstring (little-endian: rightmost bit = vertex 1)")
    ax.set_title(
        "QAOA measurement distribution at optimal angles\n(red = highest cut among shown samples)",
        fontsize=13,
        fontweight="bold",
    )
    for idx, (prob, cut) in enumerate(zip(probabilities, cuts)):
        ax.text(idx, prob, f"{cut:g}", ha="center", va="bottom", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "sample_distribution.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_solution_summary_plot(
    out_dir: str,
    V_A: List[int],
    V_B: List[int],
    cut_size: float,
    W_total: float,
    q_x: float,
    efficiency: float,
    exact_optimum: Optional[float],
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].bar(
        ["Partition A\n$x_i=1$", "Partition B\n$x_i=0$"],
        [len(V_A), len(V_B)],
        color=["royalblue", "darkorange"],
        edgecolor="black",
    )
    axes[0].set_title("Partition sizes", fontweight="bold")
    axes[0].set_ylabel("Number of vertices")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(
        ["Cut weight", "Uncut weight"],
        [cut_size, max(W_total - cut_size, 0.0)],
        color=["crimson", "lightgray"],
        edgecolor="black",
    )
    if exact_optimum is not None:
        axes[1].axhline(
            exact_optimum, color="black", linestyle="--", label=f"Exact max cut = {exact_optimum:g}"
        )
        axes[1].legend(fontsize=8)
    axes[1].set_title("Edge weight classification", fontweight="bold")
    axes[1].set_ylabel("Total weight")
    axes[1].grid(axis="y", alpha=0.3)

    metric_names = ["Q_x", "CutSize", "Efficiency"]
    metric_values = [q_x, cut_size, efficiency]
    bars = axes[2].bar(
        metric_names, metric_values, color=["indigo", "seagreen", "goldenrod"], edgecolor="black"
    )
    for bar, value in zip(bars, metric_values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            value,
            f"{value:g}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
            fontweight="bold",
        )
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_title("Benchmark metrics\nQ_x (lower better), CutSize & Efficiency (higher better)", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "solution_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_metadata_json(out_dir: str, metadata: dict) -> str:
    path = os.path.join(out_dir, "metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return path


# Written unconditionally (not gated by generate_plots) so every job leaves a
# record of exactly what input_data/solver_params produced its output.
# Deliberately excludes extra_arguments - it may carry platform-injected
# credential context, and additional_output/ assets are visible to end users.
def save_input_snapshot(out_dir: str, input_data: dict, solver_params: dict) -> str:
    path = os.path.join(out_dir, "input_used.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"data": input_data, "solver_params": solver_params}, f, indent=2)
    return path


# --- Entry point -----------------------------------------------------------

def run(input_data: dict, solver_params: dict, extra_arguments: dict) -> dict:
    logger.info("Starting QAOA Max-Cut solver (IBM Quantum / Qiskit)...")
    start_time = time.time()

    # --- Load & validate problem data (sets, parameters) ---
    V, A, Wm, declared_E = load_problem_data(input_data)
    validate_graph(V, A, Wm)
    edges = build_edge_set(V, A, Wm)
    if declared_E is not None and declared_E != len(edges):
        logger.info(
            f"Declared E={declared_E} differs from the {len(edges)} edges found in A_ij; "
            f"using the adjacency matrix as the source of truth."
        )
    degrees = compute_degrees(V, edges)
    W_total = float(sum(w for _, _, w in edges))
    logger.info(f"Graph loaded: V={V}, |E|={len(edges)}, total edge weight W={W_total:g}")

    # --- Solver parameters (validated; omitted keys are logged) ---
    validate_solver_params(solver_params)
    reps = int(get_with_default(solver_params, "reps", 2, "solver_params"))
    optimizer = str(get_with_default(solver_params, "optimizer", "COBYLA", "solver_params")).upper()
    maxiter = int(get_with_default(solver_params, "maxiter", 150, "solver_params"))
    shots = int(get_with_default(solver_params, "shots", 2048, "solver_params"))
    seed_raw = get_with_default(solver_params, "seed", 42, "solver_params")
    seed = int(seed_raw) if seed_raw is not None else None
    backend_mode = str(get_with_default(solver_params, "backend_mode", "local", "solver_params")).lower()
    backend_name = get_with_default(solver_params, "backend_name", None, "solver_params")
    optimization_level = int(get_with_default(solver_params, "optimization_level", 3, "solver_params"))
    enable_dd = bool(get_with_default(solver_params, "enable_dynamical_decoupling", True, "solver_params"))
    initial_point_strategy = str(
        get_with_default(solver_params, "initial_point_strategy", "ramp", "solver_params")
    ).lower()
    break_symmetry = bool(get_with_default(solver_params, "break_symmetry", True, "solver_params"))
    compute_exact_reference = bool(
        get_with_default(solver_params, "compute_exact_reference", True, "solver_params")
    )
    generate_plots = bool(get_with_default(solver_params, "generate_plots", True, "solver_params"))

    if reps < 1:
        raise ValueError(f"'reps' must be >= 1; received {reps}.")
    if shots < 1:
        raise ValueError(f"'shots' must be >= 1; received {shots}.")
    if maxiter < 1:
        raise ValueError(f"'maxiter' must be >= 1; received {maxiter}.")
    if optimizer not in ALLOWED_OPTIMIZERS:
        raise ValueError(
            f"Unsupported 'optimizer': {optimizer!r}. Allowed: {sorted(ALLOWED_OPTIMIZERS)}."
        )
    if backend_mode not in ALLOWED_BACKEND_MODES:
        raise ValueError(
            f"Unsupported 'backend_mode': {backend_mode!r}. Allowed: {sorted(ALLOWED_BACKEND_MODES)}."
        )
    if initial_point_strategy not in ALLOWED_INIT_STRATEGIES:
        raise ValueError(
            f"Unsupported 'initial_point_strategy': {initial_point_strategy!r}. "
            f"Allowed: {sorted(ALLOWED_INIT_STRATEGIES)}."
        )
    if optimization_level not in {0, 1, 2, 3}:
        raise ValueError(f"'optimization_level' must be 0, 1, 2 or 3; received {optimization_level}.")
    if backend_name is not None:
        backend_name = str(backend_name)

    # --- Traceability snapshot (always written) ---
    os.makedirs(ADDITIONAL_OUTPUT_DIR, exist_ok=True)
    save_input_snapshot(ADDITIONAL_OUTPUT_DIR, input_data, solver_params)

    # --- Build the QUBO matrix and the Ising cost Hamiltonian ---
    Q_matrix = build_qubo_matrix(V, edges, degrees)
    hamiltonian = build_cost_hamiltonian(V, edges, W_total)
    logger.info(f"Cost Hamiltonian built with {len(hamiltonian)} Pauli term(s) on {V} qubit(s).")

    # --- Expensive step: QAOA variational optimization + sampling ---
    qaoa_result = execute_qaoa(
        V=V,
        edges=edges,
        hamiltonian=hamiltonian,
        reps=reps,
        optimizer=optimizer,
        maxiter=maxiter,
        shots=shots,
        seed=seed,
        backend_mode=backend_mode,
        backend_name=backend_name,
        optimization_level=optimization_level,
        enable_dd=enable_dd,
        initial_point_strategy=initial_point_strategy,
        extra_arguments=extra_arguments,
    )

    best_x = qaoa_result["best_x"]
    if best_x is None:
        raise RuntimeError("QAOA returned no feasible assignment; no solution could be produced.")

    # --- Optional symmetry breaking x_1 = 0 (does not change the cut value) ---
    if break_symmetry:
        best_x = apply_symmetry_breaking(np.asarray(best_x, dtype=int))
    else:
        best_x = np.asarray(best_x, dtype=int)

    # --- Evaluate the returned solution ---
    cut_size = cut_value(best_x, edges)
    q_x = qubo_value(best_x, edges)
    efficiency = cut_size / W_total if W_total > 0 else 0.0
    V_A, V_B = build_partitions(V, best_x)
    E_cut = build_cut_edges(best_x, edges)

    # --- Optional exact reference by brute force (small instances only) ---
    exact_optimum: Optional[float] = None
    exact_assignment: Optional[List[int]] = None
    if compute_exact_reference:
        if V <= BRUTE_FORCE_MAX_VERTICES:
            exact_optimum, exact_assignment = brute_force_optimum(V, edges)
            logger.info(f"Exact (brute-force) maximum cut for reference: {exact_optimum:g}")
        else:
            logger.info(
                f"compute_exact_reference requested but V={V} exceeds the brute-force limit "
                f"of {BRUTE_FORCE_MAX_VERTICES}; skipping the exact reference."
            )

    approximation_ratio = (
        float(cut_size / exact_optimum) if exact_optimum not in (None, 0) else None
    )

    logger.info(
        f"Benchmark metrics -> Q_x={q_x:g} (lower is better), CutSize={cut_size:g} "
        f"(higher is better), Efficiency={efficiency:.4f} (higher is better)"
    )

    elapsed = time.time() - start_time

    # --- Diagnostics outside the registered output schema go to assets ---
    metadata = {
        "benchmark_metrics": {
            "Q_x": float(q_x),
            "CutSize": float(cut_size),
            "Efficiency": float(efficiency),
        },
        "graph": {
            "V": int(V),
            "E": int(len(edges)),
            "W_total": float(W_total),
            "degrees": {str(k): float(v) for k, v in degrees.items()},
            "edges": [[int(i), int(j), float(w)] for i, j, w in edges],
        },
        "qubo_matrix": [[float(v) for v in row] for row in Q_matrix],
        "exact_reference": {
            "max_cut": None if exact_optimum is None else float(exact_optimum),
            "assignment": exact_assignment,
            "approximation_ratio": approximation_ratio,
        },
        "qaoa": {
            "backend": qaoa_result["backend_name"],
            "backend_mode": backend_mode,
            "reps": reps,
            "optimizer": optimizer,
            "maxiter": maxiter,
            "shots": shots,
            "seed": seed,
            "optimization_level": optimization_level,
            "enable_dynamical_decoupling": enable_dd,
            "initial_point_strategy": initial_point_strategy,
            "initial_point": qaoa_result["initial_point"],
            "parameter_names": qaoa_result["parameter_names"],
            "optimal_parameters": qaoa_result["optimal_parameters"],
            "final_expected_Q": qaoa_result["final_expected_Q"],
            "optimizer_objective": qaoa_result["optimizer_fun"],
            "optimizer_nfev": qaoa_result["optimizer_nfev"],
            "optimizer_message": qaoa_result["optimizer_message"],
            "transpiled_depth": qaoa_result["circuit_depth"],
            "num_qubits": qaoa_result["num_qubits"],
            "solver_seconds": qaoa_result["solver_seconds"],
            "total_seconds": round(elapsed, 3),
        },
        "optimization_history": qaoa_result["history"],
        "final_counts": qaoa_result["final_counts"],
        "symmetry_breaking_applied": bool(break_symmetry),
    }

    saved_files: List[str] = [save_metadata_json(ADDITIONAL_OUTPUT_DIR, metadata)]
    if generate_plots:
        saved_files.append(
            save_graph_partition_plot(
                ADDITIONAL_OUTPUT_DIR, V, edges, best_x, cut_size, efficiency
            )
        )
        saved_files.append(save_qubo_matrix_plot(ADDITIONAL_OUTPUT_DIR, Q_matrix))
        saved_files.append(
            save_convergence_plot(ADDITIONAL_OUTPUT_DIR, qaoa_result["history"], exact_optimum)
        )
        saved_files.append(
            save_sample_distribution_plot(
                ADDITIONAL_OUTPUT_DIR, qaoa_result["final_counts"], V, edges
            )
        )
        saved_files.append(
            save_solution_summary_plot(
                ADDITIONAL_OUTPUT_DIR,
                V_A,
                V_B,
                cut_size,
                W_total,
                q_x,
                efficiency,
                exact_optimum,
            )
        )
    logger.info(f"Saved {len(saved_files)} file(s) to '{ADDITIONAL_OUTPUT_DIR}/'")

    # --- Schema-compliant output (JSON-serializable native Python types) ---
    output = {
        "x": [int(v) for v in best_x],
        "V_A": [int(v) for v in V_A],
        "V_B": [int(v) for v in V_B],
        "E_cut": [[int(i), int(j)] for i, j in E_cut],
        "Q_x": float(q_x),
        "CutSize": float(cut_size),
        "Efficiency": float(efficiency),
    }
    logger.info(f"Ending Solver... total runtime {elapsed:.3f}s")
    return output
