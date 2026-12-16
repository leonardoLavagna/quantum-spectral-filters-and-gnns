#!/usr/bin/env python3
"""Qiskit circuit validation and finite-shot coefficient-recovery experiment.

Run from any directory. The script writes only its named files in ../data/.
Ideal circuit expectations use StatevectorEstimator (precision=0) or
quantum_info.Statevector/DensityMatrix. Measurement outcomes are generated
by Statevector.sample_memory, with independent seeded streams at each node.
No device noise, optimization, or quantum service is used.
"""
from pathlib import Path
from itertools import product
import argparse
import csv
import json
import platform
import importlib.metadata

import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import DensityMatrix, Pauli, SparsePauliOp, Statevector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
VALIDATION_SEED = 42971
SHOT_SEED = 621904
REPETITIONS = 1000
SHOT_BUDGETS = (128, 1024, 8192)
SCALES = np.logspace(0, -3, 7)
RANK_RTOL = 1e-12
Z = np.diag([1., -1.])
ZERO = np.array([1., 0.], dtype=complex)


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "dependencies": {name: importlib.metadata.version(name) for name in
                             ["scipy", "rustworkx", "dill", "stevedore", "typing-extensions"]}}


def write_csv(name, header, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(name, content):
    (DATA / name).write_text(json.dumps(content, indent=2) + "\n")


def scientific(value, digits=3):
    if value == 0:
        return "0"
    exponent = int(np.floor(np.log10(abs(value))))
    return rf"{value / 10**exponent:.{digits-1}f}\times10^{{{exponent}}}"


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)],
                     [np.sin(a / 2), np.cos(a / 2)]])


def rz(a):
    return np.diag(np.exp(-.5j * a * np.array([1., -1.])))


def features(x, depth=1):
    return np.column_stack([np.ones(len(x))] +
                           [fun(k * x) * np.sqrt(2) for k in range(1, depth + 1)
                            for fun in (np.cos, np.sin)])


def numerical_rank(a):
    s = np.linalg.svd(a, compute_uv=False)
    return int(np.count_nonzero(s > RANK_RTOL * s[0]))


def single_circuit(x, a, phi):
    circuit = QuantumCircuit(1)
    circuit.ry(np.pi / 4, 0)
    circuit.rz(float(x), 0)
    circuit.rz(float(phi), 0)
    circuit.ry(float(a), 0)
    return circuit


def witness_circuit(x, depth, frequency, sine=False):
    circuit = QuantumCircuit(1)
    for block in range(depth + 1):
        if block:
            circuit.rz(float(x), 0)
        if frequency and block == depth - frequency:
            circuit.ry(np.pi / 2, 0)
        if frequency and block == depth:
            circuit.rz(-np.pi / 2 if sine else 0., 0)
            circuit.ry(-np.pi / 2, 0)
    return circuit


def expectation(circuit):
    return float(Statevector.from_instruction(circuit).expectation_value(Pauli("Z")).real)


def validate_circuits():
    rng = np.random.default_rng(VALIDATION_SEED)
    triples = rng.uniform(-np.pi, np.pi, (320, 3))
    triples[256:, 2] = 0.  # Include the restricted architecture explicitly.
    circuits = [single_circuit(x, a, phi) for x, a, phi in triples]
    result = StatevectorEstimator(default_precision=0.).run(
        [(circuit, SparsePauliOp("Z")) for circuit in circuits]).result()
    observed = np.array([float(item.data.evs) for item in result])
    analytic, matrix = [], []
    for x, a, phi in triples:
        analytic.append((np.cos(a) - np.sin(a) * np.cos(x + phi)) / np.sqrt(2))
        state = ry(a) @ rz(x + phi) @ ry(np.pi / 4) @ ZERO
        matrix.append(float(np.vdot(state, Z @ state).real))
    response_error = float(np.max(np.abs(observed - analytic)))
    numpy_error = float(np.max(np.abs(observed - matrix)))

    coefficient_errors = []
    grid = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    for index, (a, phi) in enumerate(rng.uniform(-np.pi, np.pi, (64, 2))):
        if index >= 32:
            phi = 0.
        values = [expectation(single_circuit(x, a, phi)) for x in grid]
        c = np.linalg.lstsq(features(grid), values, rcond=RANK_RTOL)[0]
        exact = [np.cos(a) / np.sqrt(2), -np.sin(a) * np.cos(phi) / 2,
                 np.sin(a) * np.sin(phi) / 2]
        coefficient_errors.append(float(np.max(np.abs(c - exact))))

    # Mixed-state, noncommuting-block check of the grouped-path formula.
    rho = np.array([[.7, .1 + .05j], [.1 - .05j, .3]])
    observable = np.array([[.4, .7 - .2j], [.7 + .2j, -.4]])
    projectors = [np.diag([1., 0.]), np.diag([0., 1.])]
    gamma = [.5, -.5]
    path_errors = []
    for _ in range(12):
        angles = rng.uniform(-np.pi, np.pi, (4, 3))
        blocks = [ry(a) @ rz(b) @ ry(c) for a, b, c in angles]
        paths = []
        for indices in product(range(2), repeat=3):
            amplitude = blocks[0].copy()
            for ell, index in enumerate(indices, start=1):
                amplitude = blocks[ell] @ projectors[index] @ amplitude
            paths.append((sum(gamma[index] for index in indices), amplitude))
        coefficients = {}
        for sa, ta in paths:
            for sb, tb in paths:
                omega = sb - sa
                coefficients[omega] = coefficients.get(omega, 0j) + np.trace(
                    observable @ ta @ rho @ tb.conj().T)
        for x in rng.uniform(-3, 3, 7):
            circuit = QuantumCircuit(1)
            for block, (a, b, c) in enumerate(angles):
                if block:
                    circuit.rz(float(x), 0)
                circuit.ry(float(c), 0)
                circuit.rz(float(b), 0)
                circuit.ry(float(a), 0)
            value = DensityMatrix(rho).evolve(circuit).expectation_value(observable)
            predicted = sum(c * np.exp(1j * w * x) for w, c in coefficients.items())
            path_errors.append(float(abs(value - predicted)))

    # Construct every witness as native gates, extract on an unaliased grid,
    # and evaluate separately on P9. No analytic responses are supplied to Qiskit.
    mu9 = 2 - 2 * np.cos(np.pi * np.arange(9) / 9)
    witness_errors, ranks = [], []
    for depth in range(6):
        grid = np.linspace(0, 2 * np.pi, 2 * depth + 3, endpoint=False)
        coefficients, graph_responses, even_coefficients, even_responses = [], [], [], []
        for frequency in range(depth + 1):
            for sine in ([False] if frequency == 0 else [False, True]):
                values = np.array([expectation(witness_circuit(x, depth, frequency, sine))
                                   for x in grid])
                graph = np.array([expectation(witness_circuit(x, depth, frequency, sine))
                                  for x in mu9])
                formula = lambda x: (np.ones_like(x) if frequency == 0 else
                                     np.sin(frequency * x) if sine else np.cos(frequency * x))
                witness_errors.extend(np.abs(values - formula(grid)).tolist())
                witness_errors.extend(np.abs(graph - formula(mu9)).tolist())
                c = np.linalg.lstsq(features(grid, depth), values, rcond=RANK_RTOL)[0]
                coefficients.append(c)
                graph_responses.append(graph)
                if not sine:
                    even_coefficients.append(c)
                    even_responses.append(graph)
        row = [depth, numerical_rank(np.column_stack(coefficients)),
               numerical_rank(np.column_stack(even_coefficients)),
               numerical_rank(np.column_stack(graph_responses)),
               numerical_rank(np.column_stack(even_responses))]
        assert row[1:] == [2 * depth + 1, depth + 1, min(9, 2 * depth + 1), min(9, depth + 1)]
        ranks.append(row)

    rows = [
        ["One-qubit responses", len(triples), max(response_error, numpy_error)],
        ["Fourier coefficient vectors", len(coefficient_errors), max(coefficient_errors)],
        ["Grouped-path responses", len(path_errors), max(path_errors)],
        ["Repeated-encoding responses", len(witness_errors), max(witness_errors)],
    ]
    assert max(row[2] for row in rows) < 1e-12
    write_csv("qiskit_validation.csv", ["check", "objects", "max_abs_error"], rows)
    write_csv("qiskit_span_validation.csv",
              ["L", "coefficient_rank_full", "coefficient_rank_even", "graph_rank_full", "graph_rank_even"], ranks)
    lines = [r"\begin{tabular}{lrr}", r"\toprule",
             r"Check & Objects & Maximum absolute error \\", r"\midrule"]
    lines += [rf"{label} & {count} & ${scientific(error)}$ \\" for label, count, error in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / "qiskit_validation_table.tex").write_text("\n".join(lines) + "\n")
    report = {"environment": environment(), "seed": VALIDATION_SEED,
              "estimator_precision": 0., "rank_relative_threshold": RANK_RTOL,
              "one_qubit_vs_analytic_max_abs_error": response_error,
              "one_qubit_vs_numpy_max_abs_error": numpy_error,
              "coefficient_max_abs_error": max(coefficient_errors),
              "grouped_path_max_abs_error": max(path_errors),
              "witness_max_abs_error": max(witness_errors),
              "span_ranks": ranks, "all_checks_passed": True,
              "scope": "Independent native-gate implementation of the stated circuits; analytic rank proofs remain separate."}
    write_json("qiskit_validation.json", report)
    print(json.dumps(report, indent=2), flush=True)


def finite_shots():
    beta = np.array([1 / np.sqrt(2), 0., 0.])
    exact_response = np.full(3, 1 / np.sqrt(2))
    rows, counts_rows, seeds, diagnostics = [], [], [], []
    used_seeds = set()
    max_ideal_error = 0.
    for scale_index, eps in enumerate(SCALES):
        mu = eps * np.array([0., 1., 3.])
        design = features(mu)
        singular_values = np.linalg.svd(design, compute_uv=False)
        inverse = np.linalg.solve(design, np.eye(3))
        assert numerical_rank(design) == 3
        for shots in SHOT_BUDGETS:
            counts = np.empty((REPETITIONS, 3), dtype=np.int64)
            for node, x in enumerate(mu):
                # SeedSequence-derived distinct streams: never reset one common
                # integer seed at every node (that would correlate equal responses).
                sequence = np.random.SeedSequence(SHOT_SEED, spawn_key=(scale_index, shots, node))
                seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
                assert seed not in used_seeds
                used_seeds.add(seed)
                seeds.append([scale_index, shots, node, seed])
                state = Statevector.from_instruction(single_circuit(x, 0., 0.))
                max_ideal_error = max(max_ideal_error,
                                      abs(float(state.expectation_value(Pauli("Z")).real) - exact_response[node]))
                state.seed(seed)
                # Each consecutive, disjoint block of N outcomes is a fresh
                # replicate. Only counts, sufficient for this estimator, are saved.
                memory = state.sample_memory(shots=REPETITIONS * shots)
                counts[:, node] = np.count_nonzero(memory.reshape(REPETITIONS, shots) == "0", axis=1)
            estimates = 2 * counts / shots - 1
            eta = estimates - exact_response
            recovered = np.linalg.solve(design, estimates.T).T
            errors = np.linalg.norm(recovered - beta, axis=1)
            bound = np.linalg.norm(eta, axis=1) / singular_values[-1]
            ratios = np.divide(errors, bound, out=np.zeros_like(errors), where=bound > 0)
            covariance = inverse @ inverse.T / (2 * shots)
            theoretical_rms = float(np.sqrt(np.trace(covariance)))
            squared_errors = errors**2
            rms = float(np.sqrt(np.mean(squared_errors)))
            rms_mc_se = float(np.std(squared_errors, ddof=1) / (2 * rms * np.sqrt(REPETITIONS)))
            quantiles = np.quantile(errors, [.05, .25, .5, .75, .95])
            correlation = np.corrcoef(eta, rowvar=False)
            max_correlation = float(np.max(np.abs(correlation - np.eye(3))))
            z = (rms - theoretical_rms) / rms_mc_se
            row = [scale_index, float(eps), shots, REPETITIONS,
                   float(singular_values[0] / singular_values[-1]),
                   rms, theoretical_rms, rms_mc_se, float(z), *map(float, quantiles),
                   *map(float, quantiles / theoretical_rms), float(np.max(ratios)), max_correlation]
            rows.append(row)
            counts_rows.extend([scale_index, float(eps), shots, replicate, *map(int, count)]
                               for replicate, count in enumerate(counts))
            mean_error_z = np.mean(recovered - beta, axis=0) / np.sqrt(np.diag(covariance) / REPETITIONS)
            diagnostics.append({"epsilon": float(eps), "shots": shots,
                                "rms_deviation_in_mc_standard_errors": float(z),
                                "coefficient_mean_z": mean_error_z.tolist(),
                                "covariance_relative_frobenius_error": float(np.linalg.norm(
                                    np.cov(recovered - beta, rowvar=False) - covariance) / np.linalg.norm(covariance)),
                                "max_node_correlation": max_correlation})
            # A broad stochastic sanity check, with no rerolling or seed selection.
            assert abs(z) < 6
            assert max(abs(mean_error_z)) < 6
            assert np.max(ratios) <= 1 + 1e-8
        print(f"Finite shots: completed scale {scale_index + 1}/{len(SCALES)} (epsilon={eps:.5g})", flush=True)

    header = ["scale_index", "epsilon", "shots", "replicates", "kappa", "rms", "rms_theory",
              "rms_mc_se", "rms_mc_z", "p05", "p25", "median", "p75", "p95",
              "normalized_p05", "normalized_p25", "normalized_median", "normalized_p75",
              "normalized_p95", "max_bound_ratio", "max_node_correlation"]
    write_csv("finite_shots_summary.csv", header, rows)
    for shots in SHOT_BUDGETS:
        write_csv(f"finite_shots_N{shots}.csv", header, [row for row in rows if row[2] == shots])
    write_csv("finite_shots_counts.csv", ["scale_index", "epsilon", "shots", "replicate", "n0_0", "n0_1", "n0_2"], counts_rows)
    write_csv("finite_shots_seeds.csv", ["scale_index", "shots", "node", "seed"], seeds)
    theory = []
    for eps in np.logspace(0, -3, 61):
        s = np.linalg.svd(features(eps * np.array([0., 1., 3.])), compute_uv=False)
        theory.append([float(eps), *[float(np.sqrt(np.sum(s**-2) / (2 * n))) for n in SHOT_BUDGETS]])
    write_csv("finite_shots_theory.csv", ["epsilon", *[f"rms_N{n}" for n in SHOT_BUDGETS]], theory)
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$\eps$ & Theoretical RMS & Observed RMS & MC s.e. & 95th percentile \\", r"\midrule"]
    for row in rows:
        if row[2] == 1024 and row[0] in (0, 2, 4, 6):
            lines.append(" & ".join(f"${scientific(row[i])}$" for i in [1, 6, 5, 7, 13]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / "finite_shots_table.tex").write_text("\n".join(lines) + "\n")
    assert max_ideal_error < 1e-13
    report = {"environment": environment(), "seed": SHOT_SEED, "repetitions_per_configuration": REPETITIONS,
              "shots_per_eigenvalue": list(SHOT_BUDGETS), "graph_scales": SCALES.tolist(),
              "configuration_count": len(rows), "coefficient_recovery_trials": len(counts_rows),
              "sampled_bit_count": int(3 * len(SCALES) * REPETITIONS * sum(SHOT_BUDGETS)),
              "sampling_api": "qiskit.quantum_info.Statevector.sample_memory",
              "stream_policy": "Distinct SeedSequence(621904, spawn_key=(scale_index, shots, node)) uint64 seed; disjoint N-shot blocks for replicates.",
              "independent_seed_count": len(used_seeds), "ideal_response_max_abs_error": max_ideal_error,
              "max_abs_rms_mc_z": max(abs(row[8]) for row in rows),
              "max_relative_rms_discrepancy": max(abs(row[5] / row[6] - 1) for row in rows),
              "max_samplewise_bound_ratio": max(row[19] for row in rows),
              "diagnostics": diagnostics, "all_checks_passed": True,
              "scope": "Ideal projective Z measurements only; no gate/readout noise or hardware execution. Unregularized three-coefficient recovery, without an ellipsoid constraint or constant-response prior. MC s.e. describes uncertainty of the estimated RMS, not the distribution of individual errors."}
    write_json("finite_shots_verification.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "diagnostics"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["all", "validation", "shots"], default="all")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    if args.mode in ("all", "validation"):
        validate_circuits()
    if args.mode in ("all", "shots"):
        finite_shots()
