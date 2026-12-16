#!/usr/bin/env python3
"""Reproduce all numerical examples with Python >= 3.10 and NumPy.

Run from any directory. CSV and LaTeX table outputs are written to ../data.
The manuscript plots the CSV files with PGFPlots; no plotting library is needed.
"""
from pathlib import Path
import csv
import json
import platform
from itertools import product
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
SEED = 20261204
RANK_RTOL = 1e-12
rng = np.random.default_rng(SEED)
Z = np.diag([1.0, -1.0])
ZERO = np.array([1.0, 0.0], dtype=complex)


def ry(a):
    return np.array([[np.cos(a / 2), -np.sin(a / 2)],
                     [np.sin(a / 2), np.cos(a / 2)]])


def rz(a):
    return np.diag(np.exp(-0.5j * a * np.array([1.0, -1.0])))


def path_laplacian(n):
    adjacency = np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)
    return np.diag(adjacency.sum(axis=1)) - adjacency


def trig_design(x, depth=1, even=False):
    columns = [np.ones(len(x))]
    for k in range(1, depth + 1):
        columns.append(np.sqrt(2) * np.cos(k * x))
        if not even:
            columns.append(np.sqrt(2) * np.sin(k * x))
    return np.column_stack(columns)


def rank(a):
    s = np.linalg.svd(a, compute_uv=False)
    return int(np.count_nonzero(s > RANK_RTOL * s[0])) if s.size and s[0] else 0


def write_csv(name, header, rows):
    with (DATA / name).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def sci(x):
    if abs(x) < 1e-12:
        return r"<10^{-12}"
    if abs(x) < 1e-3 or abs(x) >= 1e4:
        exponent = int(np.floor(np.log10(abs(x))))
        return rf"{x / 10**exponent:.3f}\times10^{{{exponent}}}"
    return f"{x:.6g}"


def math(s):
    return "$" + str(s) + "$"


def write_table(name, rows, columns, header):
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (DATA / name).write_text("\n".join(lines) + "\n")


def single_response(x, a, phi):
    state = ry(a) @ rz(x + phi) @ ry(np.pi / 4) @ ZERO
    return float(np.vdot(state, Z @ state).real)


checks = {}
# Verify the grouped-path coefficient formula independently at depth three,
# with noncommuting trainable rotations, a mixed state, and Hermitian readout.
path_errors = []
rho = np.array([[.7, .1 + .05j], [.1 - .05j, .3]])
observable = np.array([[.4, .7 - .2j], [.7 + .2j, -.4]])
projectors = [np.diag([1., 0.]), np.diag([0., 1.])]
gamma = [.5, -.5]
for _ in range(12):
    blocks = [ry(a) @ rz(b) @ ry(c) for a, b, c in rng.uniform(-np.pi, np.pi, (4, 3))]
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
        unitary = blocks[0].copy()
        for ell in range(1, 4):
            unitary = blocks[ell] @ rz(x) @ unitary
        direct = np.trace(observable @ unitary @ rho @ unitary.conj().T)
        expanded = sum(c * np.exp(1j * w * x) for w, c in coefficients.items())
        path_errors.append(float(abs(expanded - direct)))
checks["grouped_path_formula_max_abs_error"] = float(max(path_errors))
assert max(path_errors) < 1e-13

formula_errors = []
for _ in range(256):
    x, a, phi = rng.uniform(-np.pi, np.pi, 3)
    exact = (np.cos(a) - np.sin(a) * np.cos(x + phi)) / np.sqrt(2)
    formula_errors.append(abs(single_response(x, a, phi) - exact))
checks["one_qubit_formula_max_abs_error"] = float(max(formula_errors))
assert max(formula_errors) < 1e-13

# Independent extraction of coefficients from direct statevector evaluations.
grid = np.linspace(0, 2 * np.pi, 9, endpoint=False)
coefficient_errors = []
for _ in range(32):
    a, phi = rng.uniform(-np.pi, np.pi, 2)
    y = np.array([single_response(x, a, phi) for x in grid])
    extracted = np.linalg.lstsq(trig_design(grid), y, rcond=RANK_RTOL)[0]
    analytic = np.array([np.cos(a) / np.sqrt(2),
                         -np.sin(a) * np.cos(phi) / 2,
                         np.sin(a) * np.sin(phi) / 2])
    coefficient_errors.append(np.max(np.abs(extracted - analytic)))
checks["coefficient_extraction_max_abs_error"] = float(max(coefficient_errors))
assert max(coefficient_errors) < 1e-13

# Example 1: a genuine graph and a target attained by the full PQC.
mu = np.linalg.eigvalsh(path_laplacian(3))
assert np.allclose(mu, [0, 1, 3])
mu[0] = 0.0  # exact Laplacian zero, eliminating roundoff from eigvalsh
target = np.sin(mu) / np.sqrt(2)
full = trig_design(mu)
restricted = full[:, :2]
scaled = 2 * mu / 3 - 1
cheb1 = np.polynomial.chebyshev.chebvander(scaled, 1)
cheb2 = np.polynomial.chebyshev.chebvander(scaled, 2)
models = [
    ("Restricted Fourier span", restricted, 2),
    ("Full Fourier span", full, 3),
    ("Chebyshev K=1", cheb1, 2),
    ("Chebyshev K=2", cheb2, 3),
]
fit_rows = []
fit_tables = []
fits = {}
for name, design, dimension in models:
    coef = np.linalg.lstsq(design, target, rcond=RANK_RTOL)[0]
    fit = design @ coef
    relative = np.linalg.norm(fit - target) / np.linalg.norm(target)
    fits[name] = (coef, fit)
    fit_rows.append([name, dimension, rank(design), float(relative)])
    label = name.replace("K=1", "$K=1$").replace("K=2", "$K=2$")
    fit_tables.append([label, str(dimension), str(rank(design)), math(sci(relative))])
write_csv("same_band.csv", ["model", "dimension", "rank", "relative_residual"], fit_rows)
write_table("same_band_table.tex", fit_tables, "lrrr",
            ["Model", "Dimension", "Graph rank", "Relative residual"])
assert rank(restricted) == 2 and rank(full) == 3
assert np.linalg.norm(full @ fits["Full Fourier span"][0] - target) < 1e-13
assert np.max(np.abs(np.array([single_response(x, np.pi / 2, np.pi / 2) for x in mu]) - target)) < 1e-13
curve_x = np.linspace(0, 3, 241)
curve_rows = np.column_stack([
    curve_x, np.sin(curve_x) / np.sqrt(2),
    trig_design(curve_x)[:, :2] @ fits["Restricted Fourier span"][0],
    np.polynomial.chebyshev.chebval(2 * curve_x / 3 - 1, fits["Chebyshev K=1"][0]),
    np.polynomial.chebyshev.chebval(2 * curve_x / 3 - 1, fits["Chebyshev K=2"][0]),
])
write_csv("same_band_curves.csv", ["lambda", "target", "restricted", "cheb1", "cheb2"], curve_rows)
write_csv("target_nodes.csv", ["lambda", "target"], zip(mu, target))

# Example 2: fixed coefficient metric, fixed encoding, weighted graph scaling.
# Response perturbations deliberately align with the weakest left singular vector.
delta = 1e-8
condition_rows, condition_table = [], []
determinant_relative_errors = []
for eps in np.logspace(0, -3, 61):
    design = trig_design(eps * mu)
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    exact_determinant = 8 * np.sin(eps / 2) * np.sin(eps) * np.sin(3 * eps / 2)
    determinant_relative_errors.append(float(abs(np.linalg.det(design) / exact_determinant - 1)))
    assert rank(design) == 3
    beta = np.array([1.0 / np.sqrt(2), 0.0, 0.0])
    y = design @ beta
    eta = delta * u[:, -1]
    recovered = np.linalg.solve(design, y + eta)
    error = np.linalg.norm(recovered - beta)
    bound = delta / s[-1]
    assert np.isclose(error, bound, rtol=2e-6, atol=1e-12)
    condition_rows.append([float(eps), 3, float(s[0]), float(s[-1]),
                           float(s[0] / s[-1]), float(error), float(bound)])
    if any(np.isclose(eps, v, rtol=1e-10) for v in [1, .1, .01, .001]):
        condition_table.append([
            math(f"{eps:g}"), "3", math(sci(s[-1])),
            math(sci(s[0] / s[-1])), math(sci(error))])
write_csv("conditioning.csv", ["epsilon", "rank", "sigma_max", "sigma_min",
                               "kappa", "recovery_error", "bound"], condition_rows)
write_table("conditioning_table.tex", condition_table, "rrrrr",
            [r"$\eps$", "Rank", r"$\sigma_{\min}(E_\eps)$",
             r"$\kappa_2(E_\eps)$", "Coefficient error"])
checks["recovery_bound_max_relative_discrepancy"] = float(max(
    abs(row[-2] / row[-1] - 1) for row in condition_rows))
checks["compression_determinant_max_relative_error"] = max(determinant_relative_errors)
assert max(determinant_relative_errors) < 1e-8
last_scale = condition_rows[-1]
sigma_limit_error = abs(last_scale[3] / last_scale[0]**2 / np.sqrt(3 / 7) - 1)
kappa_limit_error = abs(last_scale[4] * last_scale[0]**2 / np.sqrt(21) - 1)
assert max(sigma_limit_error, kappa_limit_error) < 1e-5
checks["sigma_min_asymptotic_relative_error_at_1e-3"] = float(sigma_limit_error)
checks["kappa_asymptotic_relative_error_at_1e-3"] = float(kappa_limit_error)

# The discussion's state-mixing example leaves the span unchanged for delta>0.
mixing_errors = []
pure = np.outer(ZERO, ZERO.conj())
for weight in [.001, .1, .5, 1.]:
    mixed = (1 - weight) * np.eye(2) / 2 + weight * pure
    for x, a, phase in [(0., .3, -.7), (.8, 1.2, 1.7), (2.1, -.4, .9)]:
        unitary = ry(a) @ rz(x + phase) @ ry(np.pi / 4)
        actual = np.trace(Z @ unitary @ mixed @ unitary.conj().T)
        expected = weight * single_response(x, a, phase)
        mixing_errors.append(float(abs(actual - expected)))
assert max(mixing_errors) < 1e-13
checks["state_mixing_response_scaling_max_abs_error"] = max(mixing_errors)

# Example 3: construct individual circuits realizing every claimed basis function.
def witness_response(x, depth, frequency, sine=False):
    blocks = [np.eye(2, dtype=complex) for _ in range(depth + 1)]
    if frequency:
        blocks[depth - frequency] = ry(np.pi / 2)
        phase = -np.pi / 2 if sine else 0.0
        blocks[depth] = ry(-np.pi / 2) @ rz(phase)
    state = blocks[0] @ ZERO
    for ell in range(1, depth + 1):
        state = blocks[ell] @ rz(x) @ state
    return float(np.vdot(state, Z @ state).real)


mu9 = np.linalg.eigvalsh(path_laplacian(9))
mu9[0] = 0.0
assert np.allclose(mu9, 2 - 2 * np.cos(np.pi * np.arange(9) / 9))
span_rows, span_table = [], []
witness_errors = []
for depth in range(6):
    grid = np.linspace(0, 2 * np.pi, 2 * depth + 3, endpoint=False)
    design = trig_design(grid, depth)
    coefficients, graph_responses, even_coefficients = [], [], []
    for k in range(depth + 1):
        for sine in ([False] if k == 0 else [False, True]):
            response = np.array([witness_response(x, depth, k, sine) for x in grid])
            expected = (np.ones_like(grid) if k == 0 else
                        np.sin(k * grid) if sine else np.cos(k * grid))
            witness_errors.append(float(np.max(np.abs(response - expected))))
            coef = np.linalg.lstsq(design, response, rcond=RANK_RTOL)[0]
            coefficients.append(coef)
            graph_responses.append([witness_response(x, depth, k, sine) for x in mu9])
            if not sine:
                even_coefficients.append(coef)
    coeff_matrix = np.column_stack(coefficients)
    assert rank(coeff_matrix) == 2 * depth + 1
    assert rank(np.column_stack(even_coefficients)) == depth + 1
    efull = trig_design(mu9, depth)
    eeven = trig_design(mu9, depth, even=True)
    full_rank, even_rank = rank(efull), rank(eeven)
    assert full_rank == min(9, 2 * depth + 1)
    assert even_rank == min(9, depth + 1)
    assert rank(np.array(graph_responses).T) == full_rank
    span_rows.append([depth, 2 * depth + 1, depth + 1, full_rank, even_rank,
                      min(9, 2 * depth + 1)])
    span_table.append([str(v) for v in span_rows[-1][:-1]])
write_csv("max_span.csv", ["L", "d_full", "d_even", "rank_full", "rank_even", "ceiling"], span_rows)
write_table("max_span_table.tex", span_table, "rrrrr",
            ["$L$", r"$d_{\rm full}$", r"$d_{\rm even}$",
             "Full graph rank", "Even graph rank"])
checks["basis_witness_max_abs_error"] = float(max(witness_errors))
assert max(witness_errors) < 1e-13

# A bounded-target counterexample to single-circuit transfer sufficiency.
# For the full one-qubit example, beta must lie on 2b0^2+4bc^2+4bs^2=1.
# On the union {0,1,3}, the constant response 0.1 uniquely requires (0.1,0,0).
beta_transfer = np.linalg.solve(full, np.full(3, 0.1))
ellipsoid_value = 2 * beta_transfer[0]**2 + 4 * np.sum(beta_transfer[1:]**2)
assert np.allclose(beta_transfer, [.1, 0, 0]) and not np.isclose(ellipsoid_value, 1)
checks["transfer_counterexample_ellipsoid_value"] = float(ellipsoid_value)

report = {
    "python": platform.python_version(), "numpy": np.__version__, "seed": SEED,
    "relative_rank_threshold": RANK_RTOL, "response_perturbation_norm": delta,
    "checks": checks, "all_checks_passed": True,
    "scope": "Deterministic statevector and linear-algebra demonstrations; no shot noise or training benchmark.",
}
(DATA / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
