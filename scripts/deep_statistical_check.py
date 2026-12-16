#!/usr/bin/env python3
"""Final audit of saved shot counts; does not import the paper's scripts.

Adds exact fourth-moment checks, fresh binomial trials, and 70-digit decimal
evaluation of the inverse matrix. All results are audit diagnostics, not
additional manuscript experiments. Usage: python deep_statistical_check.py
--paper /path/to/qgnn_qiskit --output audit_statistics.json
"""
from pathlib import Path
from decimal import Decimal as D, localcontext
import argparse
import json
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
data = args.paper / 'data'
counts = np.genfromtxt(data / 'finite_shots_counts.csv', names=True, delimiter=',')
summary = np.genfromtxt(data / 'finite_shots_summary.csv', names=True, delimiter=',')
T = 1000
mean = 1 / np.sqrt(2)
p0 = (1 + mean) / 2
fresh_rng = np.random.default_rng(9071603)


def design(eps):
    x = eps * np.array([0., 1., 3.])
    return np.column_stack([np.ones(3), np.sqrt(2) * np.cos(x), np.sqrt(2) * np.sin(x)])


def decimal_sincos(x):
    sine, cosine = x, D(1)
    st, ct = x, D(1)
    for k in range(1, 150):
        st *= -x * x / D((2*k)*(2*k+1))
        ct *= -x * x / D((2*k-1)*(2*k))
        sine += st
        cosine += ct
        if abs(st) + abs(ct) < D('1e-75'):
            break
    return sine, cosine


def decimal_inverse_frobenius(eps):
    with localcontext() as context:
        context.prec = 70
        x = D(str(eps)); root2 = D(2).sqrt()
        matrix = [[D(1), root2 * decimal_sincos(t*x)[1], root2 * decimal_sincos(t*x)[0]]
                  for t in (D(0), D(1), D(3))]
        cof = []
        for i in range(3):
            row = []
            for j in range(3):
                minor = [[matrix[a][b] for b in range(3) if b != j] for a in range(3) if a != i]
                row.append(D((-1)**(i+j)) * (minor[0][0]*minor[1][1]-minor[0][1]*minor[1][0]))
            cof.append(row)
        det = sum(matrix[0][j]*cof[0][j] for j in range(3))
        norm = sum(v*v for row in cof for v in row).sqrt() / abs(det)
        return float(norm), str(norm)


configurations = []
maximum_probability_error = 0.
for row in summary:
    eps, n = float(row['epsilon']), int(row['shots'])
    block = counts[(counts['epsilon'] == eps) & (counts['shots'] == n)]
    assert len(block) == T
    c = np.column_stack([block[f'n0_{j}'] for j in range(3)])
    eta = 2*c/n - 1 - mean
    E = design(eps)
    inverse = np.linalg.solve(E, np.eye(3))
    A = inverse.T @ inverse
    # Var(Z)=1/2, fourth cumulant(Z)=1/2. For the mean of N
    # independent shots, these become 1/(2N) and 1/(2N^3).
    v = 1/(2*n)
    exact_mse = v*np.trace(A)
    exact_var_squared_error = 2*v*v*np.trace(A@A) + np.sum(np.diag(A)**2)/(2*n**3)
    errors_squared = np.einsum('ij,jk,ik->i',eta,A,eta)
    assert np.all(errors_squared >= -1e-9)
    mse_z = float((np.mean(errors_squared)-exact_mse)/np.sqrt(exact_var_squared_error/T))
    rms_se_theory = float(np.sqrt(exact_var_squared_error/T)/(2*np.sqrt(exact_mse)))
    count_mean_z = (np.mean(c,axis=0)-n*p0) / np.sqrt(n*p0*(1-p0)/T)
    correlations = np.corrcoef(eta, rowvar=False)
    lag_one = [float(np.corrcoef(eta[:-1,j],eta[1:,j])[0,1]) for j in range(3)]
    direct_frobenius, _ = decimal_inverse_frobenius(eps)
    high_precision_rms = direct_frobenius/np.sqrt(2*n)
    # An additional audit run uses a different seed and NumPy's binomial
    # generator, rather than Qiskit's outcome-memory sampling.
    fresh = fresh_rng.binomial(n,p0,size=(100000,3))
    fresh_eta = 2*fresh/n-1-mean
    fresh_mse = float(np.mean(np.einsum('ij,jk,ik->i',fresh_eta,A,fresh_eta)))
    fresh_z = (fresh_mse-exact_mse)/np.sqrt(exact_var_squared_error/len(fresh))
    record = {'epsilon':eps,'shots':n,'mse_z_using_exact_fourth_moment':mse_z,
              'delta_method_se_empirical_over_exact':float(row['rms_mc_se']/rms_se_theory),
              'count_mean_z':count_mean_z.tolist(),
              'maximum_node_correlation':float(np.max(np.abs(correlations-np.eye(3)))),
              'lag_one_correlations':lag_one,
              'theory_rms_relative_error_against_70_digit_decimal':float(abs(row['rms_theory']/high_precision_rms-1)),
              'fresh_binomial_mse_z':float(fresh_z)}
    configurations.append(record)
    assert abs(mse_z) < 6 and abs(fresh_z) < 6
    assert np.max(np.abs(count_mean_z)) < 6
    assert record['theory_rms_relative_error_against_70_digit_decimal'] < 1e-8

limits = []
for exponent in [3,4,5,6,7,8]:
    eps = 10.**(-exponent)
    norm, text_norm = decimal_inverse_frobenius(eps)
    ratio = norm*eps**2/np.sqrt(7/3)
    limits.append({'epsilon':eps,'frobenius_asymptotic_ratio_70_digits':ratio})
assert abs(limits[-1]['frobenius_asymptotic_ratio_70_digits']-1) < 1e-12

# Scope diagnostic only: a tangent model on the physical ellipsoid at beta*
# has two free coordinates (cosine/sine), so its inverse scaling can differ.
tangent = []
for eps in [1e-2,3e-3,1e-3]:
    singular = np.linalg.svd(design(eps)[:,1:],compute_uv=False)
    tangent.append({'epsilon':eps,'sigma_min_over_epsilon':float(singular[-1]/eps)})

report = {'all_checks_passed':True,'configurations':len(configurations),
          'exact_moment_mse_z_max_abs':max(abs(r['mse_z_using_exact_fourth_moment']) for r in configurations),
          'max_absolute_count_mean_z':max(abs(x) for r in configurations for x in r['count_mean_z']),
          'max_absolute_node_correlation':max(r['maximum_node_correlation'] for r in configurations),
          'max_absolute_lag_one_correlation':max(abs(x) for r in configurations for x in r['lag_one_correlations']),
          'empirical_over_exact_rms_se_range':[min(r['delta_method_se_empirical_over_exact'] for r in configurations),max(r['delta_method_se_empirical_over_exact'] for r in configurations)],
          'max_relative_rms_roundoff_against_70_digits':max(r['theory_rms_relative_error_against_70_digit_decimal'] for r in configurations),
          'fresh_binomial_seed':9071603,'fresh_trials_per_configuration':100000,
          'fresh_binomial_max_abs_mse_z':max(abs(r['fresh_binomial_mse_z']) for r in configurations),
          'asymptotic_checks':limits,'ellipsoid_tangent_scope_diagnostic':tangent,
          'per_configuration':configurations,
          'scope':'Audit-only checks. Empirical correlations are diagnostics, not a proof of independence. The tangent calculation is a local linear model, not an experiment with a globally constrained estimator.'}
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k != 'per_configuration'},indent=2))
