#!/usr/bin/env python3
"""Independently recompute finite-shot results from the saved outcome counts.

Uses SVD reconstruction instead of the experiment's direct linear solve.
--replay additionally regenerates every new Qiskit artifact in a temporary
directory and requires byte identity (use the pinned reproduction environment).
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper', type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument('--output', type=Path)
parser.add_argument('--replay', action='store_true')
args = parser.parse_args()
paper = args.paper.resolve()
data = paper / 'data'
summary = np.genfromtxt(data / 'finite_shots_summary.csv', delimiter=',', names=True)
trials = np.genfromtxt(data / 'finite_shots_counts.csv', delimiter=',', names=True)
with (data / 'finite_shots_seeds.csv').open() as stream:
    seeds = list(csv.DictReader(stream))
assert len(seeds) == 63 and len({int(row['seed']) for row in seeds}) == 63
for row in seeds:
    key = tuple(int(row[k]) for k in ['scale_index', 'shots', 'node'])
    assert int(np.random.SeedSequence(621904, spawn_key=key).generate_state(1, dtype=np.uint64)[0]) == int(row['seed'])

max_relative_summary_error = 0.
max_covariance_identity_error = 0.
max_bound_ratio = 0.
beta = np.array([1 / np.sqrt(2), 0., 0.])
assert len(summary) == 21 and len(trials) == 21000
for row in summary:
    eps, n = float(row['epsilon']), int(row['shots'])
    subset = trials[(trials['scale_index'] == row['scale_index']) & (trials['shots'] == n)]
    assert len(subset) == 1000
    assert np.array_equal(subset['replicate'], np.arange(1000))
    assert np.all(subset['epsilon'] == eps)
    counts = np.column_stack([subset[f'n0_{j}'] for j in range(3)])
    assert np.all(counts == np.floor(counts)) and np.all(counts >= 0) and np.all(counts <= n)
    x = eps * np.array([0., 1., 3.])
    matrix = np.column_stack([np.ones(3), np.sqrt(2) * np.cos(x), np.sqrt(2) * np.sin(x)])
    u, s, vh = np.linalg.svd(matrix)
    response = 2 * counts / n - 1
    coefficients = ((response @ u) / s) @ vh
    errors = np.linalg.norm(coefficients - beta, axis=1)
    rms = np.sqrt(np.mean(errors**2))
    theoretical_rms = np.sqrt(np.sum(s**-2) / (2 * n))
    quantiles = np.quantile(errors, [.05, .25, .5, .75, .95])
    calculated = {'rms': rms, 'rms_theory': theoretical_rms,
                  'rms_mc_se': np.std(errors**2, ddof=1) / (2 * rms * np.sqrt(1000))}
    calculated.update(zip(['p05', 'p25', 'median', 'p75', 'p95'], quantiles))
    for key, value in calculated.items():
        relative = abs(float(row[key]) / value - 1)
        max_relative_summary_error = max(max_relative_summary_error, relative)
        assert relative < 1e-7
    bound = np.linalg.norm(response - 1 / np.sqrt(2), axis=1) / s[-1]
    max_bound_ratio = max(max_bound_ratio, float(np.max(errors / bound)))
    assert np.all(errors <= bound * (1 + 1e-8))
    # Verify both representations of Cov(beta_hat), independent of sampling.
    inverse = (vh.T / s) @ u.T
    covariance = inverse @ inverse.T / (2 * n)
    alternative = (vh.T / (2 * n * s**2)) @ vh
    discrepancy = np.linalg.norm(covariance - alternative) / np.linalg.norm(covariance)
    max_covariance_identity_error = max(max_covariance_identity_error, float(discrepancy))
    assert discrepancy < 1e-12

# The stated small-epsilon constant is a consequence of the exact RMS formula.
eps = 1e-3
x = eps * np.array([0., 1., 3.])
s = np.linalg.svd(np.column_stack([np.ones(3), np.sqrt(2) * np.cos(x), np.sqrt(2) * np.sin(x)]), compute_uv=False)
asymptotic_ratio = float(np.sqrt(np.sum(s**-2) / (2 * 1024)) / (np.sqrt(7 / (6 * 1024)) * eps**-2))
assert abs(asymptotic_ratio - 1) < 1e-5

replayed = None
file_count = 0
if args.replay:
    with tempfile.TemporaryDirectory(prefix='qgnn_qiskit_replay_') as temp:
        dest = Path(temp)
        (dest / 'scripts').mkdir()
        shutil.copy(paper / 'scripts/run_qiskit.py', dest / 'scripts/run_qiskit.py')
        subprocess.run([sys.executable, str(dest / 'scripts/run_qiskit.py')], check=True,
                       stdout=subprocess.DEVNULL)
        artifacts = sorted((dest / 'data').iterdir())
        file_count = len(artifacts)
        mismatches = [p.name for p in artifacts if hashlib.sha256(p.read_bytes()).digest()
                      != hashlib.sha256((data / p.name).read_bytes()).digest()]
        assert not mismatches, f'Replay differs in {mismatches}; check pinned package versions.'
        replayed = True

report = {'all_checks_passed': True, 'configurations': len(summary), 'trials': len(trials),
          'distinct_sampling_seeds_verified': len(seeds),
          'max_relative_summary_discrepancy_svd_vs_solve': max_relative_summary_error,
          'max_covariance_identity_relative_error': max_covariance_identity_error,
          'max_samplewise_bound_ratio': max_bound_ratio,
          'rms_asymptotic_ratio_at_epsilon_1e-3': asymptotic_ratio,
          'qiskit_replay_byte_identical': replayed, 'replayed_files': file_count,
          'scope': 'Recomputation from saved counts and independent matrix identities; optional exact replay in the pinned environment.'}
output = args.output or paper / 'finite_shots_independent_verification.json'
output.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
