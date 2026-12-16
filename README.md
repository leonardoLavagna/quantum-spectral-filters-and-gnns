# Spectral Span Analysis of Parameterized Quantum Graph Filters

**Leonardo Lavagna, Michele Grossi, Sofia Vallecorsa and Massimo Panella**

This repository accompanies the manuscript *Spectral Span Analysis of Parameterized Quantum Graph Filters*. It contains the experiments, measurement counts and figure sources of Online Resource 1, together with two additional scripts for checking the results.

How much do we gain by encoding the same eigenvalue several times in a quantum circuit? On a path with nine vertices, a single qubit with arbitrary trainable rotations needs four encodings to span the nine-dimensional space of Laplacian responses. Restricting the rotations to the $y$ axis doubles that number, even though the same Fourier frequencies are available at each depth. Here, spanning the space means that we can produce any prescribed response by taking linear combinations of filters. Whether a single circuit can realize that response depends on the relations among its coefficients.

A smaller example illustrates why the graph matters. On the three-vertex path, the circuit in Figure 1 generates $h(\lambda)=\sin(\lambda)/\sqrt{2}$. A quadratic polynomial agrees with $h$ at all three Laplacian eigenvalues. They therefore act identically on every signal on this graph, even though their values differ between the eigenvalues.

![Figure 1. The quantum response and quadratic interpolant agree at the three black markers at 0, 1 and 3.](docs/interpolation.png)

## Reproduce the results

Run the commands from the repository root in a fresh Python 3.12 environment. The experiments use ideal local simulations with prescribed circuit parameters. They require no external dataset, quantum hardware or cloud account.

### Check the saved measurements and the NumPy calculations

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py
```

On Windows PowerShell, create the environment with `py -3.12 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. Run Python with assertions enabled.

The command regenerates five deterministic CSV files in a temporary directory, reconstructs the coefficients independently from the archived measurement counts and checks the sampling statistics. A successful run prints `PASS: 5 regenerated CSV files agree with the archived results.`

### Repeat the Qiskit simulations

```bash
python -m pip install -r requirements-qiskit.txt
python scripts/reproduce.py --qiskit
```

This also rebuilds the circuits and resamples the measurements. Expect **14 matching CSV files**, including exact matches for all **21,000 count rows and 63 seeds**. Both commands leave the archived data unchanged. The [original run](data/qiskit_validation.json) used Python 3.12.14, NumPy 2.3.5 and Qiskit 2.6.3.

## Find a result in the paper

| Manuscript | Calculation | Data |
| --- | --- | --- |
| Section 5.2, Figure 1 and Table 1 | Fourier and Chebyshev interpolation on the three-vertex path | [Residuals](data/same_band.csv), [curves](data/same_band_curves.csv), [eigenvalues](data/target_nodes.csv) |
| Section 5.3, Figure 2 and Table 2 | Recovery under a fixed perturbation at 61 spectral scales | [Singular values, condition numbers and errors](data/conditioning.csv) |
| Section 5.3, Figure 3 and Table 3 | Sampling at 128, 1,024 and 8,192 shots per eigenvalue | [Theory](data/finite_shots_theory.csv), [statistics](data/finite_shots_summary.csv), [counts](data/finite_shots_counts.csv), [seeds](data/finite_shots_seeds.csv) |
| Section 5.4, Figure 4 and Table 4 | Coefficient dimensions and graph ranks at depths 0 through 5 | [NumPy](data/max_span.csv), [Qiskit](data/qiskit_span_validation.csv) |
| Section 6 | Compatibility of two responses with shared parameters | [Ellipsoid test](data/verification.json), [individual and joint fits](scripts/check_examples.py) |
| Appendix C, Table 6 | Circuit expectations, coefficients and grouped paths | [Qiskit discrepancies](data/qiskit_validation.csv) |

Table 5 is a literature comparison. The five numerical tables have editable LaTeX fragments in [data](data/).

The paper derives the saturation depths analytically. To check the evaluation matrices through depth eight, the bipartite adjacency example in Section 4.2 and the two weighted edges in Section 6, run `python scripts/check_examples.py`. These additional checks leave the depth range of Figure 4 and Table 4 unchanged.

## Interpret the measurements

For each of seven graph scales and three shot budgets, the code performs 1,000 reconstructions. Each row of the counts file gives the number of zero outcomes at the three eigenvalues $0,\varepsilon,3\varepsilon$. With $N$ shots per eigenvalue, the estimated response at node $j$ is $2n_{0,j}/N-1$. Each reconstruction uses $3N$ shots.

The experiment recovers three coefficients by direct inversion. As the spectrum contracts, the number of shots needed for a fixed root mean square (RMS) coefficient error grows as $\varepsilon^{-4}$ in this setting. The scaling concerns this estimator with measurements at the graph eigenvalues. Applying the filter on the original graph only requires the response estimates. In Figure 3(b), the shaded band describes the central 90% of individual errors divided by the theoretical RMS. Table 3 reports the Monte Carlo standard error of the estimated RMS separately.

## Rebuild the figures and data

The four standalone PGFPlots sources read the CSV files directly. With `latexmk`, pdfLaTeX, PGFPlots 1.18, `standalone`, Latin Modern, `bm` and the AMS packages installed, run

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error Fig1.tex Fig2.tex Fig3.tex Fig4.tex
```

To **overwrite the generated data** in a working copy, run `python scripts/run_experiments.py` followed by `python scripts/run_qiskit.py`. The latter accepts `--mode validation` or `--mode shots` to run a single part. The original reports at the repository root describe the archived run. The deterministic calculations use seed `20261204`, circuit validation uses `42971` and the measurement streams are derived from `621904`.

## Numerical agreement and exact replay

[The numerical comparison](scripts/reproduce.py) checks labels, counts, seeds, ranks and dimensions exactly. It compares floating-point CSV entries with relative tolerance $10^{-7}$ and absolute tolerance $10^{-12}$. It also runs the [independent reconstruction](scripts/verify_shots.py) and [statistical checks](scripts/deep_statistical_check.py). The archived [reconstruction report](finite_shots_independent_verification.json) and [statistical report](statistical_checks.json) give the original diagnostics.

The following optional commands test **byte identity** against the archived files. Run them before overwriting any results.

```bash
python scripts/verify_manuscript.py --paper . --output checked_deterministic.json
python scripts/verify_shots.py --replay --output replay.json
```

Python patch versions, numerical libraries and line endings can affect byte identity. The first command reports numerical and byte checks separately. The second stops on a mismatch and lists the differing files. To check the saved counts alone, run `python scripts/verify_shots.py --output checked_shots.json`. To inspect manuscript references, add `--source` followed by the directory containing `main.tex` and `bibliography.bib` to the first command. The manuscript is supplied separately.
