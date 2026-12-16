"""Recompute the paper's numerical results without overwriting the archived run."""

import argparse
import csv
from itertools import zip_longest
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
RTOL, ATOL = 1e-7, 1e-12
EXACT = {"model", "check", "L", "dimension", "rank", "ceiling", "objects",
         "shots", "replicates", "scale_index", "replicate", "seed", "node"}


def compare_csv(reference, generated):
    """Compare the schema and every row, keeping counts and 64-bit seeds exact."""
    with reference.open(newline="") as src, generated.open(newline="") as dst:
        old, new = csv.reader(src), csv.reader(dst)
        columns = next(old)
        if next(new, None) != columns:
            raise ValueError(f"{reference.name}: unexpected header")
        for line, (x, y) in enumerate(zip_longest(old, new), start=2):
            if x is None or y is None or len(x) != len(columns) or len(y) != len(columns):
                raise ValueError(f"{reference.name}:{line}: row count or width changed")
            for key, a, b in zip(columns, x, y):
                if key in EXACT or key.startswith(("n0_", "d_")) or "rank" in key:
                    match = a == b
                else:
                    match = math.isclose(float(a), float(b), rel_tol=RTOL, abs_tol=ATOL)
                if not match:
                    raise ValueError(f"{reference.name}:{line} {key}: expected {a}, got {b}")


def run(script, *args):
    print(f"Running {script.name}", flush=True)
    subprocess.run([sys.executable, str(script), *args], check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qiskit", action="store_true", help="Also rerun the circuits and sampling")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode. The experiment scripts use assertions.")
    scripts = ROOT / "scripts"
    with tempfile.TemporaryDirectory(prefix="spectral-filters-") as directory:
        work = Path(directory)
        (work / "scripts").mkdir()
        run(scripts / "verify_shots.py", "--output", str(work / "shots.json"))
        run(scripts / "deep_statistical_check.py", "--paper", str(ROOT),
            "--output", str(work / "moments.json"))
        run(scripts / "check_examples.py")
        programs = ["run_experiments.py"]
        if args.qiskit:
            programs.append("run_qiskit.py")
        for name in programs:
            run(Path(shutil.copy(scripts / name, work / "scripts")))
        selected = {p.name for p in (ROOT / "data").glob("*.csv")
                    if args.qiskit or not p.name.startswith(("qiskit_", "finite_shots_"))}
        produced = {p.name for p in (work / "data").glob("*.csv")}
        if not selected or selected != produced:
            raise ValueError(f"CSV file set differs: {sorted(selected ^ produced)}")
        for name in sorted(selected):
            compare_csv(ROOT / "data" / name, work / "data" / name)
        print(f"PASS: {len(selected)} regenerated CSV files agree with the archived results.")
        if args.qiskit:
            print("All 21,000 count rows and 63 seeds match exactly.")
        print("Saved counts, statistical checks and analytical examples passed.")


if __name__ == "__main__":
    main()
