#!/usr/bin/env python3
"""Regression check: a changed data artifact must fail strict verification."""
from pathlib import Path
import json, shutil, subprocess, sys, tempfile

paper = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='qmi-verifier-regression-') as temporary:
    copy = Path(temporary)/'paper'
    shutil.copytree(paper, copy)
    with (copy/'data/same_band.csv').open('ab') as stream:
        stream.write(b'\n')
    result_path = Path(temporary)/'verification.json'
    process = subprocess.run([sys.executable,str(copy/'scripts/verify_manuscript.py'),
                              '--paper',str(copy),'--output',str(result_path)],
                             capture_output=True,text=True,check=False)
    result=json.loads(result_path.read_text())
    assert process.returncode == 1
    assert result['all_checks_passed'] is False
    assert result['reproducibility_checks_passed'] is False
    assert result['numerical_checks_passed'] is True
    report={'regression_check_passed':True,'mutated_copy_exit_code':process.returncode,
            'mutated_copy_all_checks_passed':result['all_checks_passed'],
            'mutated_copy_numerical_checks_passed':result['numerical_checks_passed'],
            'original_paper_modified':False}
    (paper/'verifier_regression.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
