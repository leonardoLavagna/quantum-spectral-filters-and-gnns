"""Independent checks of the revised paper. Does not import its experiment script."""
from pathlib import Path
import json, hashlib, re, argparse, tempfile, shutil, subprocess, sys
from itertools import product
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--paper',type=Path,required=True,help='Directory containing data and scripts')
parser.add_argument('--source',type=Path,help='Optional manuscript directory with main.tex and bibliography.bib')
parser.add_argument('--output',type=Path,default=Path('independent_verification.json'))
args=parser.parse_args()
PAPER=args.paper.resolve()
rng = np.random.default_rng(81473)

def unitary(n):
    q, r = np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))
    return q @ np.diag(np.diag(r)/np.abs(np.diag(r)))

def design(x, L=1):
    return np.column_stack([np.ones(len(x))]+[f(k*x)*np.sqrt(2) for k in range(1,L+1) for f in (np.cos,np.sin)])

errors=[]
# Three-dimensional generators in different eigenbases, including degeneracy.
for _ in range(10):
    eigenvalues=[np.array([0.,0.,1.]),np.array([-.7,.2,1.3])]
    eigenvectors=[unitary(3),unitary(3)]
    projectors=[]
    for vals, vecs in zip(eigenvalues,eigenvectors):
        projectors.append([(v,vecs[:,vals==v]@vecs[:,vals==v].conj().T) for v in np.unique(vals)])
    w=[unitary(3) for _ in range(3)]
    a=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    rho=a@a.conj().T; rho/=np.trace(rho)
    o=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); o=(o+o.conj().T)/2
    paths=[(v1+v2,w[2]@p2@w[1]@p1@w[0]) for (v1,p1),(v2,p2) in product(*projectors)]
    for x in rng.uniform(-5,5,10):
        gates=[vec@np.diag(np.exp(-1j*x*vals))@vec.conj().T for vals,vec in zip(eigenvalues,eigenvectors)]
        u=w[2]@gates[1]@w[1]@gates[0]@w[0]
        direct=np.trace(o@u@rho@u.conj().T)
        expanded=sum(np.exp(1j*x*(sb-sa))*np.trace(o@ta@rho@tb.conj().T) for sa,ta in paths for sb,tb in paths)
        errors.append(float(abs(direct-expanded)))
assert max(errors)<1e-12

perturb_ratios=[]
for _ in range(100):
    x=np.sort(rng.uniform(-2,3,7)); dx=rng.uniform(-.01,.01,7)
    b,_=np.linalg.qr(rng.normal(size=(9,5)))
    actual=np.linalg.norm((design(x+dx,4)-design(x,4))@b,2)
    bound=max(abs(dx))*np.sqrt(7*2*sum(k*k for k in range(1,5)))
    perturb_ratios.append(float(actual/bound))
assert max(perturb_ratios)<=1+1e-12

mu=np.array([0.,1.,3.]); y=np.sin(mu)/np.sqrt(2)
d=design(mu)
# QR projection, rather than the manuscript's least-squares implementation.
q,_=np.linalg.qr(d[:,:2]); restricted=float(np.linalg.norm(y-q@(q.T@y))/np.linalg.norm(y))
cos_basis=np.polynomial.chebyshev.chebvander(2*mu/3-1,1)
qc,_=np.linalg.qr(cos_basis); cheb1=float(np.linalg.norm(y-qc@(qc.T@y))/np.linalg.norm(y))
asymptotics=[]
for eps in [.01,.003,.001]:
    s=np.linalg.svd(design(eps*mu),compute_uv=False)
    asymptotics.append({'epsilon':eps,'sigma_min_over_eps_squared':float(s[-1]/eps**2),'kappa_times_eps_squared':float((s[0]/s[-1])*eps**2)})

# Pairwise distinct rows can still be dependent.
alias_example=design(np.array([0.,1.,2.,3.]))
assert np.linalg.matrix_rank(alias_example)==3
assert all(np.linalg.norm(alias_example[i]-alias_example[j])>1e-5 for i in range(4) for j in range(i))
# A commuting matrix need not be scalar on a degenerate eigenspace.
m=np.diag([0.,0.,1.]); q=np.diag([1.,2.,3.])
assert np.allclose(m@q,q@m) and q[0,0]!=q[1,1]

legacy_files=['same_band.csv','same_band_curves.csv','target_nodes.csv',
              'conditioning.csv','max_span.csv','same_band_table.tex',
              'conditioning_table.tex','max_span_table.tex','verification.json']
original={name:hashlib.sha256((PAPER/'data'/name).read_bytes()).hexdigest() for name in legacy_files}
with tempfile.TemporaryDirectory(prefix='qgnn_audit_') as temp:
    dest=Path(temp); (dest/'scripts').mkdir()
    shutil.copy(PAPER/'scripts/run_experiments.py',dest/'scripts/run_experiments.py')
    subprocess.run([sys.executable,str(dest/'scripts/run_experiments.py')],check=True,capture_output=True,text=True)
    rerun={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'data').iterdir()}
hash_match=original==rerun
# Byte identity is expected in the same environment. Other NumPy/BLAS builds can
# change final digits or environment metadata without invalidating the examples.

source = args.source.resolve() if args.source else PAPER
source_checks = {'manuscript_source_checked': False}
if args.source or (source / 'main.tex').exists():
    texts=[(source/'main.tex').read_text()]
    alltext='\n'.join(texts)
    labels=re.findall(r'\\label\{([^}]+)\}',alltext)
    refs=[x.strip() for arg in re.findall(r'\\(?:[cC]ref|eqref|ref)\{([^}]+)\}',alltext) for x in arg.split(',')]
    assert len(labels)==len(set(labels)) and set(refs)<=set(labels)
    citations={x.strip() for arg in re.findall(r'\\cite[pt]?\*?\{([^}]+)\}',alltext) for x in arg.split(',')}
    keys=re.findall(r'@\w+\{([^,]+),',(source/'bibliography.bib').read_text())
    assert len(keys)==len(set(keys)) and citations<=set(keys)
    source_checks = {'manuscript_source_checked': True, 'bib_entries':len(keys),
                     'cited_entries':len(citations),'uncited_entries':len(set(keys)-citations),
                     'labels':len(labels),'unresolved_refs':0,'unresolved_cites':0}
out={'all_checks_passed':hash_match,'numerical_checks_passed':True,
     'reproducibility_checks_passed':hash_match,'reproduction_mode':'strict','seed':81473,
     'grouped_path_3d_max_abs_error':max(errors),
     'matched_spectral_bound_max_ratio':max(perturb_ratios),
     'independent_QR_relative_residuals':{'restricted_fourier':restricted,'chebyshev_degree_1':cheb1},
     'small_epsilon_asymptotics':asymptotics,
     'same_data_hashes_after_rerun':hash_match,'generated_files_compared':len(original),
     **source_checks,
     'scope':'Algebraic review plus deterministic numerical checks; not a formal proof certificate or a statistical performance study.'}
args.output.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

sys.exit(0 if hash_match else 1)
