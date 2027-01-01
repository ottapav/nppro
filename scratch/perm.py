"""roll3000 in several orders of rows and columns (slowness is partly chance)."""
import os,sys,time; sys.path.insert(0,"benchmarks")
from pathlib import Path
import numpy as np, scipy.sparse as sp, highspy
from nppro import Options, Problem, Solver
f=next(Path("/tmp/libraries").rglob("roll3000*.mps*"))
h=highspy.Highs(); h.silent(); h.readModel(str(f)); L=h.getLp(); n,m=L.num_col_,L.num_row_; M=L.a_matrix_
S=(sp.csc_matrix if "Colwise" in str(M.format_) else sp.csr_matrix)((np.array(M.value_),np.array(M.index_),np.array(M.start_)),shape=(m,n)).tocsr()
c,l,u,a,b=(np.array(v) for v in (L.col_cost_,L.col_lower_,L.col_upper_,L.row_lower_,L.row_upper_))
T=N=0
for s in range(8):
    r=np.random.default_rng(s); p=r.permutation(n) if s else np.arange(n); q=r.permutation(m) if s else np.arange(m)
    P=Problem(None,c[p],S[q][:,p],l[p],u[p],a[q],b[q]); t=time.perf_counter(); R=Solver(P,Options(time_limit=60.)).solve(); t=time.perf_counter()-t
    T+=t; N+=R.events["newton_solves"]; print("PERM",s,R.status.name,"%.2f s"%t,R.events["newton_solves"],"%.9g"%R.objective)
print("PERM sum %.1f s"%T,N)
