"""Compare HB two-level (detail nodes only) vs standard two-level additive Schwarz
with point-Jacobi on ALL fine nodes + standard coarse P1 space, at C=1e8."""
import numpy as np, sys
from pcg import setup, prec, pcg_iters, kappa
from scaling import shapes, hi_set, count
rng=np.random.default_rng(0)
print(f"{'shape':18s} {'N':>3s} {'d':>3s} {'n_f':>3s} | {'#small HB':>9s} {'#small Std':>10s} | {'it HB':>5s} {'it Std':>6s} {'it Std C=1':>10s}")
for name,sh in shapes.items():
    for N in [8,16,24]:
        hi=hi_set(N,sh); z,nf,nc,d,_=count(N,hi)
        A,P,Pa,E,na=setup(N,hi,1e8); b=rng.standard_normal(A.shape[0])
        Bhb=prec(A,P,E)
        Bstd=P@np.linalg.inv(P.T@A@P)@P.T + np.diag(1/np.diag(A))
        _,eh=kappa(A,Bhb); _,es=kappa(A,Bstd)
        sh_=int(np.sum(eh<1e-4*eh.max())); ss=int(np.sum(es<1e-4*es.max()))
        A1,P1,_,_,_=setup(N,hi,1.0)
        B1=P1@np.linalg.inv(P1.T@A1@P1)@P1.T + np.diag(1/np.diag(A1))
        print(f"{name:18s} {N:3d} {d:3d} {nf:3d} | {sh_:9d} {ss:10d} | {pcg_iters(A,Bhb,b):5d} {pcg_iters(A,Bstd,b):6d} {pcg_iters(A1,B1,b):10d}",flush=True)
