"""PCG with the paper's Theorem R repair: HB direct sum with modified coarse space
span{fine hats at Z} + span{island indicators iota_k} + span{coarse hats at the other nodes,
minus one representative per island}; detail space W unchanged (direct sum)."""
import numpy as np, sys
import disc
from pcg import setup, prec, pcg_iters, kappa
from scaling import shapes, hi_set, count

def thmR_space(N, hi, P):
    xy, ctri, fine, bnd, cnodes = disc.mesh(N); nn=len(xy)
    free=[n for n in range(nn) if n not in bnd]; pos={n:i for i,n in enumerate(free)}
    cfree=[z for z in cnodes if z not in bnd]; cpos={z:j for j,z in enumerate(cfree)}
    hs=set(hi); hiF=[v for (t,k,v) in fine if (t,k) in hs]; hiC=[ctri[t] for t in set(t for (t,k) in hs)]
    vF=set(v for e in hiF for v in e); vC=set(v for e in hiC for v in e)
    Z=[z for z in cfree if z in vC and z not in vF]
    par={}
    def f(x):
        while par[x]!=x: par[x]=par[par[x]]; x=par[x]
        return x
    for e in hiF:
        for v in e: par.setdefault(v,v)
        for v in e[1:]: par[f(v)]=f(e[0])
    comps={}
    for v in par: comps.setdefault(f(v),set()).add(v)
    Pm=P.copy()
    for z in Z:
        Pm[:,cpos[z]]=0; Pm[pos[z],cpos[z]]=1.0          # fine hat at z
    for c in comps.values():
        if c & bnd: continue
        cn=[z for z in cfree if z in c]
        if not cn: continue
        r=cn[0]; u=np.zeros(len(free))
        for v in c: u[pos[v]]=1.0
        Pm[:,cpos[r]]=u                                    # island indicator replaces rep hat
    return Pm

rng=np.random.default_rng(0)
print(f"{'shape':18s} {'N':>3s} {'d':>3s} | {'it std':>6s} {'it thmR':>7s} {'it aug':>6s} | {'kap std':>9s} {'kap thmR':>9s} {'gam2 thmR':>9s} {'kap aug':>8s}")
for name,sh in shapes.items():
    for N in [8,16,24]:
        hi=hi_set(N,sh); d=count(N,hi)[3]
        A,P,Pa,E,na=setup(N,hi,1e8); b=rng.standard_normal(A.shape[0])
        Pm=thmR_space(N,hi,P)
        Bs,Br,Ba=prec(A,P,E),prec(A,Pm,E),prec(A,Pa,E)
        ks,_=kappa(A,Bs); kr,_=kappa(A,Br); ka,_=kappa(A,Ba)
        g=((kr-1)/(kr+1))**2   # additive two-level, exact blocks: kappa=(1+gamma)/(1-gamma)
        print(f"{name:18s} {N:3d} {d:3d} | {pcg_iters(A,Bs,b):6d} {pcg_iters(A,Br,b):7d} {pcg_iters(A,Ba,b):6d} | {ks:9.2e} {kr:9.1f} {g:9.3f} {ka:8.2f}",flush=True)
