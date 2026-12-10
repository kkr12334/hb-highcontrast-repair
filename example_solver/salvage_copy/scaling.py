"""Scaling probe: how does the Paper 2 count d = |Z| + n_f - n_c behave on
non-aligned geometries as the coarse mesh is refined (fixed physical geometry)?
High region = fine triangles whose centroid lies in the shape. d_eig checked
against the dense HB coupling spectrum at C=1e8 for small N (via disc.run)."""
import numpy as np, sys, io, contextlib
import disc

def hi_set(N, inside):
    xy, ctri, fine, bnd, cnodes = disc.mesh(N)
    return [(t,k) for (t,k,v) in fine if inside(*xy[v].mean(axis=0))]

def count(N, hi):
    xy, ctri, fine, bnd, cnodes = disc.mesh(N)
    hs = set(hi)
    hiF = [v for (t,k,v) in fine if (t,k) in hs]
    hiC = [ctri[t] for t in set(t for (t,k) in hs)]
    def comps(els):
        par = {}
        def f(x):
            while par[x]!=x: par[x]=par[par[x]]; x=par[x]
            return x
        for e in els:
            for v in e: par.setdefault(v,v)
            for v in e[1:]: par[f(v)] = f(e[0])
        cs = {}
        for v in par: cs.setdefault(f(v), set()).add(v)
        return list(cs.values())
    fc, cc = comps(hiF), comps(hiC)
    cfree = [z for z in cnodes if z not in bnd]; cset = set(cfree)
    vF = set(v for e in hiF for v in e); vC = set(v for e in hiC for v in e)
    Z = [z for z in cfree if z in vC and z not in vF]
    n_f = sum(1 for c in fc if not (c & bnd) and (c & cset))
    n_c = sum(1 for c in cc if not (c & bnd))
    return len(Z), n_f, n_c, len(Z)+n_f-n_c, len(cfree)

shapes = {
 # floating disc, radius 0.2, off-centre so it is generically non-aligned
 'disc r=0.2':        lambda x,y: (x-0.47)**2+(y-0.53)**2 < 0.2**2,
 # anchored inclined channel (touches the boundary), width 0.08
 'inclined channel':  lambda x,y: abs(y-0.3-0.4*x) < 0.04,
 # floating inclined bar
 'floating bar':      lambda x,y: abs(y-0.3-0.4*x) < 0.04 and 0.2<x<0.8,
 # five floating discs
 '5 discs r=0.08':    lambda x,y: any((x-a)**2+(y-b)**2<0.08**2 for a,b in
                        [(0.23,0.27),(0.71,0.22),(0.52,0.55),(0.28,0.76),(0.77,0.74)]),
}
if __name__=="__main__":
 print(f"{'shape':18s} {'N':>3s} {'#coarse':>7s} {'|Z|':>4s} {'n_f':>3s} {'n_c':>3s} {'d':>4s} {'d*H':>6s} {'d_eig':>5s}")
 for name, sh in shapes.items():
     for N in [4,8,12,16,24,32,48]:
         hi = hi_set(N, sh)
         z,nf,nc,d,nC = count(N, hi)
         de = ''
         if N <= 12:
             buf = io.StringIO()
             with contextlib.redirect_stdout(buf):
                 dc, dk, dei = disc.run(N, hi, name)
             de = f"{dei}" + ('' if dei==d==dk else ' MISMATCH')
         print(f"{name:18s} {N:3d} {nC:7d} {z:4d} {nf:3d} {nc:3d} {d:4d} {d/N:6.2f} {de:>5s}")
