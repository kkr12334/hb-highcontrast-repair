"""Paper 2 contribution audit: discriminating examples.
Checks, on small structured P1 meshes (coarse N x N, one uniform refinement,
Dirichlet on the whole boundary, Omega_hi = union of chosen fine elements):
  d_comb   = |Z| + n_f - n_c                       (Paper 2, Lemma 3.3)
  d_kernel = dim N - dim(N∩V_H + N∩W), N = ker g   (Schöberl / Lee-Wu-Xu-Zikatanov kernel-decomposition defect)
  d_eig    = #{lambda_k(K) > 1 - 1e-4} at C = 1e8
  gamma2   = lambda_1(K) at C = 1e8
  macro    = max_T gamma_T^2 (macroelement local CBS, Axelsson/Margenov/Kraus) at C = 1e8
  floating = number of unanchored fine high components (one-level island count, Vuik / Graham-Hagger)
"""
import numpy as np, itertools, sys
from scipy.linalg import eigh, null_space

def mesh(N):
    # nodes on (2N+1)^2 fine grid; coarse nodes = even indices
    M = 2*N
    idx = lambda i,j: i*(M+1)+j
    xy = np.array([[i/M, j/M] for i in range(M+1) for j in range(M+1)])
    coarse_tris = []
    for i in range(N):
        for j in range(N):
            a,b,c,d = (2*i,2*j),(2*i+2,2*j),(2*i+2,2*j+2),(2*i,2*j+2)
            coarse_tris += [(a,b,c),(a,c,d)]
    fine = []   # (coarse tri id, child id, vertices as fine node ids)
    for t,(p,q,r) in enumerate(coarse_tris):
        mid = lambda u,v: ((u[0]+v[0])//2,(u[1]+v[1])//2)
        pq,qr,rp = mid(p,q),mid(q,r),mid(r,p)
        kids = [(p,pq,rp),(q,qr,pq),(r,rp,qr),(pq,qr,rp)]   # 0,1,2 corner children at p,q,r; 3 middle
        for k,kid in enumerate(kids):
            fine.append((t,k,[idx(*v) for v in kid]))
    ctri = [[idx(*v) for v in T] for T in coarse_tris]
    bnd = set(n for n,(x,y) in enumerate(xy) if min(x,y)<1e-12 or max(x,y)>1-1e-12)
    cnodes = sorted(set(v for T in ctri for v in T))
    return xy, ctri, fine, bnd, cnodes

def local_K(xy, tri):
    P = xy[tri]; B = np.array([P[1]-P[0], P[2]-P[0]]).T
    area = abs(np.linalg.det(B))/2
    G = np.linalg.inv(B).T @ np.array([[-1,1,0],[-1,0,1]])
    return area * G.T @ G

def run(N, hi_children, label):
    xy, ctri, fine, bnd, cnodes = mesh(N)
    nn = len(xy); free = [n for n in range(nn) if n not in bnd]
    pos = {n:i for i,n in enumerate(free)}
    hi = set(hi_children)                       # set of (coarse tri, child)
    Alo = np.zeros((nn,nn)); G = np.zeros((nn,nn))
    for (t,k,v) in fine:
        Ke = local_K(xy, v)
        tgt = G if (t,k) in hi else Alo
        for a in range(3):
            for b in range(3): tgt[v[a],v[b]] += Ke[a,b]
    Alo = Alo[np.ix_(free,free)]; G = G[np.ix_(free,free)]
    # HB basis: coarse hats (as fine vectors) and fine hats at detail nodes
    cfree = [z for z in cnodes if z not in bnd]
    dfree = [n for n in free if n not in set(cnodes)]
    P = np.zeros((len(free), len(cfree)))
    for j,z in enumerate(cfree):
        for T in ctri:
            if z in T:
                # coarse hat value at fine nodes of T: 1 at z, 1/2 at midpoints adjacent to z
                for w in T:
                    if w==z: continue
                    m = None
                    xm = (xy[z]+xy[w])/2
                    m = int(np.argmin(np.sum((xy-xm)**2,axis=1)))
                    if m in pos: P[pos[m],j] = 0.5
        P[pos[z],j] = 1.0
    E = np.zeros((len(free), len(dfree)))
    for j,n in enumerate(dfree): E[pos[n],j] = 1
    # --- kernel-decomposition defect
    Nk = null_space(G, rcond=1e-10)
    def inter(Bs):  # basis of span(Bs) ∩ ker G
        c = null_space(G@Bs, rcond=1e-10); return Bs@c
    S = np.hstack([inter(P), inter(E)])
    rS = np.linalg.matrix_rank(S, tol=1e-8) if S.size else 0
    d_kernel = Nk.shape[1] - rS
    # --- combinatorial count
    hiF = [v for (t,k,v) in fine if (t,k) in hi]
    hiC = [ctri[t] for t in set(t for (t,k) in hi)]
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
    vF = set(v for e in hiF for v in e); vC = set(v for e in hiC for v in e)
    Z = [z for z in cfree if z in vC and z not in vF]
    cset = set(cfree)
    n_f = sum(1 for c in fc if not (c & bnd) and (c & cset))
    n_c = sum(1 for c in cc if not (c & bnd))
    floating = sum(1 for c in fc if not (c & bnd))
    d_comb = len(Z) + n_f - n_c
    # --- K at C=1e8
    C = 1e8; A = Alo + C*G
    AH = P.T@A@P; Bm = P.T@A@E; DW = E.T@A@E
    lam = eigh(Bm@np.linalg.solve(DW,Bm.T), AH, eigvals_only=True)[::-1]
    d_eig = int(np.sum(lam > 1-1e-4))
    # --- macroelement bound
    macro = 0.0
    for t,T in enumerate(ctri):
        kids = [v for (tt,k,v) in fine if tt==t]
        loc = sorted(set(v for e in kids for v in e)); lp = {n:i for i,n in enumerate(loc)}
        AT = np.zeros((6,6))
        for (tt,k,v) in fine:
            if tt!=t: continue
            Ke = local_K(xy,v)*(C if (t,k) in hi else 1.0)
            for a in range(3):
                for b in range(3): AT[lp[v[a]],lp[v[b]]] += Ke[a,b]
        cl = [lp[z] for z in T]; dl = [i for i in range(6) if i not in cl]
        PT = np.zeros((6,3))
        for j,z in enumerate(T):
            PT[lp[z],j]=1
            for w in T:
                if w!=z:
                    m = int(np.argmin(np.sum((xy-(xy[z]+xy[w])/2)**2,axis=1))); PT[lp[m],j]=0.5
        ET = np.zeros((6,3)); 
        for j,i in enumerate(dl): ET[i,j]=1
        AHt = PT.T@AT@PT; Bt = PT.T@AT@ET; Dt = ET.T@AT@ET
        Mt = Bt@np.linalg.solve(Dt,Bt.T)
        # restrict to complement of constants (kernel of AHt)
        Q = null_space(np.ones((1,3)))
        g = eigh(Q.T@Mt@Q, Q.T@AHt@Q, eigvals_only=True).max()
        macro = max(macro, g)
    print(f"{label:38s} |Z|={len(Z):2d} n_f={n_f} n_c={n_c} d_comb={d_comb:2d} d_kernel={d_kernel:2d} "
          f"d_eig={d_eig:2d} lam_d+1={lam[d_eig] if d_eig<len(lam) else 0:.4f} gamma2={lam[0]:.6f} macro={macro:.6f} floating_fine={floating}")
    return d_comb, d_kernel, d_eig

if __name__=="__main__":
    N = 4
    xy, ctri, fine, bnd, cnodes = mesh(N)
    nT = len(ctri)
    rng = np.random.default_rng(1)
    # (A) aligned: whole coarse triangles high
    run(N, [(t,k) for t in [5,6,9,10] for k in range(4)], "A aligned block")
    # (B) one corner child in every coarse triangle, corner = vertex 0
    run(N, [(t,0) for t in range(nT)], "B corner child 0 everywhere")
    # (C) three corner children (not middle) in an interior block
    run(N, [(t,k) for t in [12,13,18,19] for k in range(3)], "C three corners, interior block")
    # (D) single interior middle child (Example 3.4(d)-like)
    run(N, [(13,3)], "D single middle child")
    # (E) random corner choices, many trials: find cases with macro ~1 and d small
    res = []
    for trial in range(40):
        ch = [(t, int(rng.integers(0,3))) for t in range(nT)]
        res.append(run(N, ch, f"E random corners #{trial}"))
    ok = all(a==b==c for a,b,c in res)
    print("all random cases agree:", ok)
