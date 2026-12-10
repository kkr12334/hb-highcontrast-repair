"""PCG probe. Two-level additive HB preconditioner B^-1 = P A_H^-1 P^T + E A_W^-1 E^T
(exact blocks), vs augmented coarse space V_H + span{fine hats at Z} + span{island indicators}.
Reports kappa (dense generalized eigenvalues) and PCG iterations to rel. residual 1e-8."""
import numpy as np, sys
from scipy.linalg import eigh
import disc
from scaling import shapes, hi_set

def setup(N, hi, C):
    xy, ctri, fine, bnd, cnodes = disc.mesh(N); M=2*N; nn=len(xy)
    idx=lambda i,j:i*(M+1)+j
    hs=set(hi); A=np.zeros((nn,nn)); G=np.zeros((nn,nn))
    for (t,k,v) in fine:
        Ke=disc.local_K(xy,v); tgt=G if (t,k) in hs else A
        tgt[np.ix_(v,v)]+=Ke
    free=[n for n in range(nn) if n not in bnd]; pos={n:i for i,n in enumerate(free)}
    Af=(A+C*G)[np.ix_(free,free)]
    # structured coarse interpolation (diagonal (2i,2j)-(2i+2,2j+2))
    cfree=[z for z in cnodes if z not in bnd]; cpos={z:j for j,z in enumerate(cfree)}
    P=np.zeros((len(free),len(cfree)))
    for p in range(M+1):
        for q in range(M+1):
            n=idx(p,q)
            if n not in pos: continue
            if p%2==0 and q%2==0: par=[(p,q)]
            elif p%2==1 and q%2==0: par=[(p-1,q),(p+1,q)]
            elif p%2==0 and q%2==1: par=[(p,q-1),(p,q+1)]
            else: par=[(p-1,q-1),(p+1,q+1)]
            w=1.0/len(par)
            for (a,b) in par:
                z=idx(a,b)
                if z in cpos: P[pos[n],cpos[z]]+=w
    cset=set(cnodes); dfree=[n for n in free if n not in cset]
    E=np.zeros((len(free),len(dfree)))
    for j,n in enumerate(dfree): E[pos[n],j]=1
    # augmentation: fine hats at straddle nodes Z, indicators of floating fine components
    hiF=[v for (t,k,v) in fine if (t,k) in hs]; hiC=[ctri[t] for t in set(t for (t,k) in hs)]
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
    aug=[]
    for z in Z:
        u=np.zeros(len(free)); u[pos[z]]=1; aug.append(u)
    for c in comps.values():
        if c & bnd: continue
        u=np.zeros(len(free))
        for v in c: u[pos[v]]=1
        aug.append(u)
    Paug=np.hstack([P,np.array(aug).T]) if aug else P
    return Af,P,Paug,E,len(aug)

def prec(Af,Pc,E):
    AH=Pc.T@Af@Pc; AW=E.T@Af@E
    AHi=np.linalg.pinv(AH, rcond=1e-13, hermitian=True)  # Paug may be rank-deficient
    AWi=np.linalg.inv(AW)
    return Pc@AHi@Pc.T + E@AWi@E.T

def pcg_iters(A,Bi,b,tol=1e-8,maxit=2000):
    x=np.zeros_like(b); r=b.copy(); z=Bi@r; p=z.copy(); rz=r@z; nb=np.linalg.norm(b)
    for k in range(1,maxit+1):
        Ap=A@p; a=rz/(p@Ap); x+=a*p; r-=a*Ap
        if np.linalg.norm(r)<=tol*nb: return k
        z=Bi@r; rzn=r@z; p=z+(rzn/rz)*p; rz=rzn
    return maxit

def kappa(A,Bi):
    # eigenvalues of Bi A (similar to symmetric); use B = Bi^-1 implicitly via eigh(A, inv(Bi))
    ev=np.linalg.eigvals(Bi@A).real; ev=np.sort(ev[ev>1e-14*ev.max()])
    return ev[-1]/ev[0], ev
if __name__=='__main__':
  rng=np.random.default_rng(0)
  print(f"{'shape':18s} {'N':>3s} {'d':>3s} {'+dim':>4s} | {'it C=1':>6s} {'it std':>6s} {'it aug':>6s} | {'kap std':>9s} {'kap aug':>8s} {'#ev<1e-4':>8s}")
  for name,sh in shapes.items():
      for N in [8,12,16,24]:
          hi=hi_set(N,sh)
          from scaling import count
          d=count(N,hi)[3]
          res=[]
          A1,P,Pa,E,na=setup(N,hi,1.0); b=rng.standard_normal(A1.shape[0])
          it1=pcg_iters(A1,prec(A1,P,E),b)
          A8,P,Pa,E,na=setup(N,hi,1e8)
          Bs=prec(A8,P,E); Ba=prec(A8,Pa,E)
          its=pcg_iters(A8,Bs,b); ita=pcg_iters(A8,Ba,b)
          ks,evs=kappa(A8,Bs); ka,_=kappa(A8,Ba)
          small=int(np.sum(evs<1e-4))
          print(f"{name:18s} {N:3d} {d:3d} {na:4d} | {it1:6d} {its:6d} {ita:6d} | {ks:9.2e} {ka:8.2f} {small:8d}",flush=True)
