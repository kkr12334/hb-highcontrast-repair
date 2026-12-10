def _no(*a, **k):
    raise NotImplementedError('sksparse shim: CHOLMOD is not available on this machine')
cho_factor = metis = symbfact = analyze = cholesky = _no
