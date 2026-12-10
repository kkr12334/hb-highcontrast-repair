"""Shared set-up for steps 2-5: the selected layer (from the hashed PREDICTION.json), mesh, masks, matrices, J_H.
The frozen Study B modules (jh, icc_cert, enclose_rev1) are imported unchanged from ../pipeline."""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, '..', 'pipeline', 'ext', 'ir', 'jh_c1_2026-11-30')
sys.path.insert(0, CODE)
import _env  # noqa: E402,F401  (path set-up of the frozen code)
import jh  # noqa: E402
import spe10lib as S  # noqa: E402

DATA = os.path.join(HERE, 'data', 'spe_perm.dat')


def _sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def prediction():
    """PREDICTION.json, after checking it and the data file against SHA256SUMS_PREDICTION.txt."""
    sums = {}
    for line in open(os.path.join(HERE, 'SHA256SUMS_PREDICTION.txt')):
        h, name = line.split(); sums[name] = h
    pj = os.path.join(HERE, 'PREDICTION.json')
    assert _sha(pj) == sums['PREDICTION.json'], 'PREDICTION.json differs from its recorded digest'
    assert S.sha256_file(DATA) == sums['data/spe_perm.dat'], 'spe_perm.dat differs from its recorded digest'
    return json.load(open(pj))


class Case:
    """One placement of the selected layer: mesh, high triangles, stored A_lo, G, P, G_ww blocks and J_H."""

    def __init__(self, placement, Kx=None, pred=None):
        self.pred = pred or prediction()
        if Kx is None:
            Kx, _ = S.load_perm(DATA)
        self.placement = placement
        self.m = m = S.Mesh()
        self.layer, self.tau = self.pred['layer'], self.pred['threshold_mD']
        self.K = S.window(Kx, self.layer, placement)
        self.high = S.high_triangles(m, self.K, self.tau)
        self.counts = S.counts(m, self.high)
        p = self.pred[placement]
        for k in ('nZ', 'n_f', 'n_c', 'd', 'n_type0', 'dimX', 'dimY'):
            assert self.counts[k] == p[k], f'{k} differs from the prediction'
        self.Alo, self.G = S.matrices(m, self.high)
        self.nH = m.nc
        self.P = m.P
        self.blocks = S.detail_blocks(m, self.high)
        self.JH, self.jh_info = jh.build_JH(self.P, self.G, self.nH, self.blocks)

    def A(self, C):
        return (self.Alo + C * self.G).tocsr()
