"""Geometry of the seepage-inspired benchmark, exactly as declared in DESIGN.md (sections 1-3)."""
import numpy as np
from hbseep import RectMesh

LX, LY, NX, NY = 2.0, 1.0, 20, 10          # coarse 20 x 10, H = 0.1; fine 40 x 20, h = 0.05

# Gamma_D: top edge (j = My), x <= 0.6 (i <= 12) and x >= 1.4 (i >= 28)
I_UP, I_DOWN = 12, 28


def dirichlet(i, j, Mx, My):
    return j == My and (i <= I_UP or i >= I_DOWN)


# features as fine-cell index ranges (a = column, b = row), inclusive
WALL_CELLS = dict(a=(19, 20), b=(9, 19))    # x in [0.95, 1.05], y in [0.45, 1.0]
CLAY_CELLS = dict(a=(27, 32), b=(3, 6))     # x in [1.35, 1.65], y in [0.15, 0.35]
LENS_CELL = (30, 5, 0)                      # triangle s = 0 of fine cell (30, 5): (30,5)(31,5)(31,6)


def build_mesh():
    return RectMesh(LX, LY, NX, NY, dirichlet)


def _in_cells(mesh, rng):
    a, b = mesh.cell[:, 0], mesh.cell[:, 1]
    return (a >= rng["a"][0]) & (a <= rng["a"][1]) & (b >= rng["b"][0]) & (b <= rng["b"][1])


def masks(mesh):
    wall = _in_cells(mesh, WALL_CELLS)
    clay = _in_cells(mesh, CLAY_CELLS)
    lens = (mesh.cell[:, 0] == LENS_CELL[0]) & (mesh.cell[:, 1] == LENS_CELL[1]) & \
           (mesh.cell[:, 2] == LENS_CELL[2])
    assert lens.sum() == 1 and np.all(clay[lens]) and not np.any(wall & clay)
    return wall, clay, lens


def high_set(mesh, with_lens=True):
    """Omega_hi as a boolean per fine triangle: soil (complement of wall and clay) + sand lens."""
    wall, clay, lens = masks(mesh)
    high = ~(wall | clay)
    if with_lens:
        high = high | lens
    return high
