"""Assertion-based tests for the leaves of trees (torchannel.vegetation): a prototype."""

import math

import numpy as np
import pytest
import torch

torch.set_default_dtype(torch.float64)

from test_scalar import _city
from torchannel.scalar import Scalar
from torchannel.solver import ChannelFlow
from torchannel.utils import generate_grid
from torchannel.vegetation import Vegetation

NX, NY, NZ, LX, LY, LZ = 8, 6, 10, 4.0, 3.0, 1.0           # cells of 0.5 x 0.5 x 0.1
CROWN = [1.0, 2.0, 1.0, 2.0, 0.3, 0.6, 2.0]                 # 2 x 2 x 3 cells, leaf area density 2


def _leaves(**cfg):
    z_f, z_c, dz_f, dz_c = generate_grid(1.6, NZ, LZ, stretching_type="uniform")
    veg = Vegetation(dict({"boxes": [CROWN]}, **cfg), NX, NY, NZ, LX, LY, z_c, dz_f, "cpu")
    veg.attach(NX, NY, NZ)
    return veg, (z_c, dz_c, dz_f)


def test_the_crown_is_where_the_box_is():
    veg, _ = _leaves()
    assert len(veg.cells) == veg.n_cells == 2 * 2 * 3
    assert veg.leaf_area == pytest.approx(2.0 * 1.0 * 1.0 * 0.3)
    assert veg.opaque.sum() == 12 and _leaves(shade=False)[0].opaque is None
    with pytest.raises(ValueError, match="no cell has leaves"):
        _leaves(boxes=[[1.0, 2.0, 1.0, 2.0, 5.0, 6.0, 2.0]])


def test_the_drag_slows_a_uniform_wind_as_it_says():
    """u = 1 everywhere: a node inside the crown goes to 1 / (1 + dt drag a), one on
    its side, between a cell with leaves and one without, has half the leaves; what
    is taken from the momentum is the sum of it."""
    veg, _ = _leaves(drag=0.5)
    u = torch.ones(NX + 2, NY + 2, NZ + 2)
    v, w = torch.zeros(NX + 2, NY + 2, NZ + 2), torch.zeros(NX + 2, NY + 2, NZ + 1)
    dt = 0.1
    veg.drag_(u, v, w, dt)
    inside, side = 1.0 / (1.0 + dt * 0.5 * 2.0), 1.0 / (1.0 + dt * 0.5 * 1.0)
    assert torch.allclose(u[3, 3:5, 4:7], torch.tensor(inside))            # the face between the two cells of the crown
    assert torch.allclose(u[2, 3:5, 4:7], torch.tensor(side)) and torch.allclose(u[4, 3:5, 4:7], torch.tensor(side))
    assert int((u != 1.0).sum()) == 3 * 2 * 3 and not v.any() and not w.any()
    taken = (2 * (1 - side) + (1 - inside)) * 2 * 3 * 0.5 * 0.5 * 0.1 / dt
    assert veg.diagnostics()["veg_drag"] == pytest.approx(taken / (LX * LY))       # per unit plan area, like the form drag


def test_the_speed_at_a_node_counts_the_other_components():
    veg, _ = _leaves(drag=0.5)
    u = torch.zeros(NX + 2, NY + 2, NZ + 2)
    v, w = 3.0 * torch.ones(NX + 2, NY + 2, NZ + 2), 4.0 * torch.ones(NX + 2, NY + 2, NZ + 1)
    veg.drag_(u, v, w, 0.1)
    assert not u.any()                                                      # nothing to slow along x
    assert float(v[3, 3, 5]) == pytest.approx(3.0 / (1.0 + 0.1 * 0.5 * 2.0 * 5.0))      # |u| = 5 there
    assert float(w[3, 3, 5]) == pytest.approx(4.0 / (1.0 + 0.1 * 0.5 * 2.0 * 5.0))


def _scalar(veg, grid, **cfg):
    z_c, dz_c, dz_f = grid
    return Scalar(cfg, NX, NY, NZ, LX / NX, LY / NY, z_c, dz_c, dz_f, 1e-9, "cpu", leaves=veg)


def test_the_leaves_take_up_a_scalar_and_exchange_another():
    veg, grid = _leaves()
    still = [torch.zeros(NX + 2, NY + 2, NZ + 2), torch.zeros(NX + 2, NY + 2, NZ + 2), torch.zeros(NX + 2, NY + 2, NZ + 1)]
    dt = 0.05
    taken = _scalar(veg, grid, initial=1.0, vegetation={"deposition": 3.0})
    taken.step(*still, dt)
    inner = taken.c[1:-1, 1:-1, 1:-1]
    assert torch.allclose(inner[2:4, 2:4, 3:6], torch.tensor(math.exp(-dt * 3.0 * 2.0)))
    assert int((inner != 1.0).sum()) == 12
    gone = (1.0 - math.exp(-dt * 6.0)) * 12 * 0.5 * 0.5 * 0.1
    assert taken.diagnostics()["c_leaves"] == pytest.approx(gone / dt)
    warm = _scalar(veg, grid, initial=1.0, vegetation={"exchange": 3.0, "value": 0.2})
    for _ in range(400):
        warm.step(*still, dt)
    assert torch.allclose(warm.c[1:-1, 1:-1, 1:-1][2:4, 2:4, 3:6], torch.tensor(0.2), atol=1e-6)     # to what the leaves are at
    with pytest.raises(ValueError, match="vegetation: {enabled: true}"):
        Scalar({"vegetation": {"deposition": 1.0}}, NX, NY, NZ, 0.5, 0.5, grid[0], grid[1], grid[2], 1e-9, "cpu")
    with pytest.raises(ValueError, match="positive deposition or exchange"):
        _scalar(veg, grid, vegetation={"value": 1.0})


TREES = {"enabled": True, "drag": 0.3, "boxes": [[0.0, 0.2, 0.0, 1.0, 0.25, 0.6, 4.0]]}      # a row across the wind


def test_a_clump_of_trees_in_the_city(tmp_path):
    """The solver with leaves and a building: the flow rate is held, the velocity is as
    solenoidal and as still in the solid as without them, the leaves take momentum and
    scalar, and the air in the crowns is slower than without them."""
    clump = {"enabled": True, "drag": 1.0, "boxes": [[0.0, 0.2, 0.5, 1.0, 0.25, 0.6, 4.0]]}
    def run(trees):
        sections = {"vegetation": trees} if trees else {}
        flow = ChannelFlow(_city(tmp_path / ("with" if trees else "without"), sections, initial=1.0,
                                 **({"vegetation": {"deposition": 0.5}} if trees else {})))
        for _ in range(40):
            flow.step_imex(2e-3)
        return flow
    flow, bare = run(clump), run(None)
    assert float(flow._bulk_velocity()) == pytest.approx(0.5, rel=1e-12)
    assert float(flow._divergence().abs().max()) < 1e-11
    assert float(flow.obstacles.leak(flow.u, flow.v, flow.w)) < 1.5 * float(bare.obstacles.leak(bare.u, bare.v, bare.w))
    assert flow.vegetation.diagnostics()["veg_drag"] > 0.0 and flow.scalar.diagnostics()["c_leaves"] > 0.0
    crown = (slice(1, 4), slice(9, 17), slice(5, 11))
    assert float(flow.u[crown].mean()) < 0.97 * float(bare.u[crown].mean())
    assert float(flow.scalar.c[crown].mean()) < 0.99 and float(bare.scalar.c[crown].mean()) == pytest.approx(1.0)


def test_a_crown_casts_a_shadow_on_the_ground(tmp_path):
    """The sun overhead: the ground under the trees is out of the sun, the rest in it."""
    surfaces = [{"name": "sun", "faces": "ground", "lit": True, "type": "flux", "flux": 1.0},
                {"name": "shade", "faces": "ground", "lit": False, "type": "flux", "flux": 0.0}]
    def areas(shade):
        cfg = _city(tmp_path / str(shade), {"vegetation": dict(TREES, shade=shade), "obstacles": {"sun": {"elevation": 90.0, "azimuth": 0.0}}},
                    surfaces=surfaces)
        s = ChannelFlow(cfg).scalar.surfaces
        return dict(zip(s.names, s.areas))
    ground = 1.0 - 0.25                                     # less the cube of `_city`
    with_shade = areas(True)
    assert with_shade["shade"] == pytest.approx(3 / 16 * 1.0) and with_shade["sun"] == pytest.approx(ground - 3 / 16)
    with pytest.raises(ValueError, match="selects no face"):
        areas(False)                                        # no shadow at all: the entry `shade` is empty


def test_vegetation_is_refused_where_it_is_not_made_for(tmp_path):
    with pytest.raises(ValueError, match="AB2"):
        ChannelFlow(_city(tmp_path, {"vegetation": TREES, "time": {"scheme": "RK3"}}))
