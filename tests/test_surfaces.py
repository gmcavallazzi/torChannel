"""Assertion-based tests for what a scalar exchanges with surfaces (torchannel.surfaces)."""

import numpy as np
import pytest
import torch

torch.set_default_dtype(torch.float64)

from test_scalar import CUDA, _city, _fx, _fy
from torchannel.scalar import Scalar
from torchannel.solver import ChannelFlow, apply_bc_all
from torchannel.utils import generate_grid

NX, NY, NZ, LX, LY, LZ = 8, 6, 12, 4.0, 3.0, 1.2          # cells of 0.5 x 0.5 x 0.1


def _cube():
    """x and y from 1 to 2, z up to 0.5: 2 x 2 x 5 cells."""
    solid = torch.zeros(NX, NY, NZ, dtype=torch.bool)
    solid[2:4, 2:4, :5] = True
    return solid


CUBE = [1.0, 2.0, 1.0, 2.0, 0.0, 0.5]


def _scalar(surfaces, solid=None, n=(NX, NY, NZ), size=(LX, LY, LZ), stretching="uniform",
            nu=1e-2, labels=None, sun=None, **cfg):
    (nx, ny, nz), (lx, ly, lz) = n, size
    _, z_c, dz_f, dz_c = generate_grid(1.6, nz, lz, stretching_type=stretching)
    return Scalar(dict(cfg, surfaces=surfaces), nx, ny, nz, lx / nx, ly / ny, z_c, dz_c, dz_f, nu,
                  "cpu", solid=solid, labels=labels, sun=sun)


def _velocity(n=(NX, NY, NZ), seed=3):
    nx, ny, nz = n
    torch.manual_seed(seed)
    u = _fx(torch.randn(nx + 1, ny + 2, nz + 2))
    v = _fy(torch.randn(nx + 2, ny + 1, nz + 2))
    w = torch.randn(nx + 2, ny + 2, nz + 1)
    apply_bc_all(u, v, w, "dirichlet")
    return u, v, w


def _at_rest(s, steps, dt):
    u, v, w = (torch.zeros_like(f) for f in _velocity((s.nx, s.ny, s.nz)))
    for _ in range(steps):
        s.step(u, v, w, dt)


# ---- which faces

def test_the_faces_of_a_cube_have_its_areas():
    kinds = ["+x", "-x", "+y", "-y", "roof", "ground"]
    s = _scalar([{"name": k, "faces": k, "type": "flux", "flux": 1.0} for k in kinds], _cube())
    areas = dict(zip(s.surfaces.names, s.surfaces.areas))
    assert areas == pytest.approx({"+x": 0.5, "-x": 0.5, "+y": 0.5, "-y": 0.5, "roof": 1.0,
                                   "ground": LX * LY - 1.0}, rel=1e-13)


def test_a_box_a_label_and_the_default_select_the_same_building():
    """The box of the cube, its label and `buildings` on a single cube: the same faces."""
    labels = torch.zeros(NX, NY, dtype=torch.long)
    labels[2:4, 2:4] = 7
    chosen = [_scalar([dict(type="flux", flux=1.0, **how)], _cube(), labels=labels).surfaces
              for how in ({}, {"box": CUBE, "faces": "all"}, {"labels": [7]}, {"label": 7})]
    for other in chosen[1:]:
        assert torch.equal(other._rhs_cells, chosen[0]._rhs_cells)
        assert torch.equal(other._S, chosen[0]._S)
    assert chosen[0].areas == pytest.approx([3.0])


def test_a_building_across_the_periodic_side_is_selected_whole():
    solid = torch.zeros(NX, NY, NZ, dtype=torch.bool)
    solid[[7, 0], 2:4, :5] = True                               # x from 3.5 to 4.5
    s = _scalar([{"box": [3.5, 4.5, 1.0, 2.0, 0.0, 0.5], "type": "flux", "flux": 1.0}], solid)
    assert s.surfaces.areas == pytest.approx([3.0])


def test_the_later_entry_has_the_face():
    s = _scalar([{"name": "all", "type": "flux", "flux": 1.0},
                 {"name": "roof", "faces": "roof", "type": "flux", "flux": 5.0}], _cube())
    assert s.surfaces.areas == pytest.approx([2.0, 1.0])
    assert s.surfaces.fluxes(s.c).tolist() == pytest.approx([2.0, 5.0])


def test_what_cannot_be_meant_is_refused():
    flux = {"type": "flux", "flux": 1.0}
    for entry, message in (({"type": "heat"}, "value, flux or exchange"),
                           ({"type": "exchange", "value": 1.0}, "needs coefficient"),
                           (dict(flux, faces="top"), "unknown face"),
                           (dict(flux, faces="under"), "selects no face"),
                           (dict(flux, box=[0.0, 0.2, 0.0, 0.2, 0.0, 0.5]), "selects no face"),
                           (dict(flux, labels=[3]), "labels need"),
                           (dict(flux, rate=2.0), "unknown keys")):
        with pytest.raises(ValueError, match=message):
            _scalar([entry], _cube())


# ---- what crosses them

@pytest.mark.parametrize("scheme", ["central", "upwind", "limited"])
def test_a_flux_gives_the_fluid_what_it_says(scheme):
    """Heating on the roof, cooling on one side and on part of the ground: the total
    changes by the fluxes times the areas, to round-off, whatever the velocity."""
    s = _scalar([{"faces": "roof", "type": "flux", "flux": 2.0},
                 {"faces": "+x", "type": "flux", "flux": -1.0},
                 {"faces": "ground", "box": [2.0, 4.0, 0.0, 3.0, 0.0, 0.0], "type": "flux", "flux": 0.5}],
                _cube(), scheme=scheme)
    assert s.surfaces.fluxes(s.c).tolist() == pytest.approx([2.0, -0.5, 3.0], rel=1e-13)
    u, v, w = (0.3 * f for f in _velocity())
    for _ in range(10):
        s.step(u, v, w, 1e-3)
    assert s.total() == pytest.approx((2.0 - 0.5 + 3.0) * 10 * 1e-3, rel=1e-11)
    assert float(s.c[1:-1, 1:-1, 1:-1][_cube()].abs().max()) == 0.0


def test_the_fluxes_are_what_the_step_adds():
    """With values and coefficients the flux follows c: one Euler step adds it."""
    s = _scalar([{"faces": "walls", "type": "value", "value": 1.0},
                 {"faces": "roof", "type": "exchange", "coefficient": 0.3, "value": -2.0},
                 {"faces": "ground", "type": "value", "value": 0.5}], _cube(), scheme="upwind")
    torch.manual_seed(2)
    s.c[1:-1, 1:-1, 1:-1] = torch.rand(NX, NY, NZ) * ~_cube()
    s.apply_bc()
    before, rate = s.total(), float(s.surfaces.fluxes(s.c).sum())
    s.step(*(0.3 * f for f in _velocity()), 1e-3)
    assert s.total() - before == pytest.approx(rate * 1e-3, rel=1e-10)


def test_the_flux_of_each_face_adds_up_to_the_entry():
    """`faces` lists every face, owned or not, and `flux_density` times the area of
    each, summed over an entry, is `fluxes`."""
    from torchannel.surfaces import FACES, Surfaces
    entries = [{"name": "roof", "faces": "roof", "type": "exchange", "coefficient": 0.3, "value": 1.0},
               {"name": "sides", "faces": ["+x", "-y"], "type": "value", "value": 0.5},
               {"name": "ground", "faces": "ground", "box": [0, 1, 0, 3, 0, 0], "type": "flux", "flux": 0.2}]
    s = _scalar(entries, _cube(), stretching="symmetric")
    torch.manual_seed(1)
    s.c.copy_(torch.rand_like(s.c))
    s.apply_bc()
    f, q = s.surfaces.faces, s.surfaces.flux_density(s.c)
    kind = [FACES[n] for n in f["kind"].tolist()]
    count = lambda k: sum(name == k for name in kind)
    assert (count("roof"), count("+x"), count("-x"), count("under")) == (4, 10, 10, 0)
    assert count("ground") == NX * NY - 4
    assert (f["owner"] == -1).sum() == 10 + 10 + (NX * NY - 4 - 2 * NY)   # -x, +y, the rest of the ground
    assert (q[f["owner"] == -1] == 0).all()
    dx, dy, dz = LX / NX, LY / NY, generate_grid(1.6, NZ, LZ, stretching_type="symmetric")[2]
    area = torch.tensor([dy * float(dz[k]) if name in ("+x", "-x") else dx * float(dz[k]) if name in ("+y", "-y")
                         else dx * dy for name, k in zip(kind, f["k"].tolist())])
    total = torch.zeros(3).index_add_(0, f["owner"][f["owner"] >= 0], (q * area)[f["owner"] >= 0])
    assert torch.allclose(total, s.surfaces.fluxes(s.c).cpu(), rtol=1e-12)
    assert torch.allclose(q[f["owner"] == 2], torch.tensor(0.2))
    assert [e["type"] for e in s.surfaces.entries] == ["exchange", "value", "flux"]
    around = torch.nn.functional.pad(_cube().permute(2, 0, 1)[None].double(), (1, 1, 1, 1), mode="circular")
    bare = Surfaces([], 1.0, NX, NY, NZ, dx, dy, dz, "cpu", torch.float64,
                    solid_ghosted=around[0].permute(1, 2, 0) > 0)
    assert len(bare.faces["kind"]) == len(kind) and (bare.faces["owner"] == -1).all()


# ---- the sun

def _sun(elevation, azimuth, solid, periodic=False, n=(NX, NY, NZ), size=(LX, LY, LZ)):
    from torchannel.surfaces import sun_direction, sunlit
    towards = sun_direction({"elevation": elevation, "azimuth": azimuth})
    z_f = generate_grid(1.6, n[2], size[2], stretching_type="uniform")[0]
    return towards, sunlit(solid, size[0] / n[0], size[1] / n[1], z_f, towards, periodic)


def test_the_shadow_of_a_cube_is_as_long_as_the_sun_is_low():
    """The sun in the direction of +x at 45 degrees: the cube, 0.5 high, shades the
    ground for 0.5 behind it, which is one cell, and its own back. Higher up the
    shadow is shorter, and at the top of the cube there is none."""
    towards, lit = _sun(45.0, 0.0, _cube())
    assert torch.allclose(torch.tensor(towards), torch.tensor([0.5 ** 0.5, 0.0, 0.5 ** 0.5]))
    shade = ~lit & ~_cube()
    assert shade[:, :, 0].nonzero().tolist() == [[1, 2], [1, 3]]           # the cells at x in 0.5 .. 1
    assert not shade[:, :, 5:].any() and not shade[4:].any()
    low = _sun(14.0, 0.0, _cube())[1]                                       # 0.5 / tan(14 deg) = 2.0: both cells upstream
    assert (~low & ~_cube())[:, :, 0].nonzero().tolist() == [[0, 2], [0, 3], [1, 2], [1, 3]]
    assert _sun(90.0, 0.0, _cube())[1].eq(~_cube()).all()                   # overhead: no shadow


def test_a_shadow_leaves_through_the_side_unless_the_buildings_repeat():
    """The sun low in the direction of -x: the shadow of the cube runs to the end of
    the domain and stops there, or comes back in at the other end."""
    alone = ~_sun(8.0, 180.0, _cube())[1] & ~_cube()
    again = ~_sun(8.0, 180.0, _cube(), periodic=True)[1] & ~_cube()
    assert alone[4:, 2:4, 0].all() and not alone[:2, :, 0].any()
    assert again[4:, 2:4, 0].all() and again[:2, 2:4, 0].all()
    assert not again[:, :2].any() and not again[:, 4:].any()


def test_faces_in_the_sun_and_out_of_it_share_the_surfaces():
    """Every face is lit or not, so two entries that differ in `lit` have all the
    faces between them; the side that looks away from the sun is never lit, and the
    ground loses the cells in the shadow."""
    solid = _cube()
    sun = _sun(45.0, 0.0, solid)
    entry = lambda name, lit: {"name": name, "faces": "all", "lit": lit, "type": "flux", "flux": 1.0}
    s = _scalar([entry("sun", True), entry("shade", False)], solid, sun=sun)
    areas = dict(zip(s.surfaces.names, s.surfaces.areas))
    side, roof, ground = 2 * 0.5 * 0.5, 2 * 2 * 0.25, (NX * NY - 4) * 0.25
    assert areas["sun"] == pytest.approx(side + roof + ground - 2 * 0.25)   # the side towards the sun, less the shadow
    assert areas["sun"] + areas["shade"] == pytest.approx(4 * side + roof + ground)
    f = s.surfaces.faces
    from torchannel.surfaces import FACES
    kind = [FACES[n] for n in f["kind"].tolist()]
    lit = dict()
    for name, flag in zip(kind, f["lit"].tolist()):
        lit.setdefault(name, []).append(flag)
    assert all(lit["+x"]) and all(lit["roof"]) and not any(lit["-x"]) and not any(lit["+y"]) and not any(lit["-y"])
    with pytest.raises(ValueError, match="lit needs the sun"):
        _scalar([entry("sun", True)], solid)
    with pytest.raises(ValueError, match="true or false"):
        _scalar([dict(entry("sun", True), lit="yes")], solid, sun=sun)
    from torchannel.surfaces import sun_direction
    with pytest.raises(ValueError, match="above the horizon"):
        sun_direction({"elevation": -5.0, "azimuth": 0.0})


def test_conduction_from_a_roof_to_the_lid_is_linear():
    """A slab over the whole floor, its roof at 1, the lid at 0, on a stretched grid:
    the profile is the straight line from the roof itself, half a cell below the
    first centre, and the flux is alpha / distance."""
    n, size = (2, 2, 12), (4.0, 4.0, 1.2)
    z_f = generate_grid(1.6, 12, 1.2, stretching_type="bottom")[0]
    solid = torch.zeros(n, dtype=torch.bool)
    solid[:, :, :4] = True
    s = _scalar([{"faces": "roof", "type": "value", "value": 1.0}], solid, n, size, "bottom",
                top={"type": "dirichlet", "value": 0.0})
    gap = 1.2 - float(z_f[4])
    dt = s.diffusive_dt()
    _at_rest(s, int(4.0 * gap ** 2 / (s.alpha * dt)), dt)
    z_c = 0.5 * (z_f[1:] + z_f[:-1])
    exact = ((1.2 - z_c) / gap)[4:].view(1, 1, -1)
    assert (s.c[1:-1, 1:-1, 5:-1] - exact).abs().max() < 1e-12
    assert float(s.surfaces.fluxes(s.c)[0]) == pytest.approx(s.alpha / gap * 16.0, rel=1e-11)


def test_conduction_between_two_sides_is_linear():
    """A wall across the flow, one cell row of it either side of the periodic seam: its
    downstream side at 1 and its upstream side at 0, three units of fluid in between."""
    n, size = (8, 2, 3), (4.0, 4.0, 3.0)
    solid = torch.zeros(n, dtype=torch.bool)
    solid[[7, 0]] = True                                        # x from 3.5 to 4.5
    s = _scalar([{"faces": "+x", "type": "value", "value": 1.0},
                 {"faces": "-x", "type": "value", "value": 0.0}], solid, n, size)
    dt = s.diffusive_dt()
    _at_rest(s, int(4.0 * 9.0 / (s.alpha * dt)), dt)
    x = (torch.arange(1, 7) + 0.5) * 0.5
    assert (s.c[2:8, 1:-1, 1:-1] - (1.0 - (x - 0.5) / 3.0).view(-1, 1, 1)).abs().max() < 1e-12
    assert s.surfaces.fluxes(s.c).tolist() == pytest.approx([s.alpha / 3.0 * 12.0, -s.alpha / 3.0 * 12.0],
                                                           rel=1e-11)


def test_the_ground_as_a_surface_is_the_wall_condition():
    """Over the whole ground: a value is `bottom: dirichlet`, a flux `bottom: neumann`
    with the gradient -flux / alpha."""
    torch.manual_seed(4)
    field, alpha = torch.rand(NX, NY, NZ), 1e-2
    pairs = ((_scalar([{"faces": "ground", "type": "value", "value": 1.5}]),
              _scalar(None, bottom={"type": "dirichlet", "value": 1.5})),
             (_scalar([{"faces": "ground", "type": "flux", "flux": 0.2}]),
              _scalar(None, bottom={"type": "neumann", "value": -0.2 / alpha})))
    for surface, wall in pairs:
        for s in (surface, wall):
            s.c[1:-1, 1:-1, 1:-1] = field
            s.apply_bc()
            for _ in range(5):
                s.step(*_velocity(), 1e-3)
        assert (surface.c - wall.c)[1:-1, 1:-1, 1:-1].abs().max() < 1e-13


def test_a_value_is_an_exchange_with_the_conduction_of_half_a_cell():
    alpha, dx = 1e-2, LX / NX
    both = [_scalar([dict(faces="+x", **how)], _cube()) for how in (
        {"type": "value", "value": 0.7},
        {"type": "exchange", "coefficient": 2.0 * alpha / dx, "value": 0.7})]
    rhs = []
    for s in both:
        torch.manual_seed(6)
        s.c[1:-1, 1:-1, 1:-1] = torch.rand(NX, NY, NZ) * ~_cube()
        s.apply_bc()
        rhs.append(s.rhs(*_velocity()).clone())
    assert (rhs[0] - rhs[1]).abs().max() < 1e-13
    # the explicit step has the coefficient to resolve, the held value nothing new
    plain = _scalar(None, _cube()).diffusive_dt()
    assert both[0].diffusive_dt() == plain
    assert both[1].diffusive_dt() == pytest.approx(1.0 / (1.0 / plain + 2.0 * (2.0 * alpha / dx) / dx))


def test_an_exchange_takes_the_cell_to_its_value():
    """No diffusion: the cells on the roof relax to the value at the rate coefficient / d."""
    s = _scalar([{"faces": "roof", "type": "exchange", "coefficient": 0.5, "value": 2.0}], _cube(),
                nu=1e-14, scheme="upwind")
    _at_rest(s, 200, 1e-3)
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert torch.allclose(inner[2:4, 2:4, 5], torch.tensor(2.0 * (1.0 - (1.0 - 0.5 / 0.1 * 1e-3) ** 200)),
                          rtol=1e-12)
    assert float(inner[2:4, 2:4, 6].abs().max()) < 1e-10


# ---- a steady state: the mean held

@pytest.mark.parametrize("solid", [None, "cube"])
def test_the_mean_is_held_against_the_surfaces(solid):
    """What the surfaces give in a step goes out evenly: the total stays, to round-off,
    and the shift is that input over the volume of the fluid."""
    solid = None if solid is None else _cube()
    s = _scalar([{"faces": "ground", "type": "flux", "flux": 2.0}], solid, scheme="upwind",
                initial=0.3, hold_mean=True)
    volume = LX * LY * LZ - (0.0 if solid is None else 0.5)
    area = LX * LY - (0.0 if solid is None else 1.0)
    u, v, w = (0.3 * f for f in _velocity())
    for _ in range(10):
        s.step(u, v, w, 1e-3)
        assert float(s.shift) == pytest.approx(-2.0 * area * 1e-3 / volume, rel=1e-9)
    assert s.total() == pytest.approx(0.3 * volume, rel=1e-13)
    inner = s.c[1:-1, 1:-1, 1:-1]
    assert float(inner.max() - inner.min()) > 0.01              # warm at the ground, cool above
    if solid is not None:
        assert float(inner[solid].abs().max()) == 0.0


def test_the_mean_can_be_given():
    s = _scalar([{"faces": "roof", "type": "flux", "flux": 1.0}], _cube(), initial=0.3, hold_mean=1.5)
    _at_rest(s, 3, 1e-3)
    assert s.total() == pytest.approx(1.5 * (LX * LY * LZ - 0.5), rel=1e-13)


def test_the_time_step_resolves_the_buoyancy(tmp_path):
    """c = 4 z and buoyancy 4: N = 4, and the step is a quarter of 1 / N."""
    s = _scalar(None, buoyancy=4.0)
    assert _scalar(None).buoyancy_dt() == float("inf") and s.buoyancy_dt() == float("inf")
    z = 0.1 * (torch.arange(NZ + 2) - 0.5)
    s.c[:] = 4.0 * z
    assert s.buoyancy_dt() == pytest.approx(0.25 / 4.0, rel=1e-12)
    solid = _scalar(None, _cube(), buoyancy=4.0)                # the jump to the solid does not count
    solid.c[1:-1, 1:-1, 1:-1] = (4.0 * z[1:-1]) * ~_cube()
    assert solid.buoyancy_dt() == pytest.approx(0.25 / 4.0, rel=1e-12)
    flow = ChannelFlow(_city(tmp_path, sections={"time": {"dt": 2e-3, "dt_max": 1.0, "CFL_target": 0.3}},
                             buoyancy=1e4))            # below the diffusive limit, 0.016
    flow.scalar.c[1:-1, 1:-1, 1:-1] = flow.z_c[1:-1] * ~flow.obstacles.solid
    assert flow.compute_cfl_dt() == pytest.approx(0.25 / 100.0, rel=1e-12)


# ---- in the solver

def _heated(folder, sections=None, **scalar):
    """The cube of `_city` with a warm side, a cool roof and a warm patch of ground."""
    surfaces = [{"name": "side", "faces": "-x", "labels": [1], "type": "value", "value": 1.0},
                {"name": "roof", "faces": "roof", "type": "exchange", "coefficient": 0.05, "value": -1.0},
                {"name": "street", "faces": "ground", "box": [0.0, 0.25, 0.0, 1.0, 0.0, 0.0],
                 "type": "flux", "flux": 0.1}]
    return _city(folder, sections, surfaces=surfaces, **scalar)


def test_boxes_are_labelled_in_their_order(tmp_path):
    flow = ChannelFlow(_heated(tmp_path))
    labels = flow.obstacles.labels
    assert labels.unique().tolist() == [0, 1] and int((labels == 1).sum()) == 8 * 8
    assert flow.scalar.surfaces.areas == pytest.approx([0.25, 0.25, 0.25])


def test_heat_from_the_surfaces_stays_in_the_fluid(tmp_path):
    """In the flow around the cube the total follows the three fluxes; the central
    scheme with its own history, so only to the order of the time step."""
    flow = ChannelFlow(_heated(tmp_path, scheme="upwind"))
    s, total, given = flow.scalar, [], 0.0
    for _ in range(20):
        given += float(s.surfaces.fluxes(s.c).sum()) * 2e-3
        flow.step_imex(2e-3)
        total.append(s.total())
    assert float(s.c[1:-1, 1:-1, 1:-1][flow.obstacles.solid].abs().max()) == 0.0
    # the projection leaves a velocity on the solid nodes, which carries a little across
    assert total[-1] == pytest.approx(given, rel=1e-3)
    assert float(s.c.max()) > 0.0 > float(s.c.min())


def test_a_city_from_files_in_mixed_precision(tmp_path):
    """Heights and labels from files, LES and float32 fields, as the large runs are."""
    heights, labels = np.zeros((16, 16)), np.zeros((16, 16), dtype=np.int64)
    heights[2:6, 3:9], labels[2:6, 3:9] = 0.5, 101
    heights[9:13, 8:12], labels[9:13, 8:12] = 0.25, 205
    labels[:, 14:] = 9                                          # a strip of open ground
    np.save(tmp_path / "heights.npy", heights)
    np.save(tmp_path / "labels.npy", labels)
    surfaces = [{"name": "tower", "labels": [101], "type": "flux", "flux": 0.2},
                {"name": "hall", "faces": "roof", "labels": [205], "type": "exchange",
                 "coefficient": 0.1, "value": 1.0},
                {"name": "park", "faces": "ground", "labels": [9], "type": "value", "value": -0.5}]
    flow = ChannelFlow(_city(tmp_path, sections={
        "obstacles": {"type": "file", "file": str(tmp_path / "heights.npy"),
                      "labels": str(tmp_path / "labels.npy")},
        "les": {"enabled": True, "model": "wale"}, "compute": {"device": "cpu", "precision": "mixed"}},
        scheme="limited", buoyancy=0.5, surfaces=surfaces))
    d = 1.0 / 16
    assert flow.scalar.surfaces.areas == pytest.approx(
        [(4 * 6 + 2 * (4 + 6) * 8) * d * d, 16 * d * d, 32 * d * d])
    assert flow.scalar.surfaces._K.dtype == torch.float32
    flow._audit_dtypes()
    for _ in range(10):
        flow.step_imex(2e-3)
    c = flow.scalar.c
    assert c.dtype == torch.float32 and bool(torch.isfinite(c).all())
    assert float(c.max()) > 0.0 > float(c.min())


def test_labels_of_the_wrong_shape_are_refused(tmp_path):
    np.save(tmp_path / "labels.npy", np.zeros((16, 15), dtype=np.int64))
    with pytest.raises(ValueError, match="obstacles.labels"):
        ChannelFlow(_city(tmp_path, sections={"obstacles": {"labels": str(tmp_path / "labels.npy")}}))


@pytest.mark.gpu
@CUDA
@pytest.mark.parametrize("scheme", ["central", "limited"])
def test_the_solver_gives_the_same_heated_city_on_the_gpu(tmp_path, scheme):
    fields = {}
    for device in ("cpu", "cuda"):
        flow = ChannelFlow(_heated(tmp_path / device, sections={
            "compute": {"device": device}, "les": {"enabled": True, "model": "wale"}},
            scheme=scheme, buoyancy=0.5))
        for _ in range(12):
            flow.step_imex(flow.dt)
        fields[device] = (flow.scalar.c.cpu(), flow.w.cpu(), flow.scalar.surfaces.fluxes(flow.scalar.c).cpu())
    for on_cpu, on_gpu in zip(*fields.values()):
        assert (on_cpu - on_gpu).abs().max() < 1e-9


# ---- what a run leaves behind

def test_the_time_series_has_the_flux_of_each_entry(tmp_path):
    """Per unit area and into the fluid: the given flux as it is, the others by their
    sign; the mean of the fluid, held, and the rate that holds it."""
    flow = ChannelFlow(_heated(tmp_path, sections={
        "time": {"n_steps": 8}, "output": {"results_folder": str(tmp_path), "n_out": 2, "n_save": 8}},
        scheme="upwind", initial=0.2, hold_mean=True))
    assert flow.run_simulation()
    with np.load(tmp_path / "timeseries.npz") as series:
        assert len(series["step"]) == 4
        assert series["flux_street"] == pytest.approx(0.1, rel=1e-12)
        assert (series["flux_side"] > 0.0).all() and (series["flux_roof"] < 0.0).all()
        assert series["c_mean"] == pytest.approx(0.2, rel=1e-12)
        given = 0.25 * (series["flux_street"] + series["flux_side"] + series["flux_roof"])
        fluid = 1.0 - 0.125
        # the rate that holds the mean undoes what the surfaces gave over the last step
        assert series["c_hold"] == pytest.approx(-given / fluid, rel=0.02)


def test_movie_files_hold_the_scalars_up_to_a_height(tmp_path):
    """output.t_movie: a file with the scalars alone at the start and then every 0.02
    of time, cut above movie_zmax, with the time and the levels that go with it."""
    import glob, os
    flow = ChannelFlow(_heated(tmp_path, {"output": {"t_movie": 0.02, "movie_zmax": 0.5},
                                          "time": {"dt": 0.005, "n_steps": 9}}))
    flow.run_simulation()
    files = sorted(glob.glob(os.path.join(flow.results_folder, "movie_t*.npz")))
    assert [os.path.basename(f) for f in files] == ["movie_t00000.005.npz", "movie_t00000.020.npz", "movie_t00000.040.npz"]
    assert not glob.glob(os.path.join(flow.results_folder, "*.part.npz"))
    with np.load(files[-1]) as a, np.load(os.path.join(flow.results_folder, "fields_final.npz")) as whole:
        levels = int((whole["z_c"][1:-1] <= 0.5).sum()) + 1
        assert a["c"].shape == whole["c"].shape[:2] + (levels + 2,)
        assert np.array_equal(a["z_c"], whole["z_c"][:levels + 2]) and float(a["time"]) == pytest.approx(0.04)
        assert set(a.files) == {"time", "step", "Lx", "Ly", "z_c", "z_f", "c"}
        assert np.abs(a["c"]).max() > 0 and a["c"].shape[2] < whole["c"].shape[2]


def test_named_scalars_have_their_own_columns(tmp_path):
    from test_scalar import _two
    surfaces = [{"name": "roof", "faces": "roof", "type": "flux", "flux": 0.3}]
    flow = ChannelFlow(_two(tmp_path, {"surfaces": surfaces, "buoyancy": 0.5}, {"initial": 1.0},
                            {"time": {"n_steps": 4}, "output": {"results_folder": str(tmp_path), "n_out": 2}}))
    assert flow.run_simulation()
    with np.load(tmp_path / "timeseries.npz") as series:
        assert series["flux_first_roof"] == pytest.approx(0.3, rel=1e-12)
        assert series["second_mean"] == pytest.approx(1.0, rel=1e-6)
        assert "c_mean" not in series


def test_with_buildings_the_fluxes_are_kept_in_three_dimensions(tmp_path):
    """<w c> where it is formed, so that the mean flow's part can be taken out point by
    point; its plane mean is what the profile was."""
    flow = ChannelFlow(_heated(tmp_path, scheme="upwind"))
    for _ in range(5):
        flow.step_imex(2e-3)
    s = flow.scalar
    s.accumulate(flow.u, flow.v, flow.w)
    assert [tuple(s.sums[k].shape) for k in ("C", "uc", "vc", "wc")] == [
        (16, 16, 16), (16, 16, 16), (16, 16, 16), (16, 16, 17)]
    c, w = s.c[1:-1, 1:-1].double(), flow.w[1:-1, 1:-1].double()
    assert torch.allclose(s.sums["wc"][:, :, 1:-1], (0.5 * (c[:, :, 1:-2] + c[:, :, 2:-1]) * w[:, :, 1:-1])
                          * s._open[2][:, :, 1:-1], atol=1e-15)
    assert float(s.sums["wc"][:, :, 0].abs().max()) == 0.0      # nothing is carried through the ground
