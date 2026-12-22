"""Wall-normal grids: the double-stretched canopy grid with set end spacings."""
import pytest
import torch

from torchannel.utils import generate_double_stretched_grid, max_neighbour_ratio

torch.set_default_dtype(torch.float64)     # as main.py


@pytest.mark.parametrize("dz_bed, dz_tip", [(1.667e-3, 4.412e-4), (4.4e-4, 1.6e-3), (1e-3, 1e-3)])
def test_two_sided_canopy_hits_both_end_spacings(dz_bed, dz_tip):
    z_f, z_c, dz_f, dz_c = generate_double_stretched_grid(
        80, 150, 0.25, 1.0, 2.0, 'auto', dz_bed=dz_bed, dz_tip=dz_tip)
    assert len(dz_f) == 230 and len(z_c) == 232
    assert z_f[0].item() == 0.0
    assert z_f[80].item() == pytest.approx(0.25, abs=1e-14)
    assert z_f[-1].item() == pytest.approx(1.0, abs=1e-14)
    assert torch.all(dz_f > 0)
    assert dz_f[0].item() == pytest.approx(dz_bed, rel=1e-8)
    assert dz_f[79].item() == pytest.approx(dz_tip, rel=1e-8)
    assert dz_f[80].item() == pytest.approx(dz_tip, rel=1e-6)     # C1 into the outer tanh


def test_paper_design_stays_under_the_neighbour_ratio():
    """dz+ = 0.45 at the bed (u_tau 0.045) and the tips (0.170), nu = 1/6000."""
    nu = 1 / 6000
    _, _, dz_f, _ = generate_double_stretched_grid(
        80, 150, 0.25, 1.0, 2.0, 'auto', dz_bed=0.45 * nu / 0.045, dz_tip=0.45 * nu / 0.170)
    assert max_neighbour_ratio(dz_f) < 1.08


def test_end_spacings_too_coarse_for_the_cell_count():
    with pytest.raises(ValueError):
        generate_double_stretched_grid(200, 150, 0.25, 1.0, 2.0, 'auto', dz_bed=5e-3, dz_tip=5e-3)


def test_end_spacings_come_in_pairs():
    with pytest.raises(ValueError):
        generate_double_stretched_grid(80, 150, 0.25, 1.0, 2.0, 'auto', dz_bed=1e-3)
