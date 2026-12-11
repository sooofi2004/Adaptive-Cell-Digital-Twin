from pathlib import Path

import numpy as np
import pytest
from scipy import io

from digital_twin.data import mdck

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "mdck"
needs_data = pytest.mark.skipif(not (DATA / "U_total_1.mat").exists(),
                                reason="run scripts/download_datasets.py first")


@needs_data
@pytest.mark.parametrize("k", mdck.EXPERIMENTS)
def test_each_index_loads_its_own_file(k):
    # Regression test for the original get_dataset(), which ignored its argument.
    exp = mdck.load_experiment(k, DATA)
    raw = io.loadmat(DATA / f"U_total_{k}.mat")[f"U_{k}"][:, 0]
    assert exp.index == k
    np.testing.assert_array_equal(exp.density.ravel(), raw)
    assert exp.geometry == mdck.EXPECTED_GEOMETRY[k]


@needs_data
def test_experiments_are_distinct():
    a = mdck.load_experiment(1, DATA).density
    b = mdck.load_experiment(2, DATA).density
    assert not np.array_equal(a, b)


@needs_data
def test_layout_x_fastest():
    exp = mdck.load_experiment(3, DATA)
    raw = io.loadmat(DATA / "U_total_3.mat")["U_3"][:, 0]
    # flat index i*N + iy*nx + ix  ->  density[i, iy, ix]
    i, iy, ix = 40, 70, 23
    assert exp.density[i, iy, ix] == raw[i * mdck.NX * mdck.NY + iy * mdck.NX + ix]


def test_geometry_classifier_on_synthetic_shapes():
    yy, xx = np.mgrid[:150, :150]
    disc = ((xx - 75) ** 2 + (yy - 75) ** 2 < 40**2).astype(float)
    tri = ((yy > 40) & (yy < 40 + 1.732 * (xx - 35)) & (yy < 40 + 1.732 * (115 - xx))).astype(float)
    assert mdck.classify_geometry(disc) == "circular"
    assert mdck.classify_geometry(tri) == "triangular"


def test_downsample_preserves_mean():
    d = np.random.default_rng(0).random((3, 150, 150))
    exp = mdck.MDCKExperiment(1, "circular", d, np.linspace(0, 1, 150), np.linspace(0, 1, 150),
                              np.arange(3.0))
    small = exp.downsample(3)
    assert small.density.shape == (3, 50, 50)
    np.testing.assert_allclose(small.density.mean(), d.mean())


def _synthetic(n_t=2):
    g = mdck.cell_centres_um()
    rng = np.random.default_rng(0)
    return mdck.MDCKExperiment(1, "circular", rng.random((n_t, mdck.NY, mdck.NX)), g, g.copy(),
                               np.arange(n_t) * mdck.FRAME_MIN / 60.0)


def test_grid_is_cell_centred_at_box_stride():
    g = mdck.cell_centres_um()
    assert g.shape == (mdck.NX,)
    np.testing.assert_allclose(np.diff(g), 29.2, rtol=0, atol=1e-9)  # 58.4 µm boxes, 50 % overlap
    assert g[0] == pytest.approx(14.6) and g[-1] == pytest.approx(4365.4)
    assert mdck.NX * (g[1] - g[0]) == pytest.approx(mdck.DOMAIN_UM)  # cells tile the field


def test_downsampled_grid_keeps_extent():
    e = _synthetic().downsample(3)
    np.testing.assert_allclose(np.diff(e.x_um), 87.6, atol=1e-9)
    assert e.dx_um == pytest.approx(87.6)
    assert e.x_um[0] == pytest.approx(43.8) and e.x_um[-1] == pytest.approx(4380 - 43.8)
    assert e.x_um.size * e.dx_um == pytest.approx(mdck.DOMAIN_UM)


def test_solver_spacing_matches_data_coordinates():
    # The simulator receives exp.dx_um; a quadratic field must give Δ(x² + y²) = 4 in the
    # interior when evaluated with the data's own coordinates.
    from digital_twin.physics.fisher_kpp import laplacian

    e = _synthetic().downsample(3)
    yy, xx = np.meshgrid(e.y_um, e.x_um, indexing="ij")
    lap = np.asarray(laplacian(xx**2 + yy**2, e.dx_um))
    np.testing.assert_allclose(lap[1:-1, 1:-1], 4.0, rtol=1e-3)  # float32 by default


def test_front_distance_in_micrometres():
    from digital_twin.metrics import front_distance

    e = _synthetic().downsample(3)
    yy, xx = np.meshgrid(e.y_um, e.x_um, indexing="ij")
    r = np.hypot(xx - 2190.0, yy - 2190.0)
    shift = 4 * e.dx_um
    d = front_distance((r < 1000.0).astype(float), (r < 1000.0 + shift).astype(float), 0.5,
                       e.dx_um)
    assert d == pytest.approx(shift, rel=0.15)
