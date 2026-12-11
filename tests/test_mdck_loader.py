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
