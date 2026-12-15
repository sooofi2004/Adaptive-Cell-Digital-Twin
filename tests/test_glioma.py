import jax.numpy as jnp
import numpy as np

from digital_twin.physics import glioma


def test_divergence_conserves_mass_with_zero_flux_boundary():
    rng = np.random.default_rng(0)
    d = np.zeros((12, 12, 12), np.float32)
    d[2:10, 2:10, 2:10] = rng.uniform(0.1, 1.0, (8, 8, 8))
    c = jnp.asarray(np.where(d > 0, rng.random((12, 12, 12)), 0.0).astype(np.float32))
    div = np.asarray(glioma._div_flux(c, jnp.asarray(d), 2.0))
    assert abs(div.sum()) < 1e-4 * np.abs(div).sum()


def test_growth_reaches_target_core_volume_and_spreads_faster_in_white_matter():
    shape = (20, 20, 20)
    brain = np.ones(shape, bool)
    wm = np.zeros(shape, np.float32)
    wm[:, :, 10:] = 1.0  # white matter on one side
    d_rel = glioma.diffusivity(wm, 1.0 - wm, brain)
    c0 = np.zeros(shape, np.float32)
    c0[10, 10, 9:11] = 1.0
    c, t = glioma.make_grower(d_rel, 2.0, 3.0)(jnp.asarray(c0), 200)
    c = np.asarray(c)
    assert int((c >= 0.7).sum()) >= 200 and float(t) < 200
    assert (c[:, :, 10:] >= 0.25).sum() > (c[:, :, :10] >= 0.25).sum()


def test_iso_volume_plan_has_exact_volume_inside_brain():
    c = np.random.default_rng(1).random((10, 10, 10))
    brain = np.zeros_like(c, bool)
    brain[2:8, 2:8, 2:8] = True
    plan = glioma.iso_volume_plan(c, 50, brain)
    assert plan.sum() == 50 and not (plan & ~brain).any()



def test_zero_diffusivity_face_blocks_flux_across_brain_boundary():
    d = np.zeros((7, 7, 7), np.float32)
    d[2:5, 2:5, 2:5] = 1.0
    concentration = np.zeros_like(d)
    concentration[2:5, 2:5, 2:5] = 1.0
    div = np.asarray(glioma._div_flux(jnp.asarray(concentration), jnp.asarray(d), 1.0))
    np.testing.assert_allclose(div, 0.0, atol=1e-7)


def test_glioma_rejects_impossible_growth_and_plan_volumes():
    import pytest

    d = np.ones((5, 5, 5), np.float32)
    grow = glioma.make_grower(d, dx=1.0, lam=1.0)
    with pytest.raises(ValueError):
        grow(np.zeros_like(d), 0)
    with pytest.raises(ValueError):
        grow(np.zeros_like(d), d.size + 1)
    with pytest.raises(ValueError):
        glioma.iso_volume_plan(d, 0, np.ones_like(d, dtype=bool))
    with pytest.raises(ValueError):
        glioma.iso_volume_plan(d, d.size + 1, np.ones_like(d, dtype=bool))


def test_tissue_diffusivity_validates_geometry_and_values():
    import pytest

    wm = np.ones((4, 4, 4), dtype=float)
    gm = np.zeros_like(wm)
    brain = np.ones_like(wm, dtype=bool)
    d = glioma.diffusivity(wm, gm, brain)
    assert np.allclose(d, 1.0)
    with pytest.raises(ValueError):
        glioma.diffusivity(wm, gm[:, :, :-1], brain)
    with pytest.raises(ValueError):
        glioma.diffusivity(-wm, gm, brain)
