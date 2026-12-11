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
