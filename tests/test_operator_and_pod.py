import jax
import jax.numpy as jnp
import numpy as np

from digital_twin.models import deeponet as don
from digital_twin.pod import fit_pod

jax.config.update("jax_enable_x64", True)


def _model(q=5):
    cfg = don.OperatorConfig(n_coeffs=q, width=32, depth=2, latent=16)
    return cfg, don.init_operator(jax.random.PRNGKey(0), cfg)


def test_predict_shapes_and_branch_dependence():
    cfg, params = _model()
    coeffs = jnp.ones((4, cfg.n_coeffs)) * jnp.arange(4)[:, None]
    theta = jnp.zeros((4, 3))
    xyt = jax.random.uniform(jax.random.PRNGKey(1), (7, 3))
    out = don.predict(params, coeffs, theta, xyt)
    assert out.shape == (4, 7)
    # different input functions give different outputs (no pointwise shortcut)
    assert float(jnp.abs(out[0] - out[3]).max()) > 1e-6
    out_theta = don.predict(params, coeffs, theta + 1.0, xyt)
    assert float(jnp.abs(out - out_theta).max()) > 1e-6


def test_autodiff_derivatives_match_finite_differences():
    cfg, params = _model()
    coeffs = jax.random.normal(jax.random.PRNGKey(2), (2, cfg.n_coeffs))
    theta = jax.random.normal(jax.random.PRNGKey(3), (2, 3))
    p = jnp.array([[0.3, 0.6, 0.4]])
    u, ut, lap = don.pde_fields(params, coeffs, theta, p)
    h = 1e-4
    f = lambda q: don.predict(params, coeffs, theta, q)[:, 0]  # noqa: E731
    e = jnp.eye(3) * h
    ut_fd = (f(p + e[2]) - f(p - e[2])) / (2 * h)
    lap_fd = sum((f(p + e[i]) - 2 * f(p) + f(p - e[i])) / h**2 for i in (0, 1))
    np.testing.assert_allclose(np.asarray(u[:, 0]), np.asarray(f(p)), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ut[:, 0]), np.asarray(ut_fd), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(np.asarray(lap[:, 0]), np.asarray(lap_fd), rtol=1e-4, atol=1e-6)


def test_pod_roundtrip_and_rank_selection():
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(3, 8, 8))
    snaps = np.einsum("nk,kij->nij", rng.normal(size=(40, 3)), basis) + 5.0
    pod = fit_pod(snaps, energy=0.999999)
    assert pod.rank == 3
    np.testing.assert_allclose(pod.reconstruct(pod.project(snaps)), snaps, atol=1e-10)
    assert np.allclose(pod.modes.T @ pod.modes, np.eye(3))


def test_residual_operator_is_exact_at_horizon_zero_and_logs_diagnostics():
    from digital_twin.data import mdck
    from digital_twin.models import deeponet as don
    from digital_twin.models import training as tr
    from digital_twin.pod import fit_pod
    from digital_twin.twin import operator_propagator

    g = mdck.cell_centres_um(8, 8 * 87.6)
    rng = np.random.default_rng(0)
    exps = {k: mdck.MDCKExperiment(k, "circular", 1000 + 40 * np.arange(12)[:, None, None]
                                   + rng.normal(0, 5, (12, 8, 8)), g, g.copy(),
                                   np.arange(12) / 3.0) for k in (1, 2, 3)}
    train = {1: exps[1], 2: exps[2]}
    fits = {1: np.log([1000.0, 0.3, 2500.0]), 2: np.log([1200.0, 0.25, 2400.0])}
    pod = fit_pod(np.concatenate([e.density for e in train.values()]) / 1600.0, rank=4)
    b = tr.train_operator(train, fits, pod, don.OperatorConfig(4, width=8, depth=1, latent=4),
                          tr.TrainConfig(horizon_frames=3, steps=4, batch_inputs=2,
                                         batch_points=8, residual=True, diag_every=2),
                          val={3: exps[3]})
    phi = np.log([1100.0, 0.3, 2450.0])
    np.testing.assert_allclose(b.forecast(exps[3].density[2], phi, [0])[0],
                               exps[3].density[2], rtol=1e-6)
    assert operator_propagator(b)(exps[3].density[2][None], phi[None], 5).shape == (1, 5, 8, 8)
    assert len(b.history["grad_norms"]) == len(b.history["grad_step"]) > 0
    assert b.history["best_val_step"] in b.history["val_step"]
