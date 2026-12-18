import jax
import jax.numpy as jnp
import numpy as np
import pytest

from digital_twin.estimation import fit_log_parameters
from digital_twin.physics import fisher_kpp as fk

jax.config.update("jax_enable_x64", True)

PHI = jnp.log(jnp.array([1300.0, 0.28, 2500.0]))


def az_wave(x, t, d, r, k):
    """Ablowitz–Zeppetella exact travelling wave of u_t = D u_xx + r u (1 − u/K)."""
    z = jnp.sqrt(r / (6.0 * d)) * x - 5.0 * r / 6.0 * t
    return k / (1.0 + jnp.exp(z)) ** 2


def test_residual_zero_on_exact_solution():
    d, r, k = (float(v) for v in fk.to_physical(PHI))
    u = lambda x, t: az_wave(x, t, d, r, k)  # noqa: E731
    xs = jnp.linspace(-2000.0, 2000.0, 41)
    for t in (0.0, 3.0, 10.0):
        tt = jnp.full_like(xs, t)
        uu = jax.vmap(u)(xs, tt)
        ut = jax.vmap(jax.grad(u, 1))(xs, tt)
        uxx = jax.vmap(jax.grad(jax.grad(u, 0), 0))(xs, tt)
        res = fk.residual(uu, ut, uxx, PHI)
        assert float(jnp.max(jnp.abs(res))) < 1e-9 * k


def test_residual_signs_and_log_parameters():
    # u = 1, u_t = 0, Δu = 0 -> R = −r (1 − 1/K) with physical (exponentiated) r and K.
    d, r, k = 50.0, 0.4, 10.0
    phi = jnp.log(jnp.array([d, r, k]))
    assert np.isclose(float(fk.residual(1.0, 0.0, 0.0, phi)), -r * (1 - 1 / k))
    # pure diffusion term enters with a minus sign
    assert np.isclose(float(fk.residual(0.0, 0.0, 2.0, phi)), -d * 2.0)
    assert all(float(v) > 0 for v in fk.to_physical(jnp.array([-20.0, -20.0, -20.0])))


def test_nondimensional_residual_matches_dimensional():
    scales = fk.Scales(length=4380.0, time=4.0, density=5000.0)
    d, r, k = (float(v) for v in fk.to_physical(PHI))
    u = lambda x, t: az_wave(x, t, d, r, k)  # noqa: E731
    un = lambda xn, tn: u(xn * scales.length, tn * scales.time) / scales.density  # noqa: E731
    x, t = 300.0, 2.0
    xn, tn = x / scales.length, t / scales.time
    perturb = 0.1  # a non-solution, so the residual is not trivially zero
    r_dim = fk.residual(u(x, t), jax.grad(u, 1)(x, t) + perturb,
                        jax.grad(jax.grad(u, 0), 0)(x, t), PHI)
    r_nd = scales.residual_nd(un(xn, tn), jax.grad(un, 1)(xn, tn) + perturb * scales.time
                              / scales.density, jax.grad(jax.grad(un, 0), 0)(xn, tn), PHI)
    np.testing.assert_allclose(float(r_dim), float(r_nd) * scales.density / scales.time,
                               rtol=1e-10)


def test_laplacian_exact_for_quadratic():
    dx = 0.5
    y, x = np.mgrid[:20, :20] * dx
    u = jnp.asarray(x**2 + 3 * y**2)
    lap = fk.laplacian(u, dx)
    np.testing.assert_allclose(np.asarray(lap)[2:-2, 2:-2], 8.0, rtol=1e-12)


def test_diffusion_conserves_mass_and_logistic_matches_ode():
    dx, dt = 80.0, 1.0 / 3.0
    n_sub = fk.stable_substeps(dt, dx, d_max=5000.0, r_max=1.0)
    sim = fk.make_simulator(dx, dt, n_sub, pad=0)
    rng = np.random.default_rng(1)
    u0 = jnp.asarray(rng.random((30, 30)) * 1000)
    no_growth = jnp.log(jnp.array([2000.0, 1e-12, 1e9]))
    frames = sim(u0, no_growth, 6)
    np.testing.assert_allclose(float(frames[-1].sum()), float(u0.sum()), rtol=1e-6)
    # spatially uniform field: logistic ODE solution
    d, r, k = 1000.0, 0.3, 2500.0
    phi = jnp.log(jnp.array([d, r, k]))
    c0 = 400.0
    out = sim(jnp.full((10, 10), c0), phi, 30)
    t = 30 * dt
    exact = k / (1 + (k / c0 - 1) * np.exp(-r * t))
    np.testing.assert_allclose(float(out[-1].mean()), exact, rtol=2e-3)


def test_simulator_converges_with_resolution():
    # Front position of a radial colony should agree between dx and dx/2 grids.
    d, r, k = 1500.0, 0.25, 2500.0
    phi = jnp.log(jnp.array([d, r, k]))
    radii = []
    for n, dx in ((40, 100.0), (80, 50.0)):
        yy, xx = (np.mgrid[:n, :n] + 0.5) * dx
        u0 = jnp.asarray(np.where(np.hypot(xx - 2000, yy - 2000) < 800, 2000.0, 0.0))
        sim = fk.make_simulator(dx, 1.0, fk.stable_substeps(1.0, dx, 2000.0, 1.0), pad=10)
        u = np.asarray(sim(u0, phi, 10)[-1])
        radii.append(np.sqrt((u > k / 2).sum() * dx**2 / np.pi))
    assert abs(radii[0] - radii[1]) < 0.05 * radii[1]


def test_stable_substeps_handles_zero_physics_and_rejects_invalid_bounds():
    assert fk.stable_substeps(1.0, 10.0, 0.0, 0.0) == 1
    assert fk.stable_substeps(1.0, 10.0, 0.0, 0.5) >= 1
    assert fk.stable_substeps(1.0, 10.0, 5.0, 0.0) >= 1
    for args in ((0.0, 10.0, 1.0, 1.0), (1.0, 0.0, 1.0, 1.0),
                 (1.0, 10.0, -1.0, 1.0), (1.0, 10.0, 1.0, -1.0)):
        with pytest.raises(ValueError):
            fk.stable_substeps(*args)


def test_solver_rejects_invalid_discretisation_and_scales():
    with pytest.raises(ValueError):
        fk.make_simulator(1.0, 1.0, 0, 0)
    with pytest.raises(ValueError):
        fk.make_simulator(1.0, 1.0, 2, -1)
    with pytest.raises(ValueError):
        fk.make_simulator(0.0, 1.0, 2, 0)
    with pytest.raises(ValueError):
        fk.Scales(length=0.0, time=1.0, density=1.0)


@pytest.mark.parametrize("true", [(1200.0, 0.25, 2600.0), (2500.0, 0.15, 3000.0)])
def test_parameter_recovery_from_synthetic_data(true):
    dx, dt = 88.0, 1.0 / 3.0
    sim = fk.make_simulator(dx, dt, fk.stable_substeps(dt, dx, 2e4, 2.0), pad=12)
    yy, xx = np.mgrid[:50, :50] * dx
    u0 = jnp.asarray(np.where(np.hypot(xx - 2200, yy - 2200) < 900, 2000.0, 0.0))
    phi_true = np.log(true)
    idx = np.arange(1, 31)
    data = np.asarray(sim(u0, jnp.asarray(phi_true), 30))
    data = data + np.random.default_rng(0).normal(0, 20.0, data.shape)
    fit = fit_log_parameters(sim, u0, data, idx, np.log([1000.0, 0.1, 4000.0]))
    np.testing.assert_allclose(np.exp(fit.phi), true, rtol=0.03)


def test_profile_parameter_matches_analytic_profile():
    # Linear model y = a·t + b·t² with independent noise-free data: fixing a and refitting
    # b gives an exactly quadratic profile with its minimum at the true a.
    import jax.numpy as jnp

    from digital_twin.estimation import profile_parameter

    t = jnp.arange(1.0, 9.0)

    def sim(u0, phi, n):
        return (phi[0] * t[:n] + phi[1] * t[:n] ** 2)[:, None, None] + 0 * u0

    obs = np.asarray(sim(jnp.zeros((1, 1)), jnp.array([1.5, -0.2]), 8))
    grid = np.linspace(0.5, 2.5, 9)
    cost = profile_parameter(sim, jnp.zeros((1, 1)), obs, np.arange(1, 9),
                             np.array([1.5, -0.2]), 0, grid)
    assert np.argmin(cost) == 4 and cost[4] < 1e-12
    c2 = np.polyfit(grid, cost, 2)
    np.testing.assert_allclose(np.polyval(c2, grid), cost, atol=1e-8 * cost.max())



def test_identifiability_reports_rank_deficiency_without_nan_correlations():
    from digital_twin.estimation import Fit, identifiability

    jac = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [3.0, 3.0, 0.0]])
    result = identifiability(Fit(np.zeros(3), 0.5, 0.5, jac))
    assert np.isinf(result["condition_number"])
    assert result["fim_rank"] == 1
    assert np.all(np.isinf(result["se_log"]))
    assert np.all(np.isfinite(result["se_log_estimable_subspace"]))
    assert np.all(np.isfinite(result["corr"]))
    assert np.linalg.eigvalsh(result["corr"]).min() >= -1e-10
    assert np.isinf(result["se_log"][2])
    assert not result["coordinate_estimable"][2]
    assert result["identifiable_basis"].shape == (3, 1)
    assert np.all(np.isfinite(result["cov_log_estimable_subspace"]))


def test_parameter_fit_rejects_nonchronological_or_malformed_observations():
    import pytest

    def sim(u0, phi, n):
        return np.stack([u0 * np.exp(phi[0] * (k + 1)) for k in range(n)])

    u0 = np.ones((3, 3))
    observed = np.stack([u0 * np.exp(0.1 * (k + 1)) for k in range(4)])
    phi0 = np.array([0.05])
    with pytest.raises(ValueError):
        fit_log_parameters(sim, u0, observed, np.array([1, 1, 3, 4]), phi0)
    with pytest.raises(ValueError):
        fit_log_parameters(sim, u0, observed, np.array([-1, 1, 3, 4]), phi0)
    with pytest.raises(ValueError):
        fit_log_parameters(sim, u0, observed[:-1], np.arange(1, 5), phi0)
