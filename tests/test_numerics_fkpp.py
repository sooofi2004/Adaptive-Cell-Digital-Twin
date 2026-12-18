"""Phase 10: numerical verification of the Fisher–KPP forward solver (Track A).

Tests follow the Phase 10 task: analytic logistic growth, pure diffusion with zero-flux
mass conservation, preserved homogeneity, positivity and boundedness over the supported
parameter range, time and grid convergence, and intervention timing.
"""

from __future__ import annotations

import jax
import numpy as np
import pytest

from digital_twin.physics import fisher_kpp as fk
from digital_twin.simulation import Intervention, simulate_scenario

jax.config.update("jax_enable_x64", True)   # as in the other physics tests

DX, DT = 87.6, 1.0 / 3.0            # Track A grid (3 x 3 blocks of 29.2 µm) and 20-min frames
TINY = np.log(1e-12)                 # a numerically absent rate (log-parameters cannot be -inf)


def logistic(t, u0, r, k):
    return k / (1.0 + (k / u0 - 1.0) * np.exp(-r * t))


def sim(n_sub, pad=0, dx=DX, dt=DT):
    return fk.make_simulator(dx, dt, n_sub, pad)


# 1 --------------------------------------------------------------- homogeneous logistic

def test_uniform_logistic_growth_matches_analytic_solution():
    r, k, u0 = 0.3, 3000.0, 200.0
    phi = np.log([1000.0, r, k])
    n_sub = fk.stable_substeps(DT, DX, 2e4, 2.0)
    out = np.asarray(sim(n_sub)(np.full((8, 8), u0), phi, 60))
    t = DT * np.arange(1, 61)
    exact = logistic(t, u0, r, k)
    rel = np.abs(out[:, 0, 0] - exact) / exact
    assert rel.max() < 0.01                          # first-order Euler, h = DT / n_sub
    assert np.ptp(out, axis=(1, 2)).max() == 0.0     # diffusion of a uniform field is zero


def test_logistic_time_error_is_first_order():
    r, k, u0 = 0.3, 3000.0, 200.0
    phi = np.log([1.0, r, k])
    t = DT * np.arange(1, 31)
    errs = []
    for n_sub in (5, 10, 20, 40):
        out = np.asarray(sim(n_sub)(np.full((4, 4), u0), phi, 30))[:, 0, 0]
        errs.append(np.max(np.abs(out - logistic(t, u0, r, k))))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all((ratios > 1.8) & (ratios < 2.2)), ratios


# 2 --------------------------------------------------------------- pure diffusion

def gaussian_bump(n, dx, s_um):
    x = (np.arange(n) - (n - 1) / 2) * dx
    xx, yy = np.meshgrid(x, x)
    return 1000.0 * np.exp(-(xx**2 + yy**2) / (2 * s_um**2)), xx, yy


def test_pure_diffusion_conserves_mass_and_spreads_at_rate_2dt():
    d = 2000.0
    u0, xx, yy = gaussian_bump(61, DX, 4 * DX)
    phi = np.array([np.log(d), TINY, np.log(1e9)])
    n_sub = fk.stable_substeps(DT, DX, d, 1e-9)
    out = np.asarray(sim(n_sub)(u0, phi, 12))
    mass0 = u0.sum()
    np.testing.assert_allclose(out.sum(axis=(1, 2)), mass0, rtol=1e-10)   # zero-flux edges
    var0 = (u0 * xx**2).sum() / mass0
    var = (out[-1] * xx**2).sum() / out[-1].sum()
    t = 12 * DT
    assert abs((var - var0) - 2 * d * t) / (2 * d * t) < 0.02             # σ² grows by 2Dt


def test_padded_simulator_conserves_mass_on_the_padded_domain():
    d = 2000.0
    u0, _, _ = gaussian_bump(20, DX, 2 * DX)
    phi = np.array([np.log(d), TINY, np.log(1e9)])
    n_sub = fk.stable_substeps(DT, DX, d, 1e-9)
    s_pad = sim(n_sub, pad=30)
    big = np.pad(u0, 30)
    full = np.asarray(sim(n_sub)(big, phi, 6))
    crop = np.asarray(s_pad(u0, phi, 6))
    np.testing.assert_allclose(full.sum(axis=(1, 2)), big.sum(), rtol=1e-10)
    np.testing.assert_allclose(crop, full[:, 30:-30, 30:-30], rtol=1e-12, atol=1e-12)
    assert crop.sum(axis=(1, 2))[-1] < u0.sum()      # mass leaves the field of view (open edge)


# 3 --------------------------------------------------------------- homogeneity

def test_homogeneous_state_stays_homogeneous_with_diffusion():
    phi = np.log([1.5e4, 1.2, 2500.0])
    n_sub = fk.stable_substeps(DT, DX, 2e4, 2.0)
    out = np.asarray(sim(n_sub)(np.full((10, 12), 700.0), phi, 40))
    assert np.ptp(out, axis=(1, 2)).max() == 0.0


# 4 --------------------------------------------------------------- positivity, boundedness

@pytest.mark.parametrize("d,r", [(2e4, 2.0), (2e4, 1e-4), (10.0, 2.0), (1000.0, 0.3)])
def test_positive_and_bounded_over_supported_parameter_corners(d, r):
    k = 3000.0
    rng = np.random.default_rng(0)
    u0 = np.where(rng.random((24, 24)) < 0.5, k, 0.0)        # worst case: checkerboard-like
    n_sub = fk.stable_substeps(DT, DX, 2e4, 2.0)
    out = np.asarray(sim(n_sub)(u0, np.log([d, r, k]), 30))
    assert out.min() >= 0.0 and out.max() <= k * (1 + 1e-12)


def test_step_rule_satisfies_discrete_maximum_principle_condition():
    for dx in (29.2, 87.6, 200.0):
        for d_max, r_max in ((2e4, 2.0), (1e3, 0.5), (50.0, 2.0)):
            n = fk.stable_substeps(DT, dx, d_max, r_max)
            h = DT / n
            assert h * (4 * d_max / dx**2 + r_max) <= 0.9 + 1e-12


def test_previous_step_rule_overshoots_capacity_at_the_supported_corner():
    """Regression: the pre-Phase-10 rule (4 substeps here) violates u <= K.

    With every neighbour at K, one Euler substep maps a pixel u to
    u (1 − 4a + h r (1 − u/K)) + 4 a K, which exceeds K for u near
    K (1 − 4a + h r) / (2 h r) whenever h r > 1 − 4a.
    """
    k, d, r = 3000.0, 2e4, 2.0
    old_n = int(np.ceil(DT / min(0.9 * DX**2 / (4 * d), 0.5 / r)))
    h = DT / old_n
    a = h * d / DX**2
    u_star = k * (1 - 4 * a + h * r) / (2 * h * r)
    u0 = np.full((9, 9), k)
    u0[4, 4] = u_star
    phi = np.log([d, r, k])
    old = np.asarray(fk.make_simulator(DX, DT / old_n, 1, 0)(u0, phi, 1))   # one old substep
    assert old_n == 4 and old.max() > k * (1 + 1e-4)                          # the bug
    new_n = fk.stable_substeps(DT, DX, d, r)
    new = np.asarray(fk.make_simulator(DX, DT / new_n, 1, 0)(u0, phi, new_n))
    assert new.max() <= k * (1 + 1e-12)


# 5 --------------------------------------------------------------- convergence

def test_spatial_convergence_is_second_order_for_smooth_diffusion():
    """Heat kernel: a Gaussian of variance s² stays Gaussian with variance s² + 2Dt."""
    d, t_end = 1000.0, 2.0
    errs = []
    for refine in (1, 2, 4):
        dx = DX / refine
        n = 41 * refine
        s0 = 3 * DX
        u0, xx, yy = gaussian_bump(n, dx, s0)
        dt = t_end / 6
        n_sub = 8 * refine**2 * fk.stable_substeps(dt, dx, d, 1e-9)   # time error << space error
        out = np.asarray(sim(n_sub, dx=dx, dt=dt)(u0, np.array([np.log(d), TINY, np.log(1e9)]),
                                                   6))[-1]
        s2 = s0**2 + 2 * d * t_end
        exact = 1000.0 * s0**2 / s2 * np.exp(-(xx**2 + yy**2) / (2 * s2))
        c = n // 2
        errs.append(abs(out[c, c] - exact[c, c]))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all(ratios > 3.0), (errs, ratios)          # ≈ 4 for a second-order stencil


def test_fkpp_front_converges_under_time_refinement():
    k = 3000.0
    u0 = np.zeros((40, 40))
    u0[15:25, 15:25] = k
    phi = np.log([2000.0, 0.4, k])
    ref = np.asarray(sim(320)(u0, phi, 12))[-1]
    errs = [np.sqrt(np.mean((np.asarray(sim(n)(u0, phi, 12))[-1] - ref) ** 2))
            for n in (5, 10, 20, 40)]
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all(ratios > 1.6), (errs, ratios)          # first order in time


# 6 --------------------------------------------------------------- interventions

def test_intervention_acts_exactly_from_its_start_frame():
    u0 = np.full((41, 41), 300.0)       # centre pixel: no edge effect within 10 frames
    phi = np.log([100.0, 0.3, 3000.0])
    base = simulate_scenario(u0, phi, 10, dx_um=DX, dt_h=DT)
    iv = simulate_scenario(u0, phi, 10, dx_um=DX, dt_h=DT,
                           interventions=[Intervention(5, r_multiplier=0.5, k_multiplier=0.8)])
    np.testing.assert_array_equal(iv.frames[:6], base.frames[:6])   # frames 0..5 unchanged
    assert np.all(iv.frames[6:, 20, 20] < base.frames[6:, 20, 20])
    np.testing.assert_allclose(iv.phi_by_step[:5], np.tile(phi, (5, 1)))
    np.testing.assert_allclose(iv.phi_by_step[5:], np.tile(phi + np.log([1, 0.5, 0.8]), (5, 1)))
    # uniform field: logistic growth, then logistic with the new (r, K) from frame 5
    u5 = iv.frames[5, 20, 20]
    exact6 = logistic(DT, u5, 0.15, 2400.0)
    assert abs(iv.frames[6, 20, 20] - exact6) / exact6 < 0.01
    assert iv.intervention_frames == (5,)


def test_compounding_interventions_change_rates_not_the_state():
    u0 = np.full((41, 41), 500.0)
    phi = np.log([100.0, 0.2, 3000.0])
    one = simulate_scenario(u0, phi, 12, dx_um=DX, dt_h=DT,
                            interventions=[Intervention(3, d_multiplier=2.0)])
    two = simulate_scenario(u0, phi, 12, dx_um=DX, dt_h=DT,
                            interventions=[Intervention(3, d_multiplier=2.0),
                                           Intervention(7, d_multiplier=0.5, r_multiplier=2.0)])
    np.testing.assert_allclose(two.phi_by_step[7], phi + np.log([1.0, 2.0, 1.0]))
    np.testing.assert_array_equal(two.frames[:8], one.frames[:8])    # state continuous at 7
    u7 = two.frames[7, 20, 20]
    exact8 = logistic(DT, u7, 0.4, 3000.0)                           # new rate from frame 7
    assert abs(two.frames[8, 20, 20] - exact8) / exact8 < 0.01
