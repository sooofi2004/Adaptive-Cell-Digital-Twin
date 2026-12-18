"""Hierarchical condition-response model for Track B cancer spheroid invasion.

Fits training-only population priors and treatment contrasts (control, TGF-beta,
MMP inhibitor) within a single verified (cell_line, matrix_type) stratum, using
spheroids as biological units and experiment/batch IDs as blocking variables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SpheroidSummaryRecord:
    """One spheroid's training-fit summary for hierarchical condition modelling."""

    spheroid_id: str
    cell_line: str
    matrix_type: str
    treatment: str
    experiment_id: str
    log_v0: float
    t0_h: float
    t10_h: float | None
    t10_censored: bool
    log_tau_dec: float | None = None
    tau_identifiable: bool = False
    v0_identifiable: bool = True
    qc_category: str = "valid"
    log_k_dis: float | None = None
    rho_floor: float | None = None


@dataclass(frozen=True)
class ConditionResponseModel:
    """Regularized condition-response summary within one cell-line x matrix stratum."""

    cell_line: str
    matrix_type: str
    treatments: tuple[str, ...]
    n_spheroids: int
    n_known_batches: int
    batch_confounded: bool
    causal_claim_allowed: bool
    limitation_note: str
    beta_log_v0: dict[str, float]
    beta_t0_h: dict[str, float]
    prior_mean_by_treatment: dict[str, tuple[float, float]]
    prior_sd_by_treatment: dict[str, tuple[float, float]]
    prior_tau_by_treatment: dict[str, tuple[float, float, bool]]
    disintegration_rate_by_treatment: dict[str, float]
    prior_disintegration_by_treatment: dict[str, tuple[float, float, float, float, bool]]

    def prior_for_treatment(
        self,
        treatment: str,
        default_mean: tuple[float, float] = (-4.0, 2.0),
        default_sd: tuple[float, float] = (1.5, 4.0),
    ) -> tuple[np.ndarray, np.ndarray]:
        mean = self.prior_mean_by_treatment.get(treatment, default_mean)
        sd = self.prior_sd_by_treatment.get(treatment, default_sd)
        return np.asarray(mean, dtype=float), np.asarray(sd, dtype=float)

    def prior_tau_for_treatment(
        self,
        treatment: str,
        default_mean: float = float(np.log(12.0)),
        default_sd: float = 1.5,
    ) -> tuple[float, float, bool]:
        return self.prior_tau_by_treatment.get(treatment, (default_mean, default_sd, False))

    def prior_disintegration_for_treatment(
        self,
        treatment: str,
        default_log_k: float = float(np.log(0.25)),
        default_log_k_sd: float = 1.0,
        default_floor: float = 0.25,
        default_floor_sd: float = 0.25,
    ) -> tuple[float, float, float, float, bool]:
        return self.prior_disintegration_by_treatment.get(
            treatment,
            (default_log_k, default_log_k_sd, default_floor, default_floor_sd, False),
        )


def _check_batch_confounding(records: list[SpheroidSummaryRecord]) -> tuple[int, bool, str]:
    known = [r for r in records if r.experiment_id and not r.experiment_id.startswith("unknown")]
    batches = sorted({r.experiment_id for r in known})
    n_batches = len(batches)
    if n_batches < 2:
        return (
            n_batches,
            True,
            (
                f"Only {n_batches} known independent batch(es) present; between-batch "
                "variance is unidentifiable and treatment effects are confounded with batch."
            ),
        )
    # Check if at least one batch contains >1 treatment arm
    mixed_batches = sum(
        1 for b in batches if len({r.treatment for r in known if r.experiment_id == b}) > 1
    )
    if mixed_batches == 0:
        return (
            n_batches,
            True,
            (
                "Each known batch contains only one treatment arm; treatment is "
                "confounded with batch and causal treatment effects cannot be claimed."
            ),
        )
    note = (
        f"{n_batches} independent batches observed ({mixed_batches} with multiple arms). "
        "Condition contrasts represent phenotype associations, not molecular mechanisms."
    )
    if n_batches == 2:
        note += " With only two batches, between-batch uncertainty remains weakly supported."
    return n_batches, False, note


def fit_condition_response(
    records: list[SpheroidSummaryRecord],
    *,
    ridge_alpha: float = 1.0,
    min_prior_sd: tuple[float, float] = (0.35, 1.5),
) -> ConditionResponseModel:
    """Fit a ridge-regularized condition-response model on one stratum's training spheroids."""
    if not records:
        raise ValueError("at least one spheroid record is required")
    cell_lines = {r.cell_line for r in records}
    matrices = {r.matrix_type for r in records}
    if len(cell_lines) != 1 or len(matrices) != 1:
        raise ValueError(
            "fit_condition_response must not pool across cell lines or matrices: "
            f"got cell_lines={cell_lines}, matrices={matrices}"
        )
    cell_line = next(iter(cell_lines))
    matrix_type = next(iter(matrices))
    usable = [r for r in records if r.v0_identifiable and np.isfinite(r.log_v0)]
    if not usable:
        usable = list(records)

    treatments = tuple(sorted({r.treatment for r in usable}))
    ref = "control" if "control" in treatments else treatments[0]
    non_ref = [t for t in treatments if t != ref]
    batches = sorted(
        {
            r.experiment_id
            for r in usable
            if r.experiment_id and not r.experiment_id.startswith("unknown")
        }
    )

    # Design matrix: intercept + treatment indicators + batch indicators (if >=2 batches)
    cols = [np.ones(len(usable), dtype=float)]
    col_names = ["intercept"]
    for tr in non_ref:
        cols.append(np.array([1.0 if r.treatment == tr else 0.0 for r in usable]))
        col_names.append(tr)
    if len(batches) >= 2:
        for b in batches[1:]:
            cols.append(np.array([1.0 if r.experiment_id == b else 0.0 for r in usable]))
            col_names.append(f"batch:{b}")

    X = np.column_stack(cols)
    y_lv = np.array([r.log_v0 for r in usable], dtype=float)
    y_t0 = np.array([r.t0_h for r in usable], dtype=float)

    reg = ridge_alpha * np.eye(X.shape[1], dtype=float)
    reg[0, 0] = 0.0  # do not shrink intercept
    xtx_inv = np.linalg.inv(X.T @ X + reg)
    w_lv = xtx_inv @ (X.T @ y_lv)
    w_t0 = xtx_inv @ (X.T @ y_t0)

    beta_lv = {name: float(val) for name, val in zip(col_names, w_lv, strict=True)}
    beta_t0 = {name: float(val) for name, val in zip(col_names, w_t0, strict=True)}

    # Per-treatment prior mean and SD (with floor for unrepresented/small arms)
    all_lv_sd = float(np.std(y_lv, ddof=1)) if len(y_lv) > 1 else min_prior_sd[0]
    all_t0_sd = float(np.std(y_t0, ddof=1)) if len(y_t0) > 1 else min_prior_sd[1]
    all_tau = [r.log_tau_dec for r in usable if r.log_tau_dec is not None and r.tau_identifiable]
    global_tau_mean = float(np.mean(all_tau)) if all_tau else float(np.log(12.0))
    global_tau_sd = max(float(np.std(all_tau, ddof=1)), 0.5) if len(all_tau) > 1 else 1.5

    prior_mean: dict[str, tuple[float, float]] = {}
    prior_sd: dict[str, tuple[float, float]] = {}
    prior_tau: dict[str, tuple[float, float, bool]] = {}
    dis_rate: dict[str, float] = {}
    prior_dis: dict[str, tuple[float, float, float, float, bool]] = {}
    for tr in treatments:
        sub = [r for r in usable if r.treatment == tr]
        pred_lv = beta_lv["intercept"] + (0.0 if tr == ref else beta_lv.get(tr, 0.0))
        pred_t0 = beta_t0["intercept"] + (0.0 if tr == ref else beta_t0.get(tr, 0.0))
        if len(sub) >= 2:
            m_lv = float(np.mean([r.log_v0 for r in sub]))
            m_t0 = float(np.mean([r.t0_h for r in sub]))
            s_lv = max(float(np.std([r.log_v0 for r in sub], ddof=1)), min_prior_sd[0])
            s_t0 = max(float(np.std([r.t0_h for r in sub], ddof=1)), min_prior_sd[1])
        else:
            m_lv, m_t0 = float(pred_lv), float(pred_t0)
            s_lv = max(all_lv_sd, min_prior_sd[0])
            s_t0 = max(all_t0_sd, min_prior_sd[1])
        prior_mean[tr] = (m_lv, m_t0)
        prior_sd[tr] = (s_lv, s_t0)

        sub_tau = [r.log_tau_dec for r in sub if r.log_tau_dec is not None and r.tau_identifiable]
        if len(sub_tau) >= 2:
            prior_tau[tr] = (
                float(np.mean(sub_tau)),
                max(float(np.std(sub_tau, ddof=1)), 0.45),
                True,
            )
        elif len(sub_tau) == 1:
            prior_tau[tr] = (float(sub_tau[0]), max(global_tau_sd, 0.75), True)
        else:
            prior_tau[tr] = (global_tau_mean, global_tau_sd, bool(all_tau))

        all_tr = [r for r in records if r.treatment == tr]
        dis_recs = [r for r in all_tr if r.log_k_dis is not None and r.rho_floor is not None]
        dis_rate[tr] = (
            float(np.mean([r.qc_category == "possible_biological_disintegration" for r in all_tr]))
            if all_tr
            else 0.0
        )
        if len(dis_recs) >= 2:
            prior_dis[tr] = (
                float(np.mean([r.log_k_dis for r in dis_recs])),
                max(float(np.std([r.log_k_dis for r in dis_recs], ddof=1)), 0.5),
                float(np.mean([r.rho_floor for r in dis_recs])),
                max(float(np.std([r.rho_floor for r in dis_recs], ddof=1)), 0.15),
                True,
            )
        elif len(dis_recs) == 1:
            prior_dis[tr] = (
                float(dis_recs[0].log_k_dis),
                0.9,
                float(dis_recs[0].rho_floor),
                0.25,
                True,
            )

    n_batches, confounded, note = _check_batch_confounding(usable)
    return ConditionResponseModel(
        cell_line=cell_line,
        matrix_type=matrix_type,
        treatments=treatments,
        n_spheroids=len(usable),
        n_known_batches=n_batches,
        batch_confounded=confounded,
        causal_claim_allowed=not confounded,
        limitation_note=note,
        beta_log_v0=beta_lv,
        beta_t0_h=beta_t0,
        prior_mean_by_treatment=prior_mean,
        prior_sd_by_treatment=prior_sd,
        prior_tau_by_treatment=prior_tau,
        disintegration_rate_by_treatment=dis_rate,
        prior_disintegration_by_treatment=prior_dis,
    )
