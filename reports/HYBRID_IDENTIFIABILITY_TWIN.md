# Identifiability-aware parameter-subspace Twin (Phase 8 extension)

Status: implementation in progress; no forecast-improvement claim is made yet.

This branch adds an experimental parameter update to the Phase 7 reduced-rank
Kalman Twin. It deliberately retains the Phase 7 state-only process-error model;
the dynamic AR discrepancy state was not selected because Phase 7 found that it
worsened long-horizon forecasts. It addresses one narrow weakness of the earlier coordinate-wise
gate: the physical parameters \(D,r,K\) are correlated, so information can be
available along a combination of parameters even when an axis-by-axis gate
rejects each parameter separately.

## Motivation

Track A uses the Fisher–KPP model

\[
u_t = D\nabla^2u + r u(1-u/K),
\]

with the log-parameter vector

\[
\phi = (\log D,\log r,\log K)^T.
\]

Phase 7 showed that updating all three parameters could worsen forecasts and
that its axis-wise gate was closed in all held-out folds. This extension does
not force parameters open. It estimates admissible combinations from the
training experiments of each outer fold.

## Training-fold subspace construction

For training experiments \(j\), let \(\phi_j^{(s)}\) and
\(\phi_j^{(\ell)}\) be the short- and long-window fitted log-parameters. Define
the training spread

\[
S_\phi=\operatorname{diag}(s_D,s_r,s_K).
\]

For each training experiment, the local residual Jacobian \(J_j\) is used
to form its Fisher information matrix

\[
F_j = \frac{J_j^T J_j}{\sigma_j^2},
\qquad
S_\phi=\operatorname{diag}(s_D,s_r,s_K).
\]

The information is transformed into prior-standardised coordinates and
adjusted for the observation budget and added measurement noise:

\[
F_{j,z} =
\frac{S_\phi F_j S_\phi}{\gamma^2},
\qquad
\gamma^2 =
\frac{N_{\rm pixels}\,\Delta k}{N_{\rm observed}}
\frac{\sigma_j^2+\sigma_{\rm add}^2}{\sigma_j^2}.
\]

The directional information matrix is

\[
\mathcal I_z = \frac{1}{N_{\rm train}}\sum_j F_{j,z}.
\]

The implementation uses the Fisher matrix directly. It does not interpret
zero eigenvalues of a Moore--Penrose covariance as zero uncertainty.

Its eigenvectors \(v_i\) are ranked by information. A direction is retained
only when both of the following hold:

\[
\operatorname{median}_j
\left|v_i^T S_\phi^{-1}
(\phi_j^{(s)}-\phi_j^{(\ell)})\right| < \tau,
\]

\[
\operatorname{median}_j
\sqrt{v_i^T F_{j,z}^{\dagger}v_i}<\tau,
\]

where \(\tau=0.5\) is fixed in the Phase 8 specification. The directional
CRLB is infinite whenever \(v_i\) has a component in the null-space of that
experiment's Fisher matrix; such a direction is never selected on the basis
of a pseudo-inverse's artificial zero variance. The result is an orthonormal
basis \(V\) in standardised parameter coordinates. The held-out experiment
is not used to estimate this basis. Identifiability files must be regenerated
with \(F_j\) included; stale CRLB-only records are rejected.

## Kalman update

The filter uses standardised coordinates

\[
\eta = V_{\rm full}^T S_\phi^{-1}(\phi-\phi_0),
\]

where \(V_{\rm full}\) completes the selected basis to an orthogonal matrix.
Only the first \(q\) coordinates are allowed to update; the complement remains
at its prior mean and retains its prior uncertainty. The sensitivity passed to
the state covariance is transformed consistently:

\[
\frac{\partial F}{\partial \eta}
=
\frac{\partial F}{\partial \phi}S_\phi V_{\rm full}.
\]

This avoids treating a correlated linear combination as if it were one
coordinate parameter. The original Phase 7 variants and their default
behaviour remain available unchanged.

## Evaluation protocol

The extension uses the same eight outer leave-one-experiment-out folds, seven
observation settings, forecast origins, seeds, and observation streams as
Phase 7. The method is kf_state_subspace; the strongest comparison remains
offline_static_corrected from the saved Phase 7 results. A separate output
directory is used so the Phase 7 result files are not overwritten.

Promotion is deliberately strict: lower mean RMSE, better in at least six of
eight held-out experiments, and lower mean RMSE for each shared seed. Results
will be reported by setting, held-out experiment, and forecast horizon. A
failure to meet this rule is a valid negative result.

## Commands

The full evaluation is launched on GitHub Actions by a commit containing
`[run-phase8]` in its message. It downloads and verifies the MDCK data, runs the
application smoke test, then executes the full protocol. Locally, after downloading
the MDCK data as described in the README, run:

\`\`\`bash
PYTHONPATH=src python scripts/phase7_limited_obs.py \\
  --part main \\
  --extension-config configs/hybrid_identifiability.yaml \\
  --out-dir reports/experiments/hybrid_identifiability

PYTHONPATH=src python scripts/phase7_limited_obs.py \\
  --part summary \\
  --out-dir reports/experiments/hybrid_identifiability \\
  --baseline-dir reports/experiments/phase7
\`\`\`

The second command combines the new run outputs with immutable Phase 7
correction and raw-frame baseline artifacts. It does not modify them.

## Limitations

- The Fisher information and directional CRLB are local Gauss--Newton
  approximations. Residuals are spatially and temporally correlated, and the
  independent-error information can be optimistic; the resulting subspace is
  a screening device, not a calibrated posterior.
- The model may be misspecified. A stable parameter combination does not prove
  the Fisher–KPP equation is correct.
- The method currently uses a one-step finite-difference sensitivity model in
  the Kalman covariance propagation. Its adequacy must be checked by the
  synthetic tests and held-out forecast scores.
- No live microscope integration, clinical interpretation, or cross-track
  parameter sharing is introduced.
