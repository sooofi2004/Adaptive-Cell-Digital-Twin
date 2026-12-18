# Specification compliance

Status on 2026-12-13 against the project specification ("Adaptive Multi-Domain
Physics-Informed Digital Twin for Cell Invasion and Tumor Growth"). Status values:

- **Done**: implemented and run, with results in `reports/`.
- **Partial**: part of the requirement is done; the rest is stated.
- **Not done**: feasible with the available data but not carried out.
- **Not possible**: the released data do not support it (reason given).

A negative result still counts as done when the experiment was run and reported.

## Overall

| Measure | Result |
|---|---|
| Deliverables (§19, 17 items + report) | 14 done, 3 partial, report done |
| Definition of success (§22, 10 criteria) | 8 met, 1 partially met, 1 not met |
| Baselines (§15, 8 items) | 7 run, 1 partial (original PI-DeepONet audited and rerun, not evaluated as a forecaster across folds) |
| Audit items (§6, 12 items) | 12 of 12 addressed |
| Quality gates (§16A) | ruff clean, 102 tests pass (91 pass and 11 dataset tests skip without data, as in CI), end-to-end runs recorded |

The primary research question (§1) is answered, negatively for MDCK: sequential
assimilation did not improve long-horizon forecasts over a well-specified
offline physics model, and identifiability-aware scheduling did not reduce
forecast error at equal budgets.

## §0A Repository and workflow

| Requirement | Status | Evidence / note |
|---|---|---|
| Work only in sooofi2004/Adaptive-Cell-Digital-Twin; `origin` verified | Done | no other remote; original never added as remote or forked |
| No copied code (original has no licence) | Done | independent implementation; `reports/audit/AUDIT.md` |
| Bootstrap commit, then feature branches | Done | `f5f4038`, branches `research/phase-1` … `phase-9`, `final-shape` (data pipeline was folded into phase 1, so there is no phase-2 branch) |
| No force-push, no history rewrite, no settings changes | Done | |
| Pull request per phase | Done | PRs #1–#9 (merged at the owner's request); continuation PRs #10–#15 and Phase 7, stacked and open for review |
| Do not merge automatically | Deviation, owner-authorised | the owner explicitly asked for the PRs to be merged; merges were made from the collaborator account |
| Commit identity reflects who made the commit | Done | commits authored by the agent identity that made them; merges by the collaborator account |
| No AI branding in files or commit messages | Done | none in files or messages |
| Raw data out of Git; manifests tracked | Done | `.gitignore`, `data/manifests/` |
| Per-phase reports (branch, SHA, files, tests, push, PR) | Done | `reports/PROGRESS.md` |

## §1 Research questions and literature

| Requirement | Status | Note |
|---|---|---|
| Primary question | Done | answered on MDCK (report §4.2, §4.12, §4.13) |
| Secondary 1: adapt to A549 and MV3 | Partial | MV3 done; A549 has no raw time-lapse in the release |
| Secondary 2: identifiability-aware scheduling | Done | no forecast gain (report §4.4) |
| Secondary 3: GBM extension without confusing masks with density | Done | MRI observation model; recurrence benchmark (report §4.11) |
| Literature review before novelty claims | Done (short) | report §1A; no novelty claimed |

## §2–§4 Data

| Requirement | Status | Note |
|---|---|---|
| Verify MDCK dimensions, units, layout, geometry, timing | Done | units cells mm⁻², 20-min frames, 4380 µm field; all 616 frames match the official CSV |
| Preserve original notebook and data unchanged | Done | not modified; not copied (no licence), so `notebooks/original_baseline_reference.ipynb` is absent |
| B1 A549/MV3: verify what raw data support | Done | MV3 2.4 mg/mL collagen only; projected area, not density |
| B2 interstitial flow: reporter ≠ density; flow measured or simulated | Done | separate reporter model; flow is COMSOL output |
| B3 tumour–stroma: check longitudinal design | Done | 90 distinct spheroids, cross-sectional; excluded from forecasting |
| C PREDICT-GBM: metadata first, then subset, then cohort | Done | 243 archive folders streamed, 234 scorable |
| Catalogue, checksums, download log, provenance | Done | `data/manifests/` |

## §5 Architecture

| Requirement | Status | Note |
|---|---|---|
| Shared core with independent tracks | Done | `src/digital_twin/`; one adapter and observation model per dataset |
| Physical parameters not shared across domains | Done | separate priors and units per track |
| Layout of §16 | Partial | flatter module layout than the example; one config file (`configs/mdck.yaml`), other tracks configured by script arguments; `pyproject.toml` instead of `requirements.txt` |

## §6 Audit of the original implementation

All twelve items are addressed in `reports/audit/AUDIT.md` with evidence, severity
and fix: experiment-index bug, branch fed the target, residual regressed onto
density, log-parameters not exponentiated, residual signs, IC labelled as BC,
normalisation, geometry mapping (verified correct), temporal leakage, array layout,
boundary assumptions, training quality. Fixes are tested
(`tests/test_mdck_loader.py`, `tests/test_physics.py`).

## §7 PI-DeepONet

| Requirement | Status | Note |
|---|---|---|
| Branch encodes a function (POD coefficients + parameters); trunk (x, y, Δt) | Done | `models/deeponet.py`, unit tests |
| Zero-target PDE residual with exponentiated parameters and chain rule | Done | `tests/test_physics.py`, `tests/test_operator_and_pod.py` |
| Direct vs autoregressive rollout | Done (one fold) | report §4.5; 48-step rollouts for all Phase 5 variants (`reports/PHASE5_OPERATOR_VALIDATION.md` §4.1) |
| Accurate forecasting | Not met | Phase 5: the residual (exact-IC) form beats persistence overall (588 ± 11 vs 638) but not at 20 min, and is ~2× the solver's error; it learns the K sensitivity, not D, and r with the wrong sign |
| Data-only DeepONet ablation | Done (one fold, 3 seeds) | report §4.14; Phase 5 |

## §8 PDE development

| Model | Status | Note |
|---|---|---|
| 8.1 MDCK Fisher–KPP | Done | padded domain, no condition at the image edge |
| 8.2 A549/MV3 condition-dependent reaction–diffusion | Partial | only a radius is observed, so front models derived from Fisher–KPP (constant speed, diffusive limit) and a phenomenological decelerating model, per condition |
| 8.3 haptotaxis / 8.4 ECM–MMP | Not possible | no spatial ECM or enzyme measurements; matrix concentration is a single value per condition |
| 8.5 interstitial flow advection | Not possible | no density field and no measured velocities; reporter kinetics modelled instead |
| 8.6 tumour–stroma multi-population | Not possible | cross-sectional data |
| 8.7 GBM heterogeneous reaction–diffusion | Done | isotropic, D from tissue maps; anisotropic tensor not attempted |
| 8.8 model selection by held-out error and identifiability | Done | MDCK (no extra terms), spheroids (three front models compared) |

## §9 Verification

Done: exact travelling-wave residual, sign and log-parameter tests,
nondimensional ↔ dimensional residual, exact Laplacian, mass conservation,
logistic ODE, grid convergence, parameter recovery, autodiff vs finite differences,
glioma zero-flux conservation (`tests/test_physics.py`,
`tests/test_operator_and_pod.py`, `tests/test_glioma.py`). Loss terms are logged
separately.

## §10–§13 Assimilation, UQ, scheduling, discrepancy

| Requirement | Status | Note |
|---|---|---|
| Replay stream; no future access | Done | `ReplayStream`, leakage test |
| POD-EnKF with state and parameter update, configurable | Done | plus full-field and frame-insertion variants (report §3); NIS and covariance diagnostics, update masks, optional bounds (Phase 3) |
| POD rank by variance and predictive validation | Done (Phase 3) | ranks 10/20/40 among the nested-search candidates on inner folds; rank 20 kept in every fold |
| Compare with non-assimilated forecasting | Done | report §4.2, §4.8, §4.13; Phase 3 §5: no twin variant beats offline + correction; Phase 7: same under simulated sparse observations, although the twin reconstructs the state better |
| Ensemble UQ, coverage and width by horizon | Done | under-dispersed raw intervals |
| Conformal calibration without cross-experiment leakage | Done (protocol v2) | experiments as units; supported level 0.875, 90 % unsupported with 8 experiments (`reports/PHASE1_PROTOCOL_V2.md` §4.4) |
| Equal-budget uniform / random / uncertainty / identifiability schedules | Done | no gain (report §4.4) |
| Discrepancy correction tested on independent data | Done | geometry-conditioned version improves all 8 folds (report §4.9, §4.12); robustness to seeds, penalty grid, features, horizon extrapolation (Phase 4) |

## §14 Multi-domain transfer

| Comparison | Status | Note |
|---|---|---|
| MDCK held-out experiments | Done | leave-one-out |
| MV3 held-out spheroids | Done | priors from other spheroids of the same condition |
| A549 held-out, A549 ↔ MV3 | Not possible | no A549 time-lapse |
| MDCK ↔ cancer transfer | Not done | no shared observable (density field vs radius in pixels); judged not meaningful |
| Cross-matrix / cross-treatment | Partial | control vs MMP inhibitor vs TGF-β compared; one matrix only |
| Cross-geometry (MDCK) | Done | pooled vs geometry-conditioned correction (report §4.9) |

## §15 Evaluation

| Baseline | Status |
|---|---|
| 1 Original PI-DeepONet | Partial: rerun and shown to use the target as input (report §4.1) |
| 2 Corrected offline PI-DeepONet | Done |
| 3 Data-driven DeepONet without PDE loss | Done (one fold, 3 seeds; report §4.14, Phase 5) |
| 4 Physics without assimilation | Done (offline Fisher–KPP) |
| 5 State assimilation | Done (`enkf_state`) |
| 6 State + parameter assimilation | Done (`enkf_state_params`, `twin_param`); Phase 10 adds a gated, hierarchical parameter-adaptive twin with a leave-one-out test (not promoted) |
| 7 Full twin without active sensing | Done |
| 8 Full twin with active sensing | Done |

Metrics: RMSE, relative L2, front distance, interval coverage and width,
parameter uncertainty, error vs budget and latency for Track A; mean absolute
radius error for spheroids; recurrence coverage for GBM: done. MAE is implemented
(`metrics.mae`). Dice: GBM fit only. SSIM: not
done (MAE is reported from Phase 3 on). Multiple seeds: filter seeds 0–2; correction sampling seeds 0–4; operator training seeds 0–2. PREDICT-GBM: own
reimplementation of the coverage metric; the official pipeline was not run.

## §16A Code quality

Done: ruff clean; 155 tests pass (1 skipped; 142 pass and 14 skip without data, Phase 10); no placeholders, dead code or AI branding; seeds
explicit; CPU-sized defaults; raw data, checkpoints and caches ignored. Continuous
integration (`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.12 and 3.13
without downloading datasets; dataset-dependent tests skip. Per-experiment commits,
configurations, commands, run times and hardware: `docs/REPRODUCIBILITY.md`.

## §17 Monitoring application

Partial: `app/streamlit_app.py` replays Track A with observations, forecast mean and
SD, parameter estimates, earlier-forecast error, recommended next frame and latency;
it has no track selector, PDE-residual map or schedule comparison view.

## §18 Compute

Done: every experiment ran on two CPU cores; the GBM cohort was streamed one patient
at a time without storing the archive.

## §22 Definition of success

| Criterion | Status |
|---|---|
| 1 Physics-informed neural operator predicts future states | Not met: it runs but is less accurate than persistence |
| 2 Sequential assimilation without leakage | Met |
| 3 State and parameters updated | Met |
| 4 Uncertainty quantified and evaluated | Met |
| 5 Scheduling evaluated at equal budgets | Met |
| 6 Reproduced on MDCK | Met |
| 7 Adapted and evaluated on A549/MV3 | Partially met (MV3 only) |
| 8 Supplementary data used per their structure | Met |
| 9 GBM separate and appropriately validated | Met (retrospective benchmark, not the official pipeline) |
| 10 Every reported improvement reproducible | Met |
