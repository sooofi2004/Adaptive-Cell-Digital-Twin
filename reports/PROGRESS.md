# Progress log

Branches are stacked: each phase branch starts from the previous one, so the
pull requests should be reviewed and merged in order.

## Phase 1 — audit and MDCK data (`research/phase-1-audit`)

Added: `reports/audit/AUDIT.md` with evidence files, `src/digital_twin/data/mdck.py`,
`scripts/download_datasets.py`, `scripts/inspect_mdck.py`, `tests/test_mdck_loader.py`,
`data/manifests/` (catalog, checksums, download log, provenance).

Commands and results (2026-12-11):

| Command | Result |
|---|---|
| `python scripts/download_datasets.py` | exit 0; 8 files, checksums match |
| `python scripts/inspect_mdck.py` | exit 0; layout and geometry confirmed |
| original notebook cells 0–10, verbatim | exit 0; log in `reports/audit/original_reproduction_log.txt` |
| `pytest -q` | 12 passed |
| `ruff check .` | clean |

Open issues: grid extent, frame interval and density unit unverified (Zenodo
unreachable); Tracks B and C data hosts blocked by the environment's network policy.

## Phase 3 — physics core and function-to-function PI-DeepONet (`research/phase-3-physics-deeponet`)

Added: `physics/fisher_kpp.py` (residual with exponentiated log-parameters,
nondimensionalisation, padded-domain explicit solver), `estimation.py`
(least-squares fits, Fisher-information identifiability), `pod.py`,
`models/deeponet.py` (branch = POD coefficients + standardised log-parameters,
trunk = (x, y, Δt)), `models/training.py` (separately logged data, initial-condition
and zero-target PDE losses), `config.py`, `scripts/train_operator.py`, `configs/mdck.yaml`.

Tests (`pytest -q` on loader, physics, operator and POD tests: 23 passed):
exact Ablowitz–Zeppetella travelling wave gives zero residual; residual signs and
exponentiation; nondimensional residual × U/T equals dimensional residual;
five-point Laplacian exact on quadratics; mass conservation without growth;
uniform field follows the logistic ODE; front radius agrees between grid
spacings dx and dx/2 within 5 %; parameter recovery within 3 % from noisy
synthetic data; autodiff u_t and Δu of the operator match finite differences;
branch output depends on the input field and on θ; POD round-trip.

Smoke test: `python scripts/train_operator.py --steps 20 --tag smoke` exit 0,
non-empty checkpoint and history written (removed afterwards).

Least-squares Fisher–KPP fits on full records (50 × 50 grid; exploratory, used
only to set parameter ranges): D 1146–1950 µm² h⁻¹, r 0.221–0.315 h⁻¹,
K 2292–2789 density units; between-experiment spread far exceeds the
Gauss–Newton standard errors (≈0.5 % in log D), which ignore residual correlation.

## Phase 4 — MDCK digital twin (`research/phase-4-mdck-twin`)

Added: `assimilation.py` (stochastic EnKF, Woodbury/observation-space gain,
expected log-det reductions), `twin.py` (replay stream with future-access guard,
FD and operator propagators, full-field members with POD-space observations,
static update of unresolved component, frame-insertion variant, reduced POD-EnKF
option), `experiments.py` (replay with nested origins, equal-budget schedules),
`metrics.py`, scripts `run_digital_twin.py`, `evaluate_operator.py`,
`benchmark_active_sensing.py`, `summarize_results.py`; results in
`reports/experiments/`, figures in `reports/figures/`, write-up in
`reports/RESEARCH_REPORT.md`; `docs/TRACKS_B_C_STATUS.md`.

| Command | Result |
|---|---|
| `python scripts/train_operator.py` | exit 0, 10 000 steps, 1013 s |
| `python scripts/evaluate_operator.py` | exit 0 |
| `python scripts/run_digital_twin.py` | exit 0, 8 folds, 329 s |
| `python scripts/run_digital_twin.py --forecaster operator` | exit 0, 2 folds |
| `python scripts/benchmark_active_sensing.py` | exit 0, 144 runs, 209 s |
| `python scripts/summarize_results.py` | exit 0, 3 CSV/PNG outputs non-empty |
| `pytest -q` | 38 passed |
| `ruff check .` | clean |

Development runs that changed the design (not in the tables): pixel-space
observations diverged with parameter collapse; reduced POD state was limited by
a held-out reconstruction floor of ≈ 280; the first scheduling protocol let
adaptive strategies stop observing early and was replaced by one in which every
schedule includes the forecast-origin frame.

Headline: no assimilation variant reliably beats Fisher–KPP restarted from the
latest frame (twin better in 9 of 40 fold × origin cases); adaptive schedules
do not beat uniform; the PI-DeepONet is worse than persistence and does not
reproduce the solver's parameter sensitivity. Model-discrepancy correction,
conformal calibration, Streamlit app, multi-seed runs and Tracks B/C remain open.
