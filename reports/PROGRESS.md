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
