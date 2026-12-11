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
