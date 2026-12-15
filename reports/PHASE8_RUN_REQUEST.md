# Phase 8 full evaluation request

This marker is consumed by the opt-in CI job when a commit containing [run-phase8]
is pushed to research/hybrid-identifiability-twin.

Scope:
- checksum-verified MDCK data (8 experiments);
- Streamlit application smoke test;
- full leave-one-experiment-out protocol;
- all seven observation settings and the registered mask/noise seeds;
- comparison against immutable reports/experiments/phase7 artifacts;
- uploaded tables, per-experiment records and diagnostics.

This request does not authorize a merge into main. No results should be claimed
until the workflow artifact has been inspected.
