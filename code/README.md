# Code

All scripts are run from this directory (`cd code`). Original script names are preserved because the archived logs and the manuscript refer to them.

| Script(s) | Purpose |
|---|---|
| `phase16_pilot.py`, `phase17_benders.py`, `phase18.py`, `phase19.py` | Synthetic facility-location model, forward Benders solver, multi-scenario extension |
| `phase110.py`–`phase119.py`, `phase111_learning.py` | Cut-bank reuse, learned ranking and screening ablation (Section 7.2) |
| `phase120_independent.py`, `phase122.py`, `phase123.py` | Independent network-flow recourse and exact rational polygon reference (Section 7.1) |
| `phase124.py`–`phase128.py` | Exact rational inverse reference, constraint generation, structured capacity validation (Sections 7.3–7.4) |
| `phase129.py`–`phase132.py` | Exact primal transport evaluator, strike-duration case and grouped held-out study (Section 8) |
| `phase134.py`, `phase135.py`, `verify_phase135.py` | Regional margins, exported rational dual certificates, solver-free verifier (Sections 7.5–7.6) |
| `phase136.py` | Structured regional scalability (Section 7.7) |
| `phase137.py`, `analyze_phase137.py`, `audit_phase137_local.py` | Repeated-query benchmark on general facility location (Section 7.8) |
| `phase138.py`, `phase139.py` | Failure diagnosis and targeted numerical recovery (Section 7.8) |
| `geom.py`, `make_figures.py` | Exact geometry of the illustrative instance; regeneration of all manuscript figures from archived results |
| `archive/` | Superseded early versions kept for provenance; not used by any other script |

Scripts write to `../results/` by default. Use a different `--out` for new experiments so that the archived logs are preserved.
