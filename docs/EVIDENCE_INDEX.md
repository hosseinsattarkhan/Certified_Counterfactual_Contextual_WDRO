# Evidence index

| Manuscript section | Claim | Script (`code/`) | Archived output (`results/`) |
|---|---|---|---|
| 7.1 | Persistent versus fresh cut banks (1,062 vs 274 recourse programs); presolve check | `phase17_benders.py`, `phase17_audit.py` | `phase17_benders.csv`, `phase17_audit.txt` |
| 7.1 | Independent network-flow and rational polygon checks (36 cases, 108 comparisons) | `phase120_independent.py`, `phase122.py` | `phase120_validation.txt`, `phase122.json` |
| 7.1 | Independent primal transport checks (2,880 evaluations) | `phase123.py`, `phase129.py` | `phase123.json`, `phase129.json` |
| 7.1 | CBC / HiGHS forward comparison (24 structured instances) | `phase131.py` | `phase131.json` (`forward`) |
| 7.2, Table 3, Fig. 3 | Screening and learning ablation (2,250 requests) | `phase119.py`, `phase119_local_audit.py` | `phase119_local.jsonl`, `phase119_local_summary.csv`, `phase119_local_paired.csv` |
| 7.3 | Floating-point audits (two 16-case audits) | `phase125.py`, `phase126.py` | `phase125.json`, `phase126.json` |
| 7.3 | Radius sensitivity (378 requests; 256-request zero-radius experiment) | `phase129.py`, `phase128.py` | `phase129.json`, `phase128.json` |
| 7.4, Table 4 | Structured capacity inverse validation (276 requests) | `phase127.py`, `phase132.py` | `phase127.json`, `phase132.json` |
| 7.5 | Regional redundancy (960 margin checks, 144 requests) | `phase134.py` | `phase134.json` |
| 7.6 | 5,658 exported rational dual certificates | `phase135.py`, `verify_phase135.py` | `phase135.json` |
| 7.7, Table 5, Fig. 5 | Structured regional scalability (32 requests) | `phase136.py` | `phase136.jsonl`, `phase136_summary.csv` |
| 7.8, Table 6, Fig. 4 | Repeated-query benchmark (27 paired instances) | `phase137.py`, `analyze_phase137.py` | `phase137_local.jsonl`, `phase137_local.csv` |
| 7.8 | Failure diagnosis; targeted recovery | `phase138.py`, `phase139.py` | `phase138_diagnostics_v2.jsonl`, `phase139_local.jsonl` |
| 8, Table 7, Fig. 6 | Strike-duration case; grouped held-out study | `phase130.py`, `phase131.py` | `phase130.json`, `phase131.json` |
| 3.2, Fig. 2 | Illustrative instance (exact geometry) | `geom.py`, `make_figures.py` | `phase130.json` (validation) |

The file names `phaseNNN` refer to the chronological development stages of the project and are kept unchanged so that logs and manuscript remain consistent.
