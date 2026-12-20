# Certified counterfactual explanations in contextual Wasserstein distributionally robust optimization

Replication package for the article *Certified counterfactual explanations in contextual Wasserstein distributionally robust optimization: A decomposition framework with reusable certificates* (M. H. Sattarkhan, Industrial Engineering Department, Yazd University).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) <!-- replace after the Zenodo deposit -->

## What this repository contains

| Folder | Content |
|---|---|
| `code/` | Python implementation of the forward Benders solver, the exact rational references, the forward–inverse constraint generation, regional certificates and all experiment scripts (see `code/README.md`) |
| `results/` | Archived raw outputs (JSON, JSONL, CSV, logs) on which every number of the manuscript is based |
| `data/` | `strikes.csv`: 62 strike-duration observations (public domain subset of Kennan, 1985, as distributed with statsmodels) |
| `manuscript/` | Submission files (Word), highlights, graphical abstract, figures (PNG and PDF) and Markdown sources |
| `tests/` | Regression tests that recompute headline numbers from the archived results and re-verify the exported certificates |
| `docs/` | Evidence index mapping manuscript sections to scripts and outputs |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make verify    # solver-free check of 5,658 rational dual certificates (about 1 s)
make test      # 5 regression tests on the archived results
make smoke     # tiny end-to-end run of the repeated-query benchmark
make figures   # regenerate all manuscript figures from results/
```

Tested with Python 3.12 (sandbox) and 3.13.3 (original experiments), NumPy 2.5, SciPy 1.18 (HiGHS). No commercial solver is required.

## Reproducing the paper

`docs/EVIDENCE_INDEX.md` lists, for each section of the manuscript, the script that produces it and the archived output. The long benchmarks (Sections 7.2 and 7.8) took several hours on a Windows laptop; elapsed times depend on hardware and solver versions, whereas distances, solver-call counts and feasibility statuses are deterministic given the seeds. Write new runs to a separate `--out` file so that the archived logs remain untouched.

## Scope and caveats

* Guarantees concern the specified optimization model (fixed finite support, transport metric and recourse technology); they do not establish causal actionability or statistical coverage.
* The floating-point implementation is not an exact proof-log generator. Exact rational verification covers the small and structured cases described in the paper; the solver-free verifier checks the supplied affine branches, not their provenance.
* The strike-duration costs are illustrative assumptions, not observed company parameters.
* Third-party papers used during the literature review are not redistributed.

## Citation and licence

Code: MIT (`LICENSE`). Manuscript text and figures: © the author; archived data: public domain (strike data) and CC BY 4.0 (results). Please cite the article and this archive (`CITATION.cff`; Zenodo DOI to be added).

Contact: Mohammad Hossein Sattarkhan, mh.sattarkhan@stu.yazd.ac.ir
