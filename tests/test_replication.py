"""Lightweight regression tests on the archived results (no long experiments are re-run)."""
import csv, json, subprocess, sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))


def test_solver_free_certificates_verify():
    out = subprocess.run([sys.executable, "verify_phase135.py"], cwd=ROOT / "code", capture_output=True, text=True, check=True).stdout
    assert "Verified 5658 branch certificates across 960 comparisons" in out


def test_geometry_reproduces_stored_inverse_results():
    from geom import lines, min_dist
    rows = json.load(open(RES / "phase130.json"))["inverse"]
    cache = {}
    for r in rows:
        rad = F(r["radius"]); cache.setdefault(rad, lines(rad))
        res = min_dist(cache[rad], tuple(r["target"]), tuple(F(s) for s in r["context"]), F(r["epsilon"]))
        ref = None if r["distance"] is None else float(F(r["distance"]))
        assert (res is None) == (ref is None)
        if ref is not None:
            assert abs(res[0] - ref) < 1e-7


def test_ablation_table_counts():
    rows = {r["policy"]: r for r in csv.DictReader(open(RES / "phase119_local_summary.csv"))}
    assert (int(rows["base"]["lp"]), int(rows["base"]["milp"])) == (3690, 1818)
    for k in ("exact_rank", "screen", "learn", "pair"):
        assert (int(rows[k]["lp"]), int(rows[k]["milp"])) == (1782, 870)
    assert round(100 * (1 - 1782 / 3690), 2) == 51.71 and round(100 * (1 - 870 / 1818), 2) == 52.15


def test_repeated_query_totals():
    import collections
    R = [json.loads(l) for l in open(RES / "phase137_local.jsonl")]
    ok = [r for r in R if r["status"] == "ok"]
    P = collections.defaultdict(dict)
    for r in ok: P[(r["n"], r["S"], r["seed"])][r["policy"]] = r
    P = {k: v for k, v in P.items() if len(v) == 2}
    assert len(P) == 27
    el = lambda r, q: r["setup"] + r["initial"] + sum(x["seconds"] for x in r["rows"][:q])
    b = sum(el(v["base"], 50) for v in P.values()); g = sum(el(v["regional"], 50) for v in P.values())
    assert abs(b - 6841.818) < 1e-2 and abs(g - 6572.582) < 1e-2


def test_heldout_costs():
    import numpy as np, collections
    by = collections.defaultdict(list)
    for r in json.load(open(RES / "phase131.json"))["oos"]: by[r["radius"]].append(r["realized"])
    assert round(float(np.mean(by["0"])), 2) == 108.45 and max(by["1/10"]) == 565
