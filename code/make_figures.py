"""Regenerates all manuscript figures from archived raw results (no new optimisation runs)."""
import json, collections, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "figure.dpi": 150})
C = {"base": "#4D4D4D", "reg": "#0072B2", "acc": "#D55E00", "g": "#009E73", "y": "#E69F00", "p": "#CC79A7"}

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- Fig 1: architecture
def fig_architecture():
    fig, ax = plt.subplots(figsize=(6.4, 4.1)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.3, 6.6)
    def box(x, y, w, h, txt, fc="#EEF3F7", ec="#35566E", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.4, fontweight="bold" if bold else "normal")
    def arrow(p, q, **k):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#222", **k))
    ax.text(1.55, 6.35, "Offline / reusable", ha="center", fontsize=8, style="italic", color="#35566E")
    box(0.2, 5.0, 2.7, 1.1, "Forward robust solves:\nscenario and transport\nbounds (Props. 1–2)")
    box(0.2, 3.3, 2.7, 1.1, "Certificate bank and\nregional margins\n(Theorem 2)", fc="#E7F2EA", ec="#2D6A4F")
    box(0.2, 1.6, 2.7, 1.1, "Solver-free rational\nverification of\nregional exclusions", fc="#E7F2EA", ec="#2D6A4F")
    arrow((1.55, 5.0), (1.55, 4.4)); arrow((1.55, 3.3), (1.55, 2.7))
    ax.text(6.6, 6.35, "Online / per request", ha="center", fontsize=8, style="italic", color="#35566E")
    box(4.3, 4.85, 4.6, 1.15, "Restricted inverse problem:\nminimum context change over\ntarget branches (Theorem 1)", bold=True)
    box(4.3, 3.0, 4.6, 1.15, "Candidate context z*\nPartial bounds: strictly excluded?\n(Proposition 2)")
    box(4.3, 1.15, 4.6, 1.15, "Exact forward separation:\nvalidate z* or return violated rival", fc="#FBEFE6", ec="#B5541C")
    arrow((6.6, 4.85), (6.6, 4.15)); arrow((6.6, 3.0), (6.6, 2.3))
    ax.add_patch(FancyArrowPatch((8.9, 1.72), (8.9, 5.42), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                                 mutation_scale=11, lw=1.1, color="#B5541C"))
    ax.text(9.75, 3.6, "add rival\nconstraint", fontsize=7.6, color="#B5541C", rotation=90, va="center", ha="center")
    arrow((2.9, 3.85), (4.25, 5.1), connectionstyle="arc3,rad=-0.1")
    arrow((2.9, 2.15), (4.25, 3.4), connectionstyle="arc3,rad=-0.1")
    box(3.9, -0.1, 5.4, 0.75, "Return certified explanation or infeasibility", fc="#F3F3F3", ec="#555")
    arrow((6.6, 1.15), (6.6, 0.68))
    save(fig, "Fig1_architecture")

# ---------------------------------------------------------------- Fig 2: illustrative geometry
def fig_geometry():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from geom import lines, value, min_dist, X, F
    r = F(1, 10); L = lines(r); eps = F(1); t = (0, 0, 1); z0 = (F(1, 5), F(3, 5))
    N = 300
    zs = [(i / N, j / N) for i in range(N + 1) for j in range(N + 1 - i)]
    xs = np.array([z[0] for z in zs]); ys = np.array([z[1] for z in zs])
    dec = []; regret = []
    for z in zs:
        zz = (F(z[0]).limit_denominator(10**6), F(z[1]).limit_denominator(10**6))
        v = {x: float(value(L[x], zz)) for x in X}; m = min(v.values())
        dec.append(min(v, key=v.get)); regret.append(v[t] - m)
    regret = np.array(regret)
    best = min_dist(L, t, z0, eps)
    zstar = best[1]
    names = {(0, 1, 0): "Contract 2 only", (1, 1, 0): "Contracts 1 and 2", (0, 0, 1): "Contract 3 only"}
    cols = {(0, 1, 0): "#9CC5E4", (1, 1, 0): "#D9D9D9", (0, 0, 1): "#F2B880"}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    tri = np.array([[0, 0], [1, 0], [0, 1]])
    tri_patches = []
    for ax in axs:
        ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.08); ax.set_aspect("equal")
        ax.set_xlabel(r"$z_1$ (probability of 37-day strikes)")
    axs[0].set_ylabel(r"$z_2$ (probability of 28-day strikes)")
    for d in names:
        m = np.array([q == d for q in dec]); axs[0].scatter(xs[m], ys[m], s=2.4, color=cols[d], marker="s", linewidths=0)
    axs[0].set_title("(a) Robust-optimal contract bundle", fontsize=9)
    axs[0].legend(handles=[Line2D([0], [0], marker="s", ls="", color=cols[d], ms=7, label=names[d]) for d in names],
                  loc="upper right", fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1.0))
    mask = regret <= float(eps) + 1e-9
    sc = axs[1].scatter(xs, ys, c=np.minimum(regret, 12), s=2.4, marker="s", linewidths=0, cmap="Blues", vmin=0, vmax=12)
    axs[1].scatter(xs[mask], ys[mask], s=2.8, marker="s", linewidths=0, color=C["g"])
    zz0 = (float(z0[0]), float(z0[1])); rad = best[0]
    for ax in axs:
        p = Polygon(tri, closed=True, fc="none", ec="#222", lw=1.0); ax.add_patch(p); tri_patches.append(p)
    diam = np.array([[zz0[0] + rad, zz0[1]], [zz0[0], zz0[1] + rad], [zz0[0] - rad, zz0[1]], [zz0[0], zz0[1] - rad]])
    dp = Polygon(diam, closed=True, fc="none", ec=C["acc"], lw=1.2, ls="--"); axs[1].add_patch(dp)
    clip = Polygon(tri, closed=True, transform=axs[1].transData); dp.set_clip_path(clip)
    axs[1].plot(*zz0, "o", color=C["acc"], ms=6, mec="k", zorder=5)
    axs[1].plot(*zstar, "*", color="#FFD400", ms=13, mec="k", zorder=6)
    axs[1].annotate(r"factual context $z^0$", zz0, xytext=(0.02, 0.86), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.7))
    axs[1].annotate(r"explanation $z^\ast$", zstar, xytext=(0.66, 0.72), fontsize=8, arrowprops=dict(arrowstyle="-", lw=0.7))
    axs[1].set_title(r"(b) Regret of target (contract 3 only)", fontsize=9)
    cb = fig.colorbar(sc, ax=axs[1], fraction=0.045, pad=0.02); cb.set_label("Regret (capped at 12)", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    h = [Line2D([0], [0], marker="s", ls="", color=C["g"], ms=7, label=r"$R_t(z)\leq\varepsilon$"),
         Line2D([0], [0], ls="--", color=C["acc"], label=r"$\ell_1$ ball, radius $D^\ast$")]
    axs[1].legend(handles=h, loc="upper right", fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1.0))
    for ax in axs:
        ax.text(-0.02, -0.05, "16 d", fontsize=6.5, ha="right"); ax.text(1.02, -0.05, "37 d", fontsize=6.5, ha="left"); ax.text(-0.02, 1.03, "28 d", fontsize=6.5, ha="right")
    fig.tight_layout()
    save(fig, "Fig2_geometry")
    return dict(dist=best[0], zstar=[float(v) for v in zstar], area=float(mask.mean()))

# ---------------------------------------------------------------- Fig 3: policy runtime
def fig_policy():
    rows = list(csv_rows(RES / "phase119_local_summary.csv"))
    lab = {"base": "Baseline", "exact_rank": "Exact\nranking", "screen": "Screening", "learn": "Learned\nranking", "pair": "Pairwise\nlearning"}
    order = ["base", "exact_rank", "screen", "learn", "pair"]
    d = {r["policy"]: r for r in rows}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    sec = [float(d[k]["seconds"]) for k in order]; setup = [float(d[k]["setup_seconds"]) for k in order]
    xs = np.arange(5)
    axs[0].bar(xs, setup, color="#B8C4CF", label="Setup"); axs[0].bar(xs, sec, bottom=setup, color=[C["base"]] + [C["reg"]] * 4, label="Request processing")
    for x, a, b in zip(xs, setup, sec): axs[0].text(x, a + b + 30, f"{a + b:,.0f}", ha="center", fontsize=7.5)
    axs[0].set_xticks(xs); axs[0].set_xticklabels([lab[k] for k in order], fontsize=7.5); axs[0].set_ylabel("Total elapsed time (s)")
    axs[0].set_title("(a) Aggregate time, 2,250 requests", fontsize=9); axs[0].set_ylim(0, 2850)
    lp = [int(d[k]["lp"]) for k in order]; ml = [int(d[k]["milp"]) for k in order]
    w = 0.38; axs[1].bar(xs - w / 2, lp, w, color=C["y"], label="Recourse linear programs"); axs[1].bar(xs + w / 2, ml, w, color=C["p"], label="Master integer programs")
    axs[1].set_xticks(xs); axs[1].set_xticklabels([lab[k] for k in order], fontsize=7.5); axs[1].set_ylabel("Solver calls")
    axs[1].set_title("(b) Solver calls", fontsize=9); axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); save(fig, "Fig3_policy_runtime")

def csv_rows(p):
    import csv
    with open(p, newline="") as f: yield from csv.DictReader(f)

# ---------------------------------------------------------------- Fig 4: structured scalability (inverse time + preprocessing)
def fig_structured():
    rows = list(csv_rows(RES / "phase136_summary.csv"))
    n = [int(r["n"]) for r in rows]; full = [float(r["full"]) for r in rows]; red = [float(r["reduced"]) for r in rows]; prep = [float(r["prep"]) for r in rows]
    fig, ax = plt.subplots(figsize=(4.6, 2.9)); x = np.arange(len(n)); w = 0.26
    ax.bar(x - w, full, w, color=C["base"], label="Full inverse problem")
    ax.bar(x, red, w, color=C["reg"], label="Screened inverse problem")
    ax.bar(x + w, prep, w, color=C["acc"], label="Regional preprocessing")
    ax.set_xticks(x); ax.set_xticklabels([str(v) for v in n]); ax.set_xlabel("Binary contracts"); ax.set_ylabel("Time (s)")
    ax.legend(fontsize=7.2, frameon=False); fig.tight_layout(); save(fig, "Fig5_structured_scalability")

# ---------------------------------------------------------------- Fig 4: repeated-query benchmark (3 panels)
def pairs_local():
    R = [json.loads(l) for l in open(RES / "phase137_local.jsonl")]
    ok = [r for r in R if r["status"] == "ok"]; P = collections.defaultdict(dict)
    for r in ok: P[(r["n"], r["S"], r["seed"])][r["policy"]] = r
    return {k: v for k, v in P.items() if len(v) == 2}
def elapsed(r, q): return r["setup"] + r["initial"] + sum(x["seconds"] for x in r["rows"][:q])
def fig_repeated():
    P = pairs_local(); qs = list(range(1, 51))
    b = np.array([sum(elapsed(v["base"], q) for v in P.values()) for q in qs]); g = np.array([sum(elapsed(v["regional"], q) for v in P.values()) for q in qs])
    red = 100 * (b - g) / b; cross = next(q for q, v in zip(qs, red) if v > 0)
    assert all(v > 0 for v in red[cross - 1:])
    fig = plt.figure(figsize=(7.2, 5.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95])
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
    a0.plot(qs, b, color=C["base"], lw=1.6, label="Baseline"); a0.plot(qs, g, color=C["reg"], lw=1.6, ls="--", label="Regional screening")
    for q in (1, 5, 10, 25, 50): a0.plot(q, b[q - 1], "o", color=C["base"], ms=4); a0.plot(q, g[q - 1], "s", color=C["reg"], ms=4)
    a0.set_xlabel("Requests per instance"); a0.set_ylabel("Aggregate elapsed time (s)"); a0.legend(frameon=False, fontsize=7.5); a0.set_title("(a) Aggregate, 27 paired instances", fontsize=9)
    a1.axhline(0, color="#999", lw=0.8); a1.plot(qs, red, color=C["acc"], lw=1.6); a1.set_xlabel("Requests per instance"); a1.set_ylabel("Time reduction (%)"); a1.set_title("(b) Relative reduction", fontsize=9)
    a1.axvline(cross, color="#777", ls=":", lw=1); a1.text(cross + 1, red.min() * 0.9, f"break-even ≈ {cross}", fontsize=7.5)
    rows = []
    for (n, S, seed), v in P.items():
        bb = elapsed(v["base"], 50); gg = elapsed(v["regional"], 50); rows.append((100 * (bb - gg) / bb, n, S, seed))
    rows.sort(); vals = [r[0] for r in rows]; col = {30: C["y"], 50: C["reg"], 100: C["acc"]}
    a2.axhline(0, color="#777", lw=0.8); a2.bar(range(len(rows)), vals, color=[col[r[1]] for r in rows])
    a2.set_xticks(range(len(rows))); a2.set_xticklabels([f"{r[1]}/{r[2]}/{r[3]}" for r in rows], rotation=90, fontsize=6.2)
    a2.set_ylabel("Reduction at 50 requests (%)"); a2.set_xlabel("Instance (facilities / scenarios / seed identifier)"); a2.set_title("(c) Instance-level reduction at 50 requests", fontsize=9)
    a2.legend(handles=[Line2D([0], [0], marker="s", ls="", color=c, label=f"{n} facilities") for n, c in col.items()], frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(); save(fig, "Fig4_repeated_query")
    return dict(cross=int(cross), wins=int(sum(v > 0 for v in vals)), n=len(vals), median=float(np.median(vals)), min=float(min(vals)), max=float(max(vals)))

# ---------------------------------------------------------------- Fig 7: held-out costs by radius
def fig_empirical():
    d = json.load(open(RES / "phase131.json")); by = collections.defaultdict(list)
    for r in d["oos"]: by[r["radius"]].append(r["realized"])
    keys = ["0", "1/10", "3/10"]; lab = ["0", "0.1", "0.3"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    mean = [np.mean(by[k]) for k in keys]; mx = [np.max(by[k]) for k in keys]
    axs[0].bar(lab, mean, color=C["reg"]); axs[0].set_ylim(100, 130); axs[0].set_ylabel("Mean realised cost"); axs[0].set_xlabel("Ambiguity radius")
    for i, v in enumerate(mean): axs[0].text(i, v + 0.4, f"{v:.2f}", ha="center", fontsize=7.5)
    axs[0].set_title("(a) Average", fontsize=9)
    axs[1].bar(lab, mx, color=C["acc"]); axs[1].set_ylim(500, 620); axs[1].set_ylabel("Maximum realised cost"); axs[1].set_xlabel("Ambiguity radius")
    for i, v in enumerate(mx): axs[1].text(i, v + 2, f"{v:.0f}", ha="center", fontsize=7.5)
    axs[1].set_title("(b) Extreme", fontsize=9); fig.tight_layout(); save(fig, "Fig6_empirical_tradeoff")

# ---------------------------------------------------------------- Graphical abstract
def graphical_abstract():
    fig, ax = plt.subplots(figsize=(13.28, 5.6)); ax.axis("off"); ax.set_xlim(0, 13.28); ax.set_ylim(0, 5.6)
    def card(x, w, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, 0.5), w, 4.1, boxstyle="round,pad=0.03,rounding_size=0.18", fc=fc, ec=ec, lw=2))
        ax.text(x + w / 2, 4.2, title, ha="center", fontsize=17, fontweight="bold", color=ec)
        for i, s in enumerate(lines): ax.text(x + 0.25, 3.55 - 0.62 * i, s, fontsize=13.5, va="center")
    card(0.2, 3.9, "Question", ["A contextual robust model", "recommends one decision.", "Which smallest context change", "makes a chosen alternative", "acceptable (small regret)?"], "#EEF3F7", "#35566E")
    card(4.6, 4.1, "Method", ["Acceptance region: finite union", "of polyhedra", "Portable bounds give necessary", "inverse constraints", "Solver-free dual certificates"], "#E7F2EA", "#2D6A4F")
    card(9.2, 3.9, "Evidence", ["Globally minimum-distance", "explanations, exact arithmetic", "51.7% fewer recourse programs,", "52.1% fewer master problems", "Learned ranking: no extra gain"], "#FBEFE6", "#B5541C")
    for x in (4.14, 8.74): ax.add_patch(FancyArrowPatch((x, 2.55), (x + 0.42, 2.55), arrowstyle="-|>", mutation_scale=22, lw=2.6, color="#222"))
    ax.text(6.64, 0.12, "Certified counterfactual explanations for contextual Wasserstein distributionally robust optimization", ha="center", fontsize=12.5, style="italic")
    fig.savefig(OUT / "Graphical_Abstract.png", dpi=150, bbox_inches="tight", pad_inches=0.1); plt.close(fig)

if __name__ == "__main__":
    fig_architecture(); info = {"geometry": fig_geometry()}; fig_policy(); fig_structured()
    info["repeated"] = fig_repeated(); fig_empirical(); graphical_abstract()
    print(json.dumps(info, indent=1))
