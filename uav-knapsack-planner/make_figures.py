"""Draws the report figures from ./results/*.csv into ./results/figs/."""
import csv, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
F = os.path.join(D, "figs"); os.makedirs(F, exist_ok=True)
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C_OLD, C_NEW, C_OPT = "#C8553D", "#2E6F9E", "#555555"

# Fig 1: DP vs brute force run time
rows = rd("E1_dp_vs_bruteforce.csv")
g = defaultdict(lambda: {"dp": [], "bf": []})
for r in rows:
    n = int(r["n"]); g[n]["dp"].append(float(r["dp_s"]))
    if r["bf_s"] not in ("",):
        g[n]["bf"].append(60.0 if r["bf_timeout"] == "True" else float(r["bf_s"]))
ns = sorted(g)
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.plot(ns, [max(st.median(g[n]["dp"]), 1e-4) for n in ns], "o-", color=C_NEW, label="Exact DP with Pareto labels (median)")
nb = [n for n in ns if g[n]["bf"]]
ax.plot(nb, [max(st.median(g[n]["bf"]), 1e-4) for n in nb], "s-", color=C_OLD, label="Brute force, paper's baseline (median)")
ax.plot(nb, [max(g[n]["bf"]) for n in nb], "s:", color=C_OLD, alpha=.6, label="Brute force (worst seed; 60 s cap)")
ax.set_yscale("log"); ax.set_xlabel("number of points n"); ax.set_ylabel("seconds (log scale)")
ax.legend(frameon=False, fontsize=7.5); ax.set_title("Finding the true optimum", fontsize=9.5)
fig.savefig(os.path.join(F, "fig1_dp_vs_bf.png")); plt.close(fig)

# Fig 2: adversarial stream
rows = [r for r in rd("E2_adversarial.csv") if r["family"].startswith("stream (")]
K = [int(float(r["param"])) for r in rows]
fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.plot(K, [float(r["greedy_ratio"]) for r in rows], "o-", color=C_OLD, label="Paper's greedy ODP")
ax.plot(K, [float(r["threshold_ratio"]) for r in rows], "o-", color=C_NEW, label="Threshold ODP (ours)")
import math
L, U = 1 / 12, 100 / 11
ax.axhline(1 / (math.log(U / L) + 2), color=C_OPT, ls="--", lw=1, label="Guaranteed floor 1/(ln(U/L)+2), Theorem 3")
ax.set_ylim(0, 1); ax.set_xscale("log"); ax.minorticks_off(); ax.set_xticks(K); ax.set_xticklabels(K)
ax.set_xlabel("K (number of low then high tasks)"); ax.set_ylabel("reward / optimum")
ax.legend(frameon=False, fontsize=7.5); ax.set_title("Adversarial 'stream' instances", fontsize=9.5)
fig.savefig(os.path.join(F, "fig2_adversarial.png")); plt.close(fig)

# Fig 3: random-instance ratios (n=100)
rows = [r for r in rd("E3_random_ratios.csv") if r["n"] == "100"]
sc = ["none", "TA", "EU", "EoR", "TA+EU+EoR"]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
pos = range(len(sc))
d1 = [[float(r["odp_ratio_star"]) for r in rows if r["scenario"] == s] for s in sc]
d2 = [[float(r["thr_learned_ratio_star"]) for r in rows if r["scenario"] == s] for s in sc]
b1 = ax.boxplot(d1, positions=[p - .18 for p in pos], widths=.32, patch_artist=True)
b2 = ax.boxplot(d2, positions=[p + .18 for p in pos], widths=.32, patch_artist=True)
for b, c in ((b1, C_OLD), (b2, C_NEW)):
    for patch in b["boxes"]: patch.set(facecolor=c, alpha=.55, edgecolor=c)
    for k in ("medians",): [m.set(color="k") for m in b[k]]
ax.axhline(0.8, color=C_OPT, ls="--", lw=1)
ax.text(len(sc) - .55, 0.81, "paper's claimed 0.8", fontsize=7, ha="right", color=C_OPT)
ax.set_xticks(list(pos)); ax.set_xticklabels(sc); ax.set_ylim(0, 1.05)
ax.set_ylabel("reward / exact optimum"); ax.set_title("Random instances, n = 100 (20 seeds each)", fontsize=9.5)
ax.legend([b1["boxes"][0], b2["boxes"][0]], ["Paper's ODP", "Threshold ODP (learned bounds)"], frameon=False, fontsize=7.5, loc="lower left")
fig.savefig(os.path.join(F, "fig3_random.png")); plt.close(fig)

# Fig 4: distance violations
rows = rd("E4_distance_budget.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
for ax, s in zip(axs, ["none", "TA+EU+EoR"]):
    gs = [1.0, 0.9, 0.8, 0.7]
    fe = lambda gm: [r for r in rows if r["scenario"] == s and float(r["gamma"]) == gm and r["feasible"] == "True"]
    ax.plot(gs, [st.mean(float(r["odp_viol_pct"]) for r in rows if r["scenario"] == s and float(r["gamma"]) == gm) for gm in gs], "^-", color="#999", label="ODP (no distance check)")
    ax.plot(gs, [max([float(r["modp_viol_pct"]) for r in fe(gm)] or [float("nan")]) for gm in gs], "o-", color=C_OLD, label="Paper's MODP (worst run)")
    ax.plot(gs, [max([float(r["safe_viol_pct"]) for r in fe(gm)] or [float("nan")]) for gm in gs], "o-", color=C_NEW, label="Safe MODP (ours, worst run)")
    ax.invert_xaxis(); ax.set_xticks(gs); ax.set_xlabel("distance budget kc2 / ODP distance")
    ax.set_title(f"scenario: {s}", fontsize=9)
axs[0].set_ylabel("% over the distance budget")
axs[0].legend(frameon=False, fontsize=7)
fig.savefig(os.path.join(F, "fig4_distance.png")); plt.close(fig)

# Fig 5: run time
rows = rd("E5_runtime.csv")
fig, ax = plt.subplots(figsize=(4.4, 2.6))
ax.plot([int(r["n"]) for r in rows], [float(r["odp_ms"]) for r in rows], "o-", color=C_NEW)
ax.set_xlabel("number of points n"); ax.set_ylabel("ms per flight")
ax.set_title("Online planner run time (all constraints on)", fontsize=9.5)
fig.savefig(os.path.join(F, "fig5_runtime.png")); plt.close(fig)
print("figures written to", F)
