"""Draws the final-paper figures from ./results_v3/*.csv into ./results_v3/figs/."""
import csv, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v3")
F = os.path.join(D, "figs"); os.makedirs(F, exist_ok=True)
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "font.family": "serif"})
COL = {"paper": "#C8553D", "lookahead_v2": "#8FB8DE", "slr": "#1F4E79", "slr_true_weather": "#999999",
       "safe_modp": "#E0A458", "paper_modp": "#C8553D"}
LAB = {"paper": "Paper ODP (rebuild)", "lookahead_v2": "Lookahead (v2)", "slr": "SLR (proposed)",
       "slr_true_weather": "SLR, true weather (oracle)", "safe_modp": "Safe greedy MODP", "paper_modp": "Paper MODP"}
SC = ["none", "TA", "EU", "EoR", "TA+EU+EoR"]
short = lambda s: s.replace("TA+EU+EoR", "all")

# Fig A: main comparison, n = 60 and 100
S = rd("E10_summary.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
ks = ["paper", "lookahead_v2", "slr", "slr_true_weather"]
for ax, n in zip(axes, ["60", "100"]):
    rs = {r["scenario"]: r for r in S if r["n"] == n}
    for j, k in enumerate(ks):
        ax.bar([i + (j - 1.5) * 0.2 for i in range(len(SC))], [float(rs[s][k + "_mean"]) for s in SC], 0.2,
               color=COL[k], label=LAB[k])
    ax.set_xticks(range(len(SC))); ax.set_xticklabels([short(s) for s in SC])
    ax.set_ylim(0, 1.0); ax.set_title(f"n = {n}"); ax.axhline(0.8, color="#555", lw=.6, ls=":")
axes[0].set_ylabel("mean reward / exact optimum")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.08))
fig.savefig(os.path.join(F, "figA_main.png")); plt.close(fig)

# Fig B: distance budget
S = rd("E11_summary.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.4))
lab = [f"{short(r['scenario'])}\nγ={r['gamma']}" for r in S]
ks = ["safe_modp", "lookahead_v2", "slr"]
for j, k in enumerate(ks):
    ax.bar([i + (j - 1) * 0.27 for i in range(len(S))], [float(r[k + "_mean"]) for r in S], 0.27, color=COL[k], label=LAB[k])
ax.set_xticks(range(len(S))); ax.set_xticklabels(lab, fontsize=6)
ax.set_ylabel("reward / constrained optimum"); ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13))
fig.savefig(os.path.join(F, "figB_budget.png")); plt.close(fig)

# Fig C: ablation
S = rd("E13_summary.csv")
fig, ax = plt.subplots(figsize=(3.4, 2.3))
v = [float(r["all"]) for r in S]
ax.barh(range(len(S)), v, color=["#1F4E79"] + ["#8FB8DE"] * (len(S) - 1))
ax.set_yticks(range(len(S))); ax.set_yticklabels([r["variant"] for r in S], fontsize=6.5); ax.invert_yaxis()
for i, x in enumerate(v):
    ax.text(x + 0.005, i, f"{x:.3f}", va="center", fontsize=6)
ax.set_xlim(0.5, 0.85); ax.set_xlabel("mean reward / optimum (n = 100, all scenarios)")
fig.savefig(os.path.join(F, "figC_ablation.png")); plt.close(fig)

# Fig D: runtime
T = rd("E14_runtime.csv")
g = defaultdict(lambda: defaultdict(list))
for r in T:
    g[int(r["n"])]["paper"].append(float(r["paper_ms"])); g[int(r["n"])]["slr"].append(float(r["slr_ms"]))
ns = sorted(g)
fig, ax = plt.subplots(figsize=(3.4, 2.2))
for k, m in [("paper", "o-"), ("slr", "s-")]:
    ax.plot(ns, [st.mean(g[n][k]) for n in ns], m, color=COL[k], label=LAB[k], ms=3.5)
ax.set_yscale("log"); ax.set_xlabel("number of points n"); ax.set_ylabel("ms per whole flight (log)")
ax.legend(frameon=False, fontsize=6.5)
fig.savefig(os.path.join(F, "figD_runtime.png")); plt.close(fig)
print("figures in", F)
