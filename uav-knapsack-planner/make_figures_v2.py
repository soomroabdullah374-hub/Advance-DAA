"""Draws the lookahead-planner figures from ./results_v2/*.csv into ./results_v2/figs/."""
import csv, os, statistics as st
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2")
F = os.path.join(D, "figs"); os.makedirs(F, exist_ok=True)
rd = lambda n: list(csv.DictReader(open(os.path.join(D, n))))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
C_OLD, C_NEW = "#C8553D", "#2E6F9E"

# Fig 6: mean reward / optimum per scenario, one panel per n
S = rd("E6_summary.csv")
ns = sorted({int(r["n"]) for r in S})
fig, axes = plt.subplots(1, len(ns), figsize=(2.3 * len(ns) + 0.6, 2.9), sharey=True)
axes = axes if len(ns) > 1 else [axes]
for ax, n in zip(axes, ns):
    rs = [r for r in S if int(r["n"]) == n]
    xs = range(len(rs))
    ax.bar([x - 0.2 for x in xs], [float(r["paper_mean"]) for r in rs], 0.4, color=C_OLD, label="Paper's ODP (our rebuild)")
    ax.bar([x + 0.2 for x in xs], [float(r["lookahead_mean"]) for r in rs], 0.4, color=C_NEW, label="New lookahead planner")
    ax.set_xticks(list(xs)); ax.set_xticklabels([r["scenario"].replace("TA+EU+EoR", "all") for r in rs], rotation=40, fontsize=7.5)
    ax.set_ylim(0, 1.05); ax.axhline(1, color="#999", lw=.6, ls=":")
    ax.set_title(f"n = {n}", fontsize=9)
axes[0].set_ylabel("mean reward / exact optimum")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
fig.savefig(os.path.join(F, "fig6_lookahead_ratio.png")); plt.close(fig)

# Fig 7: per-instance scatter, paper ratio vs lookahead ratio
R = rd("E6_lookahead.csv")
fig, ax = plt.subplots(figsize=(3.4, 3.2))
for n, mk in zip(ns, "o^sD"):
    rs = [r for r in R if int(r["n"]) == n]
    ax.scatter([float(r["paper_ratio"]) for r in rs], [float(r["lookahead_ratio"]) for r in rs], s=9, marker=mk,
               alpha=.6, label=f"n={n}")
ax.plot([0, 1], [0, 1], color="#777", lw=.8, ls="--")
ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
ax.set_xlabel("paper's ODP: reward / optimum"); ax.set_ylabel("lookahead: reward / optimum")
ax.set_title("Above the line = lookahead better", fontsize=9); ax.legend(frameon=False, fontsize=7)
fig.savefig(os.path.join(F, "fig7_per_instance.png")); plt.close(fig)

# Fig 8: run time per flight
T = rd("E9_runtime.csv")
g = defaultdict(lambda: defaultdict(list))
for r in T:
    for k in ("paper_ms", "lookahead_ms_all", "lookahead_ms_none"):
        g[int(r["n"])][k].append(float(r[k]))
nt = sorted(g)
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.plot(nt, [st.mean(g[n]["paper_ms"]) for n in nt], "o-", color=C_OLD, label="Paper's ODP")
ax.plot(nt, [st.mean(g[n]["lookahead_ms_none"]) for n in nt], "s-", color=C_NEW, label="Lookahead (no constraints)")
ax.plot(nt, [st.mean(g[n]["lookahead_ms_all"]) for n in nt], "s--", color=C_NEW, alpha=.6, label="Lookahead (all constraints)")
ax.set_yscale("log"); ax.set_xlabel("number of points n"); ax.set_ylabel("ms per whole flight (log)")
ax.legend(frameon=False, fontsize=7.5); ax.set_title("Planning time", fontsize=9.5)
fig.savefig(os.path.join(F, "fig8_runtime.png")); plt.close(fig)
print("figures in", F)
