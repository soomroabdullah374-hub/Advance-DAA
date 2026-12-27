"""
Experiments for the new online lookahead planner (planners_v2.py).
Writes CSV files to ./results_v2/.
    python run_v2_experiments.py          (full, about 15-25 min)
    python run_v2_experiments.py --quick  (about 1-2 min)

Test instances are seeds 0-19 (the same seeds as the earlier report).
The lookahead settings were tuned ONLY on seeds 100-114, never on these.

E6  reward / exact optimum on random graphs: paper ODP vs lookahead
E7  distance budget (MODP): paper MODP vs safe greedy vs safe lookahead
E8  adversarial families from the earlier report
E9  running time per flight vs number of points
"""
import csv, os, statistics as st, sys, time
import uavplan as U
import planners_v2 as V

QUICK = "--quick" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v2")
os.makedirs(OUT, exist_ok=True)
LA = dict(score="rh", depth=4, width=8, mu_mode="q25", beta=0.5, lam_mode="rate")   # final setting (tuned on seeds 100-114)
SCEN = {"none": (False, False, False), "TA": (True, False, False), "EU": (False, True, False),
        "EoR": (False, False, True), "TA+EU+EoR": (True, True, True)}
SEEDS = range(20) if not QUICK else range(4)


def inst(n, seed, sc):
    a, m, e = SCEN[sc]
    return U.make_instance(n=n, seed=seed, use_mu=m, use_eor=e), a


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def timed(fn):
    t0 = time.perf_counter(); r = fn(); return r, time.perf_counter() - t0


# ------------------------------------------------------------------ E6
print("E6 lookahead vs paper ODP vs exact optimum")
rows = []
for n in ([10, 20, 60, 100] if not QUICK else [10, 60]):
    for sc in SCEN:
        for seed in SEEDS:
            I, a = inst(n, seed, sc)
            opt = U.exact_opt(I, use_angle=a)[0]
            if opt <= 0:
                continue
            p, tp = timed(lambda: U.plan(I, use_angle=a))
            l, tl = timed(lambda: V.plan2(I, use_angle=a, **LA))
            rows.append(dict(n=n, scenario=sc, seed=seed, opt=round(opt, 3),
                             paper=round(p["reward"], 3), lookahead=round(l["reward"], 3),
                             paper_ratio=round(p["reward"] / opt, 4), lookahead_ratio=round(l["reward"] / opt, 4),
                             paper_late=p["late"], lookahead_late=l["late"],
                             paper_ms=round(1000 * tp, 2), lookahead_ms=round(1000 * tl, 2)))
write("E6_lookahead.csv", rows)
E6 = []
for n in sorted({r["n"] for r in rows}):
    for sc in SCEN:
        rs = [r for r in rows if r["n"] == n and r["scenario"] == sc]
        if not rs:
            continue
        d = [r["lookahead_ratio"] - r["paper_ratio"] for r in rs]
        E6.append(dict(n=n, scenario=sc, runs=len(rs),
                       paper_mean=round(st.mean(r["paper_ratio"] for r in rs), 3),
                       lookahead_mean=round(st.mean(r["lookahead_ratio"] for r in rs), 3),
                       gain_points=round(100 * st.mean(d), 1),
                       paper_worst=round(min(r["paper_ratio"] for r in rs), 3),
                       lookahead_worst=round(min(r["lookahead_ratio"] for r in rs), 3),
                       wins=sum(x > 1e-9 for x in d), ties=sum(abs(x) <= 1e-9 for x in d),
                       losses=sum(x < -1e-9 for x in d),
                       late=sum(r["paper_late"] + r["lookahead_late"] for r in rs),
                       paper_ms=round(st.mean(r["paper_ms"] for r in rs), 2),
                       lookahead_ms=round(st.mean(r["lookahead_ms"] for r in rs), 2)))
        print(" ", E6[-1], flush=True)
write("E6_summary.csv", E6)

# ------------------------------------------------------------------ E7
print("E7 distance budget")
rows = []
n7 = 60 if not QUICK else 40
for sc in ["none", "TA+EU+EoR"]:
    for seed in SEEDS:
        I, a = inst(n7, seed, sc)
        o = U.plan(I, use_angle=a)
        R0 = U.chain_suffix(I)[0][I["wps"][0].id]
        for gamma in [0.9, 0.8, 0.7]:
            kc2 = gamma * o["dist"]
            if R0 > kc2 + 1e-9:
                continue                                 # no plan can meet this budget
            opt = U.exact_opt(I, use_angle=a, kc2=kc2)[0]
            if opt <= 0:
                continue
            m = U.plan(I, use_angle=a, kc2=kc2)
            s = U.plan(I, use_angle=a, kc2=kc2, safe=True)
            l = V.plan2(I, use_angle=a, kc2=kc2, safe=True, **LA)
            rows.append(dict(scenario=sc, seed=seed, gamma=gamma, kc2=round(kc2, 1), opt=round(opt, 3),
                             paper_modp_ratio=round(m["reward"] / opt, 4),
                             paper_modp_over_pct=round(max(0, m["dist"] / kc2 - 1) * 100, 2),
                             safe_greedy_ratio=round(s["reward"] / opt, 4),
                             safe_greedy_over_pct=round(max(0, s["dist"] / kc2 - 1) * 100, 2),
                             safe_lookahead_ratio=round(l["reward"] / opt, 4),
                             safe_lookahead_over_pct=round(max(0, l["dist"] / kc2 - 1) * 100, 2),
                             late=m["late"] + s["late"] + l["late"]))
write("E7_budget.csv", rows)
E7 = []
for sc in ["none", "TA+EU+EoR"]:
    for gamma in [0.9, 0.8, 0.7]:
        rs = [r for r in rows if r["scenario"] == sc and r["gamma"] == gamma]
        if not rs:
            continue
        E7.append(dict(scenario=sc, gamma=gamma, runs=len(rs),
                       paper_modp_over_runs=sum(r["paper_modp_over_pct"] > 0 for r in rs),
                       paper_modp_over_max=max(r["paper_modp_over_pct"] for r in rs),
                       safe_greedy_over_runs=sum(r["safe_greedy_over_pct"] > 0 for r in rs),
                       safe_lookahead_over_runs=sum(r["safe_lookahead_over_pct"] > 0 for r in rs),
                       safe_greedy_mean=round(st.mean(r["safe_greedy_ratio"] for r in rs), 3),
                       safe_lookahead_mean=round(st.mean(r["safe_lookahead_ratio"] for r in rs), 3),
                       safe_greedy_worst=round(min(r["safe_greedy_ratio"] for r in rs), 3),
                       safe_lookahead_worst=round(min(r["safe_lookahead_ratio"] for r in rs), 3),
                       late=sum(r["late"] for r in rs)))
        print(" ", E7[-1], flush=True)
write("E7_summary.csv", E7)

# ------------------------------------------------------------------ E8
print("E8 adversarial families")
rows = []
for big in [100, 1000, 10000]:
    I = U.adversarial_two_task(big)
    o = U.exact_opt(I, use_angle=False)[0]
    g = U.plan(I, use_angle=False)["reward"]; l = V.plan2(I, use_angle=False, **LA)["reward"]
    rows.append(dict(family="two-task", param=big, paper_ratio=round(g / o, 4), lookahead_ratio=round(l / o, 4), threshold_ratio=""))
for K in [5, 10, 20, 40]:
    I = U.adversarial_stream(K)
    o = U.exact_opt(I, use_angle=False, allow_skip=True)[0]
    g = U.plan(I, use_angle=False)["reward"]; l = V.plan2(I, use_angle=False, **LA)["reward"]
    th = U.plan(I, use_angle=False, rule="threshold", L=I["L"], U=I["U"])["reward"]
    rows.append(dict(family="stream", param=K, paper_ratio=round(g / o, 4), lookahead_ratio=round(l / o, 4),
                     threshold_ratio=round(th / o, 4)))
for r in rows:
    print(" ", r)
write("E8_adversarial.csv", rows)

# ------------------------------------------------------------------ E9
print("E9 runtime")
rows = []
for n in ([60, 100, 200, 400, 800] if not QUICK else [60, 200]):
    for seed in range(5 if not QUICK else 2):
        I, a = inst(n, seed, "TA+EU+EoR")
        p, tp = timed(lambda: U.plan(I, use_angle=a))
        l, tl = timed(lambda: V.plan2(I, use_angle=a, **LA))
        I0, a0 = inst(n, seed, "none")
        l0, tl0 = timed(lambda: V.plan2(I0, use_angle=a0, **LA))
        rows.append(dict(n=n, seed=seed, paper_ms=round(1000 * tp, 2), lookahead_ms_all=round(1000 * tl, 2),
                         lookahead_ms_none=round(1000 * tl0, 2), steps=l["steps"],
                         lookahead_ms_per_step=round(1000 * max(tl, tl0) / max(1, min(l["steps"], l0["steps"])), 3)))
write("E9_runtime.csv", rows)
for n in sorted({r["n"] for r in rows}):
    rs = [r for r in rows if r["n"] == n]
    print(f"  n={n} paper {st.mean(r['paper_ms'] for r in rs):.2f} ms  lookahead "
          f"{st.mean(r['lookahead_ms_all'] for r in rs):.2f}/{st.mean(r['lookahead_ms_none'] for r in rs):.2f} ms")
print("done")
