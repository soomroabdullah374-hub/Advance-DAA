"""
Experiments for the full methodology SLR (planners_v3.plan3) in the final paper.
Writes CSV files to ./results_v3/.
    python run_v3_experiments.py          (full, about 15-25 min)
    python run_v3_experiments.py --quick  (about 1 min)
Settings were tuned only on seeds 100-129; every number here uses test seeds 0-19.

E10 reward / exact optimum: paper ODP, threshold ODP, lookahead v2, SLR, and
    SLR with the true weather on unseen legs (diagnostic, not online)
E11 distance budget: paper MODP, safe MODP, safe lookahead v2, SLR
E12 adversarial families
E13 ablation: SLR with one component removed at a time (n = 100)
E14 running time per flight
"""
import csv, os, statistics as st, sys, time
import uavplan as U
import planners_v2 as V
import planners_v3 as W

QUICK = "--quick" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_v3")
os.makedirs(OUT, exist_ok=True)
SCEN = {"none": (False, False, False), "TA": (True, False, False), "EU": (False, True, False),
        "EoR": (False, False, True), "TA+EU+EoR": (True, True, True)}
SEEDS = range(20) if not QUICK else range(3)


def inst(n, seed, sc):
    a, m, e = SCEN[sc]
    return U.make_instance(n=n, seed=seed, use_mu=m, use_eor=e), a


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader(); w.writerows(rows)


def timed(fn):
    t0 = time.perf_counter(); r = fn(); return r, 1000 * (time.perf_counter() - t0)


# ------------------------------------------------------------------ E10
print("E10 main comparison")
P = {"paper": lambda I, a: U.plan(I, use_angle=a),
     "threshold": lambda I, a: U.plan(I, use_angle=a, rule="threshold"),
     "lookahead_v2": lambda I, a: V.plan2(I, use_angle=a),
     "slr": lambda I, a: W.plan3(I, use_angle=a),
     "slr_true_weather": lambda I, a: W.plan3(I, use_angle=a, clairvoyant=True)}
rows = []
for n in ([10, 20, 60, 100] if not QUICK else [10, 60]):
    for sc in SCEN:
        for seed in SEEDS:
            I, a = inst(n, seed, sc)
            opt = U.exact_opt(I, use_angle=a)[0]
            if opt <= 0:
                continue
            row = dict(n=n, scenario=sc, seed=seed, opt=round(opt, 3))
            for k, f in P.items():
                p, ms = timed(lambda: f(I, a))
                row[k + "_ratio"] = round(p["reward"] / opt, 4)
                row[k + "_late"] = p["late"]
                row[k + "_ms"] = round(ms, 2)
            rows.append(row)
write("E10_main.csv", rows)
S = []
for n in sorted({r["n"] for r in rows}):
    for sc in SCEN:
        rs = [r for r in rows if r["n"] == n and r["scenario"] == sc]
        if not rs:
            continue
        d = dict(n=n, scenario=sc, runs=len(rs))
        for k in P:
            d[k + "_mean"] = round(st.mean(r[k + "_ratio"] for r in rs), 3)
            d[k + "_worst"] = round(min(r[k + "_ratio"] for r in rs), 3)
        g = [r["slr_ratio"] - r["paper_ratio"] for r in rs]
        d.update(slr_wins=sum(x > 1e-9 for x in g), slr_losses=sum(x < -1e-9 for x in g),
                 late=sum(r[k + "_late"] for r in rs for k in P))
        S.append(d); print(" ", d, flush=True)
write("E10_summary.csv", S)

# ------------------------------------------------------------------ E11
print("E11 distance budget")
rows = []
n11 = 60 if not QUICK else 40
for sc in ["none", "EU", "TA+EU+EoR"]:
    for seed in SEEDS:
        I, a = inst(n11, seed, sc)
        o = U.plan(I, use_angle=a)
        R0 = U.chain_suffix(I)[0][I["wps"][0].id]
        for gamma in [0.9, 0.8, 0.7]:
            kc2 = gamma * o["dist"]
            if R0 > kc2 + 1e-9:
                continue
            opt = U.exact_opt(I, use_angle=a, kc2=kc2)[0]
            if opt <= 0:
                continue
            res = {"paper_modp": U.plan(I, use_angle=a, kc2=kc2),
                   "safe_modp": U.plan(I, use_angle=a, kc2=kc2, safe=True),
                   "lookahead_v2": V.plan2(I, use_angle=a, kc2=kc2, safe=True),
                   "slr": W.plan3(I, use_angle=a, kc2=kc2, safe=True)}
            row = dict(scenario=sc, seed=seed, gamma=gamma, kc2=round(kc2, 1), opt=round(opt, 3))
            for k, p in res.items():
                row[k + "_ratio"] = round(p["reward"] / opt, 4)
                row[k + "_over_pct"] = round(max(0, p["dist"] / kc2 - 1) * 100, 2)
                row[k + "_late"] = p["late"]
            rows.append(row)
write("E11_budget.csv", rows)
S = []
for sc in ["none", "EU", "TA+EU+EoR"]:
    for gamma in [0.9, 0.8, 0.7]:
        rs = [r for r in rows if r["scenario"] == sc and r["gamma"] == gamma]
        if not rs:
            continue
        d = dict(scenario=sc, gamma=gamma, runs=len(rs))
        for k in ["paper_modp", "safe_modp", "lookahead_v2", "slr"]:
            d[k + "_mean"] = round(st.mean(r[k + "_ratio"] for r in rs), 3)
            d[k + "_over_runs"] = sum(r[k + "_over_pct"] > 0 for r in rs)
            d[k + "_over_max"] = max(r[k + "_over_pct"] for r in rs)
        S.append(d); print(" ", d, flush=True)
write("E11_summary.csv", S)

# ------------------------------------------------------------------ E12
print("E12 adversarial")
rows = []
for big in [100, 1000, 10000]:
    I = U.adversarial_two_task(big); o = U.exact_opt(I, use_angle=False)[0]
    rows.append(dict(family="two-task", param=big,
                     paper=round(U.plan(I, use_angle=False)["reward"] / o, 4),
                     threshold=round(U.plan(I, use_angle=False, rule="threshold", L=4.0, U=5.0)["reward"] / o, 4),
                     lookahead_v2=round(V.plan2(I, use_angle=False)["reward"] / o, 4),
                     slr=round(W.plan3(I, use_angle=False, L=4.0, U=5.0)["reward"] / o, 4)))
for K in [5, 10, 20, 40, 80]:
    I = U.adversarial_stream(K); o = U.exact_opt(I, use_angle=False, allow_skip=True)[0]
    rows.append(dict(family="stream", param=K,
                     paper=round(U.plan(I, use_angle=False)["reward"] / o, 4),
                     threshold=round(U.plan(I, use_angle=False, rule="threshold", L=I["L"], U=I["U"])["reward"] / o, 4),
                     lookahead_v2=round(V.plan2(I, use_angle=False)["reward"] / o, 4),
                     slr=round(W.plan3(I, use_angle=False, L=I["L"], U=I["U"])["reward"] / o, 4)))
for r in rows:
    print(" ", r)
write("E12_adversarial.csv", rows)

# ------------------------------------------------------------------ E13
print("E13 ablation (n = 100)")
AB = {"SLR (full)": {}, "no weather scenarios": dict(scen=None), "no edge check": dict(edge_check=False),
      "no threshold guard": dict(guard=False), "no time price (beta=0)": dict(beta=0.0),
      "depth 1": dict(depth=1), "depth 2": dict(depth=2), "width 4": dict(width=4)}
rows = []
n13 = 100 if not QUICK else 60
for sc in SCEN:
    for seed in SEEDS:
        I, a = inst(n13, seed, sc)
        opt = U.exact_opt(I, use_angle=a)[0]
        if opt <= 0:
            continue
        row = dict(scenario=sc, seed=seed)
        for k, c in AB.items():
            row[k] = round(W.plan3(I, use_angle=a, **c)["reward"] / opt, 4)
        rows.append(row)
write("E13_ablation.csv", rows)
S = []
for k in AB:
    d = dict(variant=k)
    for sc in SCEN:
        d[sc] = round(st.mean(r[k] for r in rows if r["scenario"] == sc), 3)
    d["all"] = round(st.mean(r[k] for r in rows), 3)
    S.append(d); print(" ", d, flush=True)
write("E13_summary.csv", S)

# ------------------------------------------------------------------ E14
print("E14 runtime")
rows = []
for n in ([60, 100, 200, 400, 800] if not QUICK else [60, 200]):
    for seed in range(5 if not QUICK else 2):
        for sc in ["none", "TA+EU+EoR"]:
            I, a = inst(n, seed, sc)
            p, tp = timed(lambda: U.plan(I, use_angle=a))
            s, ts = timed(lambda: W.plan3(I, use_angle=a))
            rows.append(dict(n=n, seed=seed, scenario=sc, paper_ms=round(tp, 2), slr_ms=round(ts, 2),
                             steps=s["steps"], slr_ms_per_step=round(ts / max(1, s["steps"]), 3)))
write("E14_runtime.csv", rows)
for n in sorted({r["n"] for r in rows}):
    rs = [r for r in rows if r["n"] == n]
    print(f"  n={n} paper {st.mean(r['paper_ms'] for r in rs):.2f} ms  slr {st.mean(r['slr_ms'] for r in rs):.1f} ms")
print("done")
