"""
Runs every experiment in the results report and writes CSV files and figures
to ./results/.  Usage:   python run_experiments.py         (about 10-15 min)
                         python run_experiments.py --quick (about 1 min)
"""
import csv, json, math, os, statistics as st, sys, time
import uavplan as U

QUICK = "--quick" in sys.argv
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

SCEN = {  # name: (use_angle, use_mu (weather), use_eor)
    "none": (False, False, False),
    "TA": (True, False, False),
    "EU": (False, True, False),
    "EoR": (False, False, True),
    "TA+EU+EoR": (True, True, True),
}


def inst(n, seed, sc, **kw):
    a, m, e = SCEN[sc]
    return U.make_instance(n=n, seed=seed, use_mu=m, use_eor=e, **kw), a


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


summary = {}

# ---------------------------------------------------------------- E1: exact DP vs brute force (idea C)
print("E1 exact DP vs brute force")
rows = []
sizes = [10, 20, 40, 60, 80, 100, 120] if not QUICK else [10, 20, 40]
for n in sizes:
    for seed in range(5 if not QUICK else 2):
        I, a = inst(n, seed, "TA+EU+EoR")
        t0 = time.perf_counter(); opt, nl = U.exact_opt(I, use_angle=a); t1 = time.perf_counter()
        bf = U.brute_force(I, use_angle=a, limit_s=60 if not QUICK else 5); t2 = time.perf_counter()
        rows.append(dict(n=n, seed=seed, dp_opt=round(opt, 3), dp_labels=nl, dp_s=round(t1 - t0, 4),
                         bf_opt="" if bf is None else round(bf, 3),
                         bf_s=round(t2 - t1, 4), bf_timeout=bf is None,
                         agree="" if bf is None else abs(bf - opt) < 1e-6))
        print(" ", rows[-1], flush=True)
for n in ([200, 400] if not QUICK else []):
    for seed in range(3):
        I, a = inst(n, seed, "TA+EU+EoR")
        t0 = time.perf_counter(); opt, nl = U.exact_opt(I, use_angle=a); t1 = time.perf_counter()
        rows.append(dict(n=n, seed=seed, dp_opt=round(opt, 3), dp_labels=nl, dp_s=round(t1 - t0, 4),
                         bf_opt="", bf_s="", bf_timeout="not run", agree=""))
        print(" ", rows[-1], flush=True)
write("E1_dp_vs_bruteforce.csv", rows)
summary["E1_agree_all"] = all(r["agree"] for r in rows if r["agree"] != "")
summary["E1_bf_compared"] = sum(1 for r in rows if r["agree"] != "")

# ---------------------------------------------------------------- E2: adversarial families (idea A, B)
print("E2 adversarial")
rows = []
for big in [100, 1000, 10000, 100000]:
    I = U.adversarial_two_task(big)
    g = U.plan(I, use_angle=False)["reward"]
    th = U.plan(I, use_angle=False, rule="threshold", L=4.0, U=5.0)["reward"]
    mr = U.plan(I, use_angle=False, rule="maxreward")["reward"]
    o = U.exact_opt(I, use_angle=False)[0]
    rows.append(dict(family="two-task", param=big, greedy=g, threshold=th, opt=o,
                     greedy_ratio=round(g / o, 4), threshold_ratio=round(th / o, 4),
                     random_mix_ratio=round((g + mr) / 2 / o, 4)))
for K in [5, 10, 20, 40, 80]:
    I = U.adversarial_stream(K)
    g = U.plan(I, use_angle=False)["reward"]
    th = U.plan(I, use_angle=False, rule="threshold", L=I["L"], U=I["U"])["reward"]
    o = U.exact_opt(I, use_angle=False, allow_skip=True)[0]
    rows.append(dict(family="stream (low=1, high=100)", param=K, greedy=g, threshold=th, opt=o,
                     greedy_ratio=round(g / o, 4), threshold_ratio=round(th / o, 4),
                     random_mix_ratio=round((g + U.plan(I, use_angle=False, rule="maxreward")["reward"]) / 2 / o, 4)))
for hi in [10, 100, 1000]:
    I = U.adversarial_stream(40, high=hi)
    g = U.plan(I, use_angle=False)["reward"]
    th = U.plan(I, use_angle=False, rule="threshold", L=I["L"], U=I["U"])["reward"]
    o = U.exact_opt(I, use_angle=False, allow_skip=True)[0]
    rows.append(dict(family="stream K=40, high/low", param=hi, greedy=g, threshold=th, opt=o,
                     greedy_ratio=round(g / o, 4), threshold_ratio=round(th / o, 4),
                     random_mix_ratio=round((g + U.plan(I, use_angle=False, rule="maxreward")["reward"]) / 2 / o, 4)))
for r in rows:
    print(" ", r)
write("E2_adversarial.csv", rows)

# ---------------------------------------------------------------- E3: random instances, ratio to OPT (A, B)
print("E3 random instances vs exact optimum")
rows = []
train = [inst(100, 1000 + s, "TA+EU+EoR")[0] for s in range(10)]
Lh, Uh = U.learn_bounds(train)
summary["learned_bounds"] = [Lh, Uh]
for n in ([60, 100] if not QUICK else [40]):
    for sc in SCEN:
        for seed in range(20 if not QUICK else 4):
            I, a = inst(n, seed, sc)
            opt = U.exact_opt(I, use_angle=a)[0]
            opt_s = U.exact_opt(I, use_angle=a, allow_skip=True)[0]
            if opt_s <= 0:
                continue
            g = U.plan(I, use_angle=a)["reward"]
            th = U.plan(I, use_angle=a, rule="threshold")["reward"]
            thl = U.plan(I, use_angle=a, rule="threshold", L=Lh, U=Uh)["reward"]
            rows.append(dict(n=n, scenario=sc, seed=seed, opt=round(opt, 2), opt_flyover=round(opt_s, 2),
                             odp=round(g, 2), thr_prior=round(th, 2), thr_learned=round(thl, 2),
                             odp_ratio=round(g / opt, 4) if opt > 0 else "",
                             odp_ratio_star=round(g / opt_s, 4),
                             thr_prior_ratio_star=round(th / opt_s, 4),
                             thr_learned_ratio_star=round(thl / opt_s, 4)))
write("E3_random_ratios.csv", rows)
agg = {}
for r in rows:
    k = (r["n"], r["scenario"])
    agg.setdefault(k, []).append(r)
E3 = []
for (n, sc), rs in agg.items():
    f = lambda key: [x[key] for x in rs if x[key] != ""]
    E3.append(dict(n=n, scenario=sc, runs=len(rs),
                   odp_mean=round(st.mean(f("odp_ratio")), 3), odp_min=round(min(f("odp_ratio")), 3),
                   odp_star_mean=round(st.mean(f("odp_ratio_star")), 3),
                   thr_prior_mean=round(st.mean(f("thr_prior_ratio_star")), 3),
                   thr_learned_mean=round(st.mean(f("thr_learned_ratio_star")), 3),
                   thr_learned_min=round(min(f("thr_learned_ratio_star")), 3)))
    print(" ", E3[-1])
write("E3_summary.csv", E3)

# ---------------------------------------------------------------- E4: distance budget, paper MODP vs safe MODP (D)
print("E4 distance budget")
rows = []
for sc in ["none", "TA+EU+EoR"]:
    for seed in range(10 if not QUICK else 3):
        I, a = inst(400 if not QUICK else 150, seed, sc)
        o = U.plan(I, use_angle=a)
        dsuf, _ = U.chain_suffix(I)
        R0 = dsuf[I["wps"][0].id]
        for gamma in [1.0, 0.9, 0.8, 0.7]:
            kc2 = gamma * o["dist"]
            m = U.plan(I, use_angle=a, kc2=kc2)
            s = U.plan(I, use_angle=a, kc2=kc2, safe=True)
            rows.append(dict(scenario=sc, seed=seed, gamma=gamma, kc2=round(kc2, 1),
                             feasible=R0 <= kc2 + 1e-9,
                             odp_reward=round(o["reward"], 1),
                             odp_viol_pct=round(max(0, o["dist"] / kc2 - 1) * 100, 2),
                             modp_reward=round(m["reward"], 1),
                             modp_viol_pct=round(max(0, m["dist"] / kc2 - 1) * 100, 2),
                             safe_reward=round(s["reward"], 1),
                             safe_viol_pct=round(max(0, s["dist"] / kc2 - 1) * 100, 2),
                             late=m["late"] + s["late"]))
write("E4_distance_budget.csv", rows)
E4 = []
for sc in ["none", "TA+EU+EoR"]:
    for gamma in [1.0, 0.9, 0.8, 0.7]:
        rs = [r for r in rows if r["scenario"] == sc and r["gamma"] == gamma]
        fe = [r for r in rs if r["feasible"]]
        E4.append(dict(scenario=sc, gamma=gamma, runs=len(rs), feasible=len(fe),
                       odp_viol_mean=round(st.mean(r["odp_viol_pct"] for r in rs), 2),
                       modp_viol_runs=sum(r["modp_viol_pct"] > 0 for r in fe),
                       modp_viol_max=round(max([r["modp_viol_pct"] for r in fe] or [0]), 2),
                       safe_viol_runs=sum(r["safe_viol_pct"] > 0 for r in fe),
                       safe_viol_max=round(max([r["safe_viol_pct"] for r in fe] or [0]), 2),
                       modp_reward_vs_odp=round(st.mean(r["modp_reward"] / r["odp_reward"] for r in fe if r["odp_reward"] > 0), 3) if fe else "",
                       safe_reward_vs_odp=round(st.mean(r["safe_reward"] / r["odp_reward"] for r in fe if r["odp_reward"] > 0), 3) if fe else "",
                       late=sum(r["late"] for r in rs)))
        print(" ", E4[-1])
write("E4_summary.csv", E4)

# ---------------------------------------------------------------- E5: online planner run time vs n
print("E5 runtime scaling")
rows = []
for n in ([400, 500, 600, 700, 800, 900, 1000, 1100] if not QUICK else [200, 400]):
    ts, steps, degs = [], [], []
    for seed in range(5 if not QUICK else 2):
        I, a = inst(n, seed, "TA+EU+EoR", radius=250)
        t0 = time.perf_counter(); r = U.plan(I, use_angle=a); ts.append(time.perf_counter() - t0)
        steps.append(r["steps"]); degs.append(sum(len(v) for v in I["adj"].values()) / n)
    rows.append(dict(n=n, odp_ms=round(1000 * st.mean(ts), 3), steps=round(st.mean(steps), 1),
                     avg_out_degree=round(st.mean(degs), 1)))
    print(" ", rows[-1])
write("E5_runtime.csv", rows)

with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("done", summary)
