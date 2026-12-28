# Online knapsack UAV path planner: rebuild and improvements

DAA course project. Rebuild of ODP / MODP from Wadhwa, Gupta & Madria,
*Robotics and Autonomous Systems* 204 (2026) 105560, plus four improvements:

* **C** `exact_opt()`: exact offline optimum, DP with Pareto labels on the flight DAG
* **D** `plan(..., kc2=..., safe=True)`: MODP whose distance check can never be violated
* **B** `plan(..., rule="threshold")`: threshold rule (Zhou, Chakrabarty & Lukose 2008)
* **A** `adversarial_two_task()`, `adversarial_stream()`: inputs where greedy ODP fails

## Run on GitHub
Every push runs the full experiments (GitHub Actions, about 15 min) and checks
the numbers against `reference_results/`. To run by hand: **Actions → UAV knapsack
experiments → Run workflow** (choose `full` or `quick`). Results and figures
are under the run's **Artifacts → results**.

## Run locally
```
cd uav-knapsack-planner
pip install matplotlib
python run_experiments.py        # or --quick
python make_figures.py
python compare_results.py        # full run only
```
Every modelling choice the paper leaves open is marked `# ASSUMPTION` in `uavplan.py`.

## New: online lookahead planner (`planners_v2.py`)
`plan2(I, use_angle, kc2=None, safe=False)` is a new **online** planner that sees
exactly what the paper's ODP sees at each step (the tasks reachable from the
current point, their weather and the next waypoint). Instead of taking the single
task with the best reward-per-second, it plans the best short tour through up to
4 of the 8 most promising visible tasks, flies only the first leg, then looks again.
Unknown legs inside the tour are estimated from the weather seen so far (25th
percentile); a small time penalty (beta = 0.5 x the average reward rate on offer)
stops it from spending too much time for too little reward.

* It never misses a deadline and, with `safe=True`, never breaks the distance budget:
  every real move is checked with exact times and distances, estimates only rank choices.
* Settings were tuned only on seeds 100-114; all reported numbers use seeds 0-19.

```
python run_v2_experiments.py      # or --quick ; writes results_v2/
python make_figures_v2.py
python compare_results.py results_v2 reference_results_v2
```

## Final methodology: SLR (`planners_v3.py`)
`plan3(I, use_angle, kc2=None, safe=True)` = **S**afe, stochastic **L**ookahead with a
th**R**eshold guard. On top of the v2 lookahead it adds:
* weather scenarios: unseen legs are scored over 5 quantiles of the weather seen so far,
  and a tour only earns the part that still reaches the waypoint in time;
* an edge check (a planned leg must be shorter than the edge radius);
* a ZCL threshold guard on the task actually serviced (worst-case safety net);
* a distance price that rises as the distance budget gets tight.

```
python run_v3_experiments.py      # E10-E14, about 12 min; --quick for 10 s
python make_figures_v3.py
python compare_results.py results_v3 reference_results_v3
```
Tuned on seeds 100-129 only; all reported numbers use seeds 0-19.
