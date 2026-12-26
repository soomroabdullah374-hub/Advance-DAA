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
