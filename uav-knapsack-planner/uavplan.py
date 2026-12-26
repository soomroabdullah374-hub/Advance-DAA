"""
uavplan.py - rebuild of ODP / MODP (Wadhwa, Gupta, Madria, Robotics and
Autonomous Systems 204 (2026) 105560) plus four improvements:

  C  exact_opt()        exact offline optimum by DP with Pareto labels on the
                        flight DAG (replaces exponential brute force)
  D  plan(..., safe=True)  MODP with a provably safe return-distance check
                        (replaces the paper's adaptive-alpha guess)
  B  plan(..., rule="threshold")  threshold-based online rule in the style of
                        Zhou, Chakrabarty & Lukose (WINE 2008)
  A  adversarial_*()    instance families on which the paper's greedy ODP
                        earns an arbitrarily small fraction of the optimum

Pure Python 3 (standard library only). Every modelling choice the paper does
not specify is marked  # ASSUMPTION.
"""
import math, random, time

TAU = 60.0                                                  # paper Sec. 3
EOR_VALUES = [0.05, 0.10, 0.15, 0.20, 0.40, 0.50, 0.60, 1.00]  # paper Table 1
MU_VALUES = [0.95, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50, 0.40, 0.00]  # Table 2
EPS = 1e-9


class Node:
    __slots__ = ("id", "x", "y", "z", "wp", "r", "tc", "eor", "ts")

    def __init__(s, i, x, y, z, wp=False):
        s.id, s.x, s.y, s.z, s.wp = i, x, y, z, wp
        s.r, s.tc, s.eor, s.ts = 0.0, 0.0, 1.0, None


def dist(a, b):
    """Paper: horizontal Euclidean distance + |altitude difference|."""
    return math.hypot(a.x - b.x, a.y - b.y) + abs(a.z - b.z)


def angle(a, b, c):
    """Algorithm 4: turn angle at b when flying a -> b -> c (0 if no a)."""
    if a is None:
        return 0.0
    ab = (b.x - a.x, b.y - a.y, b.z - a.z)
    bc = (c.x - b.x, c.y - b.y, c.z - b.z)
    na = math.sqrt(sum(v * v for v in ab))
    nb = math.sqrt(sum(v * v for v in bc))
    if na < EPS or nb < EPS:
        return 0.0
    cos = sum(p * q for p, q in zip(ab, bc)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def in_nfz(p, nfzs):
    """Algorithm 3 (with the square root the paper's line 4 leaves out)."""
    return any(lo <= p.z <= hi and math.hypot(p.x - xa, p.y - ya) <= rad
               for (xa, ya, rad, lo, hi) in nfzs)


# ----------------------------------------------------------------- instances
def make_instance(n=10, seed=0, wp_frac=0.1, speed=5.0, radius=400,
                  use_eor=True, use_mu=True, slack=2.0, n_nfz=2):
    """Random instance in the paper's 1500x800 px canvas (Sec. 6)."""
    rnd = random.Random(seed)
    nodes = [Node(i, rnd.uniform(10, 1400), rnd.uniform(10, 700),
                  rnd.uniform(3, 17)) for i in range(n)]
    nodes.sort(key=lambda v: v.x)          # ASSUMPTION: source = min x, dest = max x,
    for i, v in enumerate(nodes):          # edges point to larger x (so the graph is a DAG)
        v.id = i
    k = max(0, int(round(wp_frac * n)) - 2)
    mids = rnd.sample(nodes[1:-1], k) if k else []
    wps = sorted([nodes[0], nodes[-1]] + mids, key=lambda v: v.x)
    for w in wps:
        w.wp = True
    for v in nodes:
        if not v.wp:
            v.r = float(rnd.randint(100, 1000))          # paper: 100..1000
            v.tc = rnd.uniform(1.0, 10.0)                # ASSUMPTION: paper says 100-1000 s,
            v.eor = rnd.choice(EOR_VALUES) if use_eor else 1.0   # rescaled to our canvas speed
    adj = {v.id: [u.id for u in nodes if u.x > v.x and dist(v, u) <= radius]
           for v in nodes}                                # ASSUMPTION: forward edges in a radius
    nxt = next_waypoint_map(nodes, wps)
    for v in nodes:                     # ASSUMPTION: every node can fly straight to its
        w = nxt[v.id]                   # next waypoint (paper: "there is a path from each
        if w is not None and w.id not in adj[v.id]:      # task point to the destination")
            adj[v.id].append(w.id)
    mu = {(a, b): (rnd.choice(MU_VALUES[3:]) if use_mu else 0.0)
          for a in adj for b in adj[a]}                 # ASSUMPTION: mu <= 0.8
    for a, b in zip(wps, wps[1:]):
        mu[(a.id, b.id)] = 0.0          # ASSUMPTION: the planned trajectory leg is flyable
    t = 0.0
    wps[0].ts = 0.0
    for a, b in zip(wps, wps[1:]):      # ASSUMPTION: deadline = slack x straight flight time
        t += slack * dist(a, b) / speed + 20.0
        b.ts = t
    nfz = []
    for _ in range(n_nfz):              # ASSUMPTION: cylinders of radius 40-90 px
        c = (rnd.uniform(150, 1250), rnd.uniform(80, 620), rnd.uniform(40, 90), 0.0, 20.0)
        if not any(in_nfz(w, [c]) for w in wps):
            nfz.append(c)
    return dict(nodes=nodes, adj=adj, mu=mu, wps=wps, nfz=nfz, speed=speed,
                nxt=nxt, radius=radius)


def next_waypoint_map(nodes, wps):
    """For every node: the first waypoint strictly to its right (None for dest)."""
    out = {}
    for v in nodes:
        out[v.id] = next((w for w in wps if w.x > v.x + EPS), None)
    return out


def ttime(I, a, b):
    """Travel time a -> b: distance / (speed * (1 - mu))."""
    eff = I["speed"] * (1.0 - I["mu"].get((a.id, b.id), 0.0))
    return dist(a, b) / max(eff, EPS)


def chain_suffix(I):
    """Distance and time from each waypoint to the destination along the
    waypoint chain.  Because dist() is a metric, the direct waypoint-to-waypoint
    leg is a shortest path, so this suffix sum IS the reverse shortest-path
    distance (what a reverse Dijkstra would return on this graph)."""
    wps = I["wps"]
    dsuf, tsuf = {wps[-1].id: 0.0}, {wps[-1].id: 0.0}
    for a, b in zip(reversed(wps[:-1]), reversed(wps[1:])):
        dsuf[a.id] = dist(a, b) + dsuf[b.id]
        tsuf[a.id] = ttime(I, a, b) + tsuf[b.id]
    return dsuf, tsuf


def safe_return(I, dsuf):
    """R(v): distance of the guaranteed fallback route v -> next waypoint ->
    ... -> destination.  O(V) after the O(#waypoints) suffix pass."""
    R = {}
    for v in I["nodes"]:
        w = I["nxt"][v.id]
        R[v.id] = 0.0 if w is None else dist(v, w) + dsuf[w.id]
    return R


def eff_bounds(I, r_rng=(100, 1000), tc_rng=(1.0, 10.0), mu_max=0.8):
    """Prior bounds [L, U] on efficiency, from the GENERATOR's ranges only
    (no peeking at the instance): the 'known L and U' assumption of ZCL."""
    reach_max = I["radius"] / (I["speed"] * (1 - mu_max))
    L = r_rng[0] * min(EOR_VALUES) / (tc_rng[1] + reach_max)
    U = r_rng[1] * 1.0 / (tc_rng[0] + 1.0)
    return L, U


# ----------------------------------------------------------------- online planners
def plan(I, use_angle=True, kc2=None, safe=False, rule="greedy",
         L=None, U=None, alpha_max=2.0, log=None):
    """One online flight.

    rule="greedy"    : the paper's choice (max reward*EoR / (tc + reach time)).
    rule="maxreward" : pick the largest reward (used for the randomized mix:
                       run greedy or maxreward with probability 1/2 each).
    rule="threshold" : improvement B; service a task only if its efficiency
                       >= psi(z), z = fraction of the service budget used;
                       otherwise fly over the nearest feasible task without
                       stopping (keeps exploring instead of leaving the segment).
    kc2=None         : ODP (time only).  kc2 given: MODP.
    safe=False       : paper's distance test  travelled + d(x,tp) + alpha*euclid(tp,d) <= kc2
    safe=True        : improvement D: travelled + d(x,tp) + R(tp) <= kc2
    """
    N, adj, wps, nxt = I["nodes"], I["adj"], I["wps"], I["nxt"]
    dest = wps[-1]
    dsuf, tsuf = chain_suffix(I)
    R = safe_return(I, dsuf) if safe else None
    slack_total = max(dest.ts - tsuf[wps[0].id], EPS)   # time free for tasks
    if rule == "threshold":
        if L is None or U is None:
            L, U = eff_bounds(I)
        base = U * math.e / L
    x, prev, t, travelled, reward, used = wps[0], None, 0.0, 0.0, 0.0, 0.0
    path, serviced, late = [x.id], [], 0
    steps = 0
    while x is not dest:
        steps += 1
        w = nxt[x.id]
        best, best_eff, near, near_t = None, -1.0, None, float("inf")
        if rule == "threshold":
            z = used / slack_total
            psi = (L / math.e) * base ** z if z <= 1 else float("inf")
        for j in adj[x.id]:
            u = N[j]
            if u.wp or u.x >= w.x - EPS:
                continue
            if use_angle and angle(prev, x, u) > TAU:
                continue
            if in_nfz(u, I["nfz"]):
                continue
            tr, tw = ttime(I, x, u), ttime(I, u, w)
            if kc2 is not None:
                if safe:
                    if travelled + dist(x, u) + R[u.id] > kc2 + EPS:
                        continue
                else:
                    alpha = alpha_max if travelled < EPS else min(kc2 / travelled, alpha_max)
                    if travelled + dist(x, u) + alpha * dist(u, dest) > kc2 + EPS:
                        continue        # ASSUMPTION: alpha capped (paper's is infinite at start)
            if t + tr + tw <= w.ts + EPS and tr < near_t:
                near, near_t = u, tr                  # candidate for a fly-over move
            if t + tr + u.tc + tw > w.ts + EPS:
                continue                              # cannot service and still make w
            e = u.r * u.eor / (u.tc + tr)
            if log is not None:
                log.append(e)
            if rule == "threshold" and e < psi:
                continue
            if rule == "maxreward":
                e = u.r * u.eor                       # score by reward alone
            if e > best_eff:
                best, best_eff = u, e
        if best is not None:
            t += ttime(I, x, best) + best.tc
            used += best.tc
            reward += best.r * best.eor
            serviced.append(best.id)
            nxt_node = best
        elif rule == "threshold" and near is not None:
            t += ttime(I, x, near)                    # fly over without stopping
            nxt_node = near
        else:
            t += ttime(I, x, w)                       # fallback: straight to waypoint
            nxt_node = w
        travelled += dist(x, nxt_node)
        prev, x = x, nxt_node
        path.append(x.id)
        if x.wp and t > x.ts + 1e-6:
            late += 1
    return dict(reward=reward, path=path, serviced=serviced, time=t,
                dist=travelled, late=late, steps=steps)


def learn_bounds(train_instances, lo_q=0.05, hi_q=0.95, **kw):
    """Estimate [L, U] from efficiencies seen on TRAINING instances (different
    seeds from the test set): a simple data-driven version of idea G."""
    seen = []
    for I in train_instances:
        plan(I, log=seen, **kw)
    seen.sort()
    q = lambda f: seen[min(len(seen) - 1, int(f * len(seen)))]
    return q(lo_q), q(hi_q)


# ----------------------------------------------------------------- exact optimum (C)
def _moves(I, v, prev, t, use_angle, allow_skip):
    """All moves the offline optimum may make from v (same rules as plan())."""
    N, adj, nxt = I["nodes"], I["adj"], I["nxt"]
    w = nxt[v.id]
    out = []
    tw_direct = ttime(I, v, w)
    if t + tw_direct <= w.ts + EPS:
        out.append((w, tw_direct, 0.0))               # go to waypoint
    for j in adj[v.id]:
        u = N[j]
        if u.wp or u.x >= w.x - EPS:
            continue
        if use_angle and angle(prev, v, u) > TAU:
            continue
        if in_nfz(u, I["nfz"]):
            continue
        tr, tw = ttime(I, v, u), ttime(I, u, w)
        if t + tr + u.tc + tw <= w.ts + EPS:
            out.append((u, tr + u.tc, u.r * u.eor))   # service u
        if allow_skip and t + tr + tw <= w.ts + EPS:
            out.append((u, tr, 0.0))                  # fly over u
    return out


def exact_opt(I, use_angle=True, kc2=None, allow_skip=False):
    """Improvement C: exact offline optimum.

    The flight graph is a DAG (edges go to larger x), so we can process
    nodes left to right.  A state is (current node, previous node) because the
    turning angle depends on the previous node.  Each state keeps only its
    Pareto-optimal labels (time, distance, reward): a label is dropped when
    another one is no slower, no longer and earns at least as much.  This is
    exact (no rounding of continuous time, which the paper gave as a reason
    DP could not be used) and far faster than enumerating every path.
    """
    N, wps = I["nodes"], I["wps"]
    dest = wps[-1]
    order = sorted(N, key=lambda v: v.x)
    labels = {(wps[0].id, None): [(0.0, 0.0, 0.0)]}
    by_node = {wps[0].id: [None]}
    best = -1.0
    n_labels = 0
    for v in order:
        for p in by_node.get(v.id, []):
            L = labels.pop((v.id, p), [])
            n_labels += len(L)
            prev = N[p] if p is not None else None
            if v is dest:
                for (t, d, r) in L:
                    if kc2 is None or d <= kc2 + EPS:
                        best = max(best, r)
                continue
            for (t, d, r) in L:
                for (u, dt, dr) in _moves(I, v, prev, t, use_angle, allow_skip):
                    nd = d + dist(v, u)
                    if kc2 is not None and nd + dist(u, dest) > kc2 + EPS:
                        continue                      # metric lower bound prune
                    key = (u.id, v.id)
                    if key not in labels:
                        labels[key] = []
                        by_node.setdefault(u.id, []).append(v.id)
                    _insert(labels[key], (t + dt, nd, r + dr), kc2 is not None)
    return best, n_labels


def _insert(front, lab, use_d):
    t, d, r = lab
    for (t2, d2, r2) in front:
        if t2 <= t + EPS and r2 >= r - EPS and (not use_d or d2 <= d + EPS):
            return                                   # dominated
    front[:] = [q for q in front
                if not (t <= q[0] + EPS and r >= q[2] - EPS and (not use_d or d <= q[1] + EPS))]
    front.append(lab)


def brute_force(I, use_angle=True, kc2=None, allow_skip=False, limit_s=None):
    """The paper's baseline: enumerate every s->d path (exponential)."""
    wps, dest = I["wps"], I["wps"][-1]
    best = [-1.0]
    start = time.time()

    class Timeout(Exception):
        pass

    def dfs(v, prev, t, d, r):
        if limit_s and time.time() - start > limit_s:
            raise Timeout
        if v is dest:
            if kc2 is None or d <= kc2 + EPS:
                best[0] = max(best[0], r)
            return
        for (u, dt, dr) in _moves(I, v, prev, t, use_angle, allow_skip):
            dfs(u, v, t + dt, d + dist(v, u), r + dr)
    try:
        dfs(wps[0], None, 0.0, 0.0, 0.0)
    except Timeout:
        return None
    return best[0]


# ----------------------------------------------------------------- adversarial (A)
def adversarial_two_task(big=1000.0):
    """Two visible tasks.  Greedy takes the tiny one with slightly higher
    efficiency and can no longer afford the big one.  ratio -> 0 as big grows."""
    s = Node(0, 0, 0, 0, True); a = Node(1, 10, 0, 0); b = Node(2, 10, 5, 0)
    d = Node(3, 40, 0, 0, True)
    tb = big / 4.7 - 2.24                      # make eff(b) about 4.7
    a.r, a.tc = 10.0, 0.1                      # eff(a) = 10 / 2.1 = 4.76
    b.r, b.tc = big, tb
    s.ts = 0.0
    d.ts = 2.0 + tb + 0.5 + 6.5                # enough for b alone, not a then b
    nodes = [s, a, b, d]
    I = dict(nodes=nodes, adj={0: [1, 2, 3], 1: [3], 2: [3], 3: []}, mu={},
             wps=[s, d], nfz=[], speed=5.0, radius=50)
    I["nxt"] = next_waypoint_map(nodes, [s, d])
    return I


def adversarial_stream(K=10, low=1.0, high=100.0, window=2, tc=10.0):
    """The classic online-knapsack adversary on a flight line.
    2K tasks in a row; the first K are low value, the last K high value; the
    drone only sees the next `window` tasks; time allows servicing K tasks.
    Greedy fills its budget with low tasks before the high ones appear."""
    s = Node(0, 0, 0, 5, True)
    tasks = [Node(i, 10.0 * i, 0, 5) for i in range(1, 2 * K + 1)]
    d = Node(2 * K + 1, 10.0 * (2 * K + 1), 0, 5, True)
    for i, tsk in enumerate(tasks):
        tsk.r = low if i < K else high
        tsk.tc = tc
    nodes = [s] + tasks + [d]
    adj = {}
    for v in nodes:
        adj[v.id] = [u.id for u in nodes if 0 < u.x - v.x <= 10.0 * window + EPS]
        if d.id not in adj[v.id] and v is not d:
            adj[v.id].append(d.id)
    speed = 10.0
    s.ts = 0.0
    d.ts = (d.x - s.x) / speed + K * tc + 0.5        # straight flight + K services
    I = dict(nodes=nodes, adj=adj, mu={}, wps=[s, d], nfz=[], speed=speed, radius=10.0 * window)
    I["nxt"] = next_waypoint_map(nodes, [s, d])
    # prior efficiency bounds known to the planner (ZCL assumption)
    I["L"] = low / (tc + 10.0 * window / speed)
    I["U"] = high / (tc + 10.0 / speed)
    return I
