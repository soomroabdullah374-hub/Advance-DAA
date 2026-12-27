"""
planners_v2.py - new ONLINE planners that try to beat the paper's ODP on
typical instances.  They see exactly what ODP sees at the current node x
(the out-neighbours of x with their attributes, the weather on the edges
x->u and u->w, and the next waypoint w), never the rest of the graph.

score="greedy"   : the paper's rule  r*EoR / (tc + t(x,u))            (sanity copy)
score="marginal" : r*EoR / (t(x,u) + tc + t(u,w) - t(x,w))
                   = reward per second of EXTRA time the stop really costs
                   (classic insertion cost for orienteering)
score="rh"       : receding horizon: plan the best short tour through the
                   tasks visible from x (estimating the legs between them),
                   fly its first leg, look again at the next node.
"""
import itertools, math
from uavplan import (EPS, TAU, angle, chain_suffix, dist, in_nfz, safe_return, ttime)


def plan2(I, use_angle=True, score="rh", depth=4, width=8, kc2=None, safe=False, mu_mode="q25", beta=0.5, lam_mode="rate", rho=0.0):
    N, adj, wps, nxt = I["nodes"], I["adj"], I["wps"], I["nxt"]
    dest = wps[-1]
    R = safe_return(I, chain_suffix(I)[0]) if (kc2 is not None and safe) else None
    seen_mu = []                                   # weather seen so far (online estimate)
    x, prev, t, travelled, reward = wps[0], None, 0.0, 0.0, 0.0
    path, serviced, late, steps = [x.id], [], 0, 0
    while x is not dest:
        steps += 1
        w = nxt[x.id]
        txw = ttime(I, x, w)
        cands = []
        for j in adj[x.id]:
            u = N[j]
            seen_mu.append(I["mu"].get((x.id, u.id), 0.0))
            if u.wp or u.x >= w.x - EPS:
                continue
            if use_angle and angle(prev, x, u) > TAU:
                continue
            if in_nfz(u, I["nfz"]):
                continue
            if R is not None and travelled + dist(x, u) + R[u.id] > kc2 + EPS:
                continue
            tr, tw = ttime(I, x, u), ttime(I, u, w)
            if t + tr + u.tc + tw > w.ts + EPS:
                continue
            val = u.r * u.eor
            if score == "greedy":
                s = val / (u.tc + tr)
            else:
                s = val / max(tr + u.tc + tw - txw, u.tc, EPS)
            cands.append((s, u, tr, val / (u.tc + tr)))
        best = None
        if cands:
            if score in ("greedy", "marginal"):
                best = max(cands, key=lambda c: c[0])[1]
            else:
                # opportunity cost of one second = beta * mean reward rate r*EoR/(tc + t(x,u)) of what is visible
                lam = beta * (sum(c[3] for c in cands) / len(cands)) if (lam_mode == "rate" and beta > 0) else \
                      beta * (sum(c[0] for c in cands) / len(cands)) if beta > 0 else 0.0
                bud = (kc2 - travelled, R) if R is not None else None
                best = _rh_choice(I, x, prev, w, t, cands, seen_mu, use_angle, depth, width, mu_mode, lam, txw, bud, rho)
        if best is not None:
            t += ttime(I, x, best) + best.tc
            reward += best.r * best.eor
            serviced.append(best.id)
            nx = best
        else:
            t += txw
            nx = w
        travelled += dist(x, nx)
        prev, x = x, nx
        path.append(x.id)
        if x.wp and t > x.ts + 1e-6:
            late += 1
    return dict(reward=reward, path=path, serviced=serviced, time=t, dist=travelled,
                late=late, steps=steps)


def _rh_choice(I, x, prev, w, t, cands, seen_mu, use_angle, depth, width, mu_mode="mean", lam=0.0, txw=0.0, bud=None, rho=0.0):
    """Best visible tour x -> u1 -> ... -> uk -> w (k <= depth) by total value,
    ties broken by finishing time.  Legs between two visible tasks are not
    known yet, so their time is ESTIMATED with the average weather seen so far;
    only the first leg (which is known exactly) is flown."""
    if not seen_mu or mu_mode == "zero":
        mu_hat = 0.0
    elif mu_mode == "mean":
        mu_hat = sum(seen_mu) / len(seen_mu)
    else:                                          # a quantile, e.g. "q25"
        q = sorted(seen_mu); mu_hat = q[int(float(mu_mode[1:]) / 100 * (len(q) - 1))]
    sp = I["speed"] * (1.0 - mu_hat)
    est = lambda a, b: dist(a, b) / max(sp, EPS)
    sp_bad = I["speed"] * (1.0 - (max(seen_mu) if seen_mu else 0.0))      # worst weather seen so far
    est_bad = lambda a, b: dist(a, b) / max(sp_bad, EPS)
    pool = [c[1] for c in sorted(cands, key=lambda c: -c[0])[:width]]
    first_t = {c[1].id: c[2] for c in cands}
    best_key, best_first = None, None
    for k in range(1, depth + 1):
        for seq in itertools.permutations(pool, k):
            if any(seq[i].x >= seq[i + 1].x for i in range(k - 1)):
                continue                                  # graph only goes forward
            tt = t + first_t[seq[0].id] + seq[0].tc
            ok, p, cur, val = True, x, seq[0], seq[0].r * seq[0].eor
            dd = dist(x, seq[0])
            tb, vb, safe_val = tt, val, val              # pessimistic run: value of the part that still fits
            for nxtu in seq[1:]:
                if use_angle and angle(p, cur, nxtu) > TAU:
                    ok = False; break
                tt += est(cur, nxtu) + nxtu.tc
                tb += est_bad(cur, nxtu) + nxtu.tc
                vb += nxtu.r * nxtu.eor
                if tb + ttime(I, nxtu, w) <= w.ts + EPS:
                    safe_val = vb
                dd += dist(cur, nxtu)
                val += nxtu.r * nxtu.eor
                p, cur = cur, nxtu
            if not ok:
                continue
            tt += ttime(I, cur, w)               # known: every visible task shows its leg to w
            if tt > w.ts + EPS:
                continue
            if bud is not None and dd + bud[1][cur.id] > bud[0] + EPS:
                continue                          # tour would break the distance budget
            if rho > 0:
                val = (1 - rho) * val + rho * safe_val
            key = (val - lam * (tt - t - txw), -tt)
            if best_key is None or key > best_key:
                best_key, best_first = key, seq[0]
    return best_first
