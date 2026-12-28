"""
planners_v3.py - the full methodology ("SLR": Safe, Stochastic Lookahead with
an optional threshold guard).  ONLINE: at the current point x it uses only
what the paper's ODP sees (out-neighbours of x, their attributes, weather on
x->u and u->w, next waypoint w).

Over planners_v2.plan2 it adds three fixes for gaps left open:
  1. weather  : unknown legs are scored over several weather SCENARIOS (quantiles
                of the weather seen so far); a tour earns, in each scenario, only
                the reward of the part that still reaches w in time
                -> expected reward instead of one optimistic guess.
  2. guard    : optional ZCL threshold psi(z) on the task actually serviced
                (z = share of the free time used) -> worst-case safety net.
  3. budget   : with a distance budget, extra distance is charged at a price
                that rises as the remaining budget gets tight.
Every real move is still checked with exact times / distances, so the
guarantees of v2 (never late, never over budget) carry over.
"""
import itertools, math
from uavplan import EPS, TAU, angle, chain_suffix, dist, eff_bounds, in_nfz, safe_return, ttime

SCEN = (0.1, 0.3, 0.5, 0.7, 0.9)


def plan3(I, use_angle=True, kc2=None, safe=True, depth=4, width=8, beta=0.5,
          scen=SCEN, guard=True, L=None, U=None, beta_d=0.3, edge_check=True, clairvoyant=False):
    N, adj, wps, nxt = I["nodes"], I["adj"], I["wps"], I["nxt"]
    dest = wps[-1]
    dsuf, tsuf = chain_suffix(I)
    R = safe_return(I, dsuf) if kc2 is not None and safe else None
    slack_total = max(dest.ts - tsuf[wps[0].id], EPS)
    if guard:
        if L is None or U is None:
            L, U = eff_bounds(I)
        base = U * math.e / L
    seen_mu = []
    x, prev, t, travelled, reward, used = wps[0], None, 0.0, 0.0, 0.0, 0.0
    path, serviced, late, steps = [x.id], [], 0, 0
    while x is not dest:
        steps += 1
        w = nxt[x.id]
        txw = ttime(I, x, w)
        psi = -1.0
        if guard:
            z = used / slack_total
            psi = (L / math.e) * base ** z if z <= 1 else float("inf")
        cands, near, near_t = [], None, float("inf")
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
            if guard and t + tr + tw <= w.ts + EPS and tr < near_t:
                near, near_t = u, tr
            if t + tr + u.tc + tw > w.ts + EPS:
                continue
            val = u.r * u.eor
            rate = val / (u.tc + tr)
            if rate < psi:
                continue                              # threshold guard
            cands.append((rate, u, tr))
        best = None
        if cands:
            lam = beta * sum(c[0] for c in cands) / len(cands)
            lam_d = 0.0
            if R is not None and beta_d > 0:
                left = max(kc2 - travelled - R[x.id], EPS)            # spare distance
                lam_d = beta_d * (sum(c[1].r * c[1].eor / max(dist(x, c[1]), EPS) for c in cands) / len(cands)) \
                        * min(R[x.id] / left, 10.0)
            bud = (kc2 - travelled, R) if R is not None else None
            best = _choice(I, x, w, t, cands, seen_mu, use_angle, depth, width, scen, lam, txw, bud, lam_d, edge_check, clairvoyant)
        if best is not None:
            t += ttime(I, x, best) + best.tc
            used += best.tc
            reward += best.r * best.eor
            serviced.append(best.id)
            nx = best
        elif guard and near is not None and psi > 0:
            t += ttime(I, x, near); nx = near        # fly over, keep looking
        else:
            t += txw; nx = w
        travelled += dist(x, nx)
        prev, x = x, nx
        path.append(x.id)
        if x.wp and t > x.ts + 1e-6:
            late += 1
    return dict(reward=reward, path=path, serviced=serviced, time=t, dist=travelled, late=late, steps=steps)


def _choice(I, x, w, t, cands, seen_mu, use_angle, depth, width, scen, lam, txw, bud, lam_d, edge_check=True, clairvoyant=False):
    q = sorted(seen_mu) if seen_mu else [0.0]
    mus = [q[int(p * (len(q) - 1))] for p in scen] if scen else [q[int(0.25 * (len(q) - 1))]]
    sps = [max(I["speed"] * (1 - m), EPS) for m in mus] if not clairvoyant else [1.0]
    pool = [c[1] for c in sorted(cands, key=lambda c: -c[0])[:width]]
    first_t = {c[1].id: c[2] for c in cands}
    dxw = dist(x, w)
    best_key, best_first = None, None
    for k in range(1, depth + 1):
        for seq in itertools.permutations(pool, k):
            if any(seq[i].x >= seq[i + 1].x for i in range(k - 1)):
                continue
            if edge_check and any(dist(seq[i], seq[i + 1]) > I["radius"] + EPS for i in range(k - 1)):
                continue                              # no such edge (edges exist only within the radius)
            if use_angle and any(angle(seq[i - 1] if i > 0 else x, seq[i], seq[i + 1]) > TAU for i in range(k - 1)):
                continue
            # distance of every prefix (exact) and the budget test on the whole tour
            dd = [dist(x, seq[0])]
            for i in range(1, k):
                dd.append(dd[-1] + dist(seq[i - 1], seq[i]))
            if bud is not None and dd[-1] + bud[1][seq[-1].id] > bud[0] + EPS:
                continue
            ev, et, edist = 0.0, 0.0, 0.0
            ok_any = False
            for sp in sps:
                tt = t + first_t[seq[0].id] + seq[0].tc
                v, got_v, got_t, got_d = seq[0].r * seq[0].eor, 0.0, None, 0.0
                if tt + ttime(I, seq[0], w) <= w.ts + EPS:
                    got_v, got_t, got_d = v, tt + ttime(I, seq[0], w), dd[0] + dist(seq[0], w)
                for i in range(1, k):
                    leg = ttime(I, seq[i - 1], seq[i]) if clairvoyant else dist(seq[i - 1], seq[i]) / sp
                    tt += leg + seq[i].tc
                    v += seq[i].r * seq[i].eor
                    fin = tt + ttime(I, seq[i], w)
                    if fin <= w.ts + EPS:
                        got_v, got_t, got_d = v, fin, dd[i] + dist(seq[i], w)
                    else:
                        break                          # later tasks unreachable in this scenario
                if got_t is None:
                    continue
                if got_v == v:
                    ok_any = True
                ev += got_v; et += got_t - t - txw; edist += got_d - dxw
            if not ok_any:
                continue                              # the full tour fits in no scenario
            S = len(sps)
            key = (ev / S - lam * et / S - lam_d * edist / S, -et)
            if best_key is None or key > best_key:
                best_key, best_first = key, seq[0]
    return best_first
