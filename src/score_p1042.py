"""P1042: fresh-scene replication of allocation-only plus protection quota.

Reuses P1041's frozen consequence model, upper-bound buffer, cuts, EEG and
dev posterior distribution; only the evaluation scenes are new (24017/24033/24051).
"""
import json
from collections import Counter
from math import exp, log
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parent
P1041 = ROOT.parent / "p1041_factorial_ablation"
read = lambda p: json.loads(Path(p).read_text())

a = read(P1041 / "ARCHIVE.json")
words = ("bowl", "can")
sets = (("p919", "p922", "p931"), ("p936", "p940"))
train, cal = [[r for r in a["rows"] if r["source"].startswith(keys)] for keys in sets]
assert [len(train), len(cal)] == [14, 12], (len(train), len(cal))

# --- new evaluation rows from the fresh simulation ---
admission = read(ROOT / "ADMISSION.json")
sces = read(ROOT / "endpoint" / "SCENES.json")
plan = read(ROOT / "endpoint" / "PLAN.json")
roles = {int(l["lane"]): l["roles"] for l in plan["lanes"]}
rows = []
import glob

for f in sorted(glob.glob(str(ROOT / "endpoint" / "lane_*" / "rollouts" / "ROWS.jsonl"))):
    rws = [json.loads(l) for l in Path(f).read_text().splitlines()]
    assert {r["command"] for r in rws} == {"can", "bowl"}
    for r in rws:
        assert r["policy_seed"] == 29
    scene = rws[0]["scene"]
    # find the lane for this scene
    lane = [k for k, v in sces.items() if v["scene"] == scene][0]
    ep = {}
    for r in rws:
        ep[r["command"]] = list(r["first"])
    rows.append(dict(scene=scene, seed=29, source="p1042_protected_alloc", arrangement="native",
                     slot_words=list(roles[int(lane)]), endpoints=ep,
                     distances=list(sces[lane]["distances"]), progress={}))
assert len(rows) == 3, len(rows)
rows.sort(key=lambda r: r["scene"])

settings = a["geometry"]


def geom(d):
    out = []
    for i in range(2):
        x = [1, *[(v - m) / s for v, m, s in zip((d[i], d[i] - d[1 - i]), settings["means"], settings["scales"])]]
        p = [sum(v * c[k] for v, c in zip(x, settings["coefficients"])) for k in range(3)]
        y = np.exp(np.array(p) - max(p))
        y /= y.sum()
        out.append([y[int(i == j)] + .3 * y[2] for j in (0, 1)])
    return np.asarray(out)


def feats(r):
    d = r["distances"]
    g = geom(d)
    return [int(r["slot_words"][0] == words[1]), *d, *(g[1] - g[0])]


def cost(end, y):
    return 0. if end == [words[y]] else 1. if end else .3


def losses(r):
    return np.array([[cost(r["endpoints"][w], y) for y in (0, 1)] for w in words])


x = np.array([feats(r) for r in train])
y = np.array([losses(r)[1] - losses(r)[0] for r in train])
n = Counter(r["scene"] for r in train)
w = np.array([1 / n[r["scene"]] for r in train])
mu = np.average(x, axis=0, weights=w)
sd = np.sqrt(np.average((x - mu) ** 2, axis=0, weights=w))
sd = np.where(sd > 1e-8, sd, 1)


def design(x):
    return np.c_[np.ones(len(x)), np.clip((x - mu) / sd, -3, 3)]


z = design(x)
coef = np.linalg.solve(z.T @ (w[:, None] * z) + np.diag([0] + [1] * (z.shape[1] - 1)), z.T @ (w[:, None] * y))


def pred(r):
    d = (design([feats(r)]) @ coef)[0]
    return np.stack((d, -d))


res = []
for s in sorted({r["scene"] for r in cal}):
    v = []
    for r in cal:
        if r["scene"] == s:
            d = losses(r)[1] - losses(r)[0]
            v.append(np.stack((d, -d)) - pred(r))
    res.append(np.max(v, axis=0))
buffer = np.maximum(0, np.quantile(res, .8, axis=0))


def upper(r):
    return pred(r) + buffer


def risk(row, q):
    return float(row @ [1 - q, q])


def geometry_pick(r, q):
    p = q if max(q, 1 - q) >= .8 else .5
    return int(np.argmin(geom(r["distances"]) @ [1 - p, p]))


def allow_risk(u, old, q):
    return (q if old == 0 else 1 - q) >= .5 and risk(u[old], q) < -1e-12


development = []
for fold in read(P1041 / "EEG_DEV.json")["folds"].values():
    e = fold["separate"]
    for q in e["q"]:
        result = []
        for post, scale, t in zip(q, e["temperature"], (1, 1, 4), strict=True):
            post = min(max(post, 1e-12), 1 - 1e-12)
            result.append(1 / (1 + exp(-log(post / (1 - post)) * t / scale)))
        development.append(result)
dv = np.array(development)


def acquisition(r, u, q, order):
    weights = np.exp(-.5 * ((dv[:, order] - q) / .1) ** 2)
    old = geometry_pick(r, q)
    gains = [max(0., -risk(u[old], v)) if allow_risk(u, old, v) else 0. for v in dv[:, 2]]
    base = max(0., -risk(u[old], q)) if allow_risk(u, old, q) else 0.
    return float(np.average(gains, weights=weights)) - base


cuts = [float(np.quantile([acquisition(r, upper(r), q[order], order) for r in cal for q in dv], .75))
        for order in (0, 1)]

# save these as evidence for reproducibility
(ROOT / "FIT.json").write_text(json.dumps(dict(
    coef=coef.tolist(), buffer=buffer.tolist(), cuts=cuts,
    train_rows=len(train), cal_rows=len(cal), eval_rows=rows,
    slot_words=[r["slot_words"] for r in rows],
    endpoints=[r["endpoints"] for r in rows], distances=[r["distances"] for r in rows]), indent=2) + "\n")

# --- build evaluation units on the new scenes ---
raw = a["evaluation_eeg"]
units = []
for sub, e in raw.items():
    for order in (0, 1):
        cells = []
        for r in rows:
            u = upper(r)
            for i, qs in enumerate(e["test_q"]):
                truth = i // 4
                q = qs[2]
                q2 = qs[order]
                old = geometry_pick(r, q2)
                values = losses(r)[:, truth]
                want = geometry_pick(r, q) != old
                cells.append(dict(sub=sub, scene=r["scene"], seed=29, image=i, order=order,
                                  target=truth, old_cost=float(values[old]),
                                  delta=float(values[1 - old] - values[old]),
                                  fixed_accept=want, risk_accept=allow_risk(u, old, q),
                                  fixed_rank=(int(want), q if old == 0 else 1 - q),
                                  acquire=acquisition(r, u, q2, order)))
        units.append(dict(sub=sub, order=order, cells=cells))

names = ("fixed", "allocation_only", "protected")
tally = {nm: Counter() for nm in names}

for order_seed in range(10410, 10510):
    for unit in units:
        blk = unit["cells"]
        order = list(range(len(blk)))
        Random(order_seed).shuffle(order)
        budget = len(order) // 4
        # F: random first budget in order
        sel_fixed = set(order[:budget])

        def acquire_pick(k):
            out = []
            left = k
            for j, i in enumerate(order):
                if left and (left == len(order) - j or blk[i]["acquire"] >= cuts[blk[i]["order"]]):
                    out.append(i)
                    left -= 1
            return out

        sel_a = set(acquire_pick(budget))
        # M: protection quota k1=floor(b/2) acquisition + k2 uniform-random from remaining
        k1 = budget // 2
        sel_m = set(acquire_pick(k1))
        rest = [i for i in order if i not in sel_m]
        sel_m.update(rest[:budget - k1])

        for nm, chosen in (("fixed", sel_fixed), ("allocation_only", sel_a), ("protected", sel_m)):
            t = tally[nm]
            for i, c in enumerate(blk):
                changed = (i in chosen) and c["fixed_accept"]
                loss = c["old_cost"] + (c["delta"] if changed else 0.0)
                t["n"] += 1
                t["loss"] += loss
                t["strict"] += abs(loss) < 1e-8
                t["wrong"] += abs(loss - 1) < 1e-8
                t["sw"] += changed
                t["harm"] += changed and c["delta"] > 0
                t["miss"] += (not changed) and c["delta"] < 0
                if c["target"] == 0:
                    t["bowl_loss"] += loss
                    t["bowl_n"] += 1
                else:
                    t["can_loss"] += loss
                    t["can_n"] += 1

out = {}
for nm, t in tally.items():
    nn = t["n"]
    out[nm] = dict(
        n=nn,
        loss=round(t["loss"] / nn * 100, 4),
        bowl=round(t["bowl_loss"] / t["bowl_n"] * 100, 4),
        can=round(t["can_loss"] / t["can_n"] * 100, 4),
        sw=round(t["sw"] / 100, 2),
        harm=round(t["harm"] / 100, 2),
        miss=round(t["miss"] / 100, 2),
        strict=round(t["strict"] / nn * 100, 3),
        wrong=round(t["wrong"] / nn * 100, 3),
    )

F = out["fixed"]
M = out["protected"]
g1 = M["loss"] < F["loss"]
g2 = M["bowl"] <= F["bowl"] + 0.25 and M["can"] <= F["can"] + 0.25
out["gate"] = dict(G1_total=g1, G2_per_target=g2, go=bool(g1 and g2),
                   rule="G1: M overall < F; G2: M bowl<=F bowl+0.25 and M can<=F can+0.25")
(ROOT / "RESULT.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
