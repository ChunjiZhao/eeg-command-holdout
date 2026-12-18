"""P1043: expanded fresh-scene replication of allocation-only (primary) with protection quota (secondary).

Pools endpoint products from four sequential wave directories (wave_1..wave_4) cloned
from the P1042/P953 pipeline. Reuses P1041's frozen consequence model, upper-bound
buffer, cuts, EEG and dev posterior distribution; no refit.
"""
import json
import os
from collections import Counter
from math import exp, log
from pathlib import Path
from random import Random

import numpy as np

ROOT = Path(__file__).resolve().parent
EVID = ROOT.parent
P1041 = EVID / "p1041_factorial_ablation"
read = lambda p: json.loads(Path(p).read_text())

if os.environ.get("P1043_VALIDATE_P1042") == "1":
    WAVE_DIRS = [EVID / "p1042_protected_allocation_sim"]
else:
    WAVE_DIRS = [ROOT / f"wave_{i}" for i in (1, 2, 3, 4)]

a = read(P1041 / "ARCHIVE.json")
words = ("bowl", "can")
sets = (("p919", "p922", "p931"), ("p936", "p940"))
train, cal = [[r for r in a["rows"] if r["source"].startswith(keys)] for keys in sets]
assert [len(train), len(cal)] == [14, 12], (len(train), len(cal))

# --- new evaluation rows from the fresh simulation waves ---
rows = []
for wd in WAVE_DIRS:
    admission = read(wd / "ADMISSION.json")
    sces = read(wd / "endpoint" / "SCENES.json")
    plan = read(wd / "endpoint" / "PLAN.json")
    roles = {int(l["lane"]): l["roles"] for l in plan["lanes"]}
    for lane_key, scene in sces.items():
        scene_no = scene["scene"]
        if lane_key not in admission or admission[lane_key]["scene"] != scene_no:
            continue
        folder = wd / "endpoint" / f"lane_{lane_key}" / "rollouts"
        rws = [json.loads(l) for l in (folder / "ROWS.jsonl").read_text().splitlines()]
        assert {r["command"] for r in rws} == {"can", "bowl"}, (wd, lane_key)
        assert all(r["scene"] == scene_no and r["policy_seed"] == 29 for r in rws), (wd, lane_key)
        ep = {r["command"]: list(r["first"]) for r in rws}
        rows.append(dict(scene=scene_no, seed=29, source="p1043_extension", arrangement="native",
                         slot_words=list(roles[int(lane_key)]), endpoints=ep,
                         distances=list(scene["distances"]), progress={}))
assert rows, "no endpoint rows found"
scenes = sorted(r["scene"] for r in rows)
assert len(scenes) == len(set(scenes)), "duplicate scenes across waves"
rows.sort(key=lambda r: r["scene"])
print(f"{len(rows)} admitted scenes: {scenes}")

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

(ROOT / "FIT.json").write_text(json.dumps(dict(
    coef=coef.tolist(), buffer=buffer.tolist(), cuts=cuts,
    train_rows=len(train), cal_rows=len(cal), eval_scenes=scenes,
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
scar = {(nm, sc): Counter() for nm in names for sc in scenes}

for order_seed in range(10410, 10510):
    for unit in units:
        blk = unit["cells"]
        order = list(range(len(blk)))
        Random(order_seed).shuffle(order)
        budget = len(order) // 4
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
                ts = scar[(nm, c["scene"])]
                ts["n"] += 1
                ts["loss"] += loss
                if c["target"] == 0:
                    t["bowl_loss"] += loss
                    t["bowl_n"] += 1
                    ts["bowl_loss"] += loss
                    ts["bowl_n"] += 1
                else:
                    t["can_loss"] += loss
                    t["can_n"] += 1
                    ts["can_loss"] += loss
                    ts["can_n"] += 1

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
A = out["allocation_only"]
M = out["protected"]


def gate(arm):
    g1 = arm["loss"] < F["loss"]
    g2 = arm["bowl"] <= F["bowl"] + 0.25 and arm["can"] <= F["can"] + 0.25
    return dict(G1_total=g1, G2_per_target=g2, go=bool(g1 and g2))


per_scene = {}
for sc in scenes:
    d = {}
    for nm in names:
        ts = scar[(nm, sc)]
        nn = ts["n"]
        d[nm] = dict(
            n=nn,
            loss=round(ts["loss"] / nn * 100, 4),
            bowl=round(ts["bowl_loss"] / ts["bowl_n"] * 100, 4),
            can=round(ts["can_loss"] / ts["can_n"] * 100, 4),
        )
    per_scene[str(sc)] = d

out["n_scenes"] = len(scenes)
out["scenes"] = scenes
out["gate_A_vs_F_primary"] = gate(A)
out["gate_M_vs_F_secondary"] = gate(M)
out["gate"] = dict(
    primary="A vs F",
    **gate(A),
    secondary_M_vs_F=gate(M),
    rule="G1: arm overall < F; G2: arm bowl<=F bowl+0.25 and arm can<=F can+0.25",
)
out["per_scene"] = per_scene
out["scene_wins_A_lt_F"] = sum(
    1 for sc in scenes if per_scene[str(sc)]["allocation_only"]["loss"] < per_scene[str(sc)]["fixed"]["loss"])
(ROOT / "RESULT.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "per_scene"}, indent=2))
