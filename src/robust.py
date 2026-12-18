"""v2 of the merged system: steps 1-3 of TODO_NEXT. Rules written and committed before the first run.

1. Disagreement limit = median + 3 * 1.4826 * MAD (at least 0.3 deg) of the atlas-vs-band pole distance over inner
   out-of-fold frames both methods accept. One failed atlas can no longer move it.
2. An atlas is usable only if (a) it contains a near-axis frame: a frame whose OWN 2-fold centre is unambiguous
   (validate.near_axis, label-free), and (b) its median distance to the band poles of its own frames is <= the limit.
   Otherwise the atlas is not used and the bands answer alone, or the system abstains.
   Predictions of unusable inner atlases are not used for tuning.
3. Conformal intervals from nested residuals, one score per tilt (largest error among its frames), rank ceil(0.9(n+1)),
   capped at the largest score. Primary score: |error| / sqrt(1 + leverage). Secondary: plain |error|.
   Two situations are kept apart: a whole region unseen (LRO) and a single tilt unseen (LOTO).
4. Band side (added on the coordinator's request, after the LRO result with the pole method was seen): the main track's
   joint band-set inversion (ch128 c87fa3f, kikuchi_index.py) as tilt and pole opinion instead of the line crossing.
   Recomputed inside these folds, because the exported per-frame file leaves out one tilt, not one region. phi0 and the
   handedness are refitted on training frames only. Which band answers count is decided in evaluate.py.
All of it is nested: nothing from the evaluated region (or tilt) enters atlas, calibration, limits, gate or intervals.
"""
import sys, json, csv
from itertools import combinations
from multiprocessing import Pool
import numpy as np
from atlas import Frame, load, pairwise, register, stitch, c2_pole
from merged import radon, MainCal, ser, FAR
import kikuchi_index as KI
from prep import C0
from validate import Model, region, PPD, near_axis, c2_near

G = {}
K = 3 * 1.4826


def zone_angles(b):
    ln = np.array(b["bands"]); i, _ = KI.zone_bands(ln, b["offset"], tol_px=8.0); return np.degrees(ln[i, 0]) % 180, ln[i, 2] / ln[:, 2].max()


class Inverter:
    """Main track's joint inversion, calibrated on training frames only (phi0 and handedness included)."""
    def __init__(s, T, B, m):
        k = [i for i, b in enumerate(B) if b["ok"]]; s.m = m; s.phi0 = KI.fit_phi0([zone_angles(B[i]) for i in k])[0]; best = None
        for mir in (False, True):
            bm = KI.BandModel(m.q, s.phi0)
            if mir: bm.Rz = bm.Rz @ np.diag([1., -1., 1.])
            c = np.mean([bm.cost(T[i], np.array(B[i]["bands"])) for i in k])
            if best is None or c < best[0]: best = (c, bm, mir)
        s.bm, s.mir = best[1:]

    def __call__(s, b):
        r = KI.invert(s.bm, np.array(b["bands"]), s.m.t0, n_boot=20, rng=np.random.default_rng(0)); sd = r["boot"].std(0)
        pole = s.m.forward(r["t"])[0] + b["fixed"] - b["offset"]          # implied pole, from the fixed beam centre
        return dict(ti=r["t"], pi=pole, sdi=float(sd[0]), outl=float(1 - np.mean(KI.residuals(s.bm, r["t"], np.array(b["bands"])) < 4)), costi=float(r["cost"]))


def fit(a):
    """Train on frames whose group is not in `key`; predict the frames in `key`."""
    proto, key = a; kn, bk, P = G["kn"], G["bk"], G["P"]; grp = G[proto]
    tr = [i for i in range(len(kn)) if grp[i] not in key]; h = [i for i in tr if not kn[i].haadf]
    A = Model([kn[i] for i in tr], P=P[np.ix_(h, h)], temp=False, bands=[bk[i] for i in tr]); M = MainCal([kn[i].t for i in tr], [bk[i] for i in tr], n_boot=40)
    I = Inverter([kn[i].t for i in tr], [bk[i] for i in tr], M.m)
    c = A.cal["t_on_d"]; lev = lambda d: float(np.sqrt(1 + np.r_[d, 1] @ c.UtUi @ np.r_[d, 1])); out = []
    for i in range(len(kn)):
        if grp[i] in key:
            r = A.locate(kn[i]); tm, hm = M(bk[i])
            out.append(dict(i=i, name=kn[i].name, g=grp[i], haadf=kn[i].haadf, label=kn[i].t, pa=r["d"], gap=r["gap"], mass=r["mass"], ta=c(r["d"], r["cov"])[0], lev=lev(r["d"]), lev0=1.0,
                            okm=bk[i]["ok"], pm=bk[i]["fixed"], tm=tm, hm=hm, dis=float(np.hypot(*(r["d"] - bk[i]["fixed"])) / PPD), t0=c.t0, **I(bk[i])))
            out[-1]["disi"] = float(np.hypot(*(r["d"] - out[-1]["pi"])) / PPD)
    return dict(proto=proto, key=key, pred=out, n_near=len(A.near_axis), self_dis=A.self_dis, origin_shift=A.origin_shift, c2=A.c2, phi0=I.phi0, mirror=I.mir)


def rlimit(x):
    m = np.median(x); return float(max(.3, m + K * np.median(np.abs(np.array(x) - m))))


def conf(S, key):
    """S = [(tilt, score)] -> conformal quantile with one score per tilt."""
    t = {}
    for a, s in S: t[a] = max(t.get(a, 0), s)
    v = np.sort(list(t.values()))
    if not len(v): return float("inf")      # nothing to calibrate on: no interval
    return float(v[min(int(np.ceil(.9 * (len(v) + 1))), len(v)) - 1])


def side(f, acc):
    """View of a fit in which the band opinion is the joint inversion; acc(p) says whether the band side answers."""
    q = [dict(p, dis0=p["dis"], okm0=p["okm"], tm=p["ti"], pm=p["pi"], dis=p["disi"], okm=bool(acc(p))) for p in f["pred"]]
    return dict(f, pred=q, **({"inner": [x for x in q if x["i"] in {p["i"] for p in f["inner"]}]} if "inner" in f else {}))


def threshold(inner, key):
    """Main track's rule: maximise good - 3 x bad answers; bad = alpha error > 1 deg or wrong direction."""
    e = []
    for p in inner:
        ct, cp = p["t0"][0] - p["label"][0], p["t0"][0] - p["ti"][0]; e.append((p[key], abs(p["ti"][0] - p["label"][0]) > 1 or (abs(ct) > .25 and ct * cp <= 0)))
    v = np.array([x[0] for x in e]); b = np.array([x[1] for x in e]); return float(max([*np.sort(v), 1e9], key=lambda t: (np.sum((v <= t) & ~b) - 3 * np.sum((v <= t) & b), t)))


def tune(fits, gates, proto, proto_src=False):
    """fits: inner fits for one outer fold -> limits. Order: gate -> limit -> atlas validity -> intervals."""
    near = [f for f in fits if f["n_near"] > 0]; L = dict(n_fits=len(fits), n_near=len(near)); ok = lambda p: p["gap"] >= L[f"gap_{p['haadf']}"] and p["mass"] >= .9
    for hin in (False, True):
        c = [g for g in gates if g["haadf"] == hin]
        if not c:      # no disk-only frame left once unusable atlases are dropped: use the stricter halo gate
            L[f"gap_{hin}"] = L["gap_False"]; L["gate_fallback"] = 1; continue
        L[f"gap_{hin}"] = float(np.sqrt(max(g["gap"] for g in c if g["mode"] != "true") * min(g["gap"] for g in c if g["mode"] == "true")))
    L["limit"] = rlimit([p["dis"] for f in near for p in f["inner"] if p["okm"] and ok(p)])
    # the atlas self-check compares with the line-crossing pole, so its limit always comes from that pole
    L["limit_self"] = rlimit([p.get("dis0", p["dis"]) for f in near for p in f["inner"] if p.get("okm0", p["okm"]) and ok(p)])
    L["n_dis"] = sum(bool(p["okm"] and ok(p)) for f in near for p in f["inner"])
    if L["n_dis"] < 3: L["limit"] = L["limit_self"]      # too few agreeing band answers to learn a limit
    use = [f for f in near if f["self_dis"] <= L["limit_self"]]; L["n_used"] = len(use); acc = [p for f in use for p in f["inner"] if ok(p)]; tl = lambda p: tuple(p["label"])
    L["n_tilts"] = len({tl(p) for p in acc})
    for k, ax in ((0, "a"), (1, "b")):
        L["q_" + ax] = conf([(tl(p), abs(p["ta"][k] - p["label"][k]) / p["lev"]) for p in acc], ax); L["abs_" + ax] = conf([(tl(p), abs(p["ta"][k] - p["label"][k])) for p in acc], ax)
        mb = [(tl(p), abs(p["tm"][k] - p["label"][k])) for p in acc if p["okm"]]; L["main_" + ax] = conf(mb, ax)
    if proto_src:      # per axis, the method with the smaller error on the inner folds (no gating)
        al = [p for f in near for p in f["inner"]]; mae = {t: np.mean([np.abs(np.array(p[t]) - p["label"]) for p in al], 0) for t in ("ta", "tm")}
        L["src"] = [int(mae["tm"][k] < mae["ta"][k]) for k in (0, 1)]
    return L


def decide(f, p, L):
    usable = f["n_near"] > 0 and f["self_dis"] <= L["limit_self"]; good = p["gap"] >= L[f"gap_{p['haadf']}"] and p["mass"] >= .9
    far = np.hypot(*p["pa"]) / PPD > FAR
    t = np.array(p["ta"]); h = np.array([L["q_a"], L["q_b"]]) * p["lev"]; h2 = np.array([L["abs_a"], L["abs_b"]])
    if not usable: return dict(t=np.array(p["tm"]), h=np.array([L["main_a"], L["main_b"]]), h2=np.array([L["main_a"], L["main_b"]]), status="bands only" if p["okm"] else "abstain", why="atlas not usable")
    if "src" in L:
        for k, ax in ((0, "a"), (1, "b")):
            if L["src"][k]: t[k], h[k], h2[k] = p["tm"][k], L["main_" + ax], L["main_" + ax]
    elif p["okm"] and far: t[1], h[1], h2[1] = p["tm"][1], L["main_b"], L["main_b"]
    st, why = ("abstain", "atlas score") if not good else ("abstain", "poles disagree") if p["okm"] and p["dis"] > L["limit"] else ("confirmed", "") if p["okm"] else ("single", "")
    return dict(t=t, h=h, h2=h2, status=st, why=why)


def subset(a):
    """Random small atlas: is its origin right, and do the rules notice when it is not?"""
    n, seed = a; h = G["h"]; s = np.sort(np.random.default_rng(1000 * n + seed).choice(len(h), n, replace=False)); fr = [G["kn"][h[i]] for i in s]; b = [G["bk"][h[i]] for i in s]; ref = np.array([G["ref"][f.name] for f in fr])
    D = register(fr, P=G["P"][np.ix_([h[i] for i in s], [h[i] for i in s])])[0]; A, W = stitch(fr, D); c = c2_pole(A, W)[0]; o = np.array([x["fixed"] - d for x, d in zip(b, D) if x["ok"]]); r = dict(n=n, seed=seed, near=sum(near_axis(f) for f in fr), n_bands=len(o))
    rel = D - ref; r["stitch_err"] = float(np.max(np.hypot(*(rel - np.median(rel, 0)).T)) / PPD)
    r["err_free"] = float(np.median(np.hypot(*(D + c - ref).T)) / PPD)
    if len(o):
        cb = c2_near(A, W, np.median(o, 0)); r["err_bands"] = float(np.median(np.hypot(*(D + cb - ref).T)) / PPD); r["self_dis"] = float(np.median(np.hypot(*(o - c).T)) / PPD)
    return r


def main():
    out = sys.argv[1]; J = json.load(open(out + "/merged.json")); Pk = [p for p in load() if p.known]
    with Pool(8) as po: bk = po.map(radon, [p.image for p in Pk]); kn = po.map(Frame, Pk)
    h = [i for i, f in enumerate(kn) if not f.haadf]; P = np.zeros((len(kn),) * 2); P[np.ix_(h, h)] = pairwise([kn[i] for i in h])
    for f in kn:
        if not f.haadf: near_axis(f)
    reg = [region(f.t) for f in kn]; tl = [tuple(map(float, f.t)) for f in kn]; tilts = sorted(set(tl))
    G.update(kn=kn, bk=bk, P=P, h=h, LRO=reg, LOTO=tl, ref={r["name"]: r["ref"] for r in J["rows"]})
    res = dict(near_axis=[f.name for f in kn if not f.haadf and near_axis(f)]); F = []
    for proto, gs in (("LRO", range(4)), ("LOTO", tilts)):
        with Pool(8) as po:
            for f in po.imap_unordered(fit, [(proto, k) for k in [(r,) for r in gs] + list(combinations(gs, 2))]): F.append(f)
        json.dump(F, open(out + f"/fits_{proto}.json", "w"), default=ser); F = []; print(proto, "fits written", flush=True)
    if not __import__("os").path.exists(out + "/subsets.json"):
        with Pool(8) as po: json.dump(po.map(subset, [(n, s) for n in (3, 4, 5, 6, 8, 10) for s in range(40)], chunksize=2), open(out + "/subsets.json", "w"), default=ser)
    print("ALL written", flush=True)


if __name__ == "__main__":
    main()
