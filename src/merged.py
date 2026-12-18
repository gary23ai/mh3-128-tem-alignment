"""Merged 1.28 system: atlas (pole, alpha) + Radon bands (band list, independent pole, beta far from axis).

Rules, written down before the first run:
* Cross-check = distance between the atlas pole and the Radon pole, both measured from the fixed beam centre.
* Nested leave-region-out. For outer held-out region R, everything tunable comes from the other three regions:
  inner folds leave out one more region R' and train on the remaining two. From those inner predictions:
    - disagreement limit  = 90 % quantile of the pole distance over inner frames both methods accept;
    - interval inflation  = 90 % quantile of |error| / half-width (at least 1), per method and axis, over the inner
                            frames that method accepts. (The first run forgot the atlas-accepts condition in both rules.)
  Atlas score limit = geometric mean of (highest wrong-pattern score, lowest real score) over frames outside R,
  each scored by the inner model that excludes both R and that frame's own region. (The first run used scores from
  models that still contained R; an audit found it and it was replaced before any gated number was reported.)
* alpha = atlas. beta = main track if the pole is > FAR deg off axis, else inverse-variance average.
  If the Radon method refuses the frame (disk only / unstable pole), the atlas answers alone, flagged "single".
* Status: confirmed (both, agree) | single (atlas only) | abstain (atlas score too low, or poles disagree).
"""
import sys, json, csv, os
from itertools import combinations
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np
from scipy import ndimage as ndi
import calibrate as cal
from run_pipeline import make_model, weights
from kikuchi_detect import predict_bands
from atlas import Frame, load, pairwise
from prep import C0
from validate import Model, heldout_reference, region, PPD

FAR = 2.0
Z90 = 1.645


# ---------- main track -------------------------------------------------------------------------
def radon(img):
    b = predict_bands(img)
    return dict(offset=np.array(b["pole_offset_px"]), fixed=np.array(b["pole_px"]) - C0, cov=np.array(b["pole_cov_px2"]), ok=not b["quality"]["abstain"], q=b["quality"], bands=b["bands"])


class MainCal:
    """Gnomonic calibration as in the main track's gated pipeline (run_pipeline.loto), fit on accepted frames."""
    def __init__(s, T, B, floor=3.0, n_boot=100):
        k = [i for i, b in enumerate(B) if b["ok"]]
        T = np.array([T[i] for i in k]); D = np.array([B[i]["offset"] for i in k]); C = np.array([B[i]["cov"] for i in k]); W = np.array([weights(c, floor) for c in C])
        s.m = make_model("gnomonic").fit(D, T, W); r = D - s.m.forward(T)
        s.s2 = max(np.mean(np.sum(r ** 2, 1)) / 2 - np.mean([np.trace(c) / 2 for c in C]), floor ** 2)
        keys = sorted({tuple(t) for t in T}); g = np.array([keys.index(tuple(t)) for t in T]); rng = np.random.default_rng(1); s.bs = []
        for _ in range(n_boot):
            i = np.concatenate([np.where(g == j)[0] for j in rng.choice(len(keys), len(keys))])
            try:
                m = make_model("gnomonic").fit(D[i], T[i], W[i])
                if np.linalg.cond(m.jacobian()) < 1e3: s.bs.append(m)
            except Exception: pass

    def __call__(s, b):
        t = s.m.predict(b["offset"][None])[0]; J = s.m.jacobian(t); p = []
        for m in s.bs:
            try: p.append(m.predict(b["offset"][None])[0])
            except Exception: pass
        cov = cal.propagate_cov(J, b["cov"] + s.s2 * np.eye(2)) + (np.cov(np.array(p).T) if len(p) > 3 else 0)
        return t, Z90 * np.sqrt(np.diag(cov))


# ---------- both methods trained on one set of frames --------------------------------------------
def fit(a):
    key, frames, bands, P, out = a
    tr = [i for i, f in enumerate(frames) if region(f.t) not in out]
    h = [i for i in tr if not frames[i].haadf]
    return key, Model([frames[i] for i in tr], P=P[np.ix_(h, h)]), MainCal([frames[i].t for i in tr], [bands[i] for i in tr])


def both(mods, f, b):
    A, M = mods; r = A.locate(f); ta, ha, _ = A.cal["t_on_d"](r["d"], r["cov"]); tm, hm = M(b)
    return dict(pa=r["d"], gap=r["gap"], mass=r["mass"], ta=ta, ha=ha, pm=b["fixed"], okm=b["ok"], tm=tm, hm=hm, dis=float(np.hypot(*(r["d"] - b["fixed"])) / PPD), t0=A.cal["t_on_d"].t0)


def tune(inner, controls):
    """inner = out-of-fold predictions on training regions only; controls scored by the same out-of-fold models."""
    L = {}
    for hin in (False, True):
        c = [r for r in controls if r["haadf"] == hin]
        L[f"gap_{hin}"] = float(np.sqrt(max(r["gap"] for r in c if r["mode"] != "true") * min(r["gap"] for r in c if r["mode"] == "true")))
    acc = [p for p in inner if p["gap"] >= L[f"gap_{p['haadf']}"] and p["mass"] >= .9]     # frames the atlas accepts
    ok = [p for p in inner if p["okm"]]                                                      # frames the Radon method accepts
    ag = [p["dis"] for p in acc if p["okm"]]
    infl = lambda S, t, h: np.maximum(1, np.quantile([np.abs(p[t] - p["t"]) / p[h] for p in S], .9, axis=0))
    L.update(limit=float(np.quantile(ag, .9)), ka=infl(acc, "ta", "ha"), km=infl(ok, "tm", "hm"), n_inner=len(inner), n_atlas_ok=len(acc), n_main_ok=len(ok), n_both=len(ag))
    return L


def decide(p, L, hin):
    ha, hm = p["ha"] * L["ka"], p["hm"] * L["km"]
    good = p["gap"] >= L[f"gap_{hin}"] and p["mass"] >= .9
    t, h = p["ta"].copy(), ha.copy()
    if p["okm"]:
        w = 1 / np.array([ha[1], hm[1]]) ** 2
        if np.hypot(*p["pa"]) / PPD > FAR: t[1], h[1] = p["tm"][1], hm[1]
        else: t[1], h[1] = (w @ [p["ta"][1], p["tm"][1]]) / w.sum(), min(ha[1], hm[1])   # errors are correlated: no sqrt(2) gain claimed
    st = "abstain" if not good or (p["okm"] and p["dis"] > L["limit"]) else "confirmed" if p["okm"] else "single"
    why = "atlas score" if not good else "poles disagree" if st == "abstain" else ""
    return dict(t=t, h=h, status=st, why=why)


def corrupt(im, mode):
    if mode == "mirror": return im[:, ::-1]
    if mode.startswith("mir_"): return corrupt(im[:, ::-1], mode[4:])
    yy, xx = np.indices(im.shape); x, y = xx - C0[0], yy - C0[1]
    if mode.startswith("nobands"):
        k = np.rint(np.hypot(x, y)).astype(int); mu = np.bincount(k.ravel(), im.ravel()) / np.maximum(np.bincount(k.ravel()), 1)
        return np.random.default_rng(int(mode[7:] or 0)).poisson(np.clip(mu, 0, None)[k]).astype(float)
    a = np.radians(float(mode[3:])); c, s = np.cos(a), np.sin(a)
    return ndi.map_coordinates(im, [-s * x + c * y + C0[1], c * x + s * y + C0[0]], order=1)


WRONG = ("mirror", "nobands", "rot30", "rot60", "rot90", "rot120", "rot150")
G = {}


def wrong(a):
    i, mode = a; p = G["P"][i]; r = region(G["kn"][i].t)
    q = SimpleNamespace(name=p.name, image=corrupt(p.image, mode), known=False); f = Frame(q); b = radon(q.image)
    x = both(G["mods"][(r,)], f, b); d = decide(x, G["tuned"][r], f.haadf)
    old = x["gap"] >= 3 and x["mass"] >= .9
    return dict(name=p.name, mode=mode, haadf=f.haadf, gap=x["gap"], dis=x["dis"], okm=x["okm"], status=d["status"], why=d["why"], atlas_accepts=bool(x["gap"] >= G["tuned"][r][f"gap_{f.haadf}"] and x["mass"] >= .9), atlas_accepts_gap3=bool(old), main_accepts=x["okm"])


def gate_score(a):
    """Atlas score of a real or corrupted frame under the model that leaves out `key` (which contains its region)."""
    key, i, mode = a; p = G["P"][i]
    f = Frame(SimpleNamespace(name=p.name, image=p.image if mode == "true" else corrupt(p.image, mode), known=False)); r = G["mods"][key][0].locate(f)
    return dict(key=key, i=i, name=p.name, mode=mode, haadf=G["kn"][i].haadf, gap=r["gap"])


def ser(o): return o.tolist() if isinstance(o, np.ndarray) else bool(o) if isinstance(o, np.bool_) else float(o)


def main():
    out = sys.argv[1];
    Pk = [p for p in load() if p.known]; Pu = [p for p in load() if not p.known]
    with Pool(8) as po: BB = po.map(radon, [p.image for p in Pk + Pu]); kn = po.map(Frame, Pk); un = po.map(Frame, Pu)
    bk, bu = BB[:len(Pk)], BB[len(Pk):]
    h = [i for i, f in enumerate(kn) if not f.haadf]; P = np.zeros((len(kn),) * 2); P[np.ix_(h, h)] = pairwise([kn[i] for i in h])
    outs = [()] + [(r,) for r in range(4)] + list(combinations(range(4), 2))
    with Pool(8) as po: mods = {k: (a, m) for k, a, m in po.map(fit, [(o, kn, bk, P, o) for o in outs], chunksize=1)}
    print("models fitted", flush=True)
    R = [region(f.t) for f in kn]; G.update(P=Pk, kn=kn, mods=mods)
    jobs = [(k, i, m) for k in outs if k for i in range(len(kn)) if R[i] in k for m in ("true",) + WRONG]
    with Pool(8) as po: gs = po.map(gate_score, jobs, chunksize=4)
    print("gate scores done", flush=True); pred = lambda key, i: dict(both(mods[key], kn[i], bk[i]), t=kn[i].t, i=i, haadf=kn[i].haadf)
    inner = {r: [pred(tuple(sorted((r, q))), i) for q in range(4) if q != r for i in range(len(kn)) if R[i] == q] for r in range(4)}
    tuned = {r: tune(inner[r], [c for c in gs if len(c["key"]) == 2 and r in c["key"] and R[c["i"]] != r]) for r in range(4)}
    rows = []
    for r in range(4):
        te = [i for i in range(len(kn)) if R[i] == r]; ref, _ = heldout_reference([kn[i] for i in te])
        for i, d in zip(te, ref):
            p = pred((r,), i); e = decide(p, tuned[r], kn[i].haadf)
            rows.append(dict(name=kn[i].name, region=r, haadf=kn[i].haadf, label=kn[i].t, ref=d, **{k: p[k] for k in ("pa", "pm", "ta", "ha", "tm", "hm", "gap", "okm", "dis", "t0")}, hak=p["ha"] * tuned[r]["ka"], hmk=p["hm"] * tuned[r]["km"], te=e["t"], he=e["h"], status=e["status"], why=e["why"], mean=np.mean([kn[j].t for j in range(len(kn)) if R[j] != r], 0), n_bands=len(bk[i]["bands"]), main_quality=bk[i]["q"]["pole_sd_px"]))
    # final limits for new frames: all four outer folds are out-of-fold predictions
    final = tune([dict(pred((R[i],), i)) for i in range(len(kn))], [c for c in gs if len(c["key"]) == 1])
    unk = []
    for p, f, b in zip(Pu, un, bu):
        x = both(mods[()], f, b); e = decide(x, final, f.haadf); t0 = x["t0"]
        unk.append(dict(name=p.name, status=e["status"], why=e["why"], pole_px=x["pa"], pole_deg_off_axis=np.hypot(*x["pa"]) / PPD, alpha_beta=e["t"], half90=e["h"], correction=t0 - e["t"], atlas_score=x["gap"], radon_pole_px=x["pm"], radon_ok=x["okm"], disagreement_deg=x["dis"], bands=b["bands"]))
    json.dump(dict(tuned={str(k): v for k, v in tuned.items()}, final=final, rows=rows, unknown=unk, gate_scores=gs, bands={p.name: b["bands"] for p, b in zip(Pk, bk)}), open(out + "/merged.json", "w"), default=ser, indent=1)
    print("rows written", flush=True)
    G.update(tuned=tuned)
    with Pool(8) as po: W = po.map(wrong, [(i, m) for i in range(len(kn)) for m in WRONG], chunksize=2)
    json.dump(W, open(out + "/wrong.json", "w"), default=ser, indent=1); print("controls written", flush=True)


if __name__ == "__main__":
    main()
