"""Step 4: closed-loop [110] alignment in the main track's digital twin, driven by the merged pole finder.

Differences from the main track's loop, all to make it harder to fool ourselves:
* the loop stops when ITS OWN pole reading is < 0.10 deg, not when the twin's hidden truth is; success then means the true
  misorientation is <= 0.15 deg. A wrong "aligned" call is counted as a false stop.
* the beam centre is fixed, as measured on the real camera.
The twin atlas is built from 14 simulated frames at the 14 real tilts. Gate and limit are the real-data ones, unchanged.
The band side here is the line-crossing pole, not the joint inversion (the twin run predates the swap).
Policies: bands (main track detector) | atlas (no checks) | merged (atlas + band check; bands only if the atlas is unusable).
Abstain = take the image again; two in a row = hand over to the operator (not a success, not a false stop).
"""
import sys, json
from multiprocessing import Pool
from types import SimpleNamespace
import numpy as np
from digital_twin import Twin
from atlas import Frame
from prep import C0
from merged import radon
from validate import Model, PPD

TOL_READ, TOL_TRUE, MAX_IMG, MAX_STEP = .10, .15, 8, 3.0
SC = {"halo visible": dict(haadf=False, scale=(1, 1)), "HAADF in (disk only)": dict(haadf=True, scale=(1, 1)), "beta gain wrong x0.5": dict(haadf=False, scale=(1, .5)), "atlas origin 6.6 deg wrong": dict(haadf=False, scale=(1, 1), fault=6.6)}
G = {}


def frame(im): return Frame(SimpleNamespace(name="twin", image=im, known=False))


def train_frame(a):
    k, t = a; tw = Twin(G["A"], G["t0"], PPD, seed=100 + k); im = tw.render(t, center=C0 - 256)
    f = Frame(SimpleNamespace(name=f"twin{k}", image=im, known=True, alpha=t[0], beta=t[1])); f.truth = tw.true_pole_px(t); return f, radon(im)


def read(policy, im, fault):
    """-> (pole px or None, source)"""
    m = G["model"]; b = radon(im) if policy != "atlas" else None
    if policy == "bands": return (b["fixed"], "bands") if b["ok"] else (None, "bands refuse")
    f = frame(im); r = m.locate(f); d = r["d"] + fault
    if policy == "atlas": return d, "atlas"
    if m.self_dis_fault(fault) > G["limit"]: return (b["fixed"], "bands only") if b["ok"] else (None, "atlas unusable")
    if r["gap"] < G["gap"][f.haadf] or r["mass"] < .9: return None, "atlas score"
    if b["ok"] and np.hypot(*(d - b["fixed"])) / PPD > G["limit"]: return None, "poles disagree"
    return d, "confirmed" if b["ok"] else "single"


def run(a):
    sc, policy, k, start = a; c = SC[sc]; tw = Twin(G["A"], G["t0"], PPD, haadf_in=c["haadf"], A_true_scale=c["scale"], seed=1000 + k); tw.t = np.array(start, float)
    an = np.random.default_rng(k).uniform(0, 2 * np.pi); fault = c.get("fault", 0) * PPD * np.array([np.cos(an), np.sin(an)]); tr = []; miss = 0; end = "out of images"
    for n in range(1, MAX_IMG + 1):
        d, src = read(policy, tw.render(center=C0 - 256), fault); true = tw.true_pole_px(); mis = float(tw.misorientation()); tr.append(dict(n=n, mis=mis, src=src, err=None if d is None else float(np.hypot(*(d - true)) / PPD)))
        if d is None:
            miss += 1
            if miss == 2: end = "handed over"; break
            continue
        miss = 0
        if np.hypot(*d) / PPD < TOL_READ: end = "aligned" if mis <= TOL_TRUE else "false stop"; break
        dt = -np.linalg.solve(G["A"], d); s = np.linalg.norm(dt); tw.move(dt * min(1, MAX_STEP / s))
    return dict(scenario=sc, policy=policy, k=k, end=end, images=n, final=float(tw.misorientation()), trace=tr)


def main():
    out = sys.argv[1]; here = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
    m = json.load(open(here + "/../inputs/main_metrics_bc20b30.json"))["calibration_full"]; J = json.load(open(out + "/v2.json"))
    L = [v for k, v in J["limits"].items() if k.startswith("LRO") and k.endswith("pole")]
    G.update(A=np.array(m["A_affine_px_per_deg"]), t0=np.array(m["t0_affine"]), limit=float(np.median([v["limit"] for v in L])), gap={h: float(np.median([v[f"gap_{h}"] for v in L])) for h in (False, True)})
    T = sorted({tuple(r["label"]) for r in J["rows"]})
    with Pool(8) as po: X = po.map(train_frame, [(k, t) for k, t in enumerate(T)])
    fr, b = [x[0] for x in X], [x[1] for x in X]; M = Model(fr, temp=False, bands=b, fit_sign=True)
    M.self_dis_fault = lambda fault, o=np.array([x["fixed"] - d for x, d in zip(b, M.D) if x["ok"]]): float(np.median(np.hypot(*(o - fault).T)) / PPD)
    G["model"] = M; e = np.hypot(*(M.D - np.array([f.truth for f in fr])).T) / PPD
    info = dict(limit=G["limit"], gap={str(k): v for k, v in G["gap"].items()}, n_atlas=len(fr), atlas_err_med=float(np.median(e)), atlas_err_max=float(e.max()), self_dis=M.self_dis, near=len(M.near_axis), sign=M.sign, s_in=M.s_in, c2=M.c2); print(info, flush=True)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40; rng = np.random.default_rng(42); S = np.stack([rng.uniform(-8, 1.5, 40), rng.uniform(1.8, 3.4, 40)], 1)[:n]     # same starts as the main track
    jobs = [(s, p, k, S[k]) for k in range(n) for s in SC for p in ("bands", "atlas", "merged") if not (p == "bands" and "fault" in SC[s])]; R = []
    with Pool(8) as po:
        for r in po.imap_unordered(run, jobs): R.append(r)
    json.dump(dict(info=info, runs=R), open(out + ("/twin.json" if n == 40 else "/twin_quick.json"), "w"), indent=1)
    for s in SC:
        for p in ("bands", "atlas", "merged"):
            q = [r for r in R if r["scenario"] == s and r["policy"] == p]
            if q:
                al = [r["images"] for r in q if r["end"] == "aligned"]; er = [t["err"] for r in q for t in r["trace"] if t["err"] is not None]
                print(f"{s:28s} {p:7s} n={len(q)}", {e: sum(r["end"] == e for r in q) for e in ("aligned", "false stop", "handed over", "out of images")}, "mean images", round(float(np.mean(al)), 2) if al else None, "median final mis", round(float(np.median([r["final"] for r in q])), 3), "pole err med/p90", np.round(np.quantile(er, [.5, .9]), 3).tolist() if er else None, flush=True)
    src = {}
    for r in R:
        if r["policy"] == "merged":
            for t in r["trace"]: src.setdefault(r["scenario"], {}).setdefault(t["src"], 0); src[r["scenario"]][t["src"]] += 1
    print(src); print("TWIN DONE")


if __name__ == "__main__":
    main()
