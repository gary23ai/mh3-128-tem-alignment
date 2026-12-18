"""Joint inversion on (a) the 119 wrong patterns, with each region's own left-out model, and (b) the two Unknown frames, all 17 frames in training."""
import sys, json
from types import SimpleNamespace
from multiprocessing import Pool
import numpy as np
from merged import radon, load, corrupt, WRONG, MainCal, ser
from validate import Model, pairwise, region, PPD
from atlas import Frame
from robust import Inverter
G = {}


def model(out):
    kn, bk, P = G["kn"], G["bk"], G["P"]; tr = [i for i in range(len(kn)) if region(kn[i].t) != out]; h = [i for i in tr if not kn[i].haadf]
    A = Model([kn[i] for i in tr], P=P[np.ix_(h, h)], temp=False, bands=[bk[i] for i in tr]); M = MainCal([kn[i].t for i in tr], [bk[i] for i in tr], n_boot=40)
    return out, A, Inverter([kn[i].t for i in tr], [bk[i] for i in tr], M.m)


def one(a):
    key, name, im, mode = a; A, I = G["mods"][key]; im = im if mode == "true" else corrupt(im, mode); f = Frame(SimpleNamespace(name=name, image=im, known=False)); b = radon(im); r = A.locate(f); c = A.cal["t_on_d"]; o = I(b)
    return dict(name=name, mode=mode, gap=r["gap"], mass=r["mass"], pa=r["d"], ta=c(r["d"], r["cov"])[0], lev=float(np.sqrt(1 + np.r_[r["d"], 1] @ c.UtUi @ np.r_[r["d"], 1])), okm=b["ok"], pm=b["fixed"], disi=float(np.hypot(*(r["d"] - o["pi"])) / PPD), dis=float(np.hypot(*(r["d"] - b["fixed"])) / PPD), haadf=f.haadf, t0=c.t0, **o)


if __name__ == "__main__":
    out = sys.argv[1]; L = load(); Pk = [p for p in L if p.known]; Pu = [p for p in L if not p.known]
    with Pool(8) as po: bk = po.map(radon, [p.image for p in Pk]); kn = po.map(Frame, Pk)
    h = [i for i, f in enumerate(kn) if not f.haadf]; P = np.zeros((len(kn),) * 2); P[np.ix_(h, h)] = pairwise([kn[i] for i in h]); G.update(kn=kn, bk=bk, P=P)
    with Pool(5) as po: G["mods"] = {k: (a, i) for k, a, i in po.map(model, [0, 1, 2, 3, -1])}
    if len(sys.argv) > 2:      # 340 wrong patterns of kinds not used for any gate; list fixed before the first run
        MORE = [f"rot{a}" for a in (15, 45, 75, 105, 135, 165)] + [f"mir_rot{a}" for a in range(15, 180, 15)] + ["nobands1", "nobands2", "nobands3"]
        with Pool(8) as po: W = po.map(one, [(region(f.t), p.name, p.image, m) for f, p in zip(kn, Pk) for m in MORE], chunksize=4)
        json.dump(W, open(out + "/wrong_more.json", "w"), default=ser); print("MORE DONE", len(W)); sys.exit()
    with Pool(8) as po:
        W = po.map(one, [(region(f.t), p.name, p.image, m) for f, p in zip(kn, Pk) for m in WRONG]); U = po.map(one, [(-1, p.name, p.image, "true") for p in Pu])
    A, I = G["mods"][-1]; json.dump(dict(wrong=W, unknown=U, self_dis=A.self_dis, n_near=len(A.near_axis), phi0=I.phi0, mirror=I.mir), open(out + "/extra.json", "w"), default=ser, indent=1); print("EXTRA", A.self_dis, I.phi0, I.mir)
    for u in U: print(u)
