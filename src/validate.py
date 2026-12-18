"""Leave-region-out (LRO) and leave-one-tilt-out (LOTO) validation.

* Nothing from a held-out region enters the atlas, the pole, the tilt calibration, the inner-disk
  scale or the uncertainty temperature.
* The beam-angle reference of a held-out region is built ONLY from that region's own frames
  (own stitching + own 2-fold pole), so it shares no frame with the training atlas that is tested.
  For LOTO it is the 2-fold pole of the single held-out frame, if that frame passes a quality gate.
  (v1 used offsets from all frames: a leak, found by audit and removed.)
* Calibrations: "d_on_t" = affine d = J t + c (as the main track; fixed before scoring);
  "t_on_d" = affine t = K d + k. Added after v1: d is known ~20x better than the labels, so the
  labels are the noisy variable and belong on the left-hand side.
"""
import sys, json, csv, pickle
from multiprocessing import Pool
import numpy as np
from scipy import stats, ndimage as ndi
from atlas import *
from atlas import c2_surface

PPD = 22.8278                 # px/deg from the scale bar + 300 kV wavelength (main track physics)
GATE = 10.0                   # minimum log-likelihood gap for a single-frame 2-fold reference (set before use)
CELL = 40.0                   # px^2 per independent sample of the band-passed image
G = np.arange(-DMAX, DMAX + 1)
GX, GY = np.meshgrid(G, G)


def region(t):
    a, b = t
    return 0 if a <= -5 else 1 if a <= -2.5 else 2 if b >= 2.5 else 3


def loglik(f, A, W, s_in, sign=-1):
    """Profile Gaussian log-likelihood over the pole offset; halo + (contrast-inverted) inner disk."""
    out = 0
    for w, sgn, s in ((f.wo, 1, 1.0), (f.wi, sign, s_in)):
        C, ov = surface(A, W, sgn * f.z, w)
        l = -0.5 * ov / CELL * np.log1p(-np.clip(C, 0, .99) ** 2)
        if s != 1.0:              # inner pattern sits at s*d
            l = ndi.map_coordinates(l, [GY * s + DMAX, GX * s + DMAX], order=1)
        out = out + l
    return out


def posterior(l, T):
    p = np.exp((l - l.max()) / T); p /= p.sum()
    d, _ = peak(l)
    near = np.hypot(GX - d[0], GY - d[1]) < 12
    m = p[near].sum()
    q = p * near / m
    mu = np.array([(q * GX).sum(), (q * GY).sum()])
    cov = np.array([[(q * (GX - mu[0]) ** 2).sum(), (q * (GX - mu[0]) * (GY - mu[1])).sum()]] * 2)
    cov[1] = cov[0, 1], (q * (GY - mu[1]) ** 2).sum()
    d2, _ = second_peak(l, d)
    i, j = np.rint(d2 + DMAX).astype(int)[::-1].clip(0, 2 * DMAX)
    return d, cov + np.eye(2) / 12, float(m), d2, float((l.max() - l[i, j]) / T)


class Cal:
    """Tilt calibration with Student-t prediction intervals."""
    def __init__(s, X, Y, kind):
        s.kind, n = kind, len(X)
        s.dof = max(len(np.unique(X, axis=0)) - 3, 1)
        U, V = (X, Y) if kind == "d_on_t" else (Y, X)
        U1 = np.c_[U, np.ones(n)]
        s.B, *_ = np.linalg.lstsq(U1, V, rcond=None)
        R = V - U1 @ s.B
        s.S = R.T @ R / max(n - 3, 1)
        s.UtUi = np.linalg.pinv(U1.T @ U1)
        if kind == "d_on_t":
            s.J = s.B[:2].T; s.t0 = -np.linalg.solve(s.J, s.B[2])
        else:
            s.K = s.B[:2].T; s.t0 = s.B[2].copy()

    def __call__(s, d, cov):
        if s.kind == "d_on_t":
            t = s.t0 + np.linalg.solve(s.J, d); x = np.r_[t, 1]; Ji = np.linalg.inv(s.J)
            c = Ji @ (cov + s.S * (1 + x @ s.UtUi @ x)) @ Ji.T
        else:
            t = s.t0 + s.K @ d; x = np.r_[d, 1]
            c = s.K @ cov @ s.K.T + s.S * (1 + x @ s.UtUi @ x)
        return t, stats.t.ppf(.95, s.dof) * np.sqrt(np.diag(c)), c


_NA = {}


def near_axis(f):
    """Label-free: the frame's own 2-fold centre is unambiguous, so the zone axis is well inside its halo."""
    if f.name not in _NA:
        _NA[f.name] = c2_single(f)[1] > GATE
    return _NA[f.name]


def c2_near(A, W, c0, rad=34.0, R=130):
    """2-fold centre within rad px (1.5 deg) of c0."""
    C, ov = c2_surface(A, W, R); g = np.arange(-2 * R, 2 * R + 1) / 2; X, Y = np.meshgrid(g, g)
    d, _ = peak(np.where((np.hypot(X - c0[0], Y - c0[1]) < rad) & (ov > .05 * ov.max()), C, 0))
    return (d + DMAX) / 2 - R


class Model:
    def __init__(s, train, P=None, seed=0, temp=True, rounds=4, bands=None, origin="free", fit_sign=False):
        """(merged) temp=False skips the temperature estimate (it was < 1, i.e. unused, in every fold);
        bands = band-method results for `train`; origin="bands" searches the 2-fold centre only near the band poles."""
        rng = np.random.default_rng(seed)
        hal = [f for f in train if not f.haadf]
        D, V, _ = register(hal, "wo", P=P, rounds=rounds)
        A, W = stitch(hal, D, "wo")
        c, s.c2, _ = c2_pole(A, W)
        s.near_axis = [f.name for f in hal if near_axis(f)]
        s.self_dis = s.origin_shift = float("nan")
        if bands is not None:
            b = [(bands[[g is f for g in train].index(True)], d) for f, d in zip(hal, D)]
            o = np.array([x["fixed"] - d for x, d in b if x["ok"]])
            if len(o):
                c0 = np.median(o, 0); cb = c2_near(A, W, c0)
                s.origin_shift = float(np.hypot(*(cb - c)) / PPD)
                if origin == "bands": c = cb
                s.self_dis = float(np.median(np.hypot(*(o - c).T)) / PPD)
        D = D + c
        s.A, s.W = stitch(hal, D, "wo"); s.hal, s.D = hal, D
        # inner-disk scale; contrast is inverted on the real microscope, the twin does not invert it (fit_sign=True)
        grid = np.arange(0.8, 1.021, 0.01); best = {}
        for sg in ((-1, 1) if fit_sign else (-1,)):
            sc = np.zeros(len(grid))
            for f, d in zip(hal, D):
                if np.hypot(*d) > 15:
                    C, _ = surface(s.A, s.W, sg * f.z, f.wi)
                    sc += ndi.map_coordinates(C, [d[1] * grid + DMAX, d[0] * grid + DMAX], order=1)
            best[sg] = (sc.max(), float(grid[np.argmax(sc)]) if sc.any() else 0.87)
        s.sign = max(best, key=lambda k: best[k][0]); s.s_in = best[s.sign][1]
        # temperature: spread between localisations on two disjoint half atlases, 3 random splits
        r = []
        for _ in range(3 if temp and len(hal) >= 5 else 0):
            h = rng.permutation(len(hal)) % 2
            for j in range(len(hal)):
                e, v = [], []
                for k in (0, 1):
                    o = [i for i in range(len(hal)) if h[i] == k and i != j]
                    l = loglik(hal[j], *stitch([hal[i] for i in o], D[o], "wo"), s.s_in)
                    d, cov, *_ = posterior(l, 1.0); e.append(d); v.append(np.trace(cov))
                r.append(np.sum((e[0] - e[1]) ** 2) / sum(v))
        s.T_raw = float(np.median(r) / 0.69) if r else 1.0   # median of chi2_2 / 2 is 0.69
        s.T = max(1.0, s.T_raw)
        X, Y = [], []
        for f in train:
            X.append(f.t)
            Y.append(D[[g is f for g in hal].index(True)] if not f.haadf else s.locate(f)["d"])
        s.Xc, s.Yc = np.array(X), np.array(Y)
        s.cal = {k: Cal(s.Xc, s.Yc, k) for k in ("d_on_t", "t_on_d")}

    def locate(s, f):
        d, cov, m, d2, gap = posterior(loglik(f, s.A, s.W, s.s_in, s.sign), s.T)
        return dict(d=d, cov=cov, mass=m, d2=d2, gap=gap)


def heldout_reference(test):
    """Pole offsets of a held-out region from its own frames only (disjoint from the training atlas)."""
    hal = [f for f in test if not f.haadf]
    D = register(hal, "wo")[0]
    c, q = c2_ll(*stitch(hal, D, "wo"))
    D = D + c; A, W = stitch(hal, D, "wo")
    out = []
    for f in test:
        out.append(D[[g is f for g in hal].index(True)] if not f.haadf else posterior(loglik(f, A, W, .87), 1.0)[0])
    return np.array(out), q


def ncc0(f, g):
    w = np.sqrt(f.use * g.use)
    return (w * f.z * g.z).sum() / np.sqrt((w * f.z ** 2).sum() * (w * g.z ** 2).sum())


def fold(a):
    frames, P, tag, te = a
    tr = [i for i in range(len(frames)) if i not in te]
    train, test = [frames[i] for i in tr], [frames[i] for i in te]
    h = [i for i in tr if not frames[i].haadf]
    M_ = Model(train, P=P[np.ix_(h, h)]); rows = []
    if tag.startswith("LRO"):
        ref, q = heldout_reference(test); rq = [q] * len(te)
    else:
        z = [c2_single(f) if not f.haadf else (np.full(2, np.nan), 0.) for f in test]
        rq = [x[1] for x in z]; ref = np.array([x[0] if x[1] > GATE else np.full(2, np.nan) for x in z])
    Tt, Dt = M_.Xc, M_.Yc; keys = [tuple(t) for t in Tt]
    nnq = np.quantile([np.abs(Tt[max((j for j in range(len(tr)) if keys[j] != keys[i]), key=lambda j: ncc0(train[i], train[j]))] - Tt[i]) for i in range(len(tr))], .9, axis=0)
    mnq = np.quantile(np.abs(Tt - Tt.mean(0)), .9, axis=0)
    nan = np.full(2, np.nan)
    for i, f in enumerate(test):
        r = M_.locate(f); k = int(np.argmax([ncc0(f, g) for g in train]))
        hd = 1.645 * np.sqrt(np.diag(r["cov"]))
        meth = [("atlas_" + c, *M_.cal[c](r["d"], r["cov"])[:2], r["d"], hd) for c in M_.cal]
        if np.isfinite(ref[i]).all():   # error left if localisation were perfect (disjoint reference)
            meth += [("perfectloc_" + c, *M_.cal[c](ref[i], np.zeros((2, 2)))[:2], ref[i], nan) for c in M_.cal]
        meth += [("nn_image", Tt[k], nnq, Dt[k], nan), ("mean_tilt", Tt.mean(0), mnq, Dt.mean(0), nan)]
        t0 = M_.cal["t_on_d"].t0
        for m, t, hh, d, q90 in meth:
            rows.append(dict(tag=tag, method=m, name=f.name, region=region(f.t), haadf=f.haadf, a=f.t[0], b=f.t[1], ah=t[0], bh=t[1], ha=hh[0], hb=hh[1],
                             t0a=t0[0], t0b=t0[1], rx=ref[i][0], ry=ref[i][1], refq=rq[i], dx=d[0], dy=d[1], hx=q90[0], hy=q90[1],
                             mass=r["mass"], gap=r["gap"], d2x=r["d2"][0], d2y=r["d2"][1]))
    info = dict(tag=tag, n_train=len(train), T_raw=M_.T_raw, s_in=M_.s_in, c2=M_.c2, t0={k: c.t0.tolist() for k, c in M_.cal.items()}, dof=M_.cal["d_on_t"].dof, refq=[float(x) for x in rq])
    if tag.startswith("LRO"):
        pickle.dump((M_, te, ref), open(f"{sys.argv[1]}/{tag}.pkl", "wb"))
    return rows, info


def boot(R, fn, n=4000):
    """95% CI, resampling whole tilts."""
    rng = np.random.default_rng(0); k = sorted({(r["a"], r["b"]) for r in R}); by = [np.array([fn(r) for r in R if (r["a"], r["b"]) == q]) for q in k]
    return [float(x) for x in np.quantile([np.concatenate([by[i] for i in rng.integers(0, len(k), len(k))]).mean() for _ in range(n)], [.025, .975])]


def summary(R):
    g = lambda k: np.array([r[k] for r in R], float)
    ea, eb = g("ah") - g("a"), g("bh") - g("b")
    o = dict(n=len(R), mae_a=np.abs(ea).mean(), mae_b=np.abs(eb).mean(), med_tot=np.median(np.hypot(ea, eb)), p90_tot=np.quantile(np.hypot(ea, eb), .9),
             cov90_a=(np.abs(ea) <= g("ha")).mean(), cov90_b=(np.abs(eb) <= g("hb")).mean(), med_half_a=np.median(g("ha")), med_half_b=np.median(g("hb")))
    for x, h, t0 in (("a", "ah", "t0a"), ("b", "bh", "t0b")):
        ct, cp = g(t0) - g(x), g(t0) - g(h); m = np.abs(ct) > .25
        o["wrongdir_" + x] = float((ct[m] * cp[m] <= 0).mean()) if m.any() else None; o["n_dir_" + x] = int(m.sum())
    o["ci_a"] = boot(R, lambda r: abs(r["ah"] - r["a"])); o["ci_b"] = boot(R, lambda r: abs(r["bh"] - r["b"]))
    ok = np.isfinite(g("rx")); o["n_ref"] = int(ok.sum())
    if ok.any() and not R[0]["method"].startswith("perfect"):
        e = np.hypot(g("dx") - g("rx"), g("dy") - g("ry"))[ok] / PPD
        far = ok & (np.hypot(g("rx"), g("ry")) > 10)
        dot = g("dx") * g("rx") + g("dy") * g("ry")
        o.update(beam_med_deg=np.median(e), beam_p90_deg=np.quantile(e, .9), beam_max_deg=e.max(), beam_wrongdir=(dot[far] <= 0).mean(), n_far=int(far.sum()))
        if R[0]["method"].startswith("atlas"):
            o["beam_cov90"] = np.r_[(np.abs(g("dx") - g("rx")) <= g("hx"))[ok], (np.abs(g("dy") - g("ry")) <= g("hy"))[ok]].mean()
            o["min_mass"], o["min_gap"] = g("mass").min(), g("gap").min()
    return {k: (v if v is None or isinstance(v, list) else float(v)) for k, v in o.items()}


def show(s):
    return {k: (None if x is None else [round(y, 2) for y in x] if isinstance(x, list) else round(x, 3)) for k, x in s.items()}


if __name__ == "__main__":
    out = sys.argv[1]
    P_ = load(); kn = [Frame(p) for p in P_ if p.known]
    h = [i for i, f in enumerate(kn) if not f.haadf]
    P = np.zeros((len(kn),) * 2); P[np.ix_(h, h)] = pairwise([kn[i] for i in h])
    regs = np.array([region(f.t) for f in kn]); keys = sorted({tuple(map(float, f.t)) for f in kn})
    jobs = [(kn, P, f"LRO{r}", np.where(regs == r)[0].tolist()) for r in range(4)]
    jobs += [(kn, P, f"LOTO{k}", [i for i, f in enumerate(kn) if tuple(f.t) == k]) for k in keys]
    with Pool(8) as po:
        res = po.map(fold, jobs, chunksize=1)
    rows = [r for a, _ in res for r in a]
    met = dict(ppd=PPD, gate=GATE, folds=[b for _, b in res])
    ms = list(dict.fromkeys(r["method"] for r in rows))
    for prot in ("LRO", "LOTO"):
        for sub, flt in (("", lambda r: True), ("_halo", lambda r: not r["haadf"]), ("_haadf_in", lambda r: r["haadf"]), ("_without_-267+183", lambda r: r["a"] != -2.67)):
            met[prot + sub] = {m: summary(q) for m in ms if (q := [r for r in rows if r["tag"].startswith(prot) and r["method"] == m and flt(r)])}
    met["LRO_by_region"] = {str(k): {m: summary([r for r in rows if r["tag"] == f"LRO{k}" and r["method"] == m]) for m in ms} for k in range(4)}
    met["single_frame_c2"] = [dict(name=f.name, c2=(q := c2_single(f))[0].tolist(), quality=q[1], passes=q[1] > GATE) for f in kn if not f.haadf]
    json.dump(met, open(out + "/metrics.json", "w"), indent=1, default=float)
    with open(out + "/cv_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
    for p in ("LRO", "LRO_haadf_in", "LRO_without_-267+183", "LOTO"):
        print("==", p)
        for m, s in met[p].items(): print(f"{m:18s}", show(s))
    for i in met["folds"]: print(i)
    for r in rows:
        if r["method"] == "atlas_t_on_d": print(f"{r['tag'][:4]} {r['name']:38s} ref=({r['rx']:.1f},{r['ry']:.1f}) q={r['refq']:.0f} d=({r['dx']:.1f},{r['dy']:.1f})±({r['hx']:.1f},{r['hy']:.1f}) m={r['mass']:.3f} gap={r['gap']:.0f} t=({r['a']},{r['b']}) hat=({r['ah']:.2f},{r['bh']:.2f})±({r['ha']:.2f},{r['hb']:.2f})")
    for q in met["single_frame_c2"]: print("C2", q["name"], np.round(q["c2"], 1), round(q["quality"], 1), q["passes"])
