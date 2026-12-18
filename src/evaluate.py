"""Nested evaluation from saved fits (seconds to run). Both band sides, both protocols."""
import sys, json, os
import numpy as np
from robust import tune, decide, side, threshold
from merged import ser
from validate import region, PPD

# Band opinions. "pole": line crossing. All others: joint inversion, refitted inside each fold, and they differ in when the band side answers:
#  "inv_outlier"  outlier fraction <= nested threshold (main track's rule). HEADLINE, fixed before its first run, whatever it scores.
#                 LOTO uses the main track's exported flags (inputs/invert_frames_b2c0e95.json); LRO needs the threshold from my own folds,
#                 because the export leaves out one tilt, not one region.
#  "inv_bootsd"   same with bootstrap sd (tried first).
#  "inv_gate"     the detector's original accept flag, and per axis the method with the smaller inner-fold error (added after seeing inv_bootsd).
SIDES = ("pole", "inv_outlier", "inv_bootsd", "inv_gate"); HEAD = "inv_outlier"
EXP = {f["name"]: f for f in json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/../inputs/invert_frames_b2c0e95.json"))["frames"]}
out = sys.argv[1]; J = json.load(open(out + "/merged.json")); ref = {r["name"]: r["ref"] for r in J["rows"]}; names = [r["name"] for r in J["rows"]]
W0 = json.load(open(out + "/wrong.json")); rows, limits, atl, W = [], {}, [], []; hash_ = lambda k: tuple(tuple(x) if isinstance(x, list) else x for x in k)
for proto in ("LRO", "LOTO"):
    fn = f"{out}/fits_{proto}.json"
    if not os.path.exists(fn): continue
    F = {}
    for f in json.load(open(fn)):
        f["key"] = hash_(f["key"]); f["pred"] = [dict(p, g=hash_([p["g"]])[0], ta=np.array(p["ta"]), pa=np.array(p["pa"])) for p in f["pred"]]; F[f["key"]] = f
    groups = [k[0] for k in F if len(k) == 1]; lab = {p["i"]: (p["g"], tuple(p["label"])) for f in F.values() for p in f["pred"]}
    if proto == "LRO":
        for k, f in F.items(): atl.append(dict(left_out=k, n_near=f["n_near"], self_dis=f["self_dis"], phi0=f["phi0"], mirror=f["mirror"], err=float(np.median([np.hypot(*(p["pa"] - ref[p["name"]])) / PPD for p in f["pred"] if not p["haadf"]]))))
    for r in groups:
        inner = []
        for q in groups:
            if q != r:
                f = F[tuple(sorted((r, q)))]; inner.append(dict(f, inner=[p for p in f["pred"] if p["g"] == q]))
        if proto == "LRO": gates = [g for g in J["gate_scores"] if len(g["key"]) == 2 and r in g["key"] and region(lab[g["i"]][1]) != r and F[tuple(g["key"])]["n_near"] > 0]
        else: gates = [g for g in J["gate_scores"] if len(g["key"]) == 1 and lab[g["i"]][1] != r]
        for sd in SIDES:
            if sd == "pole": I, f = inner, F[(r,)]
            else:
                key = "outl" if sd == "inv_outlier" else "sdi"; th = threshold([p for x in inner for p in x["inner"]], key)
                acc = (lambda p: p["okm"]) if sd == "inv_gate" else (lambda p: not EXP[p["name"]]["abstain"]["outlier"]) if sd == HEAD and proto == "LOTO" else (lambda p: p[key] <= th)
                I = [side(x, acc) for x in inner]; f = side(F[(r,)], acc)
            L = tune(I, gates, proto, sd == "inv_gate"); L["band_thr"] = th if sd != "pole" else -1; limits[f"{proto} {r} {sd}"] = L
            for p in f["pred"]:
                e = decide(f, p, L); rows.append(dict(proto=proto, side=sd, ref=ref[p["name"]], **{k: p[k] for k in ("name", "haadf", "label", "pa", "pm", "gap", "okm", "dis", "ta", "tm", "t0", "lev", "sdi", "outl")}, te=e["t"], h=e["h"], h2=e["h2"], status=e["status"], why=e["why"], limit=L["limit"]))
    if proto == "LRO":
        for w in W0:
            r = region(next(x["label"] for x in J["rows"] if x["name"] == w["name"])); L = limits[f"LRO {r} pole"]; m = w["atlas_accepts_gap3"]
            W.append(dict(w, score_ok=bool(m and w["gap"] >= L[f"gap_{w['haadf']}"]), v2=bool(m and w["gap"] >= L[f"gap_{w['haadf']}"] and not (w["okm"] and w["dis"] > L["limit"])), loose=bool(m), loose_limit=bool(m and not (w["okm"] and w["dis"] > L["limit"]))))
g = lambda S, k: np.array([r[k] for r in S], float); T = {}
for pr in ("LRO", "LOTO"):
    for sd in SIDES:
        R = [r for r in rows if r["proto"] == pr and r["side"] == sd]
        if not R: continue
        print(f"\n{pr}, band side = {sd}; status", {s: sum(r["status"] == s for r in R) for s in ("confirmed", "single", "bands only", "abstain")}, "median pole distance atlas-band", round(float(np.median(g(R, "dis"))), 2))
        for nm, S in (("all", R), ("answered", [r for r in R if r["status"] != "abstain"]), ("confirmed", [r for r in R if r["status"] == "confirmed"])):
            for m, t, hs in (("ensemble", "te", ("h", "h2")), ("atlas", "ta", ()), ("bands", "tm", ())):
                e = g(S, t) - g(S, "label"); c = g(S, "t0") - g(S, "label"); p = g(S, "t0") - g(S, t)
                o = dict(n=len(S), mae=np.abs(e).mean(0).round(2).tolist(), **{f"wrong>{th}": [f"{int(((c * p <= 0) & (np.abs(c) > th))[:, k].sum())}/{int((np.abs(c) > th)[:, k].sum())}" for k in (0, 1)] for th in (.25, 1.)})
                d = np.hypot(*(g(S, "pm" if m == "bands" else "pa") - g(S, "ref")).T) / PPD; o["pole_med"], o["pole_max"] = round(float(np.median(d)), 3), round(float(d.max()), 2)
                for x in hs: o["cov_" + x] = (np.abs(e) <= g(S, x)).mean(0).round(2).tolist(); o["half_" + x] = np.median(g(S, x), 0).round(2).tolist()
                T[f"{pr} {sd} {nm} {m}"] = o; print(f"  {nm:9s} {m:8s}", o)
        for r in R: r["status"] == "abstain" and print("   refused", r["name"][:30], r["why"], "dis", round(r["dis"], 2), "limit", round(r["limit"], 2), "gap", round(r["gap"]))
# the two Unknown frames: all 17 frames in training; limits from the 14 leave-one-tilt-out fits, band flag from the main track's export
UN = []
if "LOTO" in {r["proto"] for r in rows} and os.path.exists(out + "/extra.json"):
    acc = lambda p: not EXP[p["name"]]["abstain"]["outlier"]; I = [side(dict(f, inner=f["pred"]), acc) for k, f in F.items() if len(k) == 1]; L = tune(I, [g for g in J["gate_scores"] if len(g["key"]) == 1], "LOTO"); X = json.load(open(out + "/extra.json")); limits["UNKNOWN"] = L
    for u in X["unknown"]:
        f = side(dict(n_near=X["n_near"], self_dis=X["self_dis"], pred=[dict(u, label=None)]), acc); p = f["pred"][0]; e = decide(f, p, L); o = dict(name=u["name"], status=e["status"], why=e["why"], t=e["t"], half=e["h"], atlas_t=u["ta"], bands_t=u["ti"], t0=u["t0"], pole_off_axis_deg=float(np.hypot(*u["pa"]) / PPD), disagreement_deg=p["dis"], band_side_answers=p["okm"], gap=u["gap"], gate=L[f"gap_{u['haadf']}"]); UN.append(o); print("UNKNOWN", {k: np.round(v, 2).tolist() if not isinstance(v, (str, bool)) else v for k, v in o.items()})
# mean-tilt control and group-bootstrap CIs (whole tilts resampled, 10000 draws)
TL = {x["name"]: np.array(x["label"]) for x in J["rows"]}
for r in rows:
    g0 = region(r["label"]) if r["proto"] == "LRO" else tuple(r["label"]); r["mean"] = np.mean([t for t in TL.values() if (region(t) if r["proto"] == "LRO" else tuple(t)) != g0], 0)
rng = np.random.default_rng(0); CI = {}
for pr in ("LRO", "LOTO"):
    R = [r for r in rows if r["proto"] == pr and r["side"] == HEAD]
    if not R: continue
    P0 = {r["name"]: r for r in rows if r["proto"] == pr and r["side"] == "pole"}; t = [tuple(r["label"]) for r in R]; u = sorted(set(t)); ix = [[i for i, x in enumerate(t) if x == v] for v in u]
    err = lambda S, k: np.abs(g(S, k) - g(S, "label")); Z = dict(mean_tilt=err(R, "mean"), bands_line_crossing=err([P0[r["name"]] for r in R], "tm"), bands_joint_inversion=err(R, "tm"), atlas=err(R, "ta"), merged=err(R, "te")); Z["per_axis_POSTHOC"] = np.stack([Z["atlas"][:, 0], Z["bands_joint_inversion"][:, 1]], 1); pe = np.hypot(*(g(R, "pa") - g(R, "ref")).T) / PPD
    ans = np.array([r["status"] != "abstain" for r in R]); B = [np.concatenate([ix[j] for j in rng.integers(0, len(u), len(u))]).astype(int) for _ in range(10000)]; q = lambda v: np.nanpercentile(v, [2.5, 97.5], axis=0).round(2).T.tolist()
    o = {k: dict(mae=v.mean(0).round(2).tolist(), ci=q([v[b].mean(0) for b in B])) for k, v in Z.items()}
    o["merged_answered"] = dict(n=int(ans.sum()), mae=Z["merged"][ans].mean(0).round(2).tolist(), ci=q([Z["merged"][b][ans[b]].mean(0) for b in B]))
    for a_, b_ in (("mean_tilt", "merged"), ("bands_line_crossing", "merged"), ("bands_joint_inversion", "merged"), ("bands_line_crossing", "atlas"), ("atlas", "merged"), ("mean_tilt", "atlas"), ("mean_tilt", "per_axis_POSTHOC"), ("merged", "per_axis_POSTHOC")): d = Z[a_] - Z[b_]; o[f"{a_} minus {b_}"] = dict(mean=d.mean(0).round(2).tolist(), ci=q([d[b].mean(0) for b in B]))
    c = g(R, "t0") - g(R, "label"); p = g(R, "t0") - g(R, "mean"); o["mean_tilt"]["wrong>0.25"] = [f"{int(((c * p <= 0) & (np.abs(c) > .25))[:, k].sum())}/{int((np.abs(c) > .25)[:, k].sum())}" for k in (0, 1)]
    wr = lambda S, k, ref=None: [(lambda c, p: f"{int(((c * p <= 0) & (np.abs(c) > .25)).sum())}/{int((np.abs(c) > .25).sum())}")((g(S, "t0") if ref is None else ref)[:, j] - g(S, "label")[:, j], (g(S, "t0") if ref is None else ref)[:, j] - g(S, k)[:, j]) for j in (0, 1)]
    for k, S_, c_ in (("bands_line_crossing", [P0[r["name"]] for r in R], "tm"), ("bands_joint_inversion", R, "tm"), ("atlas", R, "ta"), ("merged", R, "te")): o[k]["wrong>0.25"] = wr(S_, c_)
    o["per_axis_POSTHOC"]["wrong>0.25"] = [o["atlas"]["wrong>0.25"][0], o["bands_joint_inversion"]["wrong>0.25"][1]]
    mr = np.array([[EXP[r["name"]]["t0_alpha"], EXP[r["name"]]["t0_beta"]] for r in R]); o["on_axis_reference"] = dict(atlas=np.median(g(R, "t0"), 0).round(2).tolist(), main_track=np.median(mr, 0).round(2).tolist())
    o["wrong_with_main_track_reference"] = {k: wr(R, c_, mr) for k, c_ in (("bands_joint_inversion", "tm"), ("atlas", "ta"), ("merged", "te"))}
    o["atlas_pole_error_median"] = dict(value=round(float(np.median(pe)), 3), ci=q([np.median(pe[b]) for b in B])); CI[pr] = o; print("\nCI", pr)
    for k, v in o.items(): print("  ", k, v)
    if pr == "LOTO": print("   my LOTO inversion minus export, max abs (deg)", np.max([np.abs(np.array(r["tm"]) - [EXP[r["name"]]["alpha_hat"], EXP[r["name"]]["beta_hat"]]) for r in R], 0).round(3))
for k, v in limits.items():
    if k.startswith("LRO"): print(k, {a: b if isinstance(b, list) else round(float(b), 2) for a, b in v.items()})
for r in rows:
    if r["side"] == HEAD and r["proto"] == "LRO": print(r["name"][:34], r["label"], "bands", np.round(r["tm"], 2), "atlas", np.round(r["ta"], 2), "pole err bands", round(float(np.hypot(*(np.array(r["pm"]) - r["ref"])) / PPD), 2), "outlier", round(r["outl"], 3), "band side answers", r["okm"], "lim/dis", round(r["dis"], 2))
for a in atl: print(a)
T["wrong"] = dict(n=len(W), score=sum(w["score_ok"] for w in W), v2=sum(w["v2"] for w in W), loose=sum(w["loose"] for w in W), loose_limit=sum(w["loose_limit"] for w in W)); print("wrong accepted", T["wrong"])
if os.path.exists(out + "/extra.json"):
    X = json.load(open(out + "/extra.json")); lab_ = {x["name"]: x["label"] for x in J["rows"]}
    for sd in SIDES:
        acc = []
        for w in X["wrong"]:
            L = limits[f"LRO {region(lab_[w['name']])} {sd}"]; ok = w["okm"] if sd in ("pole", "inv_gate") else w["outl" if sd == HEAD else "sdi"] <= L["band_thr"]; d = w["dis"] if sd == "pole" else w["disi"]
            acc.append((w["gap"] >= 3 and w["mass"] >= .9 and not (ok and d > L["limit"]), w["gap"] >= L[f"gap_{w['haadf']}"] and w["mass"] >= .9, w["gap"] >= L[f"gap_{w['haadf']}"] and w["mass"] >= .9 and not (ok and d > L["limit"]), ok))
        T["wrong " + sd] = dict(zip(("gap3_and_limit", "nested_score", "full_rule", "band_side_accepts"), np.sum(acc, 0).tolist()), n=len(acc)); print("wrong patterns,", sd, T["wrong " + sd])
if os.path.exists(out + "/wrong_more.json"):      # kinds of wrong pattern that no gate was tuned on
    M = json.load(open(out + "/wrong_more.json")); L_ = lambda w: limits[f"LRO {region(lab_[w['name']])} {HEAD}"]
    hit = [dict(name=w["name"], mode=w["mode"], haadf=w["haadf"], gap=w["gap"]) for w in M if w["mass"] >= .9 and w["gap"] >= L_(w)[f"gap_{w['haadf']}"] and not (w["outl"] <= L_(w)["band_thr"] and w["disi"] > L_(w)["limit"])]
    by = {n: np.mean([h_["name"] == n for h_ in hit]) * len(hit) / sum(w["name"] == n for w in M) if hit else 0. for n in {w["name"] for w in M}}; tt = sorted({tuple(v) for v in lab_.values()}); bt = [[by[n] for n in by if tuple(lab_[n]) == v] for v in tt]; rg = np.random.default_rng(1)
    T["wrong more"] = dict(n=len(M), accepted=len(hit), by_kind={k: f"{sum(h_['mode'].startswith(k) for h_ in hit)}/{sum(w['mode'].startswith(k) for w in M)}" for k in ("rot", "mir", "nob")}, halo=f"{sum(not h_['haadf'] for h_ in hit)}/{sum(not w['haadf'] for w in M)}", disk_only=f"{sum(h_['haadf'] for h_ in hit)}/{sum(w['haadf'] for w in M)}", rate_ci=np.percentile([np.mean(np.concatenate([bt[i] for i in rg.integers(0, len(bt), len(bt))])) for _ in range(10000)], [2.5, 97.5]).round(3).tolist(), hits=hit); print("wrong patterns, new kinds,", T["wrong more"])
S = json.load(open(out + "/subsets.json")); lim = float(np.median([v["limit"] for k, v in limits.items() if k.startswith("LRO") and k.endswith("pole")]))
for n in (3, 4, 5, 6, 8, 10, 0):
    q = [s for s in S if n in (0, s["n"])]; bad = np.array([s["err_free"] > .5 for s in q]); a = np.array([s["near"] == 0 for s in q]); b = np.array([s.get("self_dis", 99) > lim for s in q]); u = np.array([s.get("err_bands", 99) > .5 for s in q])
    T[f"subsets {n or 'all'}"] = o = {k: int(v) for k, v in dict(n=len(q), failed=bad.sum(), near_catches=(bad & a).sum(), near_false=(~bad & a).sum(), band_catches=(bad & b).sum(), band_false=(~bad & b).sum(), failed_if_band_anchored=u.sum()).items()}; print("subsets", n or "all", o)
json.dump(dict(headline=HEAD, unknown=UN, ci=CI, table=T, rows=rows, limits=limits, atlases=atl, wrong=W), open(out + "/v2.json", "w"), default=ser, indent=1)
