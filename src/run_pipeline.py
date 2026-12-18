"""End-to-end: detect bands + pole in every pattern, calibrate pole offset ->
stage tilt, leave-one-tilt-out (LOTO) validation, predict the UNKNOWN patterns.

Usage:  python run_pipeline.py [--data DIR] [--out ../results]
"""
from __future__ import annotations

# (merged) _env import removed: its low-priority setting was for the shared laptop

import argparse
import json
import os

import numpy as np

from kikuchi_io import DEFAULT_ROOT, load_all
from kikuchi_detect import detect, DISK_ONLY_RATIO, POLE_SD_MAX_PX
import calibrate as cal

PX_PER_DEG_SCALEBAR = None  # filled from physics below


def physics_px_per_deg(bar_px=51.5, bar_inv_nm=20.0, kv=300.0):
    """Camera scale from the FluCam scale bar (20 1/nm = bar_px px) and the
    relativistic electron wavelength. Returns px per degree of beam tilt."""
    h, m0, e, c = 6.62607015e-34, 9.1093837e-31, 1.602176634e-19, 2.99792458e8
    V = kv * 1e3
    lam = h / np.sqrt(2 * m0 * e * V * (1 + e * V / (2 * m0 * c**2)))  # m
    mrad_per_px = (bar_inv_nm / bar_px) * 1e9 * lam * 1e3
    return np.deg2rad(1.0) * 1e3 / mrad_per_px, lam


def load_detections(data, cache, n_boot=300):
    pats = [p for p in load_all(data)]
    # duplicates found by byte comparison (see README): drop them
    drop = {"23.29.09 FluCam 00", "22.44.39 FluCam -308 +288 no aperture"}
    pats = [p for p in pats if p.name not in drop]
    rows = []
    for p in pats:
        d = detect(p.image, n_boot=n_boot)
        rows.append(dict(name=p.name, alpha=p.alpha, beta=p.beta, tags=p.tags,
                         haadf_in=("haadf" not in p.tags),
                         center=d.center.tolist(), disk_radius=float(d.disk_radius),
                         halo_ratio=float(d.halo_ratio),
                         pole=d.pole.tolist(), offset=d.offset.tolist(),
                         pole_cov=d.pole_cov.tolist(), lines=d.lines.tolist()))
        print(f"{p.name:42s} off=({d.offset[0]:7.1f},{d.offset[1]:7.1f}) "
              f"sd=({np.sqrt(d.pole_cov[0,0]):5.1f},{np.sqrt(d.pole_cov[1,1]):5.1f}) halo_ratio={d.halo_ratio:.2f}")
    with open(cache, "w") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def weights(cov, floor=3.0):
    return 1.0 / (np.trace(cov) / 2 + floor**2)


def make_model(name):
    ppd, _ = physics_px_per_deg()
    L = ppd * 180 / np.pi
    if name == "affine":
        return cal.AffineModel()
    if name == "gnomonic":
        return cal.GnomonicModel(L, free_L=False)
    if name == "gnomonic_Lfree":
        return cal.GnomonicModel(L, free_L=True)
    raise ValueError(name)


def region_of(alpha, beta):
    """Coarse tilt regions for leave-region-out validation (contiguous blocks of
    the sampled tilt space; each held-out region is never seen in training)."""
    if alpha <= -5.0:
        return 0  # far negative alpha (pole far below the disk)
    if alpha <= -2.5:
        return 1  # near the zone axis
    if beta >= 2.5:
        return 2  # positive-alpha side, beta >= 2.5
    return 3  # low-beta session (beta ~ 1.8-2.2, recorded last)


def loto(rows, model="affine", floor=3.0, n_cal_boot=100, rng=None, by="tilt"):
    rng = np.random.default_rng(1) if rng is None else rng
    ppd, _ = physics_px_per_deg()
    known = [r for r in rows if r["alpha"] is not None]
    keys = sorted({(r["alpha"], r["beta"]) for r in known})
    D = np.array([r["offset"] for r in known])
    T = np.array([[r["alpha"], r["beta"]] for r in known])
    C = np.array([r["pole_cov"] for r in known])
    W = np.array([weights(c, floor) for c in C])
    gid = np.array([keys.index((r["alpha"], r["beta"])) for r in known])
    hold = gid if by == "tilt" else np.array([region_of(r["alpha"], r["beta"]) for r in known])
    out = []
    for g in np.unique(hold):
        tr, te = hold != g, hold == g
        if len(np.unique(gid[tr])) < 4:
            continue
        m = make_model(model).fit(D[tr], T[tr], W[tr])
        res = D[tr] - m.forward(T[tr])
        # extra (model / stage) scatter beyond the pole-localisation noise
        s2 = max(np.mean(np.sum(res**2, 1)) / 2 - np.mean([np.trace(c) / 2 for c in C[tr]]), floor**2)
        # calibration uncertainty: bootstrap over training tilt groups
        tr_groups = np.unique(gid[tr])
        preds_b = []
        for _ in range(n_cal_boot):
            gs = rng.choice(tr_groups, len(tr_groups))
            idx = np.concatenate([np.where(gid == k)[0] for k in gs])
            try:
                mb = make_model(model).fit(D[idx], T[idx], W[idx])
                if np.linalg.cond(mb.jacobian()) > 1e3:
                    continue
                preds_b.append(mb.predict(D[te]))
            except Exception:
                pass
        preds_b = np.array(preds_b)  # B x n_te x 2
        that = m.predict(D[te])
        for k, i in enumerate(np.where(te)[0]):
            J = m.jacobian(that[k])
            cov_meas = cal.propagate_cov(J, C[i] + s2 * np.eye(2))
            cov_cal = np.cov(preds_b[:, k, :].T)
            cov = cov_meas + cov_cal
            # beam-direction error: pole-position error converted with the scale bar
            dpx = m.forward(that[k])[0] - m.forward(T[i])[0]
            out.append(dict(name=known[i]["name"], alpha=T[i, 0], beta=T[i, 1],
                            haadf_in=known[i]["haadf_in"],
                            alpha_hat=that[k, 0], beta_hat=that[k, 1],
                            sd_alpha=float(np.sqrt(cov[0, 0])), sd_beta=float(np.sqrt(cov[1, 1])),
                            beam_dir_err_deg=float(np.linalg.norm(dpx) / ppd),
                            t0_alpha=m.t0[0], t0_beta=m.t0[1],
                            corr_true_alpha=m.t0[0] - T[i, 0], corr_true_beta=m.t0[1] - T[i, 1],
                            corr_pred_alpha=m.t0[0] - that[k, 0], corr_pred_beta=m.t0[1] - that[k, 1]))
    return out


def pairwise_relative(res):
    """Operator view: predicted relative tilt between two frames vs true relative tilt
    (independent of the unknown zone-axis readout t0)."""
    e = []
    for i in range(len(res)):
        for j in range(i + 1, len(res)):
            if (res[i]["alpha"], res[i]["beta"]) == (res[j]["alpha"], res[j]["beta"]):
                continue
            pa = res[i]["alpha_hat"] - res[j]["alpha_hat"]; ta = res[i]["alpha"] - res[j]["alpha"]
            pb = res[i]["beta_hat"] - res[j]["beta_hat"]; tb = res[i]["beta"] - res[j]["beta"]
            e.append((pa - ta, pb - tb, np.hypot(ta, tb)))
    e = np.array(e)
    return dict(n_pairs=len(e), mae_alpha=float(np.abs(e[:, 0]).mean()), mae_beta=float(np.abs(e[:, 1]).mean()),
                rel_err_alpha_frac=float(np.median(np.abs(e[:, 0]) / np.maximum(e[:, 2], 0.3))))


def _direction(res):
    out = {}
    for thr in (0.25, 1.0):
        for k, v in _direction_thr(res, thr).items():
            out[f"{k}_gt{thr}deg"] = v
    return out


def _direction_thr(res, thr):
    """Wrong-direction rate of the suggested correction, per axis, counted only
    where the true correction is larger than thr degrees."""
    if "corr_pred_alpha" not in res[0]:
        return {}
    out = {}
    for k in ["alpha", "beta"]:
        ct = np.array([r["corr_true_" + k] for r in res]); cp = np.array([r["corr_pred_" + k] for r in res])
        m = np.abs(ct) > thr
        out[f"wrong_direction_rate_{k}"] = float(np.mean(np.sign(ct[m]) != np.sign(cp[m]))) if m.any() else None
        out[f"n_direction_{k}"] = int(m.sum())
    return out


def summarize(res):
    ea = np.array([r["alpha_hat"] - r["alpha"] for r in res])
    eb = np.array([r["beta_hat"] - r["beta"] for r in res])
    za = ea / np.array([r["sd_alpha"] for r in res])
    zb = eb / np.array([r["sd_beta"] for r in res])
    tot = np.hypot(ea, eb)
    return dict(n=len(res), mae_alpha=float(np.mean(np.abs(ea))), mae_beta=float(np.mean(np.abs(eb))),
                rmse_alpha=float(np.sqrt(np.mean(ea**2))), rmse_beta=float(np.sqrt(np.mean(eb**2))),
                median_total=float(np.median(tot)), p90_total=float(np.percentile(tot, 90)),
                cov68_alpha=float(np.mean(np.abs(za) < 1)), cov68_beta=float(np.mean(np.abs(zb) < 1)),
                cov95_alpha=float(np.mean(np.abs(za) < 1.96)), cov95_beta=float(np.mean(np.abs(zb) < 1.96)),
                cov90_alpha=float(np.mean(np.abs(za) < 1.645)), cov90_beta=float(np.mean(np.abs(zb) < 1.645)),
                **_direction(res),
                median_beam_dir_err_deg=(float(np.median([r["beam_dir_err_deg"] for r in res]))
                                         if "beam_dir_err_deg" in res[0] else None))


def baseline_mean(rows):
    """Trivial baseline: predict the mean training tilt (LOTO)."""
    known = [r for r in rows if r["alpha"] is not None]
    keys = sorted({(r["alpha"], r["beta"]) for r in known})
    T = np.array([[r["alpha"], r["beta"]] for r in known])
    gid = np.array([keys.index((r["alpha"], r["beta"])) for r in known])
    res = []
    for i in range(len(known)):
        m = T[gid != gid[i]].mean(0)
        res.append(dict(alpha=T[i, 0], beta=T[i, 1], alpha_hat=m[0], beta_hat=m[1], sd_alpha=1, sd_beta=1))
    return summarize(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--redetect", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "detections.json")
    if args.redetect or not os.path.exists(cache):
        rows = load_detections(args.data, cache)
    else:
        rows = json.load(open(cache))

    for r in rows:  # detection-quality gate (abstain)
        sd = float(np.sqrt(np.max(np.linalg.eigvalsh(np.array(r["pole_cov"])))))
        r["pole_sd_px"] = sd
        r["disk_only"] = bool(r.get("halo_ratio", 0) > DISK_ONLY_RATIO)
        r["abstain"] = bool(r["disk_only"] or sd > POLE_SD_MAX_PX)
    ppd, lam = physics_px_per_deg()
    metrics = dict(physics=dict(kv_assumed=300, wavelength_pm=lam * 1e12, px_per_deg_scalebar=ppd))
    metrics["baseline_mean_tilt"] = baseline_mean(rows)
    # control: repeatability of the pole measurement at an identical stage readout
    rep = []
    kn = [r for r in rows if r["alpha"] is not None]
    for i in range(len(kn)):
        for j in range(i + 1, len(kn)):
            if (kn[i]["alpha"], kn[i]["beta"]) == (kn[j]["alpha"], kn[j]["beta"]):
                dpx = float(np.linalg.norm(np.array(kn[i]["offset"]) - np.array(kn[j]["offset"])))
                rep.append(dict(a=kn[i]["name"], b=kn[j]["name"], pole_diff_px=dpx, pole_diff_deg=dpx / ppd,
                                both_halo=(not kn[i]["haadf_in"]) and (not kn[j]["haadf_in"])))
    metrics["same_tilt_repeatability"] = rep
    all_res = {}
    for model in ["affine", "gnomonic", "gnomonic_Lfree"]:
        res = loto(rows, model)
        all_res[model] = res
        metrics[f"loto_{model}"] = summarize(res)
        metrics[f"loto_{model}_pairwise"] = pairwise_relative(res)
        rres = loto(rows, model, by="region")
        all_res[model + "_region"] = rres
        metrics[f"lro_{model}"] = summarize(rres)
        metrics[f"loto_{model}_haadf_out"] = summarize([r for r in res if not r["haadf_in"]])
        metrics[f"loto_{model}_haadf_in"] = summarize([r for r in res if r["haadf_in"]])

    # quality-gated: calibrate AND validate only on frames that pass the gate
    rows_q = [r for r in rows if not r["abstain"]]
    metrics["quality_gate"] = dict(
        rule=f"abstain if halo_ratio > {DISK_ONLY_RATIO} (disk-only, no band signal outside the disk) "
             f"or pole bootstrap sd > {POLE_SD_MAX_PX} px",
        per_frame=[dict(name=r["name"], halo_ratio=r.get("halo_ratio"), pole_sd_px=r["pole_sd_px"],
                        disk_only=r["disk_only"], abstain=r["abstain"]) for r in rows],
        n_known_answered=sum(1 for r in rows_q if r["alpha"] is not None),
        n_known_total=sum(1 for r in rows if r["alpha"] is not None))
    metrics["baseline_mean_tilt_gated"] = baseline_mean(rows_q)
    for model in ["gnomonic"]:
        res = loto(rows_q, model); all_res[model + "_gated"] = res
        metrics[f"loto_{model}_gated"] = summarize(res)
        rres = loto(rows_q, model, by="region"); all_res[model + "_gated_region"] = rres
        metrics[f"lro_{model}_gated"] = summarize(rres)

    # full-data calibration and the UNKNOWN patterns
    known = [r for r in rows if r["alpha"] is not None and not r["abstain"]]  # gated calibration
    D = np.array([r["offset"] for r in known])
    T = np.array([[r["alpha"], r["beta"]] for r in known])
    W = np.array([weights(np.array(r["pole_cov"])) for r in known])
    A, t0 = cal.fit_affine(D, T, W)
    gm = make_model("gnomonic").fit(D, T, W)
    gl = make_model("gnomonic_Lfree").fit(D, T, W)
    metrics["calibration_full"] = dict(
        A_affine_px_per_deg=A.tolist(), t0_affine=t0.tolist(),
        gnomonic=gm.params, gnomonic_Lfree=gl.params,
        camera_length_from_tilts_px_per_mrad=gl.params["L"] / 1e3,
        camera_length_from_scalebar_px_per_mrad=ppd * 180 / np.pi / 1e3,
        alpha_px_per_deg=float(np.hypot(*A[:, 0])), beta_px_per_deg=float(np.hypot(*A[:, 1])),
        angle_between_axes_deg=float(np.degrees(np.arccos(abs(A[:, 0] @ A[:, 1]) / (np.linalg.norm(A[:, 0]) * np.linalg.norm(A[:, 1]))))),
        alpha_axis_scale_vs_scalebar=float(np.hypot(*A[:, 0]) / ppd),
        beta_axis_scale_vs_scalebar=float(np.hypot(*A[:, 1]) / ppd),
    )
    unk = []
    for r in rows:
        if r["alpha"] is None:
            d = np.array(r["offset"])
            th = cal.predict(A, t0, d[None])[0]
            corr = cal.correction(A, d)[0]
            cov = cal.propagate_cov(A, np.array(r["pole_cov"]) + 9 * np.eye(2))
            tg = gm.predict(d[None])[0]
            unk.append(dict(name=r["name"], abstain=r["abstain"], halo_ratio=r.get("halo_ratio"),
                            pole_sd_px=r["pole_sd_px"], pole_offset_px=r["offset"], alpha_hat=th[0], beta_hat=th[1],
                            alpha_hat_gnomonic=tg[0], beta_hat_gnomonic=tg[1],
                            correction_alpha_gnomonic=gm.t0[0] - tg[0], correction_beta_gnomonic=gm.t0[1] - tg[1],
                            correction_alpha=corr[0], correction_beta=corr[1],
                            sd_alpha=float(np.sqrt(cov[0, 0])), sd_beta=float(np.sqrt(cov[1, 1]))))
    metrics["unknown_predictions"] = unk
    with open(os.path.join(args.out, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=1, default=float)
    import csv
    for model, res in all_res.items():
        with open(os.path.join(args.out, f"loto_{model}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
            w.writeheader(); w.writerows(res)
    print(json.dumps({k: v for k, v in metrics.items() if k != "unknown_predictions"}, indent=1, default=float))
    print(json.dumps(unk, indent=1, default=float))


if __name__ == "__main__":
    main()
