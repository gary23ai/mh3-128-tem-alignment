"""Minimal TEM 'digital twin' for closed-loop zone-axis alignment.

No twin is referenced by the challenge, so we build a geometric one:
  * GaAs (zincblende, a = 5.653 A) crystal, [110] on the optic axis at tilt t0
  * double-tilt stage: rotation about two in-plane axes whose directions and
    effective gains are taken from the calibration on the REAL data
    (results/metrics.json), so the twin reproduces the measured pole motion,
    including the beta readout that moves the pole 2.8x more than its nominal
    value
  * kinematic Kikuchi bands (width 2*theta_B, excess/deficit edges) for the
    low-index reflections, gnomonic projection with the scale-bar camera scale
    at 300 kV, a bright transmitted disk + diffuse halo, Poisson noise
  * stage execution error (gain error + random jitter)

The controller is the same detector + calibration used on the experimental data:
  image -> Radon bands -> pole -> d (px) -> dt = -A^{-1} d -> move stage.
'broyden' additionally updates A online from each (dt, dd) pair, which makes
the loop robust when the calibration is wrong.

    python digital_twin.py [--trials 30] [--quick]
"""
# (merged) _env import removed

import argparse
import itertools
import json
import os

import numpy as np

from kikuchi_detect import detect

A_LAT = 5.653  # Angstrom (GaAs; AlGaAs differs by <0.2%)
SIZE = 512


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def reflections(gmax=4.5):
    """Allowed zincblende reflections (all odd, or all even with h+k+l = 0 mod 4,
    plus weak h+k+l = 2 mod 4), one per +/- pair, with rough relative strength."""
    out = []
    rng = range(-4, 5)
    for h, k, l in itertools.product(rng, rng, rng):
        if (h, k, l) == (0, 0, 0):
            continue
        g = np.sqrt(h * h + k * k + l * l)
        if g > gmax:
            continue
        par = [x % 2 for x in (h, k, l)]
        if all(par):
            f = 1.0
        elif not any(par):
            f = 1.0 if (h + k + l) % 4 == 0 else 0.25  # (002)-type: f_Ga - f_As small
        else:
            continue
        key = tuple(np.sign([h, k, l]) * [h, k, l])
        if (-h, -k, -l) in [o[0] for o in out]:
            continue
        d = A_LAT / g
        out.append(((h, k, l), np.array([h, k, l]) / g, d, f * np.exp(-0.15 * g * g)))
    return out


class Twin:
    def __init__(self, A, t0, px_per_deg, lam_A=0.019687, haadf_in=False, exec_gain_err=0.05,
                 exec_jitter=0.02, seed=0, A_true_scale=(1.0, 1.0), contrast=0.25):
        self.contrast = contrast
        self.rng = np.random.default_rng(seed)
        self.t0 = np.asarray(t0, float)
        self.S = px_per_deg * 180 / np.pi  # px per rad
        self.lam = lam_A
        self.haadf_in = haadf_in
        A = np.asarray(A, float) * np.asarray(A_true_scale)[None, :]
        # in-plane rotation axis u with pole motion S*theta*(uy, -ux) = A[:,j] per deg
        self.axes, self.gains = [], []
        for j in range(2):
            v = A[:, j]
            self.axes.append(np.array([-v[1], v[0], 0.0]) / np.linalg.norm(v))
            self.gains.append(np.linalg.norm(v) / px_per_deg)  # effective deg per readout deg
        # crystal -> lab at zone axis: [110] -> z, [001] -> x, [1-10] -> y
        z = np.array([1, 1, 0]) / np.sqrt(2); x = np.array([0, 0, 1.0]); y = np.cross(z, x)
        self.U0 = np.stack([x, y, z])  # rows: lab axes in crystal coords -> lab = U0 @ crystal
        self.refl = reflections()
        self.exec_gain_err, self.exec_jitter = exec_gain_err, exec_jitter
        self.t = self.t0.copy()

    def M(self, t):
        da, db = (np.asarray(t) - self.t0) * np.array(self.gains)
        Ra = rot(self.axes[0], np.deg2rad(da))
        Rb = rot(Ra @ self.axes[1], np.deg2rad(db))  # beta axis rides on alpha
        return Rb @ Ra @ self.U0

    def misorientation(self, t=None):
        t = self.t if t is None else t
        zone = self.M(t) @ (np.array([1, 1, 0]) / np.sqrt(2))
        return np.degrees(np.arccos(np.clip(zone[2], -1, 1)))

    def true_pole_px(self, t=None):
        t = self.t if t is None else t
        zone = self.M(t) @ (np.array([1, 1, 0]) / np.sqrt(2))
        return self.S * zone[:2] / zone[2]

    def render(self, t=None, center=None):
        t = self.t if t is None else t
        c = np.array([256.0, 256.0]) + (self.rng.normal(0, 2, 2) if center is None else center)
        self.last_center = c
        R = getattr(self, "rand", {})
        yy, xx = np.indices((SIZE, SIZE)).astype(float)
        px, py = xx - c[0], yy - c[1]
        k = np.stack([px / self.S, py / self.S, np.ones_like(px)], -1)
        k /= np.linalg.norm(k, axis=-1, keepdims=True)
        kc = k @ self.M(t)  # lab -> crystal  (M^T k)
        mod = np.zeros((SIZE, SIZE))
        for hkl, gh, d, f in self.refl:
            sb = self.lam / (2 * d)  # sin theta_B
            s = kc @ gh
            w = R.get("edge_w", 0.6) / self.S  # edge line width (rad)
            band = 0.5 * (1 - np.tanh(np.clip((np.abs(s) - sb) / (2 * w), -50, 50)))  # inside band
            edge = np.exp(-0.5 * ((np.abs(s) - sb) / w) ** 2)
            mod += f * (R.get("band_w", 0.6) * band + R.get("edge_a", 0.5) * edge)
        r = np.hypot(px, py)
        Rd = R.get("Rd", 52.0)
        disk = 1 / (1 + np.exp((r - Rd) / 1.5))
        core = 1 / (1 + np.exp((r - R.get("Rc", 34.0)) / 2.0))
        halo = R.get("halo", 80.0) * np.exp(-np.maximum(r - Rd, 0) / R.get("halo_len", 45.0)) * (1 - disk)
        if self.haadf_in:
            halo *= 0.03
        base = (1500 * disk + 2500 * core + halo + 2.0) * R.get("dose", 1.0)
        mz = (mod - mod.mean()) / (mod.std() + 1e-9)
        lam = base * np.clip(1 + self.contrast * mz, 0.05, None)
        return self.rng.poisson(lam).astype(float)

    def move(self, dt):
        dt = np.asarray(dt, float)
        real = dt * (1 + self.rng.normal(0, self.exec_gain_err, 2)) + self.rng.normal(0, self.exec_jitter, 2)
        self.t = self.t + real


def closed_loop(twin, A_ctrl, start, mode="fixed", tol_deg=0.15, max_steps=8, max_step_deg=3.0):
    twin.t = np.asarray(start, float).copy()
    A = np.asarray(A_ctrl, float).copy()
    hist = [dict(step=0, t=twin.t.tolist(), mis=twin.misorientation())]
    prev = None
    for s in range(1, max_steps + 1):
        img = twin.render()
        det = detect(img, n_boot=30)
        d = det.offset
        if prev is not None and mode == "broyden":
            dd, dtp = d - prev[0], prev[1]
            if np.linalg.norm(dtp) > 0.05:
                A = A + np.outer(dd - A @ dtp, dtp) / (dtp @ dtp)
        dt = -np.linalg.solve(A, d)
        n = np.linalg.norm(dt)
        if n > max_step_deg:
            dt *= max_step_deg / n
        prev = (d, dt)
        if twin.misorientation() < tol_deg:
            hist.append(dict(step=s, t=twin.t.tolist(), mis=twin.misorientation(), done=True,
                             measured_px=d.tolist(), true_px=twin.true_pole_px().tolist()))
            break
        twin.move(dt)
        hist.append(dict(step=s, t=twin.t.tolist(), mis=twin.misorientation(), measured_px=d.tolist(),
                         true_px=None))
    return hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    a = ap.parse_args()
    m = json.load(open(os.path.join(a.out, "metrics.json")))
    A = np.array(m["calibration_full"]["A_affine_px_per_deg"])
    t0 = np.array(m["calibration_full"]["t0_affine"])
    ppd = m["physics"]["px_per_deg_scalebar"]
    trials = 3 if a.quick else a.trials
    rng = np.random.default_rng(42)
    starts = np.stack([rng.uniform(-8, 1.5, trials), rng.uniform(1.8, 3.4, trials)], 1)

    # 0) detector accuracy on synthetic images with known pole
    tw = Twin(A, t0, ppd, seed=1)
    det_err = []
    for st in starts[: max(3, trials // 2)]:
        img = tw.render(st)
        d = detect(img, n_boot=30)
        det_err.append(np.linalg.norm(d.offset - tw.true_pole_px(st)))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, st in zip(axs, starts[:3]):
        img = tw.render(st); d = detect(img, n_boot=10)
        o = np.array(d.crop_origin)
        lo, hi = np.percentile(d.hp, [1, 99.5]); ax.imshow(d.hp, cmap="gray", vmin=lo, vmax=hi)
        ax.plot(*(d.pole - o), "r+", ms=12, mew=2, label="detected")
        ax.plot(*(d.center + tw.true_pole_px(st) - o), "gx", ms=10, mew=2, label="true")
        ax.set_xlim(0, d.hp.shape[1]); ax.set_ylim(d.hp.shape[0], 0); ax.legend(fontsize=7)
        ax.set_title(f"twin α={st[0]:.2f} β={st[1]:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_twin_detect.png"), dpi=100); plt.close(fig)
    out = dict(detector_px_error_median=float(np.median(det_err)),
               detector_px_error_p90=float(np.percentile(det_err, 90)), scenarios={})
    print("synthetic detector error px: median", np.median(det_err), "p90", np.percentile(det_err, 90), flush=True)

    scen = {
        "calibrated_fixedA_noHAADF": dict(haadf_in=False, scale=(1, 1), mode="fixed"),
        "calibrated_fixedA_HAADFin": dict(haadf_in=True, scale=(1, 1), mode="fixed"),
        "miscalibrated_beta_x0.5_fixedA": dict(haadf_in=False, scale=(1, 0.5), mode="fixed"),
        "miscalibrated_beta_x0.5_broyden": dict(haadf_in=False, scale=(1, 0.5), mode="broyden"),
    }
    if a.quick:
        scen = {k: scen[k] for k in list(scen)[:1]}
    traces = {}
    for name, cfg in scen.items():
        tw = Twin(A, t0, ppd, haadf_in=cfg["haadf_in"], A_true_scale=cfg["scale"], seed=7)
        steps, final, ok = [], [], []
        traces[name] = []
        for st in starts:
            h = closed_loop(tw, A, st, mode=cfg["mode"])
            done = h[-1].get("done", False)
            ok.append(done); final.append(h[-1]["mis"]); steps.append(h[-1]["step"] if done else np.nan)
            traces[name].append(h)
        steps = np.array(steps, float)
        out["scenarios"][name] = dict(success_rate=float(np.mean(ok)),
                                      median_steps=float(np.nanmedian(steps)) if np.any(ok) else None,
                                      mean_steps=float(np.nanmean(steps)) if np.any(ok) else None,
                                      max_steps=float(np.nanmax(steps)) if np.any(ok) else None,
                                      median_start_mis_deg=float(np.median([tw.misorientation(s) for s in starts])),
                                      median_final_mis_deg=float(np.median(final)))
        print(name, out["scenarios"][name], flush=True)
    tag = "_quick" if a.quick else ""
    json.dump(out, open(os.path.join(a.out, f"twin_metrics{tag}.json"), "w"), indent=1)
    json.dump(traces, open(os.path.join(a.out, f"twin_traces{tag}.json"), "w"), default=float)
    # figures
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    tw = Twin(A, t0, ppd, seed=3)
    im = tw.render(starts[0])
    axs[0].imshow(np.log1p(im)[106:406, 106:406], cmap="gray")
    tp = tw.true_pole_px(starts[0]) + 150
    axs[0].plot(*tp, "r+", ms=14, mew=2)
    axs[0].set_title(f"twin pattern, α={starts[0][0]:.2f} β={starts[0][1]:.2f}\n(red: true [110] pole)", fontsize=9)
    axs[0].axis("off")
    for name, col in zip(traces, ["C0", "C1", "C3", "C2"]):
        for j, h in enumerate(traces[name]):
            axs[1].semilogy([x["step"] for x in h], [max(x["mis"], 1e-3) for x in h], "-", color=col, alpha=0.35,
                            label=name if j == 0 else None)
    axs[1].axhline(0.15, color="k", ls="--", lw=0.8)
    axs[1].set_xlabel("tilt step"); axs[1].set_ylabel("misorientation to [110] (deg)")
    axs[1].legend(fontsize=6); axs[1].set_title("closed-loop convergence")
    names = list(out["scenarios"])
    axs[2].bar(range(len(names)), [out["scenarios"][n]["mean_steps"] or 0 for n in names],
               color=["C0", "C1", "C3", "C2"][: len(names)])
    for i, n in enumerate(names):
        axs[2].text(i, (out["scenarios"][n]["mean_steps"] or 0) + 0.05,
                    f"{100*out['scenarios'][n]['success_rate']:.0f}% ok", ha="center", fontsize=8)
    axs[2].set_xticks(range(len(names))); axs[2].set_xticklabels([n.replace("_", "\n") for n in names], fontsize=6)
    axs[2].set_ylabel("mean steps to < 0.15°")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_closed_loop{tag}.png"), dpi=120)


if __name__ == "__main__":
    main()
