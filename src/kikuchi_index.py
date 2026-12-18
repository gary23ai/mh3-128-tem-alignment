"""Kikuchi band INDEXING and joint band-set inversion for the tilt.

Indexing
  * Bragg-width matched filter. Each detected line (theta, rho) gets a measured
    band width. A zero-mean top-hat kernel of width w is correlated with the
    Radon profile of the lightly filtered log image. The response is
    sign-invariant (|corr|), so excess and deficit bands both respond.
    Candidate widths are the zincblende Kikuchi widths w_hkl = L * lambda / d_hkl
    (300 kV, L from the scale bar): {111} 7.9 px, {002} 9.1, {220} 12.9,
    {113} 15.1, {222} 15.8, {004} 18.2.
  * [110]-zone template. Bands passing through the pole are in-zone planes
    (g . [110] = 0). Their normal angles about the pole follow a fixed template
    relative to (002): 0 (002/004), +-15.8 (115), +-25.2 (113), +-54.7 (111),
    +-76.7 (331), 90 (220). One in-plane rotation phi0 (the camera angle of the
    (002) normal) is fitted, jointly over all frames, and every zone band then
    gets an hkl label. Measured widths cross-check the labels.

Joint inversion ("all bands at once")
  The crystal orientation is R_stage(t) Rz(phi0) U0, with R_stage from the
  gnomonic stage calibration. Each reflection g predicts a camera line
  n.x = rho with n = (g_x, g_y)/|g_xy| and rho = -L g_z/|g_xy|. We find the stage
  readout t that best explains ALL detected lines (truncated-quadratic line
  distance; grid search + Nelder-Mead). This does not need the pole to be on
  camera, nor even well localised.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from skimage.transform import radon

from geometry import axis_from_motion, rot

A_LAT = 5.653
LAMBDA_A = 0.019687  # 300 kV
ZONE = np.array([1, 1, 0]) / np.sqrt(2)
X0 = np.array([0, 0, 1.0])  # [001] -> camera x at phi0 = 0
Y0 = np.cross(ZONE, X0)
U0 = np.stack([X0, Y0, ZONE])  # lab = U0 @ crystal


def zincblende(gmax2=20):
    out = []
    rng = range(-4, 5)
    for h in rng:
        for k in rng:
            for l in rng:
                n2 = h * h + k * k + l * l
                if n2 == 0 or n2 > gmax2:
                    continue
                par = [x % 2 for x in (h, k, l)]
                if all(par):
                    f = 1.0
                elif not any(par):
                    f = 1.0 if (h + k + l) % 4 == 0 else 0.3
                else:
                    continue
                # one of each +-g pair
                if (h, k, l) < (-h, -k, -l):
                    continue
                out.append(((h, k, l), np.array([h, k, l], float), A_LAT / np.sqrt(n2), f * np.exp(-0.08 * n2)))
    return out


REFL = zincblende()


def family(hkl):
    a = sorted(abs(x) for x in hkl)[::-1]
    return "{" + "".join(str(x) for x in a) + "}"


def zone_template():
    """In-zone reflections of [110]: (label, family, angle_deg mod 180, d, strength)."""
    t = []
    for hkl, g, d, f in REFL:
        if abs(g @ ZONE) > 1e-9:
            continue
        gn = g / np.linalg.norm(g)
        ang = np.degrees(np.arctan2(gn @ Y0, gn @ X0)) % 180
        t.append((hkl, family(hkl), ang, d, f))
    return t


ZT = zone_template()


def width_px(d, L_px_per_rad):
    return L_px_per_rad * LAMBDA_A / d


# ------------------------------------------------------------------ widths
def measure_widths(img, center, lines, half=150, L=1308.0):
    """Matched-filter band width for every line (theta_img_rad, rho_px)."""
    Lg = np.log1p(np.clip(img, 0, None))
    cx, cy = int(round(center[0])), int(round(center[1]))
    pad = np.pad(Lg, half, mode="reflect")
    crop = pad[cy:cy + 2 * half, cx:cx + 2 * half]
    crop = crop - ndi.gaussian_filter(crop, 15)
    yy, xx = np.indices(crop.shape)
    crop = crop * (np.hypot(xx - half, yy - half) < half - 2)
    cand = sorted({round(width_px(d, L), 1) for _, _, _, d, _ in ZT} | {round(width_px(A_LAT / np.sqrt(3), L), 1)})
    out = []
    for phi, rho, _ in lines:
        th = (-np.degrees(phi)) % 360
        r = rho
        if th >= 180:
            th -= 180; r = -r
        prof = radon(crop, theta=[th], circle=True)[:, 0]
        c = int(round(r)) + len(prof) // 2
        best, bw = -1, np.nan
        for w in cand:
            hw = w / 2
            xs = np.arange(-int(2 * w), int(2 * w) + 1)
            k = np.where(np.abs(xs) <= hw, 1.0, np.where(np.abs(xs) <= 1.5 * w, -1.0, 0.0))
            k = k - k.mean(); k /= np.linalg.norm(k)
            resp = 0
            for dc in range(-3, 4):
                i0 = c + dc + xs
                if i0.min() < 0 or i0.max() >= len(prof):
                    continue
                seg = prof[i0] - prof[i0].mean()
                resp = max(resp, abs(seg @ k) / (np.linalg.norm(seg) + 1e-9))
            if resp > best:
                best, bw = resp, w
        out.append((bw, best))
    return np.array(out)


# ------------------------------------------------------------------ zone-band indexing
def _ang_diff(a, b):
    d = (a - b) % 180
    return np.minimum(d, 180 - d)


def zone_bands(lines, pole_rel, tol_px):
    """Lines passing within tol of the pole (pole relative to centre)."""
    th, rho = lines[:, 0], lines[:, 1]
    dist = np.abs(np.cos(th) * pole_rel[0] + np.sin(th) * pole_rel[1] - rho)
    return np.where(dist < tol_px)[0], dist


def fit_phi0(frames, sigma=1.5):
    """frames: list of (normal_angles_deg array, weights). Returns phi0 (deg) maximising
    the template score summed over frames."""
    tang = np.array([a for _, _, a, _, _ in ZT]); tw = np.array([f for *_, f in ZT])
    grid = np.arange(0, 180, 0.1)
    score = np.zeros_like(grid)
    for angs, w in frames:
        for a, wi in zip(angs, w):
            d = _ang_diff(a - grid[:, None], tang[None, :])
            score += wi * np.max(tw[None, :] * np.exp(-0.5 * (d / sigma) ** 2), 1)
    i = int(np.argmax(score))
    return float(grid[i]), score


def label_zone(angs_deg, phi0, tol=3.0):
    out = []
    for a in angs_deg:
        best = None
        for hkl, fam, ang, d, f in ZT:
            dd = _ang_diff(a - phi0, ang)
            if dd < tol and (best is None or dd < best[2]):
                best = (hkl, fam, dd, d)
        out.append(best)
    return out


# ------------------------------------------------------------------ joint inversion
class BandModel:
    def __init__(self, q, phi0_deg, gmax2=20, vis_px=190):
        self.q = q  # gnomonic stage params (geometry.pole_px kwargs)
        self.Rz = rot([0, 0, 1], np.deg2rad(phi0_deg))
        self.G = np.array([g for _, g, _, _ in REFL if g @ g <= gmax2])
        self.W = np.array([f for _, g, _, f in REFL if g @ g <= gmax2])
        self.vis = vis_px

    def orientation(self, t):
        q = self.q
        ua, ub = axis_from_motion(q["phi_a"]), axis_from_motion(q["phi_b"])
        Ra = rot(ua, np.deg2rad(q["g_a"] * (t[0] - q["a0"])))
        Rb = rot(Ra @ ub, np.deg2rad(q["g_b"] * (t[1] - q["b0"])))
        return Rb @ Ra @ self.Rz @ U0

    def lines(self, t):
        g = self.G @ self.orientation(t).T  # lab frame
        gxy = np.hypot(g[:, 0], g[:, 1])
        ok = gxy > 1e-6
        th = np.arctan2(g[ok, 1], g[ok, 0])
        rho = -self.q["L"] * g[ok, 2] / gxy[ok]
        keep = np.abs(rho) < self.vis
        return th[keep], rho[keep], self.W[ok][keep]

    def cost(self, t, det, lever=100.0, trunc=8.0):
        th_p, rho_p, w_p = self.lines(t)
        if len(th_p) == 0:
            return 1e9
        thd, rhod, wd = det[:, 0][:, None], det[:, 1][:, None], det[:, 2]
        # (th, rho) == (th + pi, -rho)
        d1 = np.abs(rhod - rho_p[None]) + lever * np.abs(np.sin(thd - th_p[None]))
        d2 = np.abs(rhod + rho_p[None]) + lever * np.abs(np.sin(thd - th_p[None]))
        same_dir = np.cos(thd - th_p[None]) > 0
        d = np.where(same_dir, d1, d2)
        dmin = d.min(1)
        return float(np.sum(wd * np.minimum(dmin, trunc) ** 2) / np.sum(wd))


def invert(model, det, t_center, span=(7.0, 1.6), step=(0.25, 0.05), n_boot=0, rng=None):
    a = np.arange(t_center[0] - span[0], t_center[0] + span[0] + 1e-9, step[0])
    b = np.arange(t_center[1] - span[1], t_center[1] + span[1] + 1e-9, step[1])
    C = np.array([[model.cost((x, y), det) for y in b] for x in a])
    i, j = np.unravel_index(np.argmin(C), C.shape)
    t0 = np.array([a[i], b[j]])
    sol = minimize(lambda t: model.cost(t, det), t0, method="Nelder-Mead",
                   options=dict(xatol=1e-3, fatol=1e-4, initial_simplex=[t0, t0 + [0.2, 0], t0 + [0, 0.04]]))
    # ambiguity: best cost outside a 1-deg (alpha) neighbourhood of the optimum
    far = np.abs(a[:, None] - sol.x[0]) > 1.0
    second = float(np.min(np.where(far, C, np.inf))) if far.any() else np.inf
    boots = []
    if n_boot:
        rng = np.random.default_rng(0) if rng is None else rng
        for _ in range(n_boot):
            idx = rng.integers(0, len(det), len(det))
            s = minimize(lambda t: model.cost(t, det[idx]), sol.x, method="Nelder-Mead",
                         options=dict(xatol=1e-3, fatol=1e-4,
                                      initial_simplex=[sol.x, sol.x + [0.2, 0], sol.x + [0, 0.04]]))
            boots.append(s.x)
    th_p, rho_p, _ = model.lines(sol.x)
    return dict(t=sol.x, cost=float(sol.fun), second=second, ratio=float(second / (sol.fun + 1e-9)),
                boot=np.array(boots), grid=(a, b, C))


# ------------------------------------------------------------------ v4 helpers
def _line_dist(thd, rhod, th_p, rho_p, lever=100.0):
    """Distance between detected lines (column vectors) and predicted lines (row vectors)."""
    s = np.abs(np.sin(thd - th_p))
    same = np.cos(thd - th_p) > 0
    return np.where(same, np.abs(rhod - rho_p), np.abs(rhod + rho_p)) + lever * s


def residuals(model, t, det, lever=100.0):
    th_p, rho_p, _ = model.lines(t)
    d = _line_dist(det[:, 0][:, None], det[:, 1][:, None], th_p[None], rho_p[None], lever)
    return d.min(1)


def predicted_bands(model, t, L, gmax2=44):
    """All visible bands for orientation t: hkl, family, theta, rho (centre), width (px), strength."""
    R = model.orientation(t)
    out = []
    for hkl, g, d, f in zincblende(gmax2):
        gl = R @ g
        gxy = np.hypot(gl[0], gl[1])
        if gxy < 1e-6:
            continue
        rho = -L * gl[2] / gxy
        if abs(rho) > model.vis:
            continue
        out.append(dict(hkl=hkl, family=family(hkl), theta=float(np.arctan2(gl[1], gl[0])), rho=float(rho),
                        width=float(width_px(d, L)), strength=float(f), in_zone=bool(abs(g @ ZONE) < 1e-9)))
    return out
