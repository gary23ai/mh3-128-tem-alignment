"""Kikuchi band detection (Radon) and zone-axis pole localisation.

Pipeline per pattern:
  1. log-compress counts, find the transmitted-disk centre (optic-axis reference)
  2. band-pass (difference of Gaussians) to keep band-scale contrast
  3. mask the disk rim (its circular edge would vote for the disk centre)
  4. Radon transform in a circular window centred on the disk; bands are
     bright lines -> peaks in the sinogram (non-maximum suppression)
  5. every detected line is n.x = rho; the pole is the robust least-squares
     common point of all lines (Huber IRLS); a bootstrap over lines gives the
     pole covariance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage.transform import radon


@dataclass
class Detection:
    center: np.ndarray  # (x, y) disk centre, px
    disk_radius: float
    lines: np.ndarray  # (K, 3): theta_rad, rho_px (relative to centre), weight
    pole: np.ndarray  # (x, y) absolute px
    pole_cov: np.ndarray  # 2x2 px^2 (bootstrap)
    boot: np.ndarray = field(repr=False, default=None)  # (B, 2) bootstrap poles
    hp: np.ndarray = field(repr=False, default=None)  # preprocessed crop for plots
    crop_origin: tuple = (0, 0)
    halo_ratio: float = float("nan")  # band (DoG) energy outside vs inside the disk

    @property
    def offset(self) -> np.ndarray:
        """pole - disk centre (px); x right, y down."""
        return self.pole - self.center


def disk_center(img: np.ndarray):
    L = np.log1p(np.clip(img, 0, None))
    s = ndi.gaussian_filter(L, 2)
    thr = s.min() + 0.6 * (s.max() - s.min())
    m = s > thr
    lab, n = ndi.label(m)
    if n > 1:
        sizes = ndi.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    cy, cx = ndi.center_of_mass(m)
    r = np.sqrt(m.sum() / np.pi)
    # refine on the radial gradient of the outer (grey) disk edge
    return np.array([cx, cy]), r


def preprocess(img: np.ndarray, center, half=150, s_lo=1.2, s_hi=6.0):
    L = np.log1p(np.clip(img, 0, None))
    cx, cy = int(round(center[0])), int(round(center[1]))
    pad = np.pad(L, half, mode="reflect")
    crop = pad[cy:cy + 2 * half, cx:cx + 2 * half]
    hp = ndi.gaussian_filter(crop, s_lo) - ndi.gaussian_filter(crop, s_hi)
    return hp, (cx - half, cy - half)


def rim_mask(shape, c_local, r_in, r_out):
    yy, xx = np.indices(shape)
    rr = np.hypot(xx - c_local[0], yy - c_local[1])
    return (rr < r_in) | (rr > r_out)


def _peaks2d(S, n, min_dist_rho=6, min_dist_th=4):
    S = S.copy()
    out = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(S), S.shape)
        if S[i, j] <= 0:
            break
        out.append((i, j, S[i, j]))
        i0, i1 = max(0, i - min_dist_rho), min(S.shape[0], i + min_dist_rho + 1)
        # theta wraps at 180 with rho -> -rho; suppress locally (good enough)
        js = [(j + d) % S.shape[1] for d in range(-min_dist_th, min_dist_th + 1)]
        S[i0:i1, js] = -np.inf
    return out


def pole_lsq(lines: np.ndarray, iters=20, huber=6.0):
    """Robust common point of lines n.x = rho (x relative to centre)."""
    th, rho, w0 = lines[:, 0], lines[:, 1], lines[:, 2]
    N = np.stack([np.cos(th), np.sin(th)], 1)
    w = w0.copy()
    p = np.zeros(2)
    for _ in range(iters):
        A = (N * w[:, None]).T @ N + 1e-6 * np.eye(2)
        b = (N * w[:, None]).T @ rho
        p = np.linalg.solve(A, b)
        r = np.abs(N @ p - rho)
        w = w0 * np.where(r < huber, 1.0, huber / np.maximum(r, 1e-9))
    return p, N @ p - rho


def detect(img: np.ndarray, n_lines=24, half=150, n_boot=300, rng=None,
           rim_width=6.0, theta_step=0.5) -> Detection:
    rng = np.random.default_rng(0) if rng is None else rng
    c, r = disk_center(img)
    hp, origin = preprocess(img, c, half=half)
    cl = np.array([c[0] - origin[0], c[1] - origin[1]])
    # Mask the rim of the transmitted disk (bright ring + dark moat) — the
    # rim edge is not a Kikuchi band.
    keep = rim_mask(hp.shape, cl, r - rim_width, r + 2 * rim_width)
    yy, xx = np.indices(hp.shape)
    rr = np.hypot(xx - cl[0], yy - cl[1])
    win = np.clip((half - rr) / 15.0, 0, 1)  # soft circular window for Radon
    # robust normalisation: bands are bright on a noisy background
    z = hp / (np.median(np.abs(hp)) * 1.4826 + 1e-9)
    z = np.clip(z, -4, 6) * keep * win
    # suppress negative lobes so that the sinogram is not dominated by noise
    zpos = np.clip(z, 0, None)
    thetas = np.arange(0, 180, theta_step)
    S = radon(zpos, theta=thetas, circle=True)
    # local background subtraction along rho (each theta) -> line-like peaks
    S = S - ndi.uniform_filter1d(S, 25, axis=0)
    pk = _peaks2d(S, n_lines, min_dist_rho=6, min_dist_th=int(3 / theta_step))
    lines = []
    n_rho = S.shape[0]
    for i, j, v in pk:
        th = np.deg2rad(thetas[j])
        # skimage convention: projection at angle th sums along direction
        # (sin th, cos th) in (x, y-up). Calibrated in tests/test_radon_convention.
        rho = i - n_rho // 2
        lines.append((th, rho, v))
    lines = np.array(lines)
    lines = _to_image_frame(lines)
    p, _ = pole_lsq(lines)
    boots = []
    K = len(lines)
    for _ in range(n_boot):
        idx = rng.integers(0, K, K)
        try:
            pb, _ = pole_lsq(lines[idx], iters=10)
            boots.append(pb)
        except np.linalg.LinAlgError:
            pass
    boots = np.array(boots)
    cov = np.cov(boots.T) if len(boots) > 3 else np.full((2, 2), np.nan)
    # quality: band SNR just outside the transmitted disk (HAADF in -> pure noise there)
    annulus = (rr > r + 2 * rim_width) & (rr < r + 60)
    far = rr > half - 20
    halo_ratio = float(np.std(hp[annulus]) / (np.std(hp[far]) + 1e-9))
    return Detection(center=c, disk_radius=r, halo_ratio=halo_ratio, lines=lines, pole=c + p,
                     pole_cov=cov, boot=c + boots, hp=hp * keep, crop_origin=origin)


def _to_image_frame(lines):
    """Convert skimage radon (theta_deg index, rho index) to normal form in
    image coordinates (x right, y down) relative to the window centre:
    x*cos(phi) + y*sin(phi) = rho.

    skimage.radon rotates the image by -theta and sums over rows, so the
    projection coordinate is s = x*cos(theta) - y_up*sin(theta) ... with
    y_up = -y  ->  s = x cos(theta) + y sin(theta).
    """
    out = lines.copy()
    out[:, 0] = -lines[:, 0]  # verified numerically in test_radon_convention()
    return out


def line_endpoints(theta, rho, center, half):
    """Two endpoints for drawing the line n.x = rho (x relative to centre)."""
    n = np.array([np.cos(theta), np.sin(theta)])
    d = np.array([-n[1], n[0]])
    p0 = center + rho * n
    return p0 - half * d, p0 + half * d


def test_radon_convention():
    """Draw a synthetic line with known (phi, rho) and check the detector."""
    H = 150
    img = np.zeros((2 * H, 2 * H))
    yy, xx = np.indices(img.shape)
    x, y = xx - H, yy - H
    ok = True
    for phi_deg, rho in [(30, 20), (100, -35), (160, 10), (75, 40)]:
        phi = np.deg2rad(phi_deg)
        d = np.abs(x * np.cos(phi) + y * np.sin(phi) - rho)
        im = (d < 1.5).astype(float) * (np.hypot(x, y) < H - 20)
        S = radon(im, theta=np.arange(0, 180, 0.5), circle=True)
        i, j = np.unravel_index(np.argmax(S), S.shape)
        th = j * 0.5
        r = i - S.shape[0] // 2
        # candidate equivalences
        got = _to_image_frame(np.array([[np.deg2rad(th), r, 1.0]]))[0]
        n_true = np.array([np.cos(phi), np.sin(phi)]) * rho
        n_got = np.array([np.cos(got[0]), np.sin(got[0])]) * got[1]
        err = np.linalg.norm(n_true - n_got)
        ok &= err < 1.5
        print(f"true phi={phi_deg} rho={rho} -> radon th={th} rho_idx={r}  foot-point err={err:.2f}px")
    return ok


if __name__ == "__main__":
    assert test_radon_convention()


# Thresholds for the abstain rule; HALO_MIN was set from the known frames (see README).
# halo_ratio = std(DoG) in an annulus just outside the disk / std(DoG) in the far field.
# When bands extend over the whole camera (halo visible) the far field carries band
# signal and the ratio is < 1 (known frames: 0.62-0.93). When the HAADF detector
# blocks the halo, only the disk-rim ringing remains and the ratio is > 1 (known
# disk-only frames: 1.15-1.18). Threshold placed in the gap.
DISK_ONLY_RATIO = 1.1
POLE_SD_MAX_PX = 30.0


def predict_bands(frame: np.ndarray, n_boot=300):
    """Public API: bands, pole and a detection-quality verdict for one raw frame.

    Returns dict(bands=[(theta_rad, rho_px, weight)], pole_px=(x, y), pole_offset_px=(dx, dy),
    pole_cov_px2, disk_center_px, quality=dict(halo_ratio, pole_sd_px, n_lines, disk_only, abstain, reason)).
    """
    d = detect(frame, n_boot=n_boot)
    sd = float(np.sqrt(np.max(np.linalg.eigvalsh(d.pole_cov)))) if np.all(np.isfinite(d.pole_cov)) else np.inf
    disk_only = d.halo_ratio > DISK_ONLY_RATIO
    reasons = []
    if disk_only:
        reasons.append("no band signal outside the disk (HAADF in?)")
    if sd > POLE_SD_MAX_PX:
        reasons.append(f"pole bootstrap sd {sd:.1f}px > {POLE_SD_MAX_PX}px")
    return dict(bands=d.lines.tolist(), pole_px=d.pole.tolist(), pole_offset_px=d.offset.tolist(),
                pole_cov_px2=d.pole_cov.tolist(), disk_center_px=d.center.tolist(),
                quality=dict(halo_ratio=d.halo_ratio, pole_sd_px=sd, n_lines=int(len(d.lines)),
                             disk_only=bool(disk_only), abstain=bool(reasons), reason="; ".join(reasons)))
