"""Preprocessing for FluCam Kikuchi frames.

Each frame = bright direct-beam disk (r ~ 33 px) + diffuse Kikuchi halo. If the
HAADF detector is inserted, only its hole (r ~ 50 px) is visible. Band contrast exists
inside AND outside the disk, so we do not throw the disk away: we remove the mean radial
profile, mask only the circular rims, and normalise contrast locally.
"""
import numpy as np
from scipy import ndimage as ndi
from kikuchi_io import load_all

# byte-identical duplicates (re-checked by md5 in look.py)
DROP = {"23.29.09 FluCam 00", "22.44.39 FluCam -308 +288 no aperture"}
H = 140  # half-size of the crop


def nfilt(x, w, s):
    return ndi.gaussian_filter(x * w, s) / np.maximum(ndi.gaussian_filter(w, s), 1e-3)


# The direct-beam disk does not move between frames (the beam is fixed, the crystal tilts).
# Gradient-based fits on the 13 frames with a clean rim gave (257.7 +/- 0.3, 255.4 +/- 0.5), r = 31.0 +/- 0.4.
C0, R0 = np.array([257.7, 255.4]), 31.0


def radial(L, rr):
    k = np.rint(rr).astype(int)
    n = k.max() + 1
    med = np.array([np.median(L[k == i]) if (k == i).any() else 0 for i in range(n)])
    return np.interp(rr, np.arange(n), ndi.gaussian_filter1d(med, 0.7))


def haadf_in(img, c=C0):
    """HAADF detector inserted: no halo counts outside its hole (r ~ 50 px)."""
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - c[0], yy - c[1])
    b = np.median(img[(rr > 60) & (rr < 80)])
    return bool(b < 10), b


def prep(img, s_lo=1.2, s_hi=7.0, s_norm=12.0, rim=4.0, rout=130, n0=15.0):
    """Centred (2H+1)^2 crop. Returns z (normalised band contrast), w (SNR weight, 0 = masked), info."""
    hin, halo = haadf_in(img)
    yy, xx = np.mgrid[-H:H + 1, -H:H + 1].astype(float)
    crop = ndi.map_coordinates(np.clip(img, 0, None), [yy + C0[1], xx + C0[0]], order=1)
    rr = np.hypot(xx, yy)
    m = (np.abs(rr - R0) > rim).astype(float)
    m[rr > (45 if hin else rout)] = 0
    L = np.log(crop + 10)
    L = L - radial(L, rr)
    z = (nfilt(L, m, s_lo) - nfilt(L, m, s_hi)) * m
    sd = np.sqrt(nfilt(z ** 2, m, s_norm)) + 1e-6
    sd = np.maximum(sd, np.median(sd[m > 0]) * .3)
    z = np.clip(z / sd, -3.5, 3.5) * m
    cnt = np.expm1(radial(np.log1p(ndi.gaussian_filter(crop, 2)), rr))  # radial median counts
    w = m * cnt / (cnt + n0)                  # shot-noise limited far from the disk
    return z, w, dict(haadf=hin, halo=float(halo), crop=crop, rr=rr)


def load(root=None):
    ps = load_all(root) if root else load_all()
    return [p for p in ps if p.name not in DROP]
