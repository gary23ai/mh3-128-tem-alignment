"""Kikuchi atlas: masked weighted NCC, label-free stitching, C2 pole, localisation surface.

Convention: d = pole offset from the direct beam (px, x right / y down). A frame pixel at
position p (relative to the beam) shows crystal coordinate q = p - d. Gnomonic distortion over
our field (|d|,|p| ~ 100 px, L ~ 1300 px/rad) is < 0.7 px, so frames are related by translation.
"""
import numpy as np
from scipy import ndimage as ndi, fft as sfft
from prep import H, prep, load

M = 290                      # atlas half size (crystal frame)
N = sfft.next_fast_len(2 * (M + H) + 2)   # atlas self-correlation only aliases outside the window we read
DMAX = 160                   # search range for the pole offset (px) = +/- 7 deg
KW = dict(workers=1)


class Frame:
    def __init__(s, p):
        s.name, s.t = p.name, (np.array([p.alpha, p.beta]) if p.known else None)
        s.z, w, s.info = prep(p.image)
        rr = s.info["rr"]
        s.haadf = s.info["haadf"]
        s.wo = w * (rr > 31)     # halo
        s.wi = w * (rr <= 31)    # inside the direct beam
        s.use = s.wo + s.wi


def F(x):
    return sfft.rfft2(x, (N, N), **KW)


def surface(A, WA, z, w, min_ov=0.25):
    """NCC(d) for d in [-DMAX, DMAX]^2 of frame (z,w) against the atlas (A,WA). Index [dy+DMAX, dx+DMAX]."""
    fa, fa2, fw = F(WA * A), F(WA * A * A), F(WA)
    gz, gz2, gw = F((w * z)[::-1, ::-1]), F((w * z * z)[::-1, ::-1]), F(w[::-1, ::-1])
    num, sa, sz = (sfft.irfft2(p * q, (N, N), **KW) for p, q in ((fa, gz), (fa2, gw), (fw, gz2)))
    ov = sfft.irfft2(fw * gw, (N, N), **KW)
    # conv index k = a_idx + (2H - f_idx); a_idx = M + q, f_idx = H + p, q = p - d -> k = M + H - d
    k = M + H - np.arange(-DMAX, DMAX + 1)
    ix = np.ix_(k, k)
    c = num[ix] / np.sqrt(np.maximum(sa[ix] * sz[ix], 1e-6))
    f = ov[ix] / ov[ix].max()
    return np.where(f > min_ov, c, 0.0), ov[ix]


def peak(C):
    i, j = np.unravel_index(np.argmax(C), C.shape)
    o = np.zeros(2)
    for ax, (u, v) in enumerate(((0, 1), (1, 0))):
        if 0 < i < len(C) - 1 and 0 < j < len(C) - 1:
            a, b, c = C[i - u, j - v], C[i, j], C[i + u, j + v]
            o[ax] = 0.5 * (a - c) / min(a - 2 * b + c, -1e-9)
    return np.array([j + o[0], i + o[1]]) - DMAX, float(C[i, j])


def second_peak(C, d, excl=12):
    g = np.arange(-DMAX, DMAX + 1)
    X, Y = np.meshgrid(g, g)
    return peak(np.where(np.hypot(X - d[0], Y - d[1]) > excl, C, 0))


def paste(z, w, d):
    g = np.arange(-M, M + 1)
    Y, X = np.meshgrid(g + d[1] + H, g + d[0] + H, indexing="ij")
    kw = dict(order=1, cval=0.0)
    ww = ndi.map_coordinates(w, [Y, X], **kw)
    return ndi.map_coordinates(w * z, [Y, X], **kw), ww


def stitch(frames, D, key="use"):
    S = np.zeros((2 * M + 1,) * 2); W = S.copy()
    for f, d in zip(frames, D):
        a, b = paste(f.z, getattr(f, key), d)
        S += a; W += b
    return S / np.maximum(W, 1e-3) * (W > 0.05), np.minimum(W, 2.0)


def pairwise(frames, key="wo"):
    n = len(frames); P = np.zeros((n, n))
    for i in range(n):
        A, W = paste(frames[i].z, getattr(frames[i], key), (0, 0)); A = A / np.maximum(W, 1e-3) * (W > .05)
        for j in range(n):
            if i != j:
                P[i, j] = peak(surface(A, W, frames[j].z, getattr(frames[j], key))[0])[1]
    return P


def register(frames, key="wo", rounds=4, P=None, verbose=False):
    """Label-free stitching: grow from the best-connected frame, then refine each against the rest.
    Offsets have an arbitrary common origin until c2_pole() fixes the zone axis."""
    n = len(frames)
    if n == 1:
        return np.zeros((1, 2)), np.ones(1), np.zeros((1, 1))
    P = pairwise(frames, key) if P is None else P      # only used to choose the first frame
    root = int(np.argmax(np.sort(P, 1)[:, -4:].sum(1)))
    D = {root: np.zeros(2)}; order = [(frames[root].name, 1.0)]
    while len(D) < n:
        idx = list(D); A, W = stitch([frames[i] for i in idx], [D[i] for i in idx], key)
        best = max(((*peak(surface(A, W, frames[j].z, getattr(frames[j], key))[0]), j) for j in range(n) if j not in D),
                   key=lambda q: q[1])
        D[best[2]] = best[0]; order.append((frames[best[2]].name, best[1]))
    D = np.array([D[i] for i in range(n)]); V = np.zeros(n)
    for _ in range(rounds):
        for j in range(n):
            o = [i for i in range(n) if i != j]
            A, W = stitch([frames[i] for i in o], D[o], key)
            D[j], V[j] = peak(surface(A, W, frames[j].z, getattr(frames[j], key))[0])
    if verbose:
        for o in order: print("   grow", o)
    return D, V, P


def c2_surface(A, W, R=130):
    """Half-pixel grid of candidate 2-fold centres c in [-R, R]^2: correlation and overlap."""
    fa, fa2, fw = F(W * A), F(W * A * A), F(W)
    num, s, ov = (sfft.irfft2(q, (N, N), **KW) for q in (fa * fa, fa2 * fw, fw * fw))
    k = (2 * M + np.arange(-2 * R, 2 * R + 1)) % N
    ix = np.ix_(k, k)
    return np.where(ov[ix] > 1, num[ix] / np.maximum(s[ix], 1e-6), 0), ov[ix]


def c2_pole(A, W, min_ov=.3, R=130):
    """Zone axis = centre of 2-fold symmetry of the [110] Kikuchi pattern (sub-pixel)."""
    C, ov = c2_surface(A, W, R)
    C = np.where(ov / ov.max() > min_ov, C, 0)
    d, v = peak(C)
    return (d + DMAX) / 2 - R, v, C


def c2_single(f):
    """Pole of ONE frame from its own 2-fold symmetry: no atlas, no labels, no other frame."""
    A, W = paste(f.z, f.wo, (0, 0)); W = W * (W > .05)
    return c2_ll(A / np.maximum(W, 1e-3), W)


def c2_ll(A, W, cell=40.0, R=130):
    """2-fold centre with an overlap-aware score; quality = log-likelihood gap to the best rival > 12 px away."""
    C, ov = c2_surface(A, W, R)
    l = -0.25 * ov / cell * np.log1p(-np.clip(C, 0, .99) ** 2)   # each pixel pair is counted twice
    d, v = peak(l); c = (d + DMAX) / 2 - R
    g = np.arange(-2 * R, 2 * R + 1) / 2; X, Y = np.meshgrid(g, g)
    return c, float(v - np.where(np.hypot(X - c[0], Y - c[1]) > 12, l, 0).max())
