"""Pole-offset -> stage tilt calibration and leave-one-tilt-out validation.

Model (small-angle, holder-fixed axes):
    d = A (t - t0) + noise
d   : pole offset from the transmitted-disk centre (px, x right / y down)
t   : stage readout (alpha, beta) in deg
A   : 2x2 px/deg matrix (rotation of the holder axes on the camera x scale)
t0  : stage readout at which the [110] pole sits on the optic axis
Tilt correction to reach the zone axis:  dt = t0 - t = -A^{-1} d
"""
from __future__ import annotations

import numpy as np


def fit_affine(d: np.ndarray, t: np.ndarray, w: np.ndarray | None = None):
    """Weighted LSQ for d = A t + c ; returns A (2x2), t0 (2,)."""
    n = len(t)
    w = np.ones(n) if w is None else w
    X = np.hstack([t, np.ones((n, 1))])  # n x 3
    W = np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(X * W, d * W, rcond=None)  # 3 x 2
    A = coef[:2].T
    c = coef[2]
    t0 = -np.linalg.solve(A, c)
    return A, t0


def fit_physical(d, t, w=None, beta_scale_free=True):
    """Constrained model: orthogonal holder axes rotated by phi on the camera,
    d = R(phi) diag(s_a, s_b) (t - t0). 5 params (s_b tied to s_a if not free).
    Solved by Gauss-Newton from the affine solution."""
    from scipy.optimize import least_squares

    A0, t00 = fit_affine(d, t, w)
    phi0 = np.arctan2(A0[1, 0], A0[0, 0])
    sa0 = np.hypot(A0[0, 0], A0[1, 0])
    sb0 = np.hypot(A0[0, 1], A0[1, 1])
    w = np.ones(len(t)) if w is None else w

    def model(p):
        phi, sa, sb, a0, b0 = p
        if not beta_scale_free:
            sb = sa
        R = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        A = R @ np.diag([sa, sb])
        # allow handedness flip of the beta axis via sign of sb
        return A, np.array([a0, b0])

    def res(p):
        A, t0 = model(p)
        return ((d - (t - t0) @ A.T) * np.sqrt(w)[:, None]).ravel()

    # handedness: choose the sign of sb from the affine fit
    R0 = np.array([[np.cos(phi0), -np.sin(phi0)], [np.sin(phi0), np.cos(phi0)]])
    sb_signed = (R0.T @ A0)[1, 1]
    sol = least_squares(res, [phi0, sa0, np.sign(sb_signed) * sb0, *t00])
    return model(sol.x)


def predict(A, t0, d):
    """Stage readout at which the pattern was taken, from pole offset d."""
    return t0 + np.linalg.solve(A, d.T).T


def correction(A, d):
    return -np.linalg.solve(A, np.atleast_2d(d).T).T


def propagate_cov(A, cov_d):
    Ai = np.linalg.inv(A)
    return Ai @ cov_d @ Ai.T


# ---------------------------------------------------------------------------
# Model objects with a common interface: fit(D, T, W) -> model with
#   .predict(D) -> tilt readouts, .jacobian() -> 2x2 px/deg at the zone axis,
#   .t0, .params (dict)
# ---------------------------------------------------------------------------
class AffineModel:
    name = "affine"

    def fit(self, D, T, W=None):
        self.A, self.t0 = fit_affine(D, T, W)
        self.params = dict(A=self.A.tolist(), t0=self.t0.tolist())
        return self

    def predict(self, D):
        return predict(self.A, self.t0, np.atleast_2d(D))

    def forward(self, T):
        return (np.atleast_2d(T) - self.t0) @ self.A.T

    def jacobian(self, t=None):
        return self.A


class GnomonicModel:
    """Full gnomonic projection (geometry.pole_px).

    free_L=False: L fixed from the scale bar (physics), fit phi_a, phi_b, g_a, g_b, t0.
    free_L=True : g_a fixed to 1 (alpha readout trusted), fit L -> camera-length
                  calibration from the known-tilt frames.
    """

    def __init__(self, L_px_per_rad, free_L=False):
        self.L0 = L_px_per_rad
        self.free_L = free_L
        self.name = "gnomonic_Lfree" if free_L else "gnomonic"

    def _unpack(self, p):
        phi_a, phi_b, g2, a0, b0, g3 = p
        if self.free_L:
            return dict(phi_a=phi_a, phi_b=phi_b, g_a=1.0, g_b=g2, a0=a0, b0=b0, L=g3 * self.L0)
        return dict(phi_a=phi_a, phi_b=phi_b, g_a=g3, g_b=g2, a0=a0, b0=b0, L=self.L0)

    def fit(self, D, T, W=None):
        from scipy.optimize import least_squares
        from geometry import pole_px

        W = np.ones(len(T)) if W is None else W
        A, t0 = fit_affine(D, T, W)
        ppd = self.L0 * np.pi / 180
        phi_a = np.arctan2(A[1, 0], A[0, 0]); phi_b = np.arctan2(A[1, 1], A[0, 1])
        ga = np.linalg.norm(A[:, 0]) / ppd; gb = np.linalg.norm(A[:, 1]) / ppd
        p0 = [phi_a, phi_b, gb, t0[0], t0[1], ga]

        def res(p):
            q = self._unpack(p)
            return ((pole_px(T, **q) - D) * np.sqrt(W)[:, None]).ravel()

        self.sol = least_squares(res, p0)
        self.q = self._unpack(self.sol.x)
        self.t0 = np.array([self.q["a0"], self.q["b0"]])
        self.params = {k: float(v) for k, v in self.q.items()}
        self.params["phi_a_deg"] = float(np.degrees(self.q["phi_a"]))
        self.params["phi_b_deg"] = float(np.degrees(self.q["phi_b"]))
        self.params["angle_between_axes_deg"] = float(abs(np.degrees(self.q["phi_b"] - self.q["phi_a"])) % 180)
        return self

    def forward(self, T):
        from geometry import pole_px

        return pole_px(T, **self.q)

    def jacobian(self, t=None, h=1e-3):
        t = self.t0 if t is None else np.asarray(t, float)
        J = np.zeros((2, 2))
        for j in range(2):
            e = np.zeros(2); e[j] = h
            J[:, j] = (self.forward(t + e)[0] - self.forward(t - e)[0]) / (2 * h)
        return J

    def predict(self, D):
        from scipy.optimize import least_squares

        out = []
        A = self.jacobian()
        for d in np.atleast_2d(D):
            x0 = self.t0 + np.linalg.solve(A, d)
            s = least_squares(lambda t: self.forward(t)[0] - d, x0)
            out.append(s.x)
        return np.array(out)
