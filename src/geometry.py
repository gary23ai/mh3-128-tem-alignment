"""Gnomonic-projection geometry of the zone-axis pole for a double-tilt stage.

Camera frame: x right, y down, beam along +z. The pattern centre (optic axis)
is the transmitted-disk centre. A crystal direction u (lab frame) projects to
    p = L * (u_x, u_y) / u_z           (L = camera length in px per rad)
Stage: alpha rotates about a fixed in-plane axis, beta about an in-plane axis
that rides on the alpha rotation. Each axis is described by the direction phi
in which a positive tilt moves the pole, and an effective gain g (true crystal
rotation per readout degree; g = 1 for an ideal goniometer readout).
"""
import numpy as np


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def axis_from_motion(phi):
    """In-plane rotation axis u whose positive rotation moves the pole along (cos phi, sin phi)."""
    return np.array([-np.sin(phi), np.cos(phi), 0.0])


def pole_px(t, phi_a, phi_b, g_a, g_b, a0, b0, L):
    """Pole pixel offset for stage readouts t (n x 2 or 2,)."""
    t = np.atleast_2d(t)
    ua, ub = axis_from_motion(phi_a), axis_from_motion(phi_b)
    out = np.empty((len(t), 2))
    z = np.array([0, 0, 1.0])
    for i, (a, b) in enumerate(t):
        Ra = rot(ua, np.deg2rad(g_a * (a - a0)))
        Rb = rot(Ra @ ub, np.deg2rad(g_b * (b - b0)))
        u = Rb @ Ra @ z
        out[i] = L * u[:2] / u[2]
    return out


def misorientation_deg(t, phi_a, phi_b, g_a, g_b, a0, b0):
    ua, ub = axis_from_motion(phi_a), axis_from_motion(phi_b)
    a, b = t
    Ra = rot(ua, np.deg2rad(g_a * (a - a0)))
    Rb = rot(Ra @ ub, np.deg2rad(g_b * (b - b0)))
    return float(np.degrees(np.arccos(np.clip((Rb @ Ra @ np.array([0, 0, 1.0]))[2], -1, 1))))
