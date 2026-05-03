"""
kcl_help.py — Utility and auxiliary functions.
Mirrors kcl_help.c: boundary conditions, slope limiters, iterative solvers.
"""
import math
import numpy as np

from config import (
    MODULE, AMPLITUDE, GAMMA, NVAR, NDIM, TOL, theta,
    N1, N2, N1_TOT, N2_TOT, NG,
    WNLRT, SRT, SMALL, FINITE,
    BC, RECOVERY,
    EXTRAPOLATION, PERIODIC, CYLINDER_SPHERE_BOUNDARY,
    FLAT, NORMAL, MINMOD, CWENO, FOURTH,
    dxi1, dxi2,
)
from loops import idom, jdom, itot, jtot, ilft, irgt, jbot, jtop


# ═══════════════════════════════════════════════════════════════════════════
# Boundary conditions
# ═══════════════════════════════════════════════════════════════════════════

def boundary_calculation(q):
    """Apply boundary conditions to q.V in-place."""
    V = q.V

    if BC == EXTRAPOLATION:
        for j in jdom():
            for i in ilft():
                V[:, j, i] = V[:, j, i + 1]
            for i in irgt():
                V[:, j, i] = V[:, j, i - 1]
        for j in jbot():
            for i in itot():
                V[:, j, i] = V[:, j + 1, i]
        for j in jtop():
            for i in itot():
                V[:, j, i] = V[:, j - 1, i]

    elif BC == PERIODIC:
        for j in jdom():
            for i in ilft():
                V[:, j, i] = V[:, j, i + N1]
            for i in irgt():
                V[:, j, i] = V[:, j, i - N1]
        for j in jbot():
            for i in idom():
                V[:, j, i] = V[:, j + N2, i]
        for j in jtop():
            for i in idom():
                V[:, j, i] = V[:, j - N2, i]
        # corners
        for j in jbot():
            for i in ilft():
                V[:, j, i] = V[:, j + N2, i + N1]
        for j in jtop():
            for i in ilft():
                V[:, j, i] = V[:, j - N2, i + N1]
        for j in jbot():
            for i in irgt():
                V[:, j, i] = V[:, j + N2, i - N1]
        for j in jtop():
            for i in irgt():
                V[:, j, i] = V[:, j - N2, i - N1]

    elif BC == CYLINDER_SPHERE_BOUNDARY:
        # left / right: extrapolation
        for j in jdom():
            for i in ilft():
                V[:, j, i] = V[:, j, i + 1]
            for i in irgt():
                V[:, j, i] = V[:, j, i - 1]
        # bottom / top: periodic in xi2
        for j in jbot():
            for i in idom():
                V[:, j, i] = V[:, j + N2, i]
        for j in jtop():
            for i in idom():
                V[:, j, i] = V[:, j - N2, i]
        # corners: extrapolate from nearest interior
        for j in jbot():
            for i in ilft():
                V[:, j, i] = V[:, j, i + 1]
        for j in jtop():
            for i in ilft():
                V[:, j, i] = V[:, j, i + 1]
        for j in jbot():
            for i in irgt():
                V[:, j, i] = V[:, j, i - 1]
        for j in jtop():
            for i in irgt():
                V[:, j, i] = V[:, j, i - 1]


# ═══════════════════════════════════════════════════════════════════════════
# Slope limiters / recovery
# ═══════════════════════════════════════════════════════════════════════════

def _minmod_scalar(a, b):
    """Generalised minmod with parameter theta (scalar version)."""
    c = 0.5 * (a + b)
    s = theta * (a if abs(a) < abs(b) else b)
    return s if abs(s) < abs(c) else c


def _cweno_scalar(a, b):
    delta = 1.0e-6
    wa = 1.0 / (delta + a * a) ** 2
    wb = 1.0 / (delta + b * b) ** 2
    return (wa * a + wb * b) / (wa + wb)


def _fourth_order_lim(dp, dm):
    if dp * dm < 0.0:
        return 0.0
    dc = 0.5 * (dp + dm)
    d2 = 2.0 * (dp if abs(dp) < abs(dm) else dm)
    return d2 if abs(d2) < abs(dc) else dc


def linear_recovery(q, qx, qy):
    """
    Reconstruct slopes qx (xi1-direction) and qy (xi2-direction) in-place.
    qx, qy : arrays of shape (NVAR, N2_TOT, N1_TOT)
    """
    V = q.V

    if RECOVERY == FLAT:
        qx[:] = 0.0
        qy[:] = 0.0

    elif RECOVERY == NORMAL:
        for j in range(1, N2_TOT - 1):
            for i in range(1, N1_TOT - 1):
                qx[:, j, i] = 0.5 * (V[:, j, i + 1] - V[:, j, i - 1]) / dxi1
                qy[:, j, i] = 0.5 * (V[:, j + 1, i] - V[:, j - 1, i]) / dxi2

    elif RECOVERY == MINMOD:
        for j in range(1, N2_TOT - 1):
            for i in range(1, N1_TOT - 1):
                for nv in range(NVAR):
                    qx[nv, j, i] = _minmod_scalar(
                        V[nv, j, i + 1] - V[nv, j, i],
                        V[nv, j, i] - V[nv, j, i - 1]) / dxi1
                    qy[nv, j, i] = _minmod_scalar(
                        V[nv, j + 1, i] - V[nv, j, i],
                        V[nv, j, i] - V[nv, j - 1, i]) / dxi2

    elif RECOVERY == CWENO:
        for j in range(1, N2_TOT - 1):
            for i in range(1, N1_TOT - 1):
                for nv in range(NVAR):
                    qx[nv, j, i] = _cweno_scalar(
                        (V[nv, j, i + 1] - V[nv, j, i]) / dxi1,
                        (V[nv, j, i] - V[nv, j, i - 1]) / dxi1)
                    qy[nv, j, i] = _cweno_scalar(
                        (V[nv, j + 1, i] - V[nv, j, i]) / dxi2,
                        (V[nv, j, i] - V[nv, j - 1, i]) / dxi2)

    elif RECOVERY == FOURTH:
        for j in range(1, N2_TOT - 1):
            for i in range(1, N1_TOT - 1):
                for nv in range(NVAR):
                    qx[nv, j, i] = _fourth_order_lim(
                        V[nv, j, i + 1] - V[nv, j, i],
                        V[nv, j, i] - V[nv, j, i - 1]) / dxi1
                    qy[nv, j, i] = _fourth_order_lim(
                        V[nv, j + 1, i] - V[nv, j, i],
                        V[nv, j, i] - V[nv, j - 1, i]) / dxi2


# ═══════════════════════════════════════════════════════════════════════════
# Iterative solvers
# ═══════════════════════════════════════════════════════════════════════════

def fixed_point_solver(k):
    maxit = 1000
    guess = 1.0 + 0.5 * math.sqrt(k)
    for _ in range(maxit):
        root = 1.0 + math.sqrt(k) * math.exp(-guess + 1.0)
        if abs(root - guess) < TOL:
            return root
        guess = root
    raise RuntimeError(f"fixed_point_solver failed to converge for k={k}")


def newton_solver(k):
    maxit = 1000
    if AMPLITUDE == SMALL:
        guess = 1.0 + 0.5 * math.sqrt(max(k, 0.0))
    else:
        guess = 2.0

    for _ in range(maxit):
        if AMPLITUDE == SMALL:
            funct = (guess - 1.0)**2 * math.exp(2.0 * (guess - 1.0)) - k
            deriv = 2.0 * guess * (guess - 1.0) * math.exp(2.0 * (guess - 1.0))
        else:  # FINITE
            ep1 = 3.0 * (GAMMA**2 - 1.0) / (2.0 * GAMMA)
            ep2 = 3.0 * (GAMMA - 1.0) / (2.0 * GAMMA)
            base = GAMMA + (1.0 - GAMMA) * guess
            funct = (((guess - 1.0)**2
                      * base**ep1)
                     / (guess**ep2 * math.exp(1.0 / guess))) - k

            # derivative (as in original C, approximated here numerically for
            # robustness; the analytic form in kcl_help.c is reproduced below)
            _g  = guess
            _G1 = GAMMA - 1.0
            _b  = GAMMA + (1.0 - GAMMA) * _g
            _ep1 = ep1
            _ep2 = ep2

            d_num  = (2.0 * (_g - 1.0) * _b**_ep1
                      + (_g - 1.0)**2 * _ep1 * (1.0 - GAMMA) * _b**(_ep1 - 1.0))
            d_den  = _g**_ep2 * math.exp(1.0 / _g)
            d_dden = ((_ep2 * _g**(_ep2 - 1.0) - _g**_ep2 / (_g**2))
                      * math.exp(1.0 / _g))
            deriv  = (d_num * d_den - (_g - 1.0)**2 * _b**_ep1 * d_dden) / (d_den**2 + TOL)

        root = guess - funct / (deriv + TOL)
        if abs(root - guess) < TOL:
            return root
        guess = root

    raise RuntimeError(f"newton_solver failed to converge for k={k}")


def cubic_solver(k):
    maxit = 10000
    guess = 1.0 + 0.5 * math.sqrt(k)
    for _ in range(maxit):
        funct  = (guess - 1.0)**2 * math.exp(2.0 * (guess - 1.0)) - k
        deriv1 = 2.0 * guess * (guess - 1.0) * math.exp(2.0 * (guess - 1.0))
        deriv2 = 2.0 * (2.0 * guess**2 - 1.0) * math.exp(2.0 * (guess - 1.0))
        root = guess - 2.0 * funct * deriv1 / (2.0 * deriv1**2
                                                - funct * deriv2 + TOL)
        if abs(root - guess) < 1.0e-12:
            return root
        guess = root
    raise RuntimeError(f"cubic_solver failed for k={k}")


def sixth_solver(k):
    maxit = 1000
    g0 = 1.0 + 0.5 * math.sqrt(k)
    for _ in range(maxit):
        funct  = (g0 - 1.0)**2 * math.exp(2.0 * (g0 - 1.0)) - k
        deriv1 = 2.0 * g0 * (g0 - 1.0) * math.exp(2.0 * (g0 - 1.0))
        g1 = g0 - funct / (deriv1 + TOL)

        funct  = (g1 - 1.0)**2 * math.exp(2.0 * (g1 - 1.0)) - k
        deriv1 = 2.0 * g1 * (g1 - 1.0) * math.exp(2.0 * (g1 - 1.0))
        deriv2 = 2.0 * (2.0 * g1**2 - 1.0) * math.exp(2.0 * (g1 - 1.0))
        root = g1 - 2.0 * funct * deriv1 / (2.0 * deriv1**2
                                             - funct * deriv2 + TOL)
        if abs(root - g0) < 1.0e-10:
            return root
        g0 = root
    raise RuntimeError(f"sixth_solver failed for k={k}")
