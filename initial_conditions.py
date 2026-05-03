"""
initial_conditions.py — Initial condition setup.
Mirrors initial_conditions.c.
"""
import numpy as np
from config import (
    MODULE, AMPLITUDE, GAMMA, NVAR, NDIM, TOL, PI,
    WNLRT, SRT, SMALL, FINITE,
    PROBLEM, CONST_TRANSP,
    XI1MIN, XI1MAX, XI2MIN, XI2MAX, N1, N2, NG,
    dxi1, dxi2,
    GU1, GU2, GU3, GV1, GV2, GV3, GMM, GMU, GMV,
    IDIR, JDIR, KDIR,
    PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip,
    CIRCULAR_CYLINDER, SPHERE,
)
from loops import idom, jdom, itot, jtot, ilft, irgt, jbot, jtop
from kcl_help import boundary_calculation


# ── module-level parameters used by f / fx / fy ─────────────────────────────
_a = _b = _k = _k1 = _alpha = _beta = 1.0

ep1 = 1.5 * (GAMMA**2 - 1.0) / GAMMA
ep2 = 1.5 * (GAMMA - 1.0)    / GAMMA


# ─────────────────────────────────────────────────────────────────────────────
# Surface parametrisation: z = f(xi1, xi2)
# ─────────────────────────────────────────────────────────────────────────────

def f(x, y):
    """z-coordinate of the initial wavefront surface."""
    global _a, _b, _k, _k1, _alpha, _beta
    p = PROBLEM
    if p == PAR_CONE:
        _k = 1.0;  _a = 1.0;  _b = 1.0
        _k1 = 1.0 / np.sqrt(_k)
        r   = np.sqrt(x*x + y*y)
        return np.where(r <= _k1, _k * r * r, 2.0 * r / _k1 - 1.0)
    elif p == PAR:
        _a = _b = 1.0
        return x*x / (_a*_a) + y*y / (_b*_b)
    elif p == EXP:
        _k = 3.0;  _a = _b = 4.0
        return _k * (1.0 + np.exp(-x*x / (_a*_a) - y*y / (_b*_b)))
    elif p == EXP_INV:
        _k = 0.1;  _a = _b = 1.0
        return _k * (1.0 - np.exp(-x*x / (_a*_a) - y*y / (_b*_b)))
    elif p == SINE:
        _k = 0.1;  _a = _b = 2.0
        return _k * (2.0 - np.cos(PI * x / _a) - np.cos(PI * y / _b))
    elif p == Dip:
        _k = 0.5;  _alpha = 1.5;  _beta = 3.0
        return -_k / (1 + x*x / (_alpha*_alpha) + y*y / (_beta*_beta))
    elif p == CIRCULAR_CYLINDER:
        return x
    elif p == SPHERE:
        return -2.0 * np.cos(x)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")


def fx(x, y):
    global _a, _b, _k, _k1, _alpha, _beta
    p = PROBLEM
    if p == PAR_CONE:
        r = np.sqrt(x*x + y*y)
        return np.where(r <= _k1, 2.0 * _k * x, 2.0 * x / (r * _k1 + TOL))
    elif p == PAR:
        return 2.0 * x / (_a*_a)
    elif p == EXP:
        return -_k * np.exp(-x*x/(_a*_a) - y*y/(_b*_b)) * 2.0 * x / (_a*_a)
    elif p == EXP_INV:
        return  _k * np.exp(-x*x/(_a*_a) - y*y/(_b*_b)) * 2.0 * x / (_a*_a)
    elif p == SINE:
        return _k * np.sin(PI * x / _a) * PI / _a
    elif p == Dip:
        denom = (1 + x*x/(_alpha*_alpha) + y*y/(_beta*_beta))**2
        return _k * 2.0 * x / (_alpha*_alpha * denom)
    elif p == CIRCULAR_CYLINDER:
        return np.ones_like(x) if hasattr(x, '__len__') else 1.0
    elif p == SPHERE:
        return 2.0 * np.sin(x)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")


def fy(x, y):
    global _a, _b, _k, _k1, _alpha, _beta
    p = PROBLEM
    if p == PAR_CONE:
        r = np.sqrt(x*x + y*y)
        return np.where(r <= _k1, 2.0 * _k * y, 2.0 * y / (r * _k1 + TOL))
    elif p == PAR:
        return 2.0 * y / (_b*_b)
    elif p == EXP:
        return -_k * np.exp(-x*x/(_a*_a) - y*y/(_b*_b)) * 2.0 * y / (_b*_b)
    elif p == EXP_INV:
        return  _k * np.exp(-x*x/(_a*_a) - y*y/(_b*_b)) * 2.0 * y / (_b*_b)
    elif p == SINE:
        return _k * np.sin(PI * y / _b) * PI / _b
    elif p == Dip:
        denom = (1 + x*x/(_alpha*_alpha) + y*y/(_beta*_beta))**2
        return _k * 2.0 * y / (_beta*_beta * denom)
    elif p == CIRCULAR_CYLINDER:
        return np.zeros_like(x) if hasattr(x, '__len__') else 0.0
    elif p == SPHERE:
        return np.zeros_like(x) if hasattr(x, '__len__') else 0.0
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")


# ─────────────────────────────────────────────────────────────────────────────
# Parametric surface: (X1, X2) = (xi1, xi2) mapping
# ─────────────────────────────────────────────────────────────────────────────

def X1(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return x
    elif p == CIRCULAR_CYLINDER:
        return 2.0 * np.cos(y)
    elif p == SPHERE:
        return 2.0 * np.sin(x) * np.cos(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

def X2(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return y
    elif p == CIRCULAR_CYLINDER:
        return 2.0 * np.sin(y)
    elif p == SPHERE:
        return 2.0 * np.sin(x) * np.sin(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

def X1x(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return 1.0
    elif p == CIRCULAR_CYLINDER:
        return 0.0
    elif p == SPHERE:
        return 2.0 * np.cos(x) * np.cos(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

def X2x(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return 0.0
    elif p == CIRCULAR_CYLINDER:
        return 0.0
    elif p == SPHERE:
        return 2.0 * np.cos(x) * np.sin(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

def X1y(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return 0.0
    elif p == CIRCULAR_CYLINDER:
        return -2.0 * np.sin(y)
    elif p == SPHERE:
        return -2.0 * np.sin(x) * np.sin(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")

def X2y(x, y):
    p = PROBLEM
    if p in (PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip):
        return 1.0
    elif p == CIRCULAR_CYLINDER:
        return 2.0 * np.cos(y)
    elif p == SPHERE:
        return 2.0 * np.sin(x) * np.cos(y)
    raise ValueError(f"Unknown PROBLEM={PROBLEM}")


# ─────────────────────────────────────────────────────────────────────────────
# Amplitude-transport initial profile phi(m)
# ─────────────────────────────────────────────────────────────────────────────

def phi(x):
    if AMPLITUDE == SMALL:
        return (x - 1.0)**2 * np.exp(2.0 * (x - 1.0))
    else:  # FINITE
        return ((x - 1.0)**2
                * (GAMMA + (1.0 - GAMMA) * x)**ep1
                / (x**ep2 * np.exp(1.0 / x)))


# ─────────────────────────────────────────────────────────────────────────────
# Main init routine
# ─────────────────────────────────────────────────────────────────────────────

def INIT(q):
    """
    Set initial conditions on the Data object *q*.
    Mirrors void INIT(Data *q) in initial_conditions.c.
    """
    for j in jdom():
        xi2j = XI2MIN + (j - NG + 0.5) * dxi2
        for i in idom():
            xi1i = XI1MIN + (i - NG + 0.5) * dxi1

            x1  = X1 (xi1i, xi2j);  x2  = X2 (xi1i, xi2j);  z  = f  (xi1i, xi2j)
            x1x = X1x(xi1i, xi2j);  x2x = X2x(xi1i, xi2j);  zx = fx (xi1i, xi2j)
            x1y = X1y(xi1i, xi2j);  x2y = X2y(xi1i, xi2j);  zy = fy (xi1i, xi2j)

            q.x[IDIR, j, i] = x1
            q.x[JDIR, j, i] = x2
            q.x[KDIR, j, i] = z

            g1 = np.sqrt(x1x*x1x + x2x*x2x + zx*zx)
            g2 = np.sqrt(x1y*x1y + x2y*x2y + zy*zy)

            # Mach number / mu initial value
            if AMPLITUDE == SMALL:
                if PROBLEM == CIRCULAR_CYLINDER:
                    m = 1.2 + 0.05 * np.cos(8.0 * xi2j)
                elif PROBLEM == SPHERE:
                    m = 1.2 + 0.05 * np.cos(4.0 * xi1i) * np.cos(8.0 * xi2j)
                else:
                    m = 1.2
                mu = m  # alias
            else:  # FINITE
                if PROBLEM == CIRCULAR_CYLINDER:
                    mu = 2.5 + 0.05 * np.cos(8.0 * xi2j)
                elif PROBLEM == SPHERE:
                    mu = 2.5 + 0.05 * np.cos(4.0 * xi1i) * np.cos(8.0 * xi2j)
                else:
                    mu = 2.0
                m = mu  # alias

            vv = 0.1 if MODULE == SRT else 0.0

            u = np.array([x1x / g1, x2x / g1, zx / g1])
            v = np.array([x1y / g2, x2y / g2, zy / g2])

            cos_chi = np.clip(u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                              -1.0, 1.0)
            chi     = np.arccos(cos_chi)
            sin_chi = np.sin(chi)

            q.V[GU1, j, i] = g1 * u[IDIR]
            q.V[GU2, j, i] = g1 * u[JDIR]
            q.V[GU3, j, i] = g1 * u[KDIR]
            q.V[GV1, j, i] = g2 * v[IDIR]
            q.V[GV2, j, i] = g2 * v[JDIR]
            q.V[GV3, j, i] = g2 * v[KDIR]

            if AMPLITUDE == SMALL:
                q.V[GMM, j, i] = phi(m) * g1 * g2 * sin_chi
            else:
                q.V[GMU, j, i] = phi(mu) * g1 * g2 * sin_chi

            if MODULE == SRT:
                q.V[GMV, j, i] = (np.exp(2.0 * (m - 1.0))
                                   * g1 * g2 * vv * vv * sin_chi)

            if CONST_TRANSP:
                q.A[IDIR, j, i] = X1(xi1i + 0.5 * dxi1, xi2j + 0.5 * dxi2)
                q.A[JDIR, j, i] = X2(xi1i + 0.5 * dxi1, xi2j + 0.5 * dxi2)
                q.A[KDIR, j, i] = f (xi1i + 0.5 * dxi1, xi2j + 0.5 * dxi2)

    if CONST_TRANSP:
        # Initialise potentials in ghost / boundary cells
        for i in ilft():
            xi1i = XI1MIN + (i - NG + 1) * dxi1
            for j in jtot():
                xi2j = XI2MIN + (j - NG + 1) * dxi2
                q.A[IDIR, j, i] = X1(xi1i, xi2j)
                q.A[JDIR, j, i] = X2(xi1i, xi2j)
                q.A[KDIR, j, i] = f (xi1i, xi2j)
        for i in irgt():
            xi1i = XI1MIN + (i - NG + 1) * dxi1
            for j in jtot():
                xi2j = XI2MIN + (j - NG + 1) * dxi2
                q.A[IDIR, j, i] = X1(xi1i, xi2j)
                q.A[JDIR, j, i] = X2(xi1i, xi2j)
                q.A[KDIR, j, i] = f (xi1i, xi2j)
        for i in idom():
            xi1i = XI1MIN + (i - NG + 1) * dxi1
            for j in jbot():
                xi2j = XI2MIN + (j - NG + 1) * dxi2
                q.A[IDIR, j, i] = X1(xi1i, xi2j)
                q.A[JDIR, j, i] = X2(xi1i, xi2j)
                q.A[KDIR, j, i] = f (xi1i, xi2j)
            for j in jtop():
                xi2j = XI2MIN + (j - NG + 1) * dxi2
                q.A[IDIR, j, i] = X1(xi1i, xi2j)
                q.A[JDIR, j, i] = X2(xi1i, xi2j)
                q.A[KDIR, j, i] = f (xi1i, xi2j)

    boundary_calculation(q)


def flux_initial(f1, f2):
    """Zero-initialise flux arrays."""
    f1[:] = 0.0
    f2[:] = 0.0
