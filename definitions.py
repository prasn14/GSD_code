"""
definitions.py — Physics kernels: cons_to_prim, flux functions, factor, normal.
Mirrors definitions.c.
"""
import numpy as np
from config import (
    MODULE, AMPLITUDE, GAMMA, NDIM, NVAR, TOL,
    WNLRT, SRT, SMALL, FINITE,
    GU1, GU2, GU3, GV1, GV2, GV3, GMM, GMU, GMV,
    IDIR, JDIR, KDIR,
)
from kcl_help import newton_solver


# ─────────────────────────────────────────────────────────────────────────────
def cons_to_prim(dc):
    """
    Convert conservative state vector *dc* to primitive variables.

    Returns
    -------
    u    : unit tangent along xi1  (length-3 array)
    v    : unit tangent along xi2  (length-3 array)
    mmu  : Mach number (WNLRT) or mu (SRT/FINITE)
    g1   : |G_u|
    g2   : |G_v|
    vv   : wave speed amplitude (SRT only, else None)
    """
    g1 = np.sqrt(dc[GU1]**2 + dc[GU2]**2 + dc[GU3]**2)
    g2 = np.sqrt(dc[GV1]**2 + dc[GV2]**2 + dc[GV3]**2)

    u = np.array([dc[GU1] / g1, dc[GU2] / g1, dc[GU3] / g1])
    v = np.array([dc[GV1] / g2, dc[GV2] / g2, dc[GV3] / g2])

    cos_chi = np.clip(u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                      -1.0, 1.0)
    chi = np.arccos(cos_chi)

    if AMPLITUDE == SMALL:
        kk  = dc[GMM] / (g1 * g2 * np.sin(chi) + TOL)
        mmu = newton_solver(kk)
    else:  # FINITE
        kk  = dc[GMU] / (g1 * g2 * np.sin(chi) + TOL)
        mmu = newton_solver(kk)   # actually mu, not m

    vv = None
    if MODULE == SRT:
        vv = np.sqrt(dc[GMV] / (np.exp(2.0 * (mmu - 1.0)) * g1 * g2
                                * np.sin(chi) + TOL))

    return u, v, mmu, g1, g2, vv


# ─────────────────────────────────────────────────────────────────────────────
def nvelocity(mmu):
    """Normal velocity (scalar) from Mach number / mu."""
    if AMPLITUDE == SMALL:
        return mmu
    else:  # FINITE
        return (2.0 * mmu - 1.0) / (mmu * np.sqrt(GAMMA + (1.0 - GAMMA) * mmu)
                                     + TOL)


# ─────────────────────────────────────────────────────────────────────────────
def factor(x):
    """Wave-speed factor used in eigenvalue computation."""
    G1 = GAMMA - 1.0
    if AMPLITUDE == SMALL:
        return 0.5 * (x - 1.0)
    else:  # FINITE
        return ((x - 1.0) * (2.0 * G1 * x**2 - 3.0 * G1 * x + 2.0 * GAMMA)
                / (x * (GAMMA - G1 * x)
                   * (G1 * x**2 + (5.0 - 3.0 * GAMMA) * x + 2.0 * GAMMA)
                   + TOL))


# ─────────────────────────────────────────────────────────────────────────────
def normal(u, v):
    """
    Compute the unit normal  n = (u × v) / sin(chi).
    Returns a length-3 numpy array.
    """
    cos_chi = np.clip(u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                      -1.0, 1.0)
    chi     = np.arccos(cos_chi)
    sin_chi = np.sin(chi)

    n = np.array([
        (u[JDIR]*v[KDIR] - u[KDIR]*v[JDIR]) / (sin_chi + TOL),
        (u[KDIR]*v[IDIR] - u[IDIR]*v[KDIR]) / (sin_chi + TOL),
        (u[IDIR]*v[JDIR] - u[JDIR]*v[IDIR]) / (sin_chi + TOL),
    ])
    return n


# ─────────────────────────────────────────────────────────────────────────────
def _flux_common(q, direction):
    """
    Shared flux computation for xi1 (direction='xi1') and xi2 (direction='xi2').
    Returns (f, lambda_max).
    """
    u, v, mmu, g1, g2, vv = cons_to_prim(q)
    nvel = nvelocity(mmu)
    n    = normal(u, v)

    f = np.zeros(NVAR)

    if direction == 'xi1':
        f[GU1] = -nvel * n[IDIR]
        f[GU2] = -nvel * n[JDIR]
        f[GU3] = -nvel * n[KDIR]
    else:  # xi2
        f[GV1] = -nvel * n[IDIR]
        f[GV2] = -nvel * n[JDIR]
        f[GV3] = -nvel * n[KDIR]

    # GMM / GMU / GMV fluxes are all zero (advected conservatively)

    cos_chi = np.clip(u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                      -1.0, 1.0)
    chi     = np.arccos(cos_chi)
    sin_chi = np.sin(chi)

    fac = factor(mmu)
    if fac < 0.0:
        fac = 0.0      # guard against sqrt of negative due to near-shock states
    sqrt_fac = np.sqrt(fac)

    if direction == 'xi1':
        lamb = sqrt_fac / (g1 * sin_chi + TOL)
    else:
        lamb = sqrt_fac / (g2 * sin_chi + TOL)

    return f, lamb


def xi1_flux(q):
    """Return (flux_array, max_eigenvalue) for the xi1 direction."""
    return _flux_common(q, 'xi1')


def xi2_flux(q):
    """Return (flux_array, max_eigenvalue) for the xi2 direction."""
    return _flux_common(q, 'xi2')
