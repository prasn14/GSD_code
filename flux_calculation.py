"""
flux_calculation.py — Flux evaluation and solution update routines.
Mirrors flux_calculation.c.
"""
import numpy as np
from config import (
    MODULE, AMPLITUDE, GAMMA, NVAR, NDIM, TOL,
    WNLRT, SRT, SMALL, FINITE,
    CONST_TRANSP,
    N1, N2, NG, dxi1, dxi2,
    GU1, GU2, GU3, GV1, GV2, GV3, GMM, GMU, GMV,
    IDIR, JDIR, KDIR,
)
from loops import idom, jdom
from definitions import xi1_flux, xi2_flux, cons_to_prim, normal


# ─────────────────────────────────────────────────────────────────────────────

def flux_function(q, qxi1, qxi2, fxi1, fxi2, dt):
    """
    Compute LxF (Kurganov-Tadmor) numerical fluxes and accumulate them
    in fxi1 / fxi2.  Also updates constrained-transport potentials q.A.

    Mirrors  void flux_function(Data *q, ...) in flux_calculation.c.
    """
    for j in range(NG - 1, N2 + NG + 1):
        for i in range(NG - 1, N1 + NG + 1):

            # ── right-side (xi1) flux ──────────────────────────────────────
            qlft = q.V[:, j, i]     + 0.5 * qxi1[:, j, i]     * dxi1
            qrgt = q.V[:, j, i + 1] - 0.5 * qxi1[:, j, i + 1] * dxi1

            flft, alft = xi1_flux(qlft)
            frgt, argt = xi1_flux(qrgt)
            a = max(alft, argt)

            ff = 0.5 * (frgt + flft - a * (qrgt - qlft))
            fxi1[:, j, i] += ff

            if i < N1 + NG:
                fxi1[:, j, i + 1] -= ff

            # CT potential update (xi1 sweep)
            if CONST_TRANSP:
                q.A[IDIR, j, i] -= 0.25 * dt * ff[GU1]
                q.A[JDIR, j, i] -= 0.25 * dt * ff[GU2]
                q.A[KDIR, j, i] -= 0.25 * dt * ff[GU3]
                if j > NG - 1:
                    q.A[IDIR, j - 1, i] -= 0.25 * dt * ff[GU1]
                    q.A[JDIR, j - 1, i] -= 0.25 * dt * ff[GU2]
                    q.A[KDIR, j - 1, i] -= 0.25 * dt * ff[GU3]

            # ── left-side (xi1) flux (only for i == NG-1) ─────────────────
            if i == NG - 1:
                qlft2 = q.V[:, j, i - 1] + 0.5 * qxi1[:, j, i - 1] * dxi1
                qrgt2 = q.V[:, j, i]     - 0.5 * qxi1[:, j, i]     * dxi1
                fl2, al2 = xi1_flux(qlft2)
                fr2, ar2 = xi1_flux(qrgt2)
                a2 = max(al2, ar2)
                fxi1[:, j, i] -= 0.5 * (fr2 + fl2 - a2 * (qrgt2 - qlft2))

            # ── top-side (xi2) flux ────────────────────────────────────────
            qbot = q.V[:, j, i]     + 0.5 * qxi2[:, j, i]     * dxi2
            qtop = q.V[:, j + 1, i] - 0.5 * qxi2[:, j + 1, i] * dxi2

            fbot, abot = xi2_flux(qbot)
            ftop, atop = xi2_flux(qtop)
            a = max(abot, atop)

            ff = 0.5 * (ftop + fbot - a * (qtop - qbot))
            fxi2[:, j, i] += ff

            if j < N2 + NG:
                fxi2[:, j + 1, i] -= ff

            # CT potential update (xi2 sweep)
            if CONST_TRANSP:
                q.A[IDIR, j, i] -= 0.25 * dt * ff[GV1]
                q.A[JDIR, j, i] -= 0.25 * dt * ff[GV2]
                q.A[KDIR, j, i] -= 0.25 * dt * ff[GV3]
                if i > NG - 1:
                    q.A[IDIR, j, i - 1] -= 0.25 * dt * ff[GV1]
                    q.A[JDIR, j, i - 1] -= 0.25 * dt * ff[GV2]
                    q.A[KDIR, j, i - 1] -= 0.25 * dt * ff[GV3]

            # ── bottom-side (xi2) flux (only for j == NG-1) ───────────────
            if j == NG - 1:
                qbot2 = q.V[:, j - 1, i] + 0.5 * qxi2[:, j - 1, i] * dxi2
                qtop2 = q.V[:, j, i]     - 0.5 * qxi2[:, j, i]     * dxi2
                fb2, ab2 = xi2_flux(qbot2)
                ft2, at2 = xi2_flux(qtop2)
                a2 = max(ab2, at2)
                fxi2[:, j, i] -= 0.5 * (ft2 + fb2 - a2 * (qtop2 - qbot2))


# ─────────────────────────────────────────────────────────────────────────────

def FV_update(q, f1, f2, qs, dt):
    """
    Update solution at new time step.
    Mirrors  void FV_update(...) in flux_calculation.c.
    """
    for j in jdom():
        for i in idom():
            qc = q.V[:, j, i].copy()
            u, v, m, g1, g2, vv = cons_to_prim(qc)
            n = normal(u, v)

            # update coordinates
            q.x[IDIR, j, i] += dt * m * n[IDIR]
            q.x[JDIR, j, i] += dt * m * n[JDIR]
            q.x[KDIR, j, i] += dt * m * n[KDIR]

            # update conservative variables
            if MODULE == WNLRT:
                q.V[:, j, i] += dt * (-f1[:, j, i] / dxi1
                                       - f2[:, j, i] / dxi2)
            else:  # SRT
                q.V[:, j, i] += dt * (-f1[:, j, i] / dxi1
                                       - f2[:, j, i] / dxi2
                                       + qs[:, j, i])


def rk_update(q0, q, a, b):
    """
    Runge-Kutta linear combination:  q ← a * q0 + b * q.
    Mirrors  void rk_update(...) in flux_calculation.c.
    """
    for j in jdom():
        for i in idom():
            for nd in range(NDIM):
                q.x[nd, j, i] = a * q0.x[nd, j, i] + b * q.x[nd, j, i]
            q.V[:, j, i] = a * q0.V[:, j, i] + b * q.V[:, j, i]

    if CONST_TRANSP:
        for j in range(NG - 1, N2 + NG + 1):
            for i in range(NG - 1, N1 + NG + 1):
                for nd in range(NDIM):
                    q.A[nd, j, i] = a * q0.A[nd, j, i] + b * q.A[nd, j, i]


# ─────────────────────────────────────────────────────────────────────────────

_source_initialized = False

def source_term(q, qs):
    """
    Source terms for the SRT module.
    Mirrors  void source_term(...) in flux_calculation.c.
    """
    global _source_initialized
    if not _source_initialized:
        qs[:] = 0.0
        _source_initialized = True

    from config import GU1, GV1, GMM, GMV, IDIR, JDIR, KDIR
    import numpy as np

    for j in jdom():
        for i in idom():
            qc = q.V[:, j, i].copy()
            u, v, m, g1, g2, vv = cons_to_prim(qc)
            cos_chi = np.clip(
                u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                -1.0, 1.0)
            chi = np.arccos(cos_chi)
            qs[GMM, j, i] = (-2.0 * m * (m - 1.0)**2
                              * np.exp(2.0 * (m - 1.0))
                              * g1 * g2 * vv * np.sin(chi))
            qs[GMV, j, i] = (-(m + 1.0) * np.exp(2.0 * (m - 1.0))
                              * g1 * g2 * vv**3 * np.sin(chi))


def ct_correction(q):
    """
    Constrained-transport correction of cell-centred fields from potentials.
    Mirrors  void ct_correction(...) in flux_calculation.c.
    """
    for j in jdom():
        for i in idom():
            q.V[GU1, j, i] = 0.5 * (q.A[IDIR, j, i]   - q.A[IDIR, j, i - 1]
                                   + q.A[IDIR, j - 1, i] - q.A[IDIR, j - 1, i - 1]) / dxi1
            q.V[GU2, j, i] = 0.5 * (q.A[JDIR, j, i]   - q.A[JDIR, j, i - 1]
                                   + q.A[JDIR, j - 1, i] - q.A[JDIR, j - 1, i - 1]) / dxi1
            q.V[GU3, j, i] = 0.5 * (q.A[KDIR, j, i]   - q.A[KDIR, j, i - 1]
                                   + q.A[KDIR, j - 1, i] - q.A[KDIR, j - 1, i - 1]) / dxi1
            q.V[GV1, j, i] = 0.5 * (q.A[IDIR, j, i]   - q.A[IDIR, j - 1, i]
                                   + q.A[IDIR, j, i - 1] - q.A[IDIR, j - 1, i - 1]) / dxi2
            q.V[GV2, j, i] = 0.5 * (q.A[JDIR, j, i]   - q.A[JDIR, j - 1, i]
                                   + q.A[JDIR, j, i - 1] - q.A[JDIR, j - 1, i - 1]) / dxi2
            q.V[GV3, j, i] = 0.5 * (q.A[KDIR, j, i]   - q.A[KDIR, j - 1, i]
                                   + q.A[KDIR, j, i - 1] - q.A[KDIR, j - 1, i - 1]) / dxi2
