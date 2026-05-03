"""
time_step.py — CFL-based time-step calculation.
Mirrors time_step.c.
"""
import numpy as np
from config import (
    NVAR, CFL, MODULE, WNLRT, SRT,
    dxi1, dxi2, TOL,
    IDIR, JDIR, KDIR,
)
from loops import idom, jdom
from definitions import cons_to_prim, factor


def new_deltat(q):
    """
    Compute the maximum stable time step via the CFL condition.
    Mirrors  double new_deltat(Data *q) in time_step.c.
    """
    max_term = -1.0e8

    for j in jdom():
        for i in idom():
            qc = q.V[:, j, i].copy()
            u, v, m, g1, g2, vv = cons_to_prim(qc)

            cos_chi = np.clip(
                u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                -1.0, 1.0)
            chi = np.arccos(cos_chi)
            sin_chi = np.sin(chi)

            fac = factor(m)
            if fac < 0.0:
                fac = 0.0
            sqrt_fac = np.sqrt(fac)

            eig1 = sqrt_fac / (g1 * sin_chi + TOL)
            eig2 = sqrt_fac / (g2 * sin_chi + TOL)

            term     = max(eig1 / dxi1, eig2 / dxi2)
            max_term = max(term, max_term)

    return CFL / max_term
