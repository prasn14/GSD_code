"""
write_output.py — Data file generation and diagnostic output.
Mirrors write_output.c.
"""
import os
import math
import numpy as np

from config import (
    MODULE, AMPLITUDE, NVAR, NDIM, TOL,
    WNLRT, SRT, SMALL, FINITE,
    PROBLEM, FILE_FORMAT,
    XI1MIN, XI2MIN, N1, N2, N1_TOT, N2_TOT, NG,
    dxi1, dxi2,
    GU1, GU2, GU3, GV1, GV2, GV3, GMM, GMU, GMV,
    IDIR, JDIR, KDIR,
    PAR_CONE, PAR, EXP, EXP_INV, SINE, Dip,
    CIRCULAR_CYLINDER, SPHERE,
    DAT, VTK,
)
from loops import idom, jdom
from definitions import cons_to_prim, normal


# ── problem name string ───────────────────────────────────────────────────────
_PROB_NAMES = {
    PAR_CONE: "PAR_CONE",
    PAR:      "PAR",
    EXP:      "EXP",
    EXP_INV:  "EXP_INV",
    SINE:     "SINE",
    Dip:      "Dip",
    CIRCULAR_CYLINDER: "CIRCULAR_CYLINDER",
    SPHERE:   "SPHERE",
}

_EXT = "dat" if FILE_FORMAT == DAT else "vtk"


def _open(name, t, tag):
    prob = _PROB_NAMES.get(PROBLEM, "UNKNOWN")
    fname = f"{prob}_{tag}_{t:.6f}.{_EXT}"
    return open(fname, "w"), fname


# ─────────────────────────────────────────────────────────────────────────────

def make_data_files(q, t):
    """
    Write all output data files for the current solution at time *t*.
    Mirrors  void make_data_files(Data *q, double t) in write_output.c.
    """
    prob = _PROB_NAMES.get(PROBLEM, "UNKNOWN")
    ext  = _EXT

    fnames = {
        "wave": f"{prob}_wavefront_{t:.6f}.{ext}",
        "met":  f"{prob}_metrics_{t:.6f}.{ext}",
        "xi1":  f"{prob}_met_xi1_{t:.6f}.{ext}",
        "xi2":  f"{prob}_met_xi2_{t:.6f}.{ext}",
        "xid":  f"{prob}_met_xid_{t:.6f}.{ext}",
        "t1":   f"{prob}_tgt_xi1_{t:.6f}.{ext}",
        "t2":   f"{prob}_tgt_xi2_{t:.6f}.{ext}",
        "xx":   f"{prob}_sect_x_{t:.6f}.{ext}",
        "yy":   f"{prob}_sect_y_{t:.6f}.{ext}",
        "dd":   f"{prob}_sect_d_{t:.6f}.{ext}",
    }

    handles = {k: open(v, "w") for k, v in fnames.items()}
    wave = handles["wave"];  met  = handles["met"]
    xi1  = handles["xi1"];   xi2  = handles["xi2"];  xid = handles["xid"]
    t1   = handles["t1"];    t2   = handles["t2"]
    xx   = handles["xx"];    yy   = handles["yy"];   dd  = handles["dd"]

    if FILE_FORMAT == VTK:
        vtk_hdr = ("# vtk DataFile Version 3.0\nvtk output\nASCII\n"
                   "DATASET STRUCTURED_GRID\nDIMENSIONS 100 200 1\n"
                   "POINTS 20000 float\n")
        for h in handles.values():
            h.write(vtk_hdr)

    k = 0.0
    j_mid = (N2_TOT - 1) // 2
    i_mid = (N1_TOT - 1) // 2

    for j in jdom():
        xi2j = XI2MIN + (j - NG + 0.5) * dxi2
        for i in idom():
            xi1i = XI1MIN + (i - NG + 0.5) * dxi1
            qc   = q.V[:, j, i].copy()

            u, v, m, g1, g2, vv = cons_to_prim(qc)
            n   = normal(u, v)
            cos_chi = np.clip(u[IDIR]*v[IDIR] + u[JDIR]*v[JDIR] + u[KDIR]*v[KDIR],
                              -1.0, 1.0)
            chi = np.arccos(cos_chi)

            wave.write(f"{q.x[IDIR,j,i]:.6f}\t{q.x[JDIR,j,i]:.6f}\t"
                       f"{q.x[KDIR,j,i]:.6f}\n")

            if MODULE == WNLRT:
                met.write(f"{xi1i:.6f}\t{xi2j:.6f}\t{m:.6f}\t{g1:.6f}\t"
                          f"{g2:.6f}\t{n[IDIR]:.6f}\t{n[JDIR]:.6f}\t"
                          f"{n[KDIR]:.6f}\n")
            else:  # SRT
                met.write(f"{xi1i:.6f}\t{xi2j:.6f}\t{m:.6f}\t{g1:.6f}\t"
                          f"{g2:.6f}\t{vv:.6f}\n")

            if j == j_mid:
                if MODULE == WNLRT:
                    xi1.write(f"{xi1i:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\t"
                              f"{n[IDIR]:.6f}\t{n[JDIR]:.6f}\t{n[KDIR]:.6f}\n")
                    xx.write(f"{q.x[IDIR,j,i]:.6f}\t{q.x[KDIR,j,i]:.6f}\t"
                             f"{k:.6f}\n")
                else:
                    xi1.write(f"{xi1i:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\t"
                              f"{vv:.6f}\t{chi:.6f}\n")
                    xx.write(f"{q.x[IDIR,j,i]:.6f}\t{q.x[KDIR,j,i]:.6f}\t"
                             f"{m:.6f}\t{g1:.6f}\t{g2:.6f}\t{vv:.6f}\n")
                t1.write(f"{xi1i:.6f}\t{u[0]:.6f}\t{u[1]:.6f}\t{u[2]:.6f}\t"
                         f"{v[0]:.6f}\t{v[1]:.6f}\t{v[2]:.6f}\n")

            if i == i_mid:
                if MODULE == WNLRT:
                    xi2.write(f"{xi2j:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\t"
                              f"{n[IDIR]:.6f}\t{n[JDIR]:.6f}\t{n[KDIR]:.6f}\n")
                    yy.write(f"{q.x[JDIR,j,i]:.6f}\t{q.x[KDIR,j,i]:.6f}\t"
                             f"{k:.6f}\n")
                else:
                    xi2.write(f"{xi2j:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\t"
                              f"{vv:.6f}\n")
                    yy.write(f"{q.x[JDIR,j,i]:.6f}\t{q.x[KDIR,j,i]:.6f}\t"
                             f"{m:.6f}\t{g1:.6f}\t{g2:.6f}\t{vv:.6f}\n")
                t2.write(f"{xi2j:.6f}\t{u[0]:.6f}\t{u[1]:.6f}\t{u[2]:.6f}\t"
                         f"{v[0]:.6f}\t{v[1]:.6f}\t{v[2]:.6f}\n")

            if j == i:
                xi = math.sqrt(2.0) * xi1i
                if MODULE == WNLRT:
                    xid.write(f"{xi:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\n")
                    dd.write(f"{math.sqrt(2.0)*q.x[IDIR,j,i]:.6f}\t"
                             f"{q.x[JDIR,j,i]:.6f}\n")
                else:
                    xid.write(f"{xi:.6f}\t{m:.6f}\t{g1:.6f}\t{g2:.6f}\n")
                    dd.write(f"{math.sqrt(2.0)*q.x[IDIR,j,i]:.6f}\t"
                             f"{q.x[KDIR,j,i]:.6f}\t{m:.6f}\t"
                             f"{g1:.6f}\t{g2:.6f}\t{vv:.6f}\n")

    for h in handles.values():
        h.close()


# ─────────────────────────────────────────────────────────────────────────────

_param_file = None   # global file handle (mirrors C global *param)


def open_param_file():
    global _param_file
    _param_file = open("parameters.dat", "w")


def close_param_file():
    if _param_file:
        _param_file.close()


def write_parameters(q, time):
    """
    Write time-series diagnostic parameters (min/max radius and Mach number).
    Mirrors  void write_parameters(Data *q, double time) in write_output.c.
    """
    i0 = NG + N1 // 2

    r_max = mu_max = -1.0e8
    r_min = mu_min =  1.0e8

    if PROBLEM in (CIRCULAR_CYLINDER, SPHERE):
        for j in jdom():
            xx = q.x[IDIR, j, i0]
            yy = q.x[JDIR, j, i0]
            zz = q.x[KDIR, j, i0]
            rr = _distance(xx, yy, zz)
            r_max = max(rr, r_max);  r_min = min(rr, r_min)
            qc = q.V[:, j, i0].copy()
            _, _, m, g1, g2, vv = cons_to_prim(qc)
            mu = m
            mu_max = max(mu, mu_max);  mu_min = min(mu, mu_min)

    elif PROBLEM == SINE:
        for j in jdom():
            for i in idom():
                zz = q.x[KDIR, j, i]
                r_max = max(zz, r_max);  r_min = min(zz, r_min)
                qc = q.V[:, j, i0].copy()
                _, _, m, g1, g2, vv = cons_to_prim(qc)
                mu = m
                mu_max = max(mu, mu_max);  mu_min = min(mu, mu_min)

    if _param_file:
        _param_file.write(f"{time:.6f}\t{r_min:.6f}\t{r_max:.6f}\t"
                          f"{mu_min:.6f}\t{mu_max:.6f}\n")
        _param_file.flush()


def section(q):
    """Write a cross-section slice for cylinder/sphere problems."""
    i0 = NG + N1 // 2
    with open("section.dat", "w") as sptr:
        for j in jdom():
            sptr.write(f"{q.x[IDIR,j,i0]:.6f}\t{q.x[JDIR,j,i0]:.6f}\n")


def divergence(q):
    """
    Compute and write the numerical divergence of the CT potentials.
    Mirrors  void divergence(Data *q) in write_output.c.
    """
    with open("divergence.dat", "w") as divB:
        for j in jdom():
            xi2j = XI2MIN + (j - NG + 0.5) * dxi2
            for i in idom():
                xi1i = XI1MIN + (i - NG + 0.5) * dxi1
                divBk = np.zeros(NDIM)
                for nd in range(NDIM):
                    A = q.A[nd]
                    divBk[nd] = (((A[j, i]   - A[j - 1, i])
                                  - (A[j, i - 1] - A[j - 1, i - 1]))
                                 - ((A[j, i]   - A[j, i - 1])
                                    - (A[j - 1, i] - A[j - 1, i - 1]))) \
                                / (dxi1 * dxi2)
                divB.write(f"{xi1i:.6f}\t{xi2j:.6f}\t"
                           f"{divBk[0]:.29f}\t{divBk[1]:.29f}\t{divBk[2]:.29f}\n")


def _distance(x, y, z):
    if PROBLEM == CIRCULAR_CYLINDER:
        return math.sqrt(x*x + y*y)
    elif PROBLEM == SPHERE:
        return math.sqrt(x*x + y*y + z*z)
    return 0.0
