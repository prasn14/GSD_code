#!/usr/bin/env python3
"""
kcl.py — Main solver entry point.
Mirrors kcl.c: 3-D KCL system solved with a second-order
Kurganov–Tadmor scheme + optional constrained transport.

Usage
-----
    python kcl.py

Configuration is read from config.py.  Run setup_interactive.py first
to generate config.py interactively, or edit config.py directly.
"""

import os
import shutil
import numpy as np

from config import (
    MODULE, NVAR, NDIM, ORDER, CONST_TRANSP, T,
    WNLRT, SRT,
    PROBLEM, CIRCULAR_CYLINDER, SPHERE, SINE,
    FILE_FORMAT, DAT, VTK,
    N1_TOT, N2_TOT,
)
from arrays import Data
from loops import jdom, idom, jtot, itot
from initial_conditions import INIT, flux_initial
from kcl_help import boundary_calculation, linear_recovery
from flux_calculation import (
    flux_function, FV_update, rk_update,
    source_term, ct_correction,
)
from time_step import new_deltat
from write_output import (
    make_data_files, write_parameters, section,
    divergence, open_param_file, close_param_file,
)


def main():
    # ── allocate data structures ──────────────────────────────────────────────
    Q  = Data()
    Q0 = Data()

    Qxi1 = np.zeros((NVAR, N2_TOT, N1_TOT))
    Qxi2 = np.zeros((NVAR, N2_TOT, N1_TOT))
    Fxi1 = np.zeros((NVAR, N2_TOT, N1_TOT))
    Fxi2 = np.zeros((NVAR, N2_TOT, N1_TOT))
    Qs   = np.zeros((NVAR, N2_TOT, N1_TOT)) if MODULE == SRT else None

    # ── remove old output folder if present ──────────────────────────────────
    if os.path.isdir("folder"):
        shutil.rmtree("folder")

    # ── set initial conditions ────────────────────────────────────────────────
    INIT(Q)
    print("\nInitial conditions set.\n")

    # ── Runge-Kutta coefficients ──────────────────────────────────────────────
    if ORDER == 1:
        stages = 1
        alpha  = [0.0]
        beta   = [1.0]
    else:
        stages = 2
        alpha  = [0.0, 0.5]
        beta   = [1.0, 0.5]

    # ── time loop ─────────────────────────────────────────────────────────────
    time  = 0.0
    count = 0
    open_param_file()

    while time < T:

        # copy Q → Q0 (for RK staging)
        Q0.copy_from(Q)

        # CFL time step
        DELTAT = new_deltat(Q)
        if time + DELTAT > T:
            DELTAT = T - time

        print(f"  deltat = {DELTAT:.6e}")

        for stage in range(stages):

            # boundary conditions
            boundary_calculation(Q)

            # slope recovery
            linear_recovery(Q, Qxi1, Qxi2)

            # zero flux arrays and compute fluxes
            flux_initial(Fxi1, Fxi2)
            flux_function(Q, Qxi1, Qxi2, Fxi1, Fxi2, DELTAT)

            # source terms (SRT module only)
            if MODULE == SRT:
                source_term(Q, Qs)

            # finite-volume update
            FV_update(Q, Fxi1, Fxi2, Qs, DELTAT)

            # RK combination  Q ← alpha*Q0 + beta*Q
            rk_update(Q0, Q, alpha[stage], beta[stage])

            # constrained-transport correction
            if CONST_TRANSP:
                ct_correction(Q)

        time  += DELTAT
        count += 1

        if PROBLEM in (CIRCULAR_CYLINDER, SPHERE, SINE):
            write_parameters(Q, time)

        print(f"time = {time:.6f}   (step {count})")

    # ── post-processing ───────────────────────────────────────────────────────
    if PROBLEM in (CIRCULAR_CYLINDER, SPHERE):
        section(Q)

    divergence(Q)
    make_data_files(Q, time)

    # move output files into folder/
    ext = "*.dat" if FILE_FORMAT == DAT else "*.vtk"
    os.makedirs("folder", exist_ok=True)

    import glob
    for fpath in glob.glob(ext):
        shutil.move(fpath, os.path.join("folder", fpath))

    close_param_file()
    print("\nDone.  Output written to folder/\n")


if __name__ == "__main__":
    main()
