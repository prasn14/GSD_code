"""
arrays.py — Data structure and array allocation utilities.
Replaces arrays.c and the Data struct from kcl.h.
"""
import numpy as np
from config import NVAR, NDIM, N1_TOT, N2_TOT


class Data:
    """
    Mirrors the C  `Data` struct:
        double ***V;   cell-centred conservative variables  [NVAR][N2_TOT][N1_TOT]
        double ***A;   vertex-centred potentials             [NDIM][N2_TOT][N1_TOT]
        double ***x;   cell-centred coordinates              [NDIM][N2_TOT][N1_TOT]
    """
    def __init__(self):
        self.V = np.zeros((NVAR,  N2_TOT, N1_TOT))
        self.A = np.zeros((NDIM,  N2_TOT, N1_TOT))
        self.x = np.zeros((NDIM,  N2_TOT, N1_TOT))

    def copy_from(self, other: "Data"):
        """Deep-copy all arrays from *other* into self (used by RK staging)."""
        self.V[:] = other.V
        self.A[:] = other.A
        self.x[:] = other.x
