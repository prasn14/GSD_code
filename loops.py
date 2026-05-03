"""
loops.py — Index-range helpers that mirror the C macros in kcl.h.

All ranges are expressed as Python range objects so they can be used
directly in for-loops or passed to numpy slice notation.
"""
from config import N1, N2, N1_TOT, N2_TOT, NG


# ── domain loops (interior cells only) ──────────────────────────────────────
def idom():  return range(NG, N1 + NG)
def jdom():  return range(NG, N2 + NG)

# ── total-grid loops (including ghost cells) ─────────────────────────────────
def itot():  return range(0, N1_TOT)
def jtot():  return range(0, N2_TOT)

# ── ghost-cell / boundary loops ───────────────────────────────────────────────
def ilft():  return range(NG - 1, -1, -1)          # left ghosts (NG-1 … 0)
def irgt():  return range(N1 + NG, N1_TOT)          # right ghosts
def jbot():  return range(NG - 1, -1, -1)           # bottom ghosts
def jtop():  return range(N2 + NG, N2_TOT)          # top ghosts

# ── slice equivalents (useful for numpy vectorised ops) ───────────────────────
IDOM_SL = slice(NG, N1 + NG)
JDOM_SL = slice(NG, N2 + NG)
ITOT_SL = slice(None)
JTOT_SL = slice(None)
ILFT_SL = slice(0, NG)
IRGT_SL = slice(N1 + NG, N1_TOT)
JBOT_SL = slice(0, NG)
JTOP_SL = slice(N2 + NG, N2_TOT)
