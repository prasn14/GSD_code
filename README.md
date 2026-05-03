# KCL Solver — Python Port

A faithful Python translation of the 3-D **Kinematical Conservation Laws (KCL)**
solver originally written in C by Arun K. R. (IISc / IISER Thiruvananthapuram).

## What it solves

The code numerically integrates the KCL system governing the propagation of a
nonlinear wavefront in 3-D space.  Two physical modules are supported:

| `MODULE` | Description |
|----------|-------------|
| `1` — WNLRT | Weakly Nonlinear Ray Theory |
| `2` — SRT   | Shock Ray Theory |

## File structure

| File | Mirrors C file | Purpose |
|------|---------------|---------|
| `config.py` | `config.h` | All compile-time constants |
| `arrays.py` | `arrays.c` | `Data` class (V, A, x arrays) |
| `loops.py` | macros in `kcl.h` | Index-range helpers |
| `definitions.py` | `definitions.c` | Physics kernels: fluxes, factor, normal |
| `kcl_help.py` | `kcl_help.c` | Boundary conditions, limiters, iterative solvers |
| `initial_conditions.py` | `initial_conditions.c` | Initial condition setup |
| `flux_calculation.py` | `flux_calculation.c` | LxF flux, FV update, RK, CT correction |
| `time_step.py` | `time_step.c` | CFL time-step computation |
| `write_output.py` | `write_output.c` | Data file output |
| `kcl.py` | `kcl.c` | **Main entry point** |
| `setup_interactive.py` | `setup.py` | Interactive configuration wizard |

## Quick start

### 1. Requirements

```bash
pip install numpy
```

Python ≥ 3.9 and NumPy are the only dependencies.

### 2. Configure

Either edit `config.py` directly, or run the interactive wizard:

```bash
python setup_interactive.py
```

The wizard asks the same questions as the original `setup.py` and
regenerates `config.py`.

The current `config.py` defaults match the original `config.h`:

- **Problem**: Circular cylinder (PROBLEM = 7)
- **Module**: WNLRT
- **Amplitude**: FINITE
- **Grid**: 200 × 100 interior cells, 3 ghost cells
- **Boundary**: Cylinder/Sphere BC
- **Scheme**: 2nd order, CWENO recovery
- **Final time**: T = 0.6, CFL = 0.45

### 3. Run

```bash
python kcl.py
```

Output `.dat` files are written to `folder/` at the end of the run.

### 4. Performance note

The Python port is a direct translation and runs the main loops in pure Python
(no NumPy vectorisation of the per-cell physics, which is inherently sequential
due to data dependencies).  For production use on large grids consider:

- **Numba**: decorate the hot loops with `@numba.njit` for near-C speed.
- **Cython / C extension**: wrap the original C files and call them from Python.
- **Reduce grid size** for testing (N1=50, N2=25 runs much faster).

## Problem IDs

| ID | Name |
|----|------|
| 1 | Parabolic cone |
| 2 | Paraboloid |
| 3 | Exponential |
| 4 | Inverted exponential |
| 5 | Sine surface |
| 6 | Dip |
| 7 | Circular cylinder |
| 8 | Sphere |

## Boundary condition IDs

| ID | Name |
|----|------|
| 1 | Extrapolation |
| 2 | Periodic |
| 3 | Cylinder / Sphere boundary |

## Recovery types

| ID | Name |
|----|------|
| 0 | Flat (1st-order fallback) |
| 1 | Central differences |
| 2 | Generalised minmod |
| 3 | CWENO |
| 4 | Fourth-order (Colella) |

## References

- Arun K. R. & Prasad P., *Kinematical conservation laws in a 3-D dynamic geometry*
- Original C code: Arun K. R., IISc Bangalore / IISER Thiruvananthapuram (2009–2013)
