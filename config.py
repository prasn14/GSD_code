"""
config.py — Configuration constants (mirrors config.h)
Edit these values directly, or run setup.py to generate them interactively.
"""

MODULE    = 1          # 1 = WNLRT, 2 = SRT
NVAR      = 7          # 7 for WNLRT, 8 for SRT
NDIM      = 3

AMPLITUDE = 2          # 1 = SMALL, 2 = FINITE
GAMMA     = 1.4

PROBLEM   = 7          # 7 = CIRCULAR_CYLINDER, 8 = SPHERE, etc.

XI1MIN = -1.570796
XI1MAX =  1.570796
XI2MIN =  0.000000
XI2MAX =  6.283185

N1 = 200
N2 = 100
NG = 3
N1_TOT = N1 + 2 * NG   # 206
N2_TOT = N2 + 2 * NG   # 106

dxi1 = (XI1MAX - XI1MIN) / N1
dxi2 = (XI2MAX - XI2MIN) / N2

BC       = 3   # 1=EXTRAPOLATION, 2=PERIODIC, 3=CYLINDER_SPHERE_BOUNDARY
ORDER    = 2   # 1 or 2
RECOVERY = 3   # 0=FLAT,1=NORMAL,2=MINMOD,3=CWENO,4=FOURTH
theta    = 0.0

CONST_TRANSP = 1   # 1=YES, 0=NO

T   = 0.6
CFL = 0.45

FILE_FORMAT = 1   # 1=DAT, 2=VTK

TOL = 1.0e-12
PI  = 3.141592653589793

# ── symbolic constants ───────────────────────────────────────────────────────
WNLRT = 1;  SRT = 2
SMALL = 1;  FINITE = 2

IDIR = 0;  JDIR = 1;  KDIR = 2

PAR_CONE = 1;  PAR = 2;  EXP = 3;  EXP_INV = 4
SINE = 5;      Dip = 6;  CIRCULAR_CYLINDER = 7;  SPHERE = 8

EXTRAPOLATION = 1;  PERIODIC = 2;  CYLINDER_SPHERE_BOUNDARY = 3

FLAT = 0;  NORMAL = 1;  MINMOD = 2;  CWENO = 3;  FOURTH = 4

DAT = 1;  VTK = 2

# ── variable index enumerations (mirrors mod_defs.h) ────────────────────────
GU1 = 0;  GU2 = 1;  GU3 = 2
GV1 = 3;  GV2 = 4;  GV3 = 5

if AMPLITUDE == SMALL:
    GMM = 6
    GMU = None
elif AMPLITUDE == FINITE:
    GMU = 6
    GMM = None

if MODULE == SRT:
    GMV = 7 if AMPLITUDE == FINITE else 7
else:
    GMV = None
