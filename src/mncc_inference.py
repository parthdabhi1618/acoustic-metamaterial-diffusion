"""
mncc_inference.py
=================
Track B: conditional DDPM for the *paper-faithful* MNCC acoustic metamaterial.

This module is the reusable half of ``MNCC_DDPM_pipeline.ipynb``.  It consumes the
reproduced dataset ``data/mncc_dataset.npz`` (60,005 designs, 10-D geometry,
131-point spectra, 200-1500 Hz) and provides:

* the thermoviscous transmission-line labeller of Zeng et al. (2026), including
  the seven-equivalent-channel MNCC model (Table S2) and the calibrated
  ``ktube`` / ``scale`` constants;
* the feasible design space, ``feasible()`` and an MNCC-aware ``repair()``;
* the conditional DDPM (epsilon-prediction MLP, cosine schedule, classifier-free
  guidance) with the Track A recipe adapted to ``D = 10`` and a 51-point
  conditioning band (400-900 Hz);
* generate-and-filter sampling, spectral metrics, design metrics and plotting;
* checkpoint save/load with architecture, conditioning-band and physics checks.

Typical use
-----------
>>> import mncc_inference as mncc
>>> ds = mncc.load_dataset("data/mncc_dataset.npz")
>>> S = mncc.split_arrays(ds)
>>> meta = mncc.load("mncc_artifacts")           # after training
>>> target = mncc.reference_spectrum(index=0)
>>> res = mncc.generate_designs(target, n=4, scale=1.0, n_candidates=64)
>>> mncc.design_card(res.x[0], target=target)

All lengths are millimetres in the data/API; the physics converts to metres
internally.  ``alpha`` is absorptance in [0, 1], not dB and not percent.

Track B only.  Do not pass a 13-D Track A design here, and do not pass a 10-D
Track B design to ``deper/src/mnc_inference.py``.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from scipy.special import jv
from scipy.stats import qmc

dev = "cuda" if torch.cuda.is_available() else "cpu"

# %% [section:constants]
# ---- Air at 20 degC (paper S2.1) ----
RHO0, C0 = 1.204, 343.0                  # density [kg/m^3], speed of sound [m/s]
MU, KAPPA, CP = 1.81e-5, 0.0258, 1005.0  # viscosity, conductivity, Cp
GAM, P0 = 1.4, 101325.0                  # heat-capacity ratio, static pressure [Pa]
CV = CP / GAM
NU = MU / RHO0                           # momentum diffusivity [m^2/s]
NUH = KAPPA / (RHO0 * CV)                # thermal diffusivity [m^2/s]

# ---- Cell geometry (Fig. 1, Tables S4-S7); all lengths in mm ----
MM = 1e-3
H = 49.0                                 # internal cavity height
WCELL = 41.0                             # cell width
T = 3.5                                  # cell thickness = duct depth
T0 = 0.5                                 # wall / panel thickness
T1 = 0.5                                 # front panel thickness
NCH = 5                                  # geometric channels in an MNCC
WSUM = WCELL - (NCH + 1) * T0            # = 38 mm shared by w1..w5
MT = 30                                  # odd modes per direction in the series

# ---- End correction and calibration (paper Table S3; Track B fit) ----
EPS, DEL = 3.0, 0.3                      # MNCC-1 end-correction values
KTUBE = 0.45878906249999996              # effective tube length / l0
SCALE = 0.9828125000000001               # effective channel-length multiplier

# ---- Frequency grids ----
FGRID = np.arange(100.0, 2501.0, 2.0)    # tabulation grid [Hz]
FREQ = np.arange(200.0, 1501.0, 10.0)    # dataset / evaluation grid [Hz]
NF = len(FREQ)                           # 131
FI = np.round((FREQ - FGRID[0]) / (FGRID[1] - FGRID[0])).astype(int)
OMG = 2 * np.pi * FGRID

# ---- Design vector: X = [w1 w2 w3 w4 l1 l2 l3 l4 d2 l0] (mm); w5 is derived ----
D = 10
DESIGN_NAMES = ("w1", "w2", "w3", "w4", "l1", "l2", "l3", "l4", "d2", "l0")
RANGES = (("w1", 2.5, 5.0), ("w2", 17.5, 26.5), ("w3", 1.0, 2.0), ("w4", 1.0, 2.0),
          ("l1", 15.0, 45.0), ("l2", 0.5, 3.0), ("l3", 15.0, 45.0), ("l4", 0.5, 15.0),
          ("d2", 1.0, 3.0), ("l0", 1.5, 15.0))
LO = np.array([r[1] for r in RANGES])
HI = np.array([r[2] for r in RANGES])

# ---- Conditioning band: the 400-900 Hz region where the labeller is trustworthy ----
COND_LO, COND_HI = 400.0, 900.0
COND_IDX = np.where((FREQ >= COND_LO) & (FREQ <= COND_HI))[0]
C = len(COND_IDX)                        # 51 conditioning points


# %% [section:physics]
def psi_rect(a, b, om, nu_):
    """Viscous / thermal loss function of a rectangular duct (paper S8, S10).

    a, b : cross-section [m]; om : angular frequency [rad/s]; nu_ : mu/rho0 or
    kappa/(rho0 Cv).  Double series over odd modes, normalised so psi -> 1 for a
    wide duct and -> 0 for a very narrow one.
    """
    om = np.atleast_1d(np.asarray(om, float))
    m = np.arange(1, 2 * MT, 2)
    al = (m * np.pi / a)[:, None, None] ** 2
    be = (m * np.pi / b)[None, :, None] ** 2
    wgt = (64 / np.pi ** 4) / (m[:, None, None] ** 2 * m[None, :, None] ** 2)
    den = nu_ * (al + be) + 1j * om[None, None, :]
    return ((1j * om)[None, None, :] * wgt / den).sum((0, 1))


def psi_circ(r, om, nu_):
    """Viscous / thermal loss function of a circular tube (paper S4, S5), Stinson form."""
    om = np.atleast_1d(np.asarray(om, float))
    x = np.sqrt(-1j * om / nu_) * r
    return 1 - 2 * jv(1, x) / (x * jv(0, x))


def props(psv, psh, om, S):
    """Complex wavenumber k and characteristic impedance Zc = sqrt(rho/C)/S (S2, S3)."""
    rho = RHO0 / psv
    Cc = (GAM - (GAM - 1) * psh) / (GAM * P0)
    return om * np.sqrt(rho * Cc), np.sqrt(rho / Cc) / S


def chain(widths, lengths, om, scale=1.0):
    """Cascade of rectangular channels terminated by a rigid wall (S14-S17)."""
    Z = None
    for w, L in zip(widths[::-1], lengths[::-1]):
        k, Zc = props(psi_rect(w * MM, T * MM, om, NU),
                      psi_rect(w * MM, T * MM, om, NUH), om, w * MM * T * MM)
        if Z is None:
            Z = -1j * Zc / np.tan(k * L * scale * MM)
        else:
            t = np.tan(k * L * scale * MM)
            Z = Zc * (Z + 1j * Zc * t) / (Zc + 1j * Z * t)
    return Z


def alpha_one(widths, lengths, d2, l0, eps=EPS, delta=DEL, f=FREQ,
              ktube=KTUBE, scale=SCALE):
    """Absorption coefficient of one design on the frequency grid f [Hz] (S12, S13, S21)."""
    om = 2 * np.pi * np.asarray(f, float)
    Zch = chain(widths, lengths, om, scale)
    r = d2 / 2 * MM
    St = np.pi * r ** 2
    k, Zc = props(psi_circ(r, om, NU), psi_circ(r, om, NUH), om, St)
    t = np.tan(k * l0 * ktube * MM)
    Zt = Zc * (Zch + 1j * Zc * t) / (Zc + 1j * Zch * t)
    Ze = (eps * np.sqrt(2 * om * RHO0 * MU) + 1j * om * RHO0 * delta * d2 * MM) / St
    Zs = (Zt + Ze) * (WCELL * MM * T * MM) / (RHO0 * C0)
    return 1 - np.abs((Zs - 1) / (Zs + 1)) ** 2


def ucc(N, wu, l0=15.0):
    """Uniform coiled-up channel: effective lengths from S18."""
    lp = l0 - T1
    L1 = np.sqrt((wu + T0) ** 2 + (H - lp - wu / 2) ** 2)
    L2 = np.sqrt((wu + T0) ** 2 + (H - wu / 2) ** 2)
    return [wu] * N, [L1] + [L2] * (N - 1)


def nucc(wn, l0):
    """Non-uniform coiled-up channel: effective lengths from S19, S20."""
    lp = l0 - T1
    L = [np.sqrt((wn[0] + T0) ** 2 + (H - lp - wn[0] / 2) ** 2)]
    for i in range(1, len(wn)):
        L.append(np.sqrt((wn[i] + T0) ** 2 + (H - wn[i] / 2) ** 2))
    return list(wn), L


def mncc_channels(w1, l1, w2, l2, w3, l3, w4, l4, l0):
    """MNCC -> seven equivalent channels, verbatim from Table S2.

    Returns (equivalent widths, equivalent lengths, w5).
    """
    w5 = WSUM - (w1 + w2 + w3 + w4)
    lp = l0 - T1
    we = np.array([w1,
                   np.sqrt((w1 + T0 + w2) ** 2 + (l1 / 2) ** 2),
                   np.sqrt((w2 + T0) ** 2 + ((H - l1) / 3) ** 2),
                   w3,
                   w3 + T0 + w4,
                   w4,
                   w5])
    L = np.array([H - lp - l1,
                  np.sqrt((w1 / 2 + T0) ** 2 + (l1 / 2) ** 2),
                  np.sqrt((w2 + T0) ** 2 + (H - l1 / 2 - l2 / 2) ** 2),
                  H - l2 / 2 - l3 + T0 + w3 / 2,
                  (w3 + w4) / 2 + T0,
                  H - l3 - l4 / 2 + w4 / 2,
                  1.1 * H])
    return we, L, w5


def peaks(a, f=FREQ, thresh=0.02):
    """Local maxima of a spectrum: list of (frequency, amplitude)."""
    return [(f[i], a[i]) for i in range(1, len(a) - 1)
            if a[i] > a[i - 1] and a[i] >= a[i + 1] and a[i] > thresh]


# ---- Published units: only used for verification plots and sanity checks ----
REFERENCE_UNITS = [
    dict(name="UCC-N2", family="UCC", N=2, w=[19.75], l=[], d2=2.0, l0=15,
         eps=2.31, delta=1.77, f1=364, f2=2204, a1=0.89, a2=0.25),
    dict(name="UCC-N4", family="UCC", N=4, w=[9.625], l=[], d2=2.0, l0=15,
         eps=1.50, delta=1.71, f1=315, f2=1096, a1=0.95, a2=0.78),
    dict(name="UCC-N6", family="UCC", N=6, w=[6.25], l=[], d2=2.0, l0=15,
         eps=3.15, delta=1.42, f1=249, f2=780, a1=1.00, a2=0.83),
    dict(name="NUCC-1", family="NUCC", N=6, w=[4.25, 4.25, 4.25, 4.25, 4.5, 16.0], l=[],
         d2=2.5, l0=7, eps=7.30, delta=1.80, f1=200, f2=771, a1=0.99, a2=0.88),
    dict(name="NUCC-2", family="NUCC", N=6, w=[5.0, 7.5, 6.25, 6.25, 6.25, 6.25], l=[],
         d2=2.0, l0=15, eps=3.15, delta=0.95, f1=250, f2=770, a1=1.00, a2=0.78),
    dict(name="NUCC-3", family="NUCC", N=5, w=[6.0, 6.0, 5.4, 4.8, 15.8], l=[],
         d2=2.0, l0=10, eps=1.20, delta=0.69, f1=300, f2=927, a1=1.00, a2=0.94),
    dict(name="MNCC-1", family="MNCC", N=5, w=[3.5, 23.5, 1.0, 1.1], l=[25.0, 1.0, 35.0, 1.5],
         d2=2.0, l0=10, eps=3.00, delta=0.30, f1=300, f2=560, a1=1.00, a2=0.98),
    dict(name="MNCC-2", family="MNCC", N=5, w=[3.5, 25.0, 1.0, 1.1], l=[36.5, 1.0, 35.0, 1.5],
         d2=2.0, l0=10, eps=3.15, delta=0.52, f1=350, f2=598, a1=1.00, a2=1.00),
    dict(name="MNCC-3", family="MNCC", N=5, w=[3.5, 26.0, 1.0, 1.1], l=[44.5, 1.0, 35.0, 1.5],
         d2=1.5, l0=4, eps=3.90, delta=0.60, f1=400, f2=640, a1=1.00, a2=0.94),
    # The fourth MNCC (printed for the experimental array, Fig. 6) and HRET-AP
    # have no Table 1 row; they use the MNCC-1 end-correction defaults.
    dict(name="MNCC-4", family="MNCC", w=[3.5, 23.5, 1.0, 1.1], l=[25.0, 1.0, 35.0, 11.5],
         d2=2.0, l0=10, eps=3.00, delta=0.30),
    dict(name="HRET-AP", family="MNCC", w=[10.0, 15.0, 1.2, 1.2], l=[25.0, 1.5, 30.0, 1.5],
         d2=2.0, l0=15, eps=3.00, delta=0.30),
]


def unit_channels(r):
    """Effective (widths, lengths) of one published reference unit."""
    if r["family"] == "UCC":
        return ucc(r["N"], r["w"][0], r["l0"])
    if r["family"] == "NUCC":
        return nucc(r["w"], r["l0"])
    we, L, _ = mncc_channels(r["w"][0], r["l"][0], r["w"][1], r["l"][1],
                             r["w"][2], r["l"][2], r["w"][3], r["l"][3], r["l0"])
    return list(we), list(L)


# %% [section:simulator]
# ---- Batched simulator: loss functions are tabulated once and interpolated ----
WG = np.arange(0.5, 45.001, 0.05)        # equivalent channel widths [mm]
DG = np.arange(0.8, 3.601, 0.01)         # tube diameters [mm]
_TAB = None


def build_tables():
    """Tabulate psi_v, psi_h for all grid widths / diameters (about 10 s)."""
    PVw = np.zeros((len(WG), len(FGRID)), complex)
    PHw = np.zeros_like(PVw)
    for i, w in enumerate(WG):
        PVw[i] = psi_rect(w * MM, T * MM, OMG, NU)
        PHw[i] = psi_rect(w * MM, T * MM, OMG, NUH)
    PVd = np.zeros((len(DG), len(FGRID)), complex)
    PHd = np.zeros_like(PVd)
    for i, d in enumerate(DG):
        PVd[i] = psi_circ(d / 2 * MM, OMG, NU)
        PHd[i] = psi_circ(d / 2 * MM, OMG, NUH)
    return PVw, PHw, PVd, PHd


def tables():
    """Build the loss-function tables once per process."""
    global _TAB
    if _TAB is None:
        t0 = time.time()
        _TAB = build_tables()
        print("MNCC loss tables built in %.1f s" % (time.time() - t0))
    return _TAB


def lut(tab, grid, x):
    """Linear interpolation of a (grid x frequency) table at positions x."""
    p = (np.clip(x, grid[0], grid[-1] - 1e-9) - grid[0]) / (grid[1] - grid[0])
    i = np.floor(p).astype(int)
    t = (p - i)[:, None]
    return tab[i] * (1 - t) + tab[i + 1] * t


def alpha_batch_mncc(X, eps=EPS, delta=DEL, ktube=KTUBE, scale=SCALE, full=False):
    """Vectorised absorption spectra of MNCC designs.

    X : (B, 10) = [w1 w2 w3 w4 l1 l2 l3 l4 d2 l0]  [mm]
    Returns alpha (B, 131) on FREQ (200-1500 Hz, 10 Hz), or (B, 1201) on FGRID
    when ``full=True``.  The dataset labels were produced on FGRID and then
    subsampled, so ``full=False`` reproduces them.
    """
    X = np.atleast_2d(np.asarray(X, float))
    PVw, PHw, PVd, PHd = tables()
    w1, w2, w3, w4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    l1, l2, l3, l4 = X[:, 4], X[:, 5], X[:, 6], X[:, 7]
    d2, l0 = X[:, 8], X[:, 9]
    B = len(X)
    w5 = WSUM - (w1 + w2 + w3 + w4)
    lp = l0 - T1
    WE = np.stack([w1,
                   np.sqrt((w1 + T0 + w2) ** 2 + (l1 / 2) ** 2),
                   np.sqrt((w2 + T0) ** 2 + ((H - l1) / 3) ** 2),
                   w3,
                   w3 + T0 + w4,
                   w4,
                   w5], 1)
    LL = np.stack([H - lp - l1,
                   np.sqrt((w1 / 2 + T0) ** 2 + (l1 / 2) ** 2),
                   np.sqrt((w2 + T0) ** 2 + (H - l1 / 2 - l2 / 2) ** 2),
                   H - l2 / 2 - l3 + T0 + w3 / 2,
                   (w3 + w4) / 2 + T0,
                   H - l3 - l4 / 2 + w4 / 2,
                   np.full(B, 1.1 * H)], 1)
    om = OMG[None, :]
    Z = None
    for i in range(6, -1, -1):
        w = WE[:, i]
        rho = RHO0 / lut(PVw, WG, w)
        Cc = (GAM - (GAM - 1) * lut(PHw, WG, w)) / (GAM * P0)
        k = om * np.sqrt(rho * Cc)
        Zc = np.sqrt(rho / Cc) / (w * MM * T * MM)[:, None]
        Lm = (LL[:, i] * scale * MM)[:, None]
        if Z is None:
            Z = -1j * Zc / np.tan(k * Lm)
        else:
            t = np.tan(k * Lm)
            Z = Zc * (Z + 1j * Zc * t) / (Zc + 1j * Z * t)
    Sn = (np.pi * (d2 / 2 * MM) ** 2)[:, None]
    rho = RHO0 / lut(PVd, DG, d2)
    Cc = (GAM - (GAM - 1) * lut(PHd, DG, d2)) / (GAM * P0)
    k = om * np.sqrt(rho * Cc)
    Zc = np.sqrt(rho / Cc) / Sn
    t = np.tan(k * (l0 * ktube * MM)[:, None])
    Zt = Zc * (Z + 1j * Zc * t) / (Zc + 1j * Z * t)
    eps_ = np.asarray(eps, float)
    delta_ = np.asarray(delta, float)
    Ze = (eps_[..., None] * np.sqrt(2 * om * RHO0 * MU)
          + 1j * om * RHO0 * delta_[..., None] * (d2 * MM)[:, None]) / Sn
    Zs = (Zt + Ze) * (WCELL * MM * T * MM) / (RHO0 * C0)
    A = 1 - np.abs((Zs - 1) / (Zs + 1)) ** 2
    return A if full else A[:, FI]


def batched_alpha(X, bs=5000):
    """alpha_batch_mncc over a large (n, 10) design matrix in chunks."""
    X = np.atleast_2d(np.asarray(X, float))
    return np.concatenate([alpha_batch_mncc(X[i:i + bs]) for i in range(0, len(X), bs)])


def band_mean(a, lo=400, hi=800):
    """Mean absorptance in [lo, hi] Hz for each row of a (n, NF) spectrum array."""
    a = np.asarray(a, float)
    m = (FREQ >= lo) & (FREQ <= hi)
    return a[..., m].mean(-1)


# %% [section:design_space]
def w5_of(X):
    """Derived fifth width: w5 = 38 - (w1 + w2 + w3 + w4)."""
    return WSUM - np.sum(np.asarray(X, float)[..., :4], axis=-1)


def feasible(X):
    """Geometric and manufacturing constraints of the MNCC family (paper S2-S6)."""
    X = np.atleast_2d(np.asarray(X, float))
    w1, w2, w3, w4 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    l1, l2, l3, l4 = X[:, 4], X[:, 5], X[:, 6], X[:, 7]
    d2, l0 = X[:, 8], X[:, 9]
    w5 = WSUM - (w1 + w2 + w3 + w4)
    L1 = H - (l0 - T1) - l1
    L2 = np.sqrt((w1 / 2 + T0) ** 2 + (l1 / 2) ** 2)
    L3 = np.sqrt((w2 + T0) ** 2 + (H - l1 / 2 - l2 / 2) ** 2)
    L4 = H - l2 / 2 - l3 + T0 + w3 / 2
    L5 = (w3 + w4) / 2 + T0
    L6 = H - l3 - l4 / 2 + w4 / 2
    return ((w5 >= 1.0) & (w1 >= 1.0) & (w3 >= 1.0) & (w4 >= 1.0)
            & (L1 >= 0.5) & (L4 >= 2.0) & (L6 >= 2.0)
            & (L2 > 0) & (L3 > 0) & (L5 > 0))


def repair(X):
    """Project arbitrary 10-D vectors onto the feasible MNCC set.

    The box already satisfies the 38 mm width budget (the maximum possible
    w1+w2+w3+w4 is 35.5 mm, so w5 >= 2.5 mm).  Only the two coupled length
    constraints need projection:

    * L1 = H - (l0 - T1) - l1 >= 0.5  ->  l0 + l1 <= 49.0
    * L6 = H - l3 - l4/2 + w4/2 >= 2  ->  l3 + l4/2 <= 47 + w4/2

    l1 and l4 are reduced first; l0 and l3 absorb any remainder.  The result
    always passes ``feasible()``.
    """
    X = np.atleast_2d(np.asarray(X, float)).copy()
    X = np.clip(X, LO, HI)
    l1, l3, l4, l0 = X[:, 4].copy(), X[:, 6].copy(), X[:, 7].copy(), X[:, 9].copy()

    # A 1e-6 mm margin keeps the projected design strictly inside the
    # constraint boundaries despite floating-point round-off.
    cap1 = H + T1 - 0.5 - 1e-6                # 49.0
    over = np.maximum(l0 + l1 - cap1, 0.0)
    l1 = np.maximum(l1 - np.minimum(over, l1 - 15.0), 15.0)
    over = np.maximum(l0 + l1 - cap1, 0.0)
    l0 = np.maximum(l0 - over, 1.5)

    cap6 = H + X[:, 3] / 2.0 - 2.0 - 1e-6     # 47 + w4/2
    over = np.maximum(l3 + l4 / 2.0 - cap6, 0.0)
    l4 = np.maximum(l4 - 2.0 * over, 0.5)
    over = np.maximum(l3 + l4 / 2.0 - cap6, 0.0)
    l3 = np.maximum(l3 - over, 15.0)

    X[:, 4], X[:, 6], X[:, 7], X[:, 9] = l1, l3, l4, l0
    return np.clip(X, LO, HI)


def box_acceptance(n=20000, seed=11):
    """Fraction of a uniform Latin-hypercube sample of the box that is feasible."""
    u = qmc.LatinHypercube(d=D, seed=seed).random(n)
    return float(feasible(LO + u * (HI - LO)).mean())


def sample_designs(n, seed=0, batch=20000):
    """Latin-hypercube sample of the feasible MNCC design space."""
    out, have = [], 0
    gen = np.random.default_rng(seed)
    while have < n:
        u = qmc.LatinHypercube(d=D, seed=int(gen.integers(1 << 31))).random(batch)
        X = LO + u * (HI - LO)
        X = X[feasible(X)]
        out.append(X)
        have += len(X)
    return np.concatenate(out)[:n]


# %% [section:diffusion]
# ---- Conditional DDPM: epsilon-prediction MLP, cosine schedule, classifier-free guidance ----
TSTEPS = 200
model = None                       # trained denoiser (set by train_ddpm / load)
mu = sd = None                     # design standardisation (set by init_diffusion / load)
betas = alphas = abar = None       # noise schedule tensors (set by init_diffusion / load)


def make_schedule(tsteps=TSTEPS, device=dev):
    """Cosine noise schedule (Nichol & Dhariwal): returns betas, alphas, cumulative alpha-bar."""
    s = 0.008
    tt = torch.arange(tsteps + 1) / tsteps
    ab = torch.cos((tt + s) / (1 + s) * math.pi / 2) ** 2
    ab = ab / ab[0]
    b = torch.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    a = 1 - b
    return b.to(device), a.to(device), torch.cumprod(a, 0).to(device)


def init_diffusion(Xtrain):
    """Set standardisation statistics from the training designs and build the noise schedule."""
    global mu, sd, betas, alphas, abar
    # float64 keeps the in-memory statistics and the reloaded checkpoint identical.
    mu = Xtrain.mean(0).astype(np.float64)
    sd = Xtrain.std(0).astype(np.float64) + 1e-6
    betas, alphas, abar = make_schedule(TSTEPS, dev)


def tx(x):
    """Standardise designs -> tensor."""
    return torch.tensor((np.asarray(x) - mu) / sd, dtype=torch.float32)


def tc(a):
    """Scale spectra (alpha in [0,1]) for conditioning -> tensor.

    Accepts full 131-point spectra (slices the 400-900 Hz band) or already
    band-limited (51-point) spectra.
    """
    a = np.asarray(a, float)
    if a.shape[-1] == NF:
        a = a[..., COND_IDX]
    return torch.tensor((a - 0.5) / 0.3, dtype=torch.float32)


class SinEmb(nn.Module):
    """Sinusoidal embedding of the diffusion step."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, t):
        h = self.d // 2
        fr = torch.exp(-math.log(10000) * torch.arange(h, device=t.device) / h)
        a = t[:, None].float() * fr[None]
        return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    """Pre-norm residual MLP block; the (step + spectrum) embedding is added to its input."""

    def __init__(self, h):
        super().__init__()
        self.n = nn.LayerNorm(h)
        self.f = nn.Sequential(nn.Linear(h, 2 * h), nn.SiLU(), nn.Linear(2 * h, h))

    def forward(self, x, e):
        return x + self.f(self.n(x + e))


class Denoiser(nn.Module):
    """epsilon_theta(x_t, t, spectrum): predicts the noise added to a design vector.

    ``drop`` marks samples whose spectrum is replaced by a learned null embedding
    (classifier-free guidance).
    """

    def __init__(self, D=D, C=C, h=256, nb=5):
        super().__init__()
        self.inp = nn.Linear(D, h)
        self.temb = nn.Sequential(SinEmb(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h))
        self.cemb = nn.Sequential(nn.Linear(C, h), nn.SiLU(), nn.Linear(h, h))
        self.null = nn.Parameter(torch.zeros(h))
        self.blocks = nn.ModuleList([Block(h) for _ in range(nb)])
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, D))

    def forward(self, x, t, c, drop=None):
        ce = self.cemb(c)
        if drop is not None:
            ce = torch.where(drop[:, None], self.null[None].expand_as(ce), ce)
        e = self.temb(t) + ce
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, e)
        return self.out(h)


def train_ddpm(Xtrain, Atrain, Xval=None, Aval=None, epochs=150, bs=512, lr=1e-3,
               p_uncond=0.1, eval_every=10, log_every=10, seed=0):
    """Train the denoiser (requires ``init_diffusion``).  Returns a history dict.

    If ``Xval``/``Aval`` are given, the validation loss is evaluated every
    ``eval_every`` epochs with a fixed noise draw, and the best-validation
    weights are restored at the end.
    """
    global model
    torch.manual_seed(seed)
    X_t, C_t = tx(Xtrain).to(dev), tc(Atrain).to(dev)
    model = Denoiser().to(dev)
    bs = int(min(bs, len(X_t)))
    steps_per_epoch = max(1, len(X_t) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps_per_epoch)
    print("parameters: %.2fM | training designs: %d | batch: %d | device: %s"
          % (sum(p.numel() for p in model.parameters()) / 1e6, len(X_t), bs, dev))

    Xv_t = Cv_t = None
    if Xval is not None and Aval is not None and len(Xval) > 0:
        Xv_t, Cv_t = tx(Xval).to(dev), tc(Aval).to(dev)
        g = torch.Generator(device=dev)
        g.manual_seed(1234)
        t_val = torch.randint(0, TSTEPS, (len(Xv_t),), generator=g, device=dev)
        eps_val = torch.randn(len(Xv_t), D, generator=g, device=dev)

    losses, val_losses, val_epochs = [], [], []
    best = None
    t0 = time.time()
    for ep in range(epochs):
        idx = torch.randperm(len(X_t), device=dev)
        run, nb = 0.0, 0
        for i in range(0, len(idx) - bs + 1, bs):
            b = idx[i:i + bs]
            x0, c = X_t[b], C_t[b]
            t = torch.randint(0, TSTEPS, (bs,), device=dev)
            eps = torch.randn_like(x0)
            xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * eps
            drop = torch.rand(bs, device=dev) < p_uncond
            loss = F.mse_loss(model(xt, t, c, drop), eps)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            nb += 1
        losses.append(run / max(nb, 1))

        if Xv_t is not None and (ep % eval_every == 0 or ep == epochs - 1):
            model.eval()
            tot, nvb = 0.0, 0
            with torch.no_grad():
                for j in range(0, len(Xv_t), bs):
                    x0 = Xv_t[j:j + bs]
                    c = Cv_t[j:j + bs]
                    t = t_val[j:j + bs]
                    e = eps_val[j:j + bs]
                    xt = abar[t].sqrt()[:, None] * x0 + (1 - abar[t]).sqrt()[:, None] * e
                    tot += F.mse_loss(model(xt, t, c, None), e).item()
                    nvb += 1
            model.train()
            vl = tot / max(nvb, 1)
            val_losses.append(vl)
            val_epochs.append(ep)
            if best is None or vl < best[0]:
                best = (vl, ep, {k: v.detach().cpu().clone()
                                 for k, v in model.state_dict().items()})
            print("epoch %3d  train %.4f  val %.4f  (%.0fs)"
                  % (ep, losses[-1], vl, time.time() - t0))
        elif ep % log_every == 0 or ep == epochs - 1:
            print("epoch %3d  train %.4f  (%.0fs)" % (ep, losses[-1], time.time() - t0))

    if best is not None:
        model.load_state_dict(best[2])
        print("restored best validation weights: epoch %d  val %.4f" % (best[1], best[0]))
    return dict(losses=losses, val_losses=val_losses, val_epochs=val_epochs,
                best_epoch=(best[1] if best else epochs - 1),
                best_val=(best[0] if best else float("nan")))


# %% [section:sampling]
@torch.no_grad()
def sample_x(cond, n_per=8, scale=1.0):
    """Generate designs for target spectra.

    cond  : (K, 131) target spectra, alpha in [0, 1] (or already (K, 51))
    n_per : candidates per target
    scale : classifier-free guidance weight (0 = ignore target, 1 = conditional, >1 = stronger)
    Returns (K, n_per, 10) feasible designs [mm] (after ``repair``).
    """
    if model is None:
        raise RuntimeError("no model: call train_ddpm or load first")
    model.eval()
    cond = np.asarray(cond, float)
    if cond.ndim == 1:
        cond = cond[None]
    K = len(cond)
    c = tc(cond).to(dev).repeat_interleave(n_per, 0)
    B = len(c)
    x = torch.randn(B, D, device=dev)
    nodrop = torch.zeros(B, dtype=torch.bool, device=dev)
    alld = ~nodrop
    for t in reversed(range(TSTEPS)):
        tb = torch.full((B,), t, device=dev)
        eps_u = model(x, tb, c, alld)
        eps = eps_u + scale * (model(x, tb, c, nodrop) - eps_u)
        x = (x - betas[t] / (1 - abar[t]).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    x = x.cpu().numpy() * sd + mu
    return repair(x).reshape(K, n_per, D)


def evaluate(designs):
    """Re-simulate designs (K, n, 10) with the physics model -> alpha (K, n, 131)."""
    designs = np.asarray(designs, float)
    K, n, _ = designs.shape
    return alpha_batch_mncc(designs.reshape(-1, D)).reshape(K, n, NF)


@dataclass
class Generated:
    """Result of ``generate_designs``, sorted by spectrum RMSE (best first)."""
    x: np.ndarray        # (n, 10) designs [mm]
    alpha: np.ndarray    # (n, 131) re-simulated spectra
    rmse: np.ndarray     # (n,) RMSE to the target (400-900 Hz band)
    target: np.ndarray   # (131,) target spectrum


def generate_designs(target, n=4, scale=1.0, n_candidates=None, seed=None):
    """Sample ``n_candidates`` designs for one target, re-simulate, and return the best ``n``.

    Generate-and-filter: the physics model ranks the diffusion candidates by
    spectral RMSE on the 400-900 Hz conditioning band.
    """
    if seed is not None:
        torch.manual_seed(seed)
    target = np.asarray(target, np.float32)
    if target.ndim != 1 or target.shape[0] != NF:
        raise ValueError(f"target must be a 1-D spectrum of length {NF}; got {target.shape}")
    m = n_candidates or n
    d = sample_x(target[None], m, scale)[0]
    a = evaluate(d[None])[0]
    r = rmse(a, target)
    o = np.argsort(r)[:n]
    return Generated(d[o], a[o], r[o], target)


# %% [section:metrics]
def rmse(a_gen, a_tgt, band=True):
    """RMSE between generated and target spectra.

    By default the error is measured on the 400-900 Hz conditioning band.  The
    shapes may be (K, n, NF) vs (K, NF), or (n, NF) vs (NF,).
    """
    a_gen = np.asarray(a_gen, float)
    a_tgt = np.asarray(a_tgt, float)
    if band:
        # Accept full 131-point spectra or already band-limited 51-point slices.
        if a_gen.shape[-1] == NF:
            a_gen = a_gen[..., COND_IDX]
        if a_tgt.shape[-1] == NF:
            a_tgt = a_tgt[..., COND_IDX]
        if a_gen.shape[-1] != C or a_tgt.shape[-1] != C:
            raise ValueError(f"band=True expects {NF}- or {C}-point spectra; "
                             f"got {a_gen.shape} and {a_tgt.shape}")
    if a_gen.ndim == a_tgt.ndim:
        return np.sqrt(((a_gen - a_tgt) ** 2).mean(-1))
    return np.sqrt(((a_gen - a_tgt[..., None, :]) ** 2).mean(-1))


def diversity(d):
    """Mean pairwise distance between candidates in standardised design space; d: (K, n, 10)."""
    z = (np.asarray(d, float) - mu) / sd
    K, n, _ = z.shape
    if n < 2:
        return np.zeros(K)
    Dm = np.sqrt(((z[:, :, None] - z[:, None]) ** 2).sum(-1))
    return Dm.sum((1, 2)) / (n * (n - 1))


def longest_run(mask):
    """(start, end) indices of the longest run of True values, or None."""
    best, start = None, None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        if not v and start is not None:
            if best is None or i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


def longest_run_width(mask, step=10.0):
    """Width [Hz] of the longest contiguous True run."""
    best = cur = 0.0
    for v in mask:
        cur = cur + step if v else 0.0
        best = max(best, cur)
    return best


def design_metrics(x, alpha=None, target=None, level=0.7):
    """Engineering summary of one MNCC design: spectrum, bandwidth, FOM and geometry.

    The absorption band is the longest contiguous range with alpha >= ``level``.
    FOM follows Zeng et al. Eq. 8: alpha_avg * (df / f_centre) * lambda_max / V^(1/3),
    with lambda_max = c0 / f_low and V the cell volume (WCELL * T * cell height).
    The acoustic path is the sum of the seven equivalent lengths plus the
    effective tube length; it is an engineering summary, not a measured path.
    """
    x = np.asarray(x, float)
    if alpha is None:
        alpha = alpha_batch_mncc(x[None])[0]
    m = {"peak_alpha": float(alpha.max()),
         "peak_freq_Hz": float(FREQ[int(alpha.argmax())]),
         "mean_alpha_400_800": float(alpha[(FREQ >= 400) & (FREQ <= 800)].mean())}
    cell_height = H + 2 * T0
    for lvl, key in ((level, "band"), (0.9, "band90")):
        run = longest_run(alpha >= lvl)
        if run is None:
            m[key + "_Hz"] = (0.0, 0.0)
            m[key + "_width_Hz"] = 0.0
        else:
            lo, hi = FREQ[run[0]], FREQ[run[1]]
            m[key + "_Hz"] = (float(lo), float(hi))
            m[key + "_width_Hz"] = float(hi - lo)
            if key == "band":
                fc = (lo + hi) / 2
                rel = (hi - lo) / fc
                avg = float(alpha[run[0]:run[1] + 1].mean())
                V = WCELL * T * cell_height
                m["alpha_avg_in_band"] = avg
                m["relative_bandwidth"] = float(rel)
                m["lambda_over_thickness"] = float(C0 / lo * 1e3 / cell_height)
                m["FOM_paper_eq8"] = float(avg * rel * (C0 / lo * 1e3) / V ** (1 / 3))
    m.setdefault("FOM_paper_eq8", 0.0)
    _, L, w5 = mncc_channels(x[0], x[4], x[1], x[5], x[2], x[6], x[3], x[7], x[9])
    m["acoustic_path_mm"] = float(np.sum(L) + KTUBE * x[9] + T1)
    m["folding_factor"] = m["acoustic_path_mm"] / cell_height
    m["min_channel_mm"] = float(min(x[0], x[1], x[2], x[3], w5))
    m["w5_mm"] = float(w5)
    m["tube_d2_mm"], m["tube_l0_mm"] = float(x[8]), float(x[9])
    if target is not None:
        m["rmse_to_target"] = float(rmse(alpha, target))
    return m


# %% [section:visualisation]
_CMAP = ListedColormap(["#f4f6f8", "#2b2b2b", "#c0392b"])


def render_mncc(x, h=0.25):
    """Schematic pixel image of an MNCC cross-section. 0 = air, 1 = wall/panel, 2 = tube."""
    x = np.asarray(x, float)
    w, l, d2, l0 = list(x[:4]), list(x[4:8]), x[8], x[9]
    widths = w + [WSUM - sum(w)]
    P = lambda v: int(round(v / h))
    nx, ny = P(WCELL), P(H + 2 * T0)
    img = np.zeros((ny, nx), np.uint8)
    img[:P(T0), :] = 1
    img[-P(T0):, :] = 1
    img[:, :P(T0)] = 1
    img[:, -P(T0):] = 1
    xs = T0
    for i in range(4):
        xs += widths[i]
        y0 = (H + T0 - l[i]) if i % 2 == 0 else T0
        img[P(y0):P(y0 + l[i]), P(xs):P(xs) + P(T0)] = 1
        xs += T0
    cx, ytop, ybot = T0 + widths[0] / 2, H + T0, H + T0 - l0
    for xx in (cx - d2 / 2 - T0, cx + d2 / 2):
        img[P(ybot):P(ytop), P(xx):P(xx) + P(T0)] = 2
    return img


def draw(ax, x, title="", label_dims=True):
    """Draw one MNCC design: walls/panels (dark), embedded tube (red), air (light)."""
    x = np.asarray(x, float)
    ax.imshow(render_mncc(x), cmap=_CMAP, vmin=0, vmax=2, origin="lower",
              extent=[0, WCELL, 0, H + 2 * T0])
    if label_dims:
        widths = list(x[:4]) + [w5_of(x)]
        xs = T0
        for wd in widths:
            ax.text(xs + wd / 2, -2.2, "%.1f" % wd, ha="center", va="top", fontsize=6.5)
            xs += wd + T0
        ax.text(WCELL / 2, -5.5, "channel widths [mm]", ha="center", va="top",
                fontsize=6.5, color="gray")
    ax.set_xlim(0, WCELL)
    ax.set_ylim(-8 if label_dims else 0, H + 2 * T0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)


def design_card(x, target=None, title=None, level=0.7):
    """One-figure summary of a design: geometry, spectrum (vs target) and key numbers."""
    x = np.asarray(x, float)
    a = alpha_batch_mncc(x[None])[0]
    m = design_metrics(x, a, target, level)
    fig = plt.figure(figsize=(11.5, 4.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.8, 1.6], height_ratios=[1.5, 1])
    draw(fig.add_subplot(gs[:, 0]), x, title or "Generated MNCC geometry")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(FREQ, a, color="#1f77b4", lw=2, label="simulated")
    if target is not None:
        ax.plot(FREQ, target, "k--", lw=1.8, label="target")
    run = longest_run(a >= level)
    if run:
        ax.axvspan(FREQ[run[0]], FREQ[run[1]], color="#2ecc71", alpha=0.15,
                   label="alpha >= %.1f band" % level)
    ax.axvspan(COND_LO, COND_HI, color="#f39c12", alpha=0.07, label="conditioning band")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Absorptance")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)
    tx_ = fig.add_subplot(gs[1, 1])
    tx_.axis("off")
    band = m["band_Hz"]
    lines = [
        "peak alpha %.2f at %.0f Hz        mean alpha (400-800 Hz) %.2f"
        % (m["peak_alpha"], m["peak_freq_Hz"], m["mean_alpha_400_800"]),
        "alpha>=%.1f band: %.0f-%.0f Hz (%.0f Hz wide)   alpha>=0.9 width: %.0f Hz"
        % (level, band[0], band[1], m["band_width_Hz"], m["band90_width_Hz"]),
        "lambda / thickness at band start: %.1f        paper-style FOM (Eq. 8): %.1f"
        % (m.get("lambda_over_thickness", 0), m["FOM_paper_eq8"]),
        "equivalent path %.0f mm in a %.0f mm cell (folding x%.1f)   tube d=%.1f mm, l=%.1f mm"
        % (m["acoustic_path_mm"], H + 2 * T0, m["folding_factor"],
           m["tube_d2_mm"], m["tube_l0_mm"]),
        "w1..w5 = %.1f / %.1f / %.1f / %.1f / %.1f mm"
        % (x[0], x[1], x[2], x[3], m["w5_mm"]),
    ]
    if "rmse_to_target" in m:
        lines.append("spectrum RMSE to target (400-900 Hz): %.3f" % m["rmse_to_target"])
    tx_.text(0, 1, "\n".join(lines), va="top", fontsize=8.5, family="monospace")
    plt.tight_layout()
    return fig, m


def gallery(result, k=4):
    """Top-k generated geometries side by side, with their spectra overlaid on the target."""
    k = min(k, len(result.x))
    fig = plt.figure(figsize=(2.9 * k, 6.2))
    gs = fig.add_gridspec(2, k, height_ratios=[1.7, 1])
    for j in range(k):
        draw(fig.add_subplot(gs[0, j]), result.x[j], "#%d  RMSE %.3f" % (j + 1, result.rmse[j]))
    ax = fig.add_subplot(gs[1, :])
    for j in range(k):
        ax.plot(FREQ, result.alpha[j], lw=1.6, label="#%d" % (j + 1))
    ax.plot(FREQ, result.target, "k--", lw=2, label="target")
    ax.axvspan(COND_LO, COND_HI, color="#f39c12", alpha=0.07, label="conditioning band")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("Absorptance")
    ax.legend(ncol=k + 2, fontsize=8)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    return fig


# %% [section:dataset]
def load_dataset(path):
    """Load ``mncc_dataset.npz`` and decode its JSON ``meta`` field."""
    d = np.load(Path(path), allow_pickle=True)
    out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(out["meta"]))
    return out


def split_arrays(ds):
    """Return {'train': (X, A), 'val': ..., 'test': ..., 'reference': ...}."""
    s = ds["split"]
    return {name: (ds["X"][s == name], ds["A"][s == name])
            for name in ("train", "val", "test", "reference")}


def validate_dataset(ds):
    """Read-only schema and invariant checks for the reproduced dataset."""
    X, A, f = np.asarray(ds["X"]), np.asarray(ds["A"]), np.asarray(ds["FREQ"])
    w5 = np.asarray(ds["w5"])
    checks = {
        "X_shape": tuple(X.shape),
        "A_shape": tuple(A.shape),
        "FREQ_shape": tuple(f.shape),
        "freq_grid_ok": bool(np.allclose(f, FREQ)),
        "alpha_range": (float(A.min()), float(A.max())),
        "nan_count": int(np.isnan(A).sum()),
        "w5_max_abs_error": float(np.abs(w5 - w5_of(X)).max()),
        "splits": {str(k): int((ds["split"] == k).sum()) for k in np.unique(ds["split"])},
        "sources": {str(k): int((ds["source"] == k).sum()) for k in np.unique(ds["source"])},
        "meta_calibration": ds["meta"].get("calibration"),
    }
    return checks


# %% [section:io]
ARTIFACT_FILES = {"checkpoint": "mncc_ddpm.pt", "demo": "demo_targets.npz",
                  "results": "results.json"}


def save_artifacts(path, train_meta=None, results=None, demo=None):
    """Write everything needed to reuse the trained model without retraining.

    path       : output directory (created)
    train_meta : dict of training facts (epochs, final loss, dataset size, seed, ...)
    results    : dict of evaluation numbers (saved as results.json)
    demo       : dict with arrays 'A' (n, 131) and optionally 'X' (n, 10)
    """
    if model is None or mu is None or sd is None:
        raise RuntimeError("no trained model/statistics to save: train or load one first")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "format_version": 2,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mu": np.asarray(mu, dtype=np.float64), "sd": np.asarray(sd, dtype=np.float64),
        "arch": {"D": D, "C": C, "h": 256, "nb": 5},
        "tsteps": TSTEPS,
        "cond_band": {"lo": COND_LO, "hi": COND_HI, "n": C},
        "physics": {"FREQ": FREQ, "FGRID": FGRID, "EPS": EPS, "DEL": DEL,
                    "KTUBE": KTUBE, "SCALE": SCALE, "WCELL": WCELL, "T": T,
                    "T0": T0, "T1": T1, "H": H, "WSUM": WSUM},
        "train_meta": train_meta or {},
    }
    torch.save(ckpt, path / ARTIFACT_FILES["checkpoint"])
    if results is not None:
        (path / ARTIFACT_FILES["results"]).write_text(
            json.dumps(results, indent=2, default=float))
    if demo is not None:
        np.savez_compressed(path / ARTIFACT_FILES["demo"], **demo)
    print("saved to", path.resolve(), "->", sorted(p.name for p in path.iterdir()))


def load(path, device=None, strict=True):
    """Restore the trained model and statistics from ``save_artifacts``.

    The checkpoint metadata is validated before the weights are used:
    architecture (D=10, C=51, h=256, nb=5), diffusion steps, design
    standardisation, conditioning band and physics constants.  A mismatch
    raises ``ValueError`` when ``strict`` is True (default); with
    ``strict=False`` a physics mismatch is reported as a warning instead.

    Only load checkpoints from a trusted artifact directory: the file is a
    pickled PyTorch dictionary.
    """
    global model, mu, sd, betas, alphas, abar, dev, _ARTIFACT_DIR
    if device is not None:
        dev = device
    path = Path(path)
    ckpt_path = path / ARTIFACT_FILES["checkpoint"]
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)

    expected_arch = {"D": D, "C": C, "h": 256, "nb": 5}
    arch = ckpt.get("arch")
    if arch != expected_arch:
        raise ValueError(f"unexpected architecture {arch}; this module expects {expected_arch}")
    tsteps = ckpt.get("tsteps")
    if tsteps != TSTEPS:
        raise ValueError(f"unexpected number of diffusion steps {tsteps}; this module expects {TSTEPS}")

    cond = ckpt.get("cond_band") or {}
    if (cond.get("lo"), cond.get("hi"), cond.get("n")) != (COND_LO, COND_HI, C):
        raise ValueError(f"unexpected conditioning band {cond}; this module expects "
                         f"{{'lo': {COND_LO}, 'hi': {COND_HI}, 'n': {C}}}")

    mu_ = np.asarray(ckpt.get("mu"), dtype=float)
    sd_ = np.asarray(ckpt.get("sd"), dtype=float)
    if mu_.shape != (D,) or sd_.shape != (D,):
        raise ValueError(f"mu and sd must both have {D} entries; got {mu_.shape} and {sd_.shape}")
    if not np.isfinite(mu_).all() or not np.isfinite(sd_).all() or not (sd_ > 0).all():
        raise ValueError("mu and sd must be finite and sd must be strictly positive")

    ph = ckpt.get("physics") or {}
    expected_physics = {"FREQ": FREQ, "FGRID": FGRID, "EPS": EPS, "DEL": DEL,
                        "KTUBE": KTUBE, "SCALE": SCALE, "WCELL": WCELL, "T": T,
                        "T0": T0, "T1": T1, "H": H, "WSUM": WSUM}
    mismatched = []
    for key, expected in expected_physics.items():
        if key not in ph:
            mismatched.append(f"{key} (missing)")
            continue
        got = np.asarray(ph[key], dtype=float)
        ref = np.asarray(expected, dtype=float)
        if got.shape != ref.shape or not np.allclose(got, ref):
            mismatched.append(key)
    if mismatched:
        msg = ("physics constants in this module differ from the ones used for training: "
               + ", ".join(mismatched))
        if strict:
            raise ValueError(msg + " (pass strict=False to load anyway)")
        print("WARNING:", msg)

    model = Denoiser(**arch).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mu, sd = mu_, sd_
    betas, alphas, abar = make_schedule(tsteps, dev)
    print("model restored | architecture: %s | %d diffusion steps | parameters: %.2fM | device: %s"
          % (arch, tsteps, sum(p.numel() for p in model.parameters()) / 1e6, dev))
    _ARTIFACT_DIR = path
    return {"format_version": ckpt.get("format_version"), "arch": arch, "tsteps": tsteps,
            "cond_band": cond,
            "physics": {k: np.asarray(ph[k]) for k in expected_physics if k in ph},
            "train_meta": ckpt.get("train_meta") or {}}


_ARTIFACT_DIR = None


def _demo_arrays():
    """Load ``demo_targets.npz`` from the artifact directory set by ``load``."""
    if _ARTIFACT_DIR is None:
        raise RuntimeError("call load(path) before reference_spectrum / reference_design")
    p = Path(_ARTIFACT_DIR) / ARTIFACT_FILES["demo"]
    if not p.is_file():
        raise FileNotFoundError(f"demo targets not found: {p}; run the full pipeline first")
    return np.load(p)


def reference_spectrum(index=0):
    """A realistic target: the index-th best-absorbing held-out spectrum stored with the model."""
    return _demo_arrays()["A"][index].astype(np.float32)


def reference_design(index=0):
    """The original design that produced ``reference_spectrum(index)`` (if stored)."""
    return _demo_arrays()["X"][index].astype(float)


def shift_spectrum(a, frac):
    """Slide a spectrum along frequency by ``frac`` (0.05 = +5 %)."""
    return np.interp(FREQ, FREQ * (1 + frac), a).astype(np.float32)
