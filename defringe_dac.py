"""
defringe_dac.py
---------------
Remove Fabry-Perot fringe artifacts from diamond-anvil cell white-light spectra.

Model:
    I_det(lam) = I_laun(lam) * [1 + V(n) * cos(4*pi*n(lam)*t / lam)]

Five fitting methods, each producing separate output files:
  _detrend     : polynomial detrend, LSQ sinusoidal fit  (Cauchy / LinearN / ConstantN)
  _envelope    : envelope-subtracted normalisation, same LSQ fitters
  _logcurv     : minimise curvature of log(I_laun) derived from trial parameters
  _autocorr    : maximise variable-lag autocorrelation of log(I_det)
  _phasematch  : minimise phase-matched projection of log(I_laun) onto fringe template

Free parameters: A, B (Cauchy dispersion), t (thickness; reported in µm,
fitter-internal in nm to pair with wn in 1/nm).
V is derived from Fresnel:  R = ((n_diamond - n_sample)/(n_diamond + n_sample))^2,  V = 2R

Unit zones (rule: if a value is about to multiply wn[1/nm] or divide wl[nm],
it must be in nm; otherwise — storage, CSV, display, human reading — it is µm):

  Fitter zone (nm)
    locals:    t_fit, nt_fit, t_cnt_*, t_seg, params lists [..., t_nm, phi0]
    constants: T_BOUNDS_NM, FRINGE_NT_MIN_NM, FRINGE_NT_MAX_NM
    args:      wl_nm, t_nm, nt_fft_nm, nt_fft_nm=
    fns:       _dispersion_n, _defringe_from_params, fit_signal_*,
               airy_factor, defringe, _compute_demod_dict (consumes nt+params nm)

  User zone (µm)
    keys:      t_um, nt_um, t_um_full/wide/narrow/fine, nt_um_*
    csvs:      'fits_singlewindow' / 'fits_multiscale' columns 't', 'nt', 't_err', 'nt_err'
    display:   print lines, figure axis labels, defringed-CSV trailing columns

  Boundary helpers (the only places the µm↔nm crossing happens; multiplied by _NM_TO_UM)
    µm out:  _dispersion_result_dict, _msv_extract_*, _fine_fit_sigma,
             _lstsq_V_n_t_errors return, _compute_demod_dict outputs,
             cnt_result population in _run_all_fitters, _fft_peaks_records
    nm in:   _params_from_singlewindow_row, _msv_n_from_wl,
             _rebuild_fits_for_overview demod-params block,
             plot_overview multiscale-cascade overlay (line ~5096)
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.signal import find_peaks, hilbert as scipy_hilbert, savgol_filter
from scipy.ndimage import median_filter, grey_opening
from scipy.special import erfinv, comb
from scipy.interpolate import UnivariateSpline
from scipy import sparse
from scipy.sparse.linalg import spsolve
from pathlib import Path
import argparse
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')          # non-interactive: safe for batch runs
import matplotlib.pyplot as plt
from matplotlib.ticker import (AutoLocator, AutoMinorLocator, FixedLocator,
                               FuncFormatter, MaxNLocator, MultipleLocator,
                               ScalarFormatter)
from matplotlib.transforms import Bbox


def _winlong(path):
    r"""Return an extended-length path string (\\?\…) on Windows so very long
    output paths don't trip the 260-char MAX_PATH limit (which surfaces as a
    spurious 'No such file or directory' on savefig). Pass-through elsewhere."""
    s = str(path)
    if sys.platform == 'win32':
        try:
            s = str(Path(s).resolve())
        except Exception:
            pass
        if not s.startswith('\\\\?\\'):
            s = '\\\\?\\' + s
    return s


_BASE_DIR_NAME = 'Processed CSVs'


def _discover_base_candidates(root):
    """Find plausible --base directories under `root`, sorted by name.

    Looks for '<root>/*/Processed CSVs' (run from the level holding the dataset
    folders) and '<root>/Processed CSVs' (run from inside one dataset folder).
    A candidate counts only when it holds at least one subdirectory, so an empty
    or placeholder 'Processed CSVs' doesn't become the default. Returns [] when
    `root` is unreadable — callers treat that as 'no default'.
    """
    root = Path(root)
    candidates = []
    try:
        here = root / _BASE_DIR_NAME
        if here.is_dir():
            candidates.append(here)
        for child in root.iterdir():
            if not child.is_dir() or child.name == _BASE_DIR_NAME:
                continue
            cand = child / _BASE_DIR_NAME
            if cand.is_dir():
                candidates.append(cand)
    except OSError:
        return []

    def _has_series(d):
        try:
            return any(c.is_dir() for c in d.iterdir())
        except OSError:
            return False

    return sorted((c for c in candidates if _has_series(c)), key=lambda p: str(p).lower())

# -- Constants ----------------------------------------------------------------

# Diamond refractive index model — set via --diamond-model CLI argument
DIAMOND_MODEL        = 'constant' # 'constant' | 'cauchy' | 'oscillator' | 'eremets'
DIAMOND_PRESSURE_GPA = 0.0        # set per-file from parsed filename pressure
MSV_MODELS_TO_RUN    = ['constant_n', 'cauchy', 'linear_n']  # set via --dispersion

# Cauchy (current default)
N_DIAMOND_A     = 2.380         # Cauchy A for diamond (n at infinite lam)
N_DIAMOND_B     = 13000.0       # Cauchy B for diamond (nm^2); gives n~2.40 at 800 nm

# Constant — Phillip & Taft (1964) at 589 nm
N_DIAMOND_CONST = 2.4168

# Single-oscillator model for diamond: n² - 1 = F1 / (ω1² - ω²)
# ω1(P) = ω0 + K·P;  F1(P) = C · ω1(P) · ρ(P)
#
# ω0 and F1(P=0) from Eggert, Goettel & Silvera, EPL 11, 775 (1990),
#   who fit Edwards & Ochoa (1981) ambient data to single-oscillator form.
# K from Eremets et al., Int. J. High Press. Res. 9, 347 (1992),
#   who measured n(P,λ) up to 40 GPa via interference fringes.
# EOS: Vinet EOS from Dewaele et al., Phys. Rev. B 77, 094106 (2008), Table III.
#   X-ray diffraction in neon medium, 0–80 GPa at 298 K.
#   K0 = isothermal conversion of Brillouin data (Vogelgesang et al. 1996).
_DIAMOND_W0    = 84900.0        # cm⁻¹, resonance frequency at P=0 (Eggert 1990)
_DIAMOND_F1_0  = 3.35e10        # (cm⁻¹)², oscillator strength at P=0 (Eggert 1990)
_DIAMOND_K     = 218.0          # cm⁻¹ GPa⁻¹, dω1/dP (Eremets 1992)
_DIAMOND_V0    = 5.6693         # ų/atom, ambient atomic volume (Dewaele 2008)
_DIAMOND_K0    = 444.5          # GPa, isothermal bulk modulus (Dewaele 2008)
_DIAMOND_K0P   = 4.18           # K0' (Dewaele 2008)
_DIAMOND_RHO0  = 12.011 / (6.02214076e23 * _DIAMOND_V0 * 1e-24)  # g/cm³; M_C = 12.011 g/mol (IUPAC)
_DIAMOND_C     = _DIAMOND_F1_0 / (_DIAMOND_W0 * _DIAMOND_RHO0)  # F1 = C·ω1·ρ

# Rhenium gasket EOS (3rd-order Birch-Murnaghan)
_RE_K0  = 352.6   # GPa, bulk modulus
_RE_K0P = 4.56    # K0', pressure derivative of bulk modulus

# LiF sample EOS (3rd-order Birch-Murnaghan, Lee et al. 2026 JPCS)
_LIF_K0  = 73.3   # GPa, bulk modulus
_LIF_K0P = 3.97   # K0', pressure derivative of bulk modulus

# KCl pressure medium EOS (3rd-order Birch-Murnaghan, Chidester et al. 2021 PRB 104 094107)
_KCL_K0  = 24.0   # GPa, bulk modulus
_KCL_K0P = 4.56   # K0', pressure derivative of bulk modulus

# Ambient refractive index of pressure media (Li 1976, refractiveindex.info)
def _n_kcl(wl_nm):
    """KCl refractive index at ambient P (Li 1976 Sellmeier). wl_nm in nm."""
    lam2 = (wl_nm / 1000.0) ** 2  # µm²
    n2 = (1 + 0.26486
          + 0.30523 * lam2 / (lam2 - 0.100**2)
          + 0.41620 * lam2 / (lam2 - 0.131**2)
          + 0.18870 * lam2 / (lam2 - 0.162**2)
          + 2.6200  * lam2 / (lam2 - 70.42**2))
    return np.sqrt(np.clip(n2, 1.0, None))

def _n_lif(wl_nm):
    """LiF refractive index at ambient P (Li 1976 Sellmeier). wl_nm in nm."""
    lam2 = (wl_nm / 1000.0) ** 2
    n2 = 1 + 0.92549 * lam2 / (lam2 - 0.07376**2) + 6.96747 * lam2 / (lam2 - 32.790**2)
    return np.sqrt(np.clip(n2, 1.0, None))

def _n_air(wl_nm):
    """Air refractive index (~1.0003, effectively non-dispersive over vis/NIR).
    Used for an air-medium reference line; there is no high-pressure EOS for air."""
    return np.full_like(np.asarray(wl_nm, float), 1.000273)

_AMBIENT_N_FUNC = {'KCl': _n_kcl, 'LiF': _n_lif, 'air': _n_air}

def _ambient_n_stats(material, wn_lo_nm1=9000e-7, wn_hi_nm1=21500e-7, npts=200):
    """Compute ambient n statistics over a wavenumber range.

    Returns dict with n_mean, n_min, n_max, wl_nm (array), n_arr (array),
    or None if material is not recognized.
    """
    func = _AMBIENT_N_FUNC.get(material)
    if func is None:
        return None
    wl_nm = np.linspace(1.0 / wn_hi_nm1, 1.0 / wn_lo_nm1, npts)
    n_arr = func(wl_nm)
    return dict(n_mean=float(np.mean(n_arr)), n_min=float(np.min(n_arr)),
                n_max=float(np.max(n_arr)), wl_nm=wl_nm, n_arr=n_arr)


def _diamond_n_stats(wn_lo_nm1=9000e-7, wn_hi_nm1=21500e-7, npts=200):
    """Compute diamond n statistics over a wavenumber range.

    Uses current DIAMOND_PRESSURE_GPA global for pressure-dependent models.
    Returns dict with n_mean, n_min, n_max.
    """
    wl_nm = np.linspace(1.0 / wn_hi_nm1, 1.0 / wn_lo_nm1, npts)
    n_arr = n_diamond(wl_nm)
    return dict(n_mean=float(np.mean(n_arr)), n_min=float(np.min(n_arr)),
                n_max=float(np.max(n_arr)))


def _vinet_density(P_gpa, K0=_DIAMOND_K0, K0p=_DIAMOND_K0P, rho0=_DIAMOND_RHO0):
    """Diamond density at pressure P via Vinet EOS (Dewaele et al. 2008).

    Vinet: P = 3 K0 x⁻² (1-x) exp[η(1-x)],  η = 1.5(K0'-1),  x = (V/V0)^(1/3).
    Returns ρ(P) = ρ0 / x³.
    """
    if P_gpa <= 0:
        return rho0
    from scipy.optimize import brentq
    eta = 1.5 * (K0p - 1.0)
    def _vinet_residual(x):
        return 3.0 * K0 * x**(-2) * (1.0 - x) * np.exp(eta * (1.0 - x)) - P_gpa
    x_sol = brentq(_vinet_residual, 0.3, 1.0)  # x = (V/V0)^(1/3), between 0.3 and 1
    return rho0 / x_sol**3


def _bm3_v_ratio(P_gpa, K0, K0p):
    """V/V₀ at pressure P via 3rd-order Birch-Murnaghan EOS."""
    if P_gpa <= 0:
        return 1.0
    from scipy.optimize import brentq
    def _bm3(x):  # x = V₀/V
        f = 0.5 * (x**(2.0/3.0) - 1.0)
        return 3.0 * K0 * f * (1.0 + 2.0*f)**2.5 * (1.0 + 1.5*(K0p - 4.0)*f) - P_gpa
    x_sol = brentq(_bm3, 1.0, 5.0)
    return 1.0 / x_sol  # V/V₀


def _bm3_P_from_v_ratio(v_ratio, K0, K0p):
    """Pressure (GPa) from V/V₀ via 3rd-order Birch-Murnaghan EOS."""
    x = 1.0 / v_ratio  # V₀/V
    f = 0.5 * (x**(2.0/3.0) - 1.0)
    return 3.0 * K0 * f * (1.0 + 2.0*f)**2.5 * (1.0 + 1.5*(K0p - 4.0)*f)


# LiF: density & refractive index from Spataru, Shulenburger, Benedict 2015
# (PRB 92 245117).  Density (g/cc), n.  Convert density → pressure via BM3
# using LiF ρ₀ = 2.640 g/cc.
_LIF_RHO0 = 2.640
_LIF_SPATARU_RHO_N = [
    (2.643, 1.423),
    (4.118, 1.477),
    (4.888, 1.502),
    (5.470, 1.519),
    (5.954, 1.530),
    (6.383, 1.542),
]

# Hawreliak, Winey, Gupta 2024 Lorentz-Lorenz strain polarizability parameter
# α/α₀ = (V/V₀)^Λ, Λ = 0.73 ± 0.02
_LIF_HAWRELIAK_LAMBDA = 0.73
_LIF_HAWRELIAK_LAMBDA_ERR = 0.02


def _lif_n_lorentz_lorenz(P_gpa, n0, Lambda=_LIF_HAWRELIAK_LAMBDA):
    """LiF refractive index at pressure P via the Lorentz-Lorenz model with
    strain polarizability α/α₀ = (V/V₀)^Λ (Hawreliak et al. 2024).

    Parameters
    ----------
    P_gpa : array_like
        Pressure in GPa.
    n0 : float
        Ambient refractive index.
    Lambda : float
        Strain polarizability parameter.
    """
    P_arr = np.atleast_1d(np.asarray(P_gpa, dtype=float))
    v_ratios = np.array([_bm3_v_ratio(p, _LIF_K0, _LIF_K0P) for p in P_arr])
    f0 = (n0**2 - 1) / (n0**2 + 2)
    # f(n)/f(n0) = (α/V) / (α₀/V₀) = (V/V₀)^(Λ-1)
    f_n = f0 * v_ratios**(Lambda - 1.0)
    f_n = np.clip(f_n, 0, 0.9999)
    n_sq = (2 * f_n + 1) / (1 - f_n)
    return np.sqrt(np.clip(n_sq, 1.0, None))


# KCl: refractive index vs pressure from Proctor et al. 2024 (Phys. Fluids).
# Pressure (GPa), n.  Fig. 4(c) raw data and Lorentz-Lorenz fit values.
_KCL_PROCTOR_RAW = [
    (0.527, 1.607), (0.617, 1.545), (0.845, 1.558), (1.377, 1.507),
    (1.776, 1.666), (3.685, 1.598), (4.217, 1.599), (4.407, 1.706),
    (4.929, 1.721), (5.129, 1.641), (5.442, 1.592), (5.794, 1.600),
    (6.278, 1.658), (6.919, 1.911),
]
_KCL_PROCTOR_LL = [
    (0.527, 1.484), (0.617, 1.475), (0.845, 1.486), (1.377, 1.501),
    (1.776, 1.538), (1.919, 1.521), (3.685, 1.648), (4.217, 1.663),
    (4.407, 1.699), (4.920, 1.707), (5.129, 1.709), (5.442, 1.702),
    (5.803, 1.702), (6.278, 1.720), (6.910, 1.792),
]


# ---------------------------------------------------------------------------
# Argon pressure medium: n(P, λ) from an EOS + a one-electron dielectric model.
#
# Two papers chained together:
#   (1) Dewaele et al., Sci. Rep. 11, 15192 (2021), Eqs. (2)-(5) + Table 2.
#       Quasi-harmonic Mie-Grüneisen-Debye EOS for fcc Ar gives P(V, T); we
#       invert it numerically for V at the sample pressure, then ρ = M/(N_A·V).
#   (2) Grimsditch, Loubeyre & Polian, PRB 33, 7192 (1986), Eqs. (3)-(4).
#       A Clausius-Mossotti / one-electron form giving n from ρ and photon
#       energy E, via a density-dependent band gap E_b(ρ).
#
# NOTE on Eq. (3).  As printed it reads
#     3(n²-1)/(n²+2) = 5.4/(E_b²-E²) + 3.125e-4
# which taken literally gives n ≈ 1.007 instead of the ~1.2-1.6 of the paper's own
# Table I, and is nearly flat in ρ.  The omission is a leading factor A·ρ on the
# right-hand side, made explicit in the primary source that Grimsditch's Eq. (3)
# condenses — Itié & Le Toullec, J. Phys. Colloques 45, C8-53 (1984), their Eq. (3):
#     ε₁(E,ρ) − 1 = A·ρ·[f_b/(E_b²−E²) + f_c/(E_c²−E²)],   A = 4πℏ²N_a e²/m_e
# with ε₁ − 1 = 3(n²−1)/(n²+2) (their Eq. 4, Clausius-Mossotti).  So the printed
# "5.4" is NOT an error: it is f_b, the outer-shell oscillator strength.
#
# A is not a constant of nature in its own right — it is shorthand for a product of
# ordinary physical constants (as R = N_a·k_B is), so it is spelled out from CODATA
# values in the code rather than hardcoded:
#     A = 4πℏ²N_a e²/m_e = 830.358 eV²·cm³/mol
# Itié's ρ is MOLAR (mol/cm³) while Grimsditch's Table I tabulates MASS density
# (g/cm³), so for argon the working coefficient is A/M_Ar with M_Ar = 39.948 g/mol:
#     A/M_Ar = 20.7860 eV²·cm³/g
#
# PROVENANCE of every constant used below — "computed" means from physical constants,
# "fitted" means the cited authors fitted it to their own measurements:
#   A                          computed (CODATA)
#   f_b = 5.4                  fitted — Itié & Le Toullec, to low-T xenon n(ρ,E)
#   3.125e-4                   fitted — Grimsditch, argon core term (NOT Itié's xenon
#                              f_c/(E_c²−E²) ≈ 1.4e-3, which fits argon ~30× worse)
#   E_b(ρ) coefficients        fitted — Grimsditch, an explicitly "empiric law"
#   V₀ K₀ K₀′ θ_D0 γ₀ (EOS)    fitted — Dewaele et al., to X-ray P–V data
#   P_melt(T) coefficients     Datchi 2000 melting curve (via Jia 2008 Eq. 3)
#   liquid n(P) cubic          measured — Lallemand & Vidal 1977, via Grimsditch Table I
#                              (see _n_argon_liquid / the liquid-branch block below)
# So the model is not parameter-free — it is built from OTHER papers' published fits,
# with nothing refitted to the data it is checked against below.  (An earlier version
# of this code used a coefficient fitted here to Table I itself; that was circular and
# has been removed.)
#
# VERIFICATION — nothing below is tuned to the table it is compared with:
#   * A reproduces Itié's own xenon table to ≤0.0026 in n, using their published
#     f_b = 5.4, E_b0 = 12.33 eV, E₁ = 0.381 eV, β = 1.8.
#   * For argon, A/M_Ar with the printed f_b = 5.4 and 3.125e-4 reproduces Table I
#     to ≤0.0024 (rms 0.0007), below its 3-decimal precision.  Fitting f_b freely
#     against argon returns 5.3990 — recovering the published 5.4 to three figures,
#     which is the strongest single check that Eq. (3) is right as printed.
#   * Chained to the Dewaele EOS (which independently matches Grimsditch's tabulated
#     ρ to ~1%), the full P → n path reproduces Table I to ≤0.0053 (rms 0.0027) on
#     the solid branch over 2.0-33.6 GPa.
# Checked against a 14-row sample of Table I spanning ρ = 1.03-3.94 g/cm³; the
# remaining ~84 rows have not been checked.
_AR_V0     = 38.0      # Å³/atom, ambient-P 0 K atomic volume (Dewaele Table 2)
_AR_K0     = 2.65      # GPa, bulk modulus at ambient P, 0 K
_AR_K0P    = 7.423     # K0'
_AR_THETA0 = 93.3      # K, Debye temperature at low T / ambient P
_AR_GAMMA_A = 2.20     # γ(V) = 2.20·(V/V0) + 0.5   (Dewaele Eq. 4)
_AR_GAMMA_B = 0.5
_AR_M      = 39.948    # g/mol, molar mass (IUPAC)
_AR_T_REF  = 296.0     # K, room temperature of the Dewaele 296 K isotherm
# --- Eq. (3) constants -----------------------------------------------------
# "A" is not a measured constant of its own: it is shorthand for a product of ordinary
# physical constants, A = 4πℏ²N_a e²/m_e, the way R = N_a·k_B is shorthand.  So it is
# spelled out from CODATA 2018 values here rather than hardcoded as a literal, which
# keeps it checkable and visibly distinct from the FITTED constants below.
# Unit note: the paper works in Gaussian units, where 4πe²(Gaussian) → e²/ε₀ in SI.
_CODATA_HBAR  = 1.054571817e-34   # J·s
_CODATA_E     = 1.602176634e-19   # C (also the J→eV conversion factor)
_CODATA_ME    = 9.1093837015e-31  # kg
_CODATA_NA    = 6.02214076e23     # 1/mol
_CODATA_EPS0  = 8.8541878128e-12  # F/m
# A in J²·m³/mol, then → eV²·cm³/mol:  /e² converts J²→eV², ×1e6 converts m³→cm³.
_AR_A_EV2_CM3 = (_CODATA_HBAR ** 2 * _CODATA_NA * _CODATA_E ** 2
                 / (_CODATA_ME * _CODATA_EPS0)) / _CODATA_E ** 2 * 1e6   # = 830.358
# Fitted (not computed) constants — see the provenance table above.
_AR_FB     = 5.4           # outer-shell oscillator strength (the "5.4" of Eq. 3)
_AR_GRIM_C2 = 3.125e-4     # additive core-electron term of Eq. (3), as printed
# Working coefficient for MASS density in g/cm³ (Grimsditch's Table I convention).
_AR_A_MASS = _AR_A_EV2_CM3 / _AR_M    # eV² cm³/g = 20.7860
# --- Melting curve (liquid/solid phase boundary) ---------------------------
# fcc Ar crystallisation pressure vs temperature, the Datchi melting curve:
#     P_melt(T) = 2.172e-4·T^1.556 − 0.21   (GPa, T in K)  →  1.311 GPa at 296 K.
# Primary: Datchi, Loubeyre & LeToullec, PRB 61, 6535 (2000); the coefficients here are
# quoted from Jia et al., J. Chem. Phys. 129, 154503 (2008), Eq. (3) — a second-hand
# transcription (Datchi 2000 not consulted directly; the same ref is already cited for
# the diamond EOS). This replaces the former hardcoded _AR_P_MIN = 1.4 and the Chen
# _AR_CHEN_PMIN = 1.3, which were arbitrary round thresholds rather than a phase boundary.
_AR_MELT_A   = 2.172e-4   # GPa·K^-EXP
_AR_MELT_EXP = 1.556
_AR_MELT_B   = 0.21       # GPa


def _ar_p_melt(T=None):
    """fcc Ar melting pressure (GPa) at temperature T (K) via the Datchi curve."""
    if T is None:
        T = _AR_T_REF
    return _AR_MELT_A * float(T) ** _AR_MELT_EXP - _AR_MELT_B


# The solid-branch floor for every Ar model is now the melting pressure at room T, not an
# arbitrary threshold. Same symbol names retained so downstream references (p_floor of the
# volume-ratio helpers, _MEDIUM_SUBSOLID_P, model docs, GUI status) pick up the new value.
# Both Ar variants melt at the same P; the former split (1.4 vs 1.3) was not physical.
_AR_P_MIN      = _ar_p_melt()   # ≈ 1.311 GPa at 296 K
_AR_CHEN_PMIN  = _AR_P_MIN


# --- Liquid branch: n(P) below the melting curve ---------------------------
# Below melting, argon is liquid and no solid EOS applies. The liquid index is taken
# directly from a cubic fit to the LIQUID n column of Grimsditch Table I (its sub-melting
# rows, 21 points, P = 0.11–1.36 GPa) — no density, no dielectric model, no EOS.
#
# PROVENANCE. Grimsditch Table I's caption: n is "measured in the liquid (Ref. 16) and
# calculated in the solid using Eqs. (4) and (5)." So for the LIQUID rows n is measured,
# and Grimsditch Ref. 16 is Lallemand & Vidal, J. Chem. Phys. 66, 4776 (1977) — the
# origin of the liquid optical index. Lallemand's own argon data reach only ~0.89 GPa;
# Grimsditch's liquid rows extend to 1.36 GPa, so the 0.89–1.36 GPa part is Grimsditch's
# extension of Lallemand, not raw Lallemand data. These are used as the in-hand tabulated
# optical liquid n, credited to Lallemand via Grimsditch Table I — NOT computed from the
# Itié/Grimsditch dielectric model (that applies only to the solid rows).
#
# The coefficients are numpy.polyfit(P, n, 3) over those 21 rows (rms 0.0027, max 0.0047),
# computed once and frozen here so there is no runtime fit.
# Cross-checks (not used by the model): Jia et al. 2008 Eq. (6) at Grimsditch's tabulated
# ρ reproduces this liquid n to ≤0.008; Lallemand's √ε_static sits ~0.005 below it
# (static- vs optical-frequency index).
_AR_LIQUID_N_COEFFS = (0.095703, -0.298537, 0.362537, 1.136303)  # high→low, for np.polyval
_AR_LIQUID_P_LO = 0.11    # GPa, lowest Grimsditch liquid row (below → gas tail)
_AR_GAS_N       = 1.0     # n of argon gas as P → 0 (tail endpoint)


def _n_argon_liquid(P_gpa):
    """Optical n of LIQUID argon at pressure P (GPa), shared by every Ar medium model.

    0.11 ≤ P < P_melt: the frozen cubic fit to Grimsditch Table I's liquid n rows
    (measured index, Lallemand & Vidal 1977 via Grimsditch — see the block above).
    0 ≤ P < 0.11: a short linear tail from n(0.11) down to gas n ≈ 1.0 at P = 0 (argon is
    gas there; the cubic must not be extrapolated). Scalar in/out."""
    P = float(P_gpa)
    if P <= 0.0:
        return _AR_GAS_N
    if P >= _AR_LIQUID_P_LO:
        return float(np.polyval(_AR_LIQUID_N_COEFFS, P))
    n_lo = float(np.polyval(_AR_LIQUID_N_COEFFS, _AR_LIQUID_P_LO))
    return _AR_GAS_N + (n_lo - _AR_GAS_N) * (P / _AR_LIQUID_P_LO)


def _ar_debye_D(y):
    """Debye function D(y) = (3/y³)∫₀^y t³/(eᵗ-1) dt, used by the MGD thermal term."""
    if y < 1e-6:
        return 1.0
    if y > 30.0:                      # high-y limit; integral → π⁴/15
        return 3.0 * (np.pi ** 4 / 15.0) / y ** 3
    from scipy.integrate import quad
    return 3.0 / y ** 3 * quad(lambda t: t ** 3 / np.expm1(t), 0.0, y)[0]


def _ar_pressure(x, T=_AR_T_REF):
    """Total pressure (GPa) of fcc Ar at x = V/V₀ and temperature T.

    P(V,T) = P₀(V) + P_th(V,T): Rydberg-Vinet static term (Dewaele Eq. 2) plus
    the quasi-harmonic Mie-Grüneisen-Debye thermal term (Eq. 3), with γ(V) and
    θ_D(V) from Eqs. (4) and (5).  Zero-point pressure is neglected, as there.
    """
    R_GAS = 8.314462618            # J/(mol·K)
    N_AV = 6.02214076e23
    p0 = (3.0 * _AR_K0 * (1.0 - x ** (1.0 / 3.0)) * x ** (-2.0 / 3.0)
          * np.exp(1.5 * (_AR_K0P - 1.0) * (1.0 - x ** (1.0 / 3.0))))
    if T <= 0:
        return p0
    theta = _AR_THETA0 * np.sqrt(1.0 / x) * np.exp(_AR_GAMMA_A * (1.0 - x))
    gamma = _AR_GAMMA_A * x + _AR_GAMMA_B
    v_m3mol = x * _AR_V0 * 1e-30 * N_AV        # Å³/atom → m³/mol
    p_th = 3.0 * gamma * R_GAS * T / v_m3mol * _ar_debye_D(theta / T) / 1e9
    return p0 + p_th


def _ar_density(P_gpa, T=_AR_T_REF):
    """fcc Ar density (g/cm³) at pressure P via the Dewaele MGD EOS.

    Inverts P(V,T) for V.  At 296 K the thermal term makes P(x) non-monotonic
    below ~0.78 GPa (argon is fluid there), so this is only called for
    P ≥ _AR_P_MIN; callers handle the sub-solid range separately.
    """
    from scipy.optimize import brentq
    N_AV = 6.02214076e23
    x = brentq(lambda xx: _ar_pressure(xx, T) - float(P_gpa), 0.15, 3.0)
    return _AR_M / (x * _AR_V0 * 1e-24 * N_AV)


def _n_argon(P_gpa, wl_nm, T=_AR_T_REF):
    """Refractive index of argon at pressure P (GPa) and wavelength wl_nm.

    Solid branch (P ≥ P_melt): Dewaele MGD EOS → ρ(P), then Grimsditch Eqs. (3)-(4)
    → n(ρ, E). Liquid branch (P < P_melt): the shared measured liquid n(P) from
    _n_argon_liquid (Lallemand via Grimsditch — see that helper). The liquid/solid
    boundary is the Datchi melting curve _ar_p_melt(T); n steps by the physical
    volume-of-melting difference there (not smoothed). Scalar in, scalar out.
    """
    P = float(P_gpa)
    wl = np.asarray(wl_nm, dtype=float)

    def _n_solid(p):
        rho = _ar_density(p, T)                   # g/cm³
        E = 1239.84193 / wl                       # eV, photon energy (hc in eV·nm)
        E_b = 19.23 + 0.381 * np.abs(0.9107 * rho - 1.0) ** 1.8   # Grimsditch Eq. (4)
        # ε₁ − 1 = A·ρ·[f_b/(E_b²−E²) + core], and ε₁ − 1 = 3(n²−1)/(n²+2).
        eps_m1 = _AR_A_MASS * rho * (_AR_FB / (E_b ** 2 - E ** 2) + _AR_GRIM_C2)
        lhs = np.clip(eps_m1 / 3.0, 0.0, 0.9999)
        return np.sqrt((1.0 + 2.0 * lhs) / (1.0 - lhs))

    if P >= _ar_p_melt(T):
        return float(np.mean(_n_solid(P)))
    return _n_argon_liquid(P)


# ---------------------------------------------------------------------------
# Constant Lorentz-Lorenz (LL) reconstructions of argon n(P).
#
# An alternative to the Grimsditch dielectric model of _n_argon above. Rather
# than a density-dependent band gap, these hold the molar Lorentz-Lorenz
# refractivity fixed:
#     LL = (1/ρ_molar)·(n²−1)/(n²+2)   [cm³/mol]
# fitted (averaged) over 19 digitized (P, n) points, then inverted:
#     CM = LL·ρ_molar,   n = √((1 + 2·CM)/(1 − CM)).
# Being a single averaged constant, the reconstruction is wavelength-INDEPENDENT
# (the wl_nm argument is accepted only for a common medium-model signature).
#
# The two variants differ ONLY in which EOS turns P into the density used both
# to fit LL and to reconstruct n — hence the ~6 % gap in the fitted constant:
#   ArChen  — Chen et al., PRB 81, 144110 (2010): 3rd-order Birch-Murnaghan in
#             Eulerian finite strain, referenced at a FINITE P_ref = 2 GPa
#             (K_ref = 15.1 GPa, K_ref' = 5.4, ρ_ref = 2.18 g/cm³).
#   ArChenD — same LL machinery, but density from the Dewaele 2021 MGD EOS
#             (_ar_density, the same P→ρ used by _n_argon).
# Fitted LL constants and solid-branch thresholds are per the digitization run
# (constant_LL_parameters.csv); below threshold n is a liquid-branch placeholder
# linearly ramped from n = 1.2 at 0 GPa, matching _n_argon's continuity trick.
_AR_LL_DEWAELE = 4.4068     # cm³/mol, constant LL fitted on Dewaele-2021 densities
_AR_LL_CHEN    = 4.6616     # cm³/mol, constant LL fitted on Chen-2010 densities
# Chen 2010 BM3 (Eulerian) reference state at 2 GPa.
_AR_CHEN_PREF   = 2.0       # GPa
_AR_CHEN_KREF   = 15.1      # GPa, K at P_ref
_AR_CHEN_KREFP  = 5.4       # K' at P_ref
_AR_CHEN_RHOREF = 2.18      # g/cm³, ρ at P_ref
# (_AR_CHEN_PMIN is defined above near the melting curve = _ar_p_melt(); the Chen model
#  melts at the same room-T pressure as the others — the former 1.3 GPa was arbitrary.)


def _ar_density_chen(P_gpa):
    """fcc Ar mass density (g/cm³) at pressure P via the Chen 2010 BM3 EOS.

    3rd-order Birch-Murnaghan referenced at P_ref = 2 GPa. The BM3 P(V) polynomial is
    the SAME one as the P=0-referenced _bm3_P_from_v_ratio; we reuse it (single source of
    the formula, no re-stated coefficients) with the compression ratio taken relative to
    the 2 GPa reference and P_ref added on:
        η = V_ref/V = ρ/ρ_ref  (the ratio _bm3_P_from_v_ratio calls V₀/V internally),
        P(η) = P_ref + _bm3_P_from_v_ratio(1/η, K_ref, K_ref').
    Inverted numerically for η, then ρ = ρ_ref·η. Reproduces the source anchors
    ρ(1.3 GPa) ≈ 2.066 g/cm³ and ρ(25 GPa) ≈ 3.42 g/cm³. Meaningful on the solid branch
    (P ≥ _AR_CHEN_PMIN); callers gate on that."""
    from scipy.optimize import brentq

    def _P_of_eta(eta):
        # _bm3_P_from_v_ratio takes v_ratio = V/V_ref = 1/η and forms V_ref/V = η itself.
        return _AR_CHEN_PREF + _bm3_P_from_v_ratio(1.0 / eta, _AR_CHEN_KREF, _AR_CHEN_KREFP)

    # P(η) is monotonic in η over the physical range; bracket from mild expansion
    # (η=0.5, P well below the solid branch) to strong compression (η=3).
    eta = brentq(lambda e: _P_of_eta(e) - float(P_gpa), 0.5, 3.0)
    return _AR_CHEN_RHOREF * eta


def _n_argon_LL(P_gpa, rho_g_cm3, LL_cm3_mol, p_min):
    """Argon n at pressure P from a constant molar Lorentz-Lorenz refractivity.

    Solid branch (P ≥ p_min): ρ_molar = ρ_mass/M_Ar, CM = LL·ρ_molar,
    n = √((1+2CM)/(1−CM)). Below p_min (the melting pressure): the SHARED measured
    liquid n(P) from _n_argon_liquid — identical for every Ar model, since the liquid
    does not depend on which solid EOS is chosen. n steps by whatever this model's solid
    branch gives at p_min (not smoothed); the Chen solid models sit well above the
    measured liquid there. `rho_g_cm3` is a callable P→ρ (Chen or Dewaele). Scalar in/out."""
    def _n_solid(p):
        rho_molar = rho_g_cm3(p) / _AR_M          # mol/cm³
        cm = LL_cm3_mol * rho_molar
        cm = float(np.clip(cm, 0.0, 0.9999))
        return np.sqrt((1.0 + 2.0 * cm) / (1.0 - cm))

    P = float(P_gpa)
    if P >= p_min:
        return _n_solid(P)
    return _n_argon_liquid(P)


def _n_argon_chen(P_gpa, wl_nm, T=_AR_T_REF):
    """Argon n(P): constant-LL model with density from the Chen 2010 BM3 EOS.
    Wavelength-independent (LL is a single constant); wl_nm/T unused, kept for a
    uniform medium-model signature."""
    return _n_argon_LL(P_gpa, _ar_density_chen, _AR_LL_CHEN, _AR_CHEN_PMIN)


def _n_argon_chenD(P_gpa, wl_nm, T=_AR_T_REF):
    """Argon n(P): constant-LL model with density from the Dewaele 2021 MGD EOS.
    Same LL machinery as _n_argon_chen but a different P→ρ, and a different
    fitted LL constant. Wavelength-independent; wl_nm passed through unused."""
    return _n_argon_LL(P_gpa, lambda p: _ar_density(p, T),
                       _AR_LL_DEWAELE, _AR_P_MIN)


def _ar_volume(P_gpa, T=_AR_T_REF):
    """fcc Ar atomic volume V (Å³/atom) at pressure P via the Dewaele 2021 MGD EOS.

    Same inversion of P(V,T) as _ar_density, but returns V = x·V₀ directly rather
    than converting to mass density — the L-vs-pressure overlay needs V, not ρ."""
    from scipy.optimize import brentq
    x = brentq(lambda xx: _ar_pressure(xx, T) - float(P_gpa), 0.15, 3.0)
    return x * _AR_V0


def _ar_volume_ratio(P_gpa, P_anchor, T=_AR_T_REF):
    """fcc-Ar volume ratio V(P)/V(P_anchor) via the Dewaele 2021 MGD EOS. Valid on the solid branch
    (P ≥ _AR_P_MIN), which the caller enforces."""
    return _ar_volume(P_gpa, T) / _ar_volume(P_anchor, T)


def _ar_volume_ratio_chen(P_gpa, P_anchor):
    """fcc-Ar volume ratio V(P)/V(P_anchor) via the Chen 2010 BM3 EOS, from the density (V ∝ 1/ρ):
    ρ_chen(P_anchor)/ρ_chen(P). Valid on the solid branch (P ≥ _AR_CHEN_PMIN)."""
    return _ar_density_chen(P_anchor) / _ar_density_chen(P_gpa)


# (Mg,Fe)SiO₃ perovskite sample EOS — Dorfman et al., EPSL 361 (2013) 249, Table 2,
# "This work" Fe#74 row (3rd-order Birch-Murnaghan). Only K₀ and K₀′ are needed: the volume RATIO
# V(P)/V(P_anchor) cancels V₀ (= 166.7 Å³, unused here). The published fit was constrained to
# 69-107 GPa; anchoring below that extrapolates outside that window.
_PV_FE74_K0  = 271.0   # GPa
_PV_FE74_K0P = 4.0     # K0' (fixed in the published fit)


def _bm3_volume_ratio(P_gpa, P_anchor, K0, K0p):
    """Volume ratio V(P)/V(P_anchor) for a 3rd-order Birch-Murnaghan material (V₀ cancels, so only
    K₀, K₀′ matter)."""
    return _bm3_v_ratio(P_gpa, K0, K0p) / _bm3_v_ratio(P_anchor, K0, K0p)


def _vinet_volume_ratio(P_gpa, P_anchor, K0, K0p):
    """Volume ratio V(P)/V(P_anchor) for a Vinet material, from the density (V ∝ 1/ρ)."""
    return _vinet_density(P_anchor, K0, K0p, 1.0) / _vinet_density(P_gpa, K0, K0p, 1.0)


# EoS registry for the results-plot overlays. Each 'fn' is a pure EoS returning the VOLUME RATIO
# V(P)/V(P_anchor); the caller turns that into a thickness via y = y_anchor·ratio^(1/3) (isotropic
# compression), so the thickness step is not baked into the EoS. 'p_floor' is the pressure below
# which the EoS has no valid solution. Materials filling the gap (Ar/KCl medium, perovskite/LiF
# sample) are the physical fits; diamond (anvil) / rhenium (gasket) are offered too but aren't gap
# materials. BM3/Vinet models bind K₀/K₀′ via a small named closure (no functools).
def _mk_bm3(K0, K0p):
    def _fn(P, Pa):
        return _bm3_volume_ratio(P, Pa, K0, K0p)
    return _fn


def _mk_vinet(K0, K0p):
    def _fn(P, Pa):
        return _vinet_volume_ratio(P, Pa, K0, K0p)
    return _fn


_EOS_NONE = 'None'
_EOS_MODELS = {
    'Ar (Dewaele)':    {'fn': _ar_volume_ratio,      'p_floor': _AR_P_MIN},
    'Ar (Chen)':       {'fn': _ar_volume_ratio_chen, 'p_floor': _AR_CHEN_PMIN},
    'KCl (Chidester)': {'fn': _mk_bm3(_KCL_K0, _KCL_K0P), 'p_floor': 1e-9},
    'Fe#74 (Dorfman)': {'fn': _mk_bm3(_PV_FE74_K0, _PV_FE74_K0P), 'p_floor': 1e-9},
    'LiF (Lee)':       {'fn': _mk_bm3(_LIF_K0, _LIF_K0P), 'p_floor': 1e-9},
    'Diamond':         {'fn': _mk_vinet(_DIAMOND_K0, _DIAMOND_K0P), 'p_floor': 1e-9},
    'Rhenium':         {'fn': _mk_bm3(_RE_K0, _RE_K0P), 'p_floor': 1e-9},
}
# Material model (from the medium/layer2 dropdown) → the EoS that panel's dropdown defaults to.
# Ar-family media default to their matching Ar EoS; materials with no volume EoS (air, manual/Other)
# → None.
_MATERIAL_EOS = {'Ar': 'Ar (Dewaele)', 'ArChen': 'Ar (Chen)', 'ArChenD': 'Ar (Dewaele)'}


def _n_air_of_P(P_gpa, wl_nm):
    """Air refractive index as a medium model. Pressure-independent (a leaked cell is at ~ambient,
    and air is effectively non-dispersive over the fringe window), so P is ignored — the wrapper
    just gives _n_air a (P, wl) signature so it registers like the other media models. Used e.g.
    for decompression points where the pressure medium has leaked out and air fills the gap."""
    return float(np.mean(_n_air(wl_nm)))


# Media with a functional n(P) model available to the GUI dropdown.  Values are
# callables (P_gpa, wl_nm) -> n.  '(manual)' is handled separately as the
# no-model case; media whose only data is digitized points (e.g. KCl above) are
# deliberately excluded so the dropdown never implies a model that isn't there.
_MEDIUM_N_OF_P = {'Ar': _n_argon,
                  'ArChen': _n_argon_chen,      # constant-LL, Chen-2010 density
                  'ArChenD': _n_argon_chenD,    # constant-LL, Dewaele-2021 density
                  'air': _n_air_of_P}           # ~1.0003, pressure-independent (leaked cell)
# Solid-branch threshold per Ar model — below it n(P) is a liquid-branch ramp, so
# the status readout can flag "(sub-solid ramp)". Each model uses its source's range.
_MEDIUM_SUBSOLID_P = {'Ar': _AR_P_MIN, 'ArChen': _AR_CHEN_PMIN, 'ArChenD': _AR_P_MIN}
_MEDIUM_MANUAL = 'Other'        # dropdown sentinel: no model, user types the name and n


# ---------------------------------------------------------------------------
# Model documentation, one entry per material, surfaced in the GUI.
#
# Single source for both the hover tooltips and the View → Refractive index models window, so the
# equations/constants/references shown to the user cannot drift from the code:
# every numeric value below is interpolated from the same module constants the
# models actually use.
#
#   'summary'  one line — what the model gives you (used in the slim tooltip)
#   'equations'/'constants'/'refs'/'notes'  full detail (used in the info window)

# Shared liquid-branch documentation, common to all three Ar models (the liquid n(P) is
# identical across them). Spliced into each model's 'notes' and 'refs'.
_MODEL_DOC_LIQUID_NOTE = [
    'Liquid branch (P < P_melt), shared by every Ar model:',
    '  n(P) is a cubic fit to the LIQUID n column of Grimsditch Table I (21 rows,',
    '  0.11–1.36 GPa; rms 0.0027). Grimsditch\'s caption marks that column "measured',
    '  in the liquid (Ref. 16)"; Ref. 16 is Lallemand & Vidal 1977 — the measured',
    '  optical index. (Lallemand\'s own data reach ~0.89 GPa; the 0.89–1.36 GPa part is',
    '  Grimsditch\'s extension.) No density, no dielectric model, no EOS on this branch.',
    '  Below 0.11 GPa (gas): a short linear tail to n → 1.0 at P = 0.',
    '  The liquid/solid boundary is the Datchi melting curve (Jia 2008 Eq. 3).',
]
_MODEL_DOC_LIQUID_REFS = [
    'Liquid n (P < P_melt) — Lallemand & Vidal, J. Chem. Phys. 66, 4776 (1977),',
    '    via the liquid n column of Grimsditch Table I (Grimsditch Ref. 16).',
    'Melting curve — Datchi, Loubeyre & LeToullec, PRB 61, 6535 (2000),',
    '    coefficients quoted from Jia et al., J. Chem. Phys. 129, 154503 (2008), Eq. (3).',
]


def _model_doc_diamond():
    return {
        'title': 'Diamond (anvils) — n(P, λ)',
        'summary': 'Single-oscillator model with a pressure-shifted resonance.',
        'equations': [
            'n² − 1 = F₁ / (ω₁² − ω²)',
            'resonance:  ω₁(P) = ω₀ + K·P',
            'strength:   F₁(P) = C·ω₁(P)·ρ(P),   C = F₁(0) / (ω₀·ρ₀)',
        ],
        'constants': [
            f'ω₀     = {_DIAMOND_W0:.0f} cm⁻¹',
            f'F₁(0)  = {_DIAMOND_F1_0:.3g} (cm⁻¹)²',
            f'K      = dω₁/dP = {_DIAMOND_K:.0f} cm⁻¹/GPa',
            f'ρ(P)   : Vinet EOS, V₀ = {_DIAMOND_V0:.4f} Å³/atom, '
            f'K₀ = {_DIAMOND_K0:.1f} GPa, K₀′ = {_DIAMOND_K0P:.2f}',
            f'ρ₀     = {_DIAMOND_RHO0:.4f} g/cm³ (from M_C = 12.011 g/mol, IUPAC)',
            f'ambient constant model: n = {N_DIAMOND_CONST:g}',
        ],
        'refs': [
            'ω₀, F₁(0) — Eggert, Goettel & Silvera, EPL 11, 775 (1990); single-oscillator',
            '    fit to the ambient n(λ) of Edwards & Ochoa (1981).',
            'K — Eremets et al., High Press. Res. 9, 347 (1992); n(P,λ) fringes to 40 GPa.',
            'Vinet EOS — Dewaele et al., PRB 77, 094106 (2008), Table III (XRD in Ne,',
            '    0–80 GPa, 298 K; K₀ via Brillouin isothermal conversion, Vogelgesang 1996).',
            'n = 2.4168 constant — Phillip & Taft (1964) at 589 nm.',
        ],
        'notes': [
            'Used directly by "calc n", independent of the batch --diamond-model setting.',
        ],
    }


def _model_doc_argon():
    return {
        'title': 'Argon (medium) — n(P, λ)',
        'summary': 'EOS gives ρ(P); a one-electron dielectric model gives n(ρ, E).',
        'equations': [
            'ρ(P):  P(V,T) = P₀(V) + P_th(V,T), inverted numerically for V',
            '       P₀: Rydberg-Vinet;  P_th: quasi-harmonic Mie-Grüneisen-Debye',
            '       γ(V) = 2.20·(V/V₀) + 0.5,   θ_D(V) = 93.3·√(V₀/V)·exp[2.20(1−V/V₀)]',
            '',
            'n(ρ,E):  3(n²−1)/(n²+2) = ε₁ − 1 = A·ρ·[f_b/(E_b²−E²) + 3.125×10⁻⁴]',
            '         E_b = 19.23 + 0.381·|0.9107·ρ − 1|^1.8',
            '',
            f'Liquid (P < P_melt = {_ar_p_melt():.3f} GPa at 296 K): measured n(P), see below.',
        ],
        'constants': [
            f'EOS: V₀ = {_AR_V0:g} Å³/at, K₀ = {_AR_K0:g} GPa, K₀′ = {_AR_K0P:g},',
            f'     θ_D0 = {_AR_THETA0:g} K, γ₀ = 2.7,  M = {_AR_M:g} g/mol',
            f'A    = 4πℏ²N_a e²/m_e = {_AR_A_EV2_CM3:.3f} eV² cm³/mol  (from CODATA values)',
            f'A/M  = {_AR_A_MASS:.4f} eV² cm³/g   (for ρ in g/cm³)',
            f'f_b  = {_AR_FB:g}   (outer-shell oscillator strength, Itié & Le Toullec)',
            f'core = {_AR_GRIM_C2:g}   (core-electron term, Grimsditch Eq. 3)',
        ],
        'refs': [
            'EOS — Dewaele, Rosa, Guignot et al., Sci. Rep. 11, 15192 (2021),',
            '    Eqs. (2)–(5) and Table 2.',
            'n(ρ,E) — Grimsditch, Loubeyre & Polian, PRB 33, 7192 (1986), Eqs. (3)–(4).',
            'A·ρ prefactor — Itié & Le Toullec, J. Phys. Colloques 45, C8-53 (1984),',
            '    Eqs. (3)–(4). Cited by Grimsditch as the source of this model.',
        ] + _MODEL_DOC_LIQUID_REFS,
        'notes': [
            'The A·ρ prefactor follows Itié & Le Toullec Eq. (3); Grimsditch Eq. (3) is',
            'written without it. A = 4πℏ²N_a e²/m_e is evaluated from CODATA values in',
            'the code. Itié\'s ρ is molar and Grimsditch\'s is mass density, so the code',
            'uses A/M_Ar.',
            '',
            'Agreement with published tables (solid branch):',
            '  n(ρ) vs Grimsditch Table I (98 rows): max 0.0047, rms 0.0009.',
            '  Full P→n chain, P ≥ P_melt (74 rows): max 0.0053.',
            '  n(ρ) vs Itié Table (xenon, 5 rows): max 0.0026.',
            '  Dewaele ρ(P) vs Grimsditch tabulated ρ: within 1.4%.',
            '',
            'Liquid branch (P < P_melt): the shared measured liquid n(P) — see the',
            'liquid-branch note common to all Ar models below.',
            '',
        ] + _MODEL_DOC_LIQUID_NOTE + [
            '',
            f'Melting step (Ar): n_liq → n_sol at P_melt = {_ar_p_melt():.3f} GPa is +0.010,',
            '  the physical volume of melting for this model.',
        ],
    }


def _model_doc_argon_LL(*, chen):
    """Doc dict for the constant-Lorentz-Lorenz Ar variants. `chen=True` is the
    Chen-2010-density variant (ArChen); `chen=False` the Dewaele-2021 one (ArChenD).
    Both share the LL machinery and differ only in the P→ρ EOS and fitted LL."""
    if chen:
        title, ll, pmin = 'Argon (medium) — ArChen n(P)', _AR_LL_CHEN, _AR_CHEN_PMIN
        eos = ['ρ(P): Chen 2010 3rd-order Birch-Murnaghan (Eulerian strain),',
               f'      referenced at P_ref = {_AR_CHEN_PREF:g} GPa,',
               f'      K_ref = {_AR_CHEN_KREF:g} GPa, K_ref′ = {_AR_CHEN_KREFP:g}, '
               f'ρ_ref = {_AR_CHEN_RHOREF:g} g/cm³']
        eos_ref = 'EOS — Chen et al., Phys. Rev. B 81, 144110 (2010).'
    else:
        title, ll, pmin = 'Argon (medium) — ArChenD n(P)', _AR_LL_DEWAELE, _AR_P_MIN
        eos = ['ρ(P): Dewaele 2021 Mie-Grüneisen-Debye EOS (same as the "Ar" model),',
               f'      V₀ = {_AR_V0:g} Å³/at, K₀ = {_AR_K0:g} GPa, K₀′ = {_AR_K0P:g}']
        eos_ref = 'EOS — Dewaele et al., Sci. Rep. 11, 15192 (2021), Eqs. (2)–(5), Table 2.'
    return {
        'title': title,
        'summary': 'EOS gives ρ(P); a constant molar Lorentz-Lorenz refractivity gives n(ρ). '
                   'Wavelength-independent.',
        'equations': eos + [
            '',
            'n(ρ):  LL = (1/ρ_molar)·(n²−1)/(n²+2)  held constant',
            '       CM = LL·ρ_molar,   n = √((1 + 2·CM)/(1 − CM))',
            '',
            f'Liquid (P < P_melt = {_ar_p_melt():.3f} GPa at 296 K): measured n(P), see below.',
        ],
        'constants': [
            f'LL   = {ll:g} cm³/mol   (averaged over 19 digitized (P, n) points)',
            f'M    = {_AR_M:g} g/mol',
        ],
        'refs': [
            eos_ref,
            'Lorentz-Lorenz reconstruction fitted to digitized argon n(P) points.',
        ] + _MODEL_DOC_LIQUID_REFS,
        'notes': [
            'The molar Lorentz-Lorenz refractivity is fitted (averaged) over the digitized',
            'points using this variant\'s EOS density, then inverted to reconstruct n(P). As a',
            'single averaged constant it carries no wavelength dependence.',
            '',
        ] + _MODEL_DOC_LIQUID_NOTE + [
            '',
            f'Melting step ({"ArChen" if chen else "ArChenD"}): this solid model sits above the',
            f'  measured liquid at P_melt, so n jumps by ~{"+0.084" if chen else "+0.044"} there —',
            '  a real disagreement between the constant-LL solid model and the measured liquid,',
            '  shown as-is, not smoothed.',
        ],
    }


# key → callable returning the doc dict (called lazily so the text always reflects
# the current module constants).
_MODEL_DOCS = {'diamond': _model_doc_diamond, 'Ar': _model_doc_argon,
               'ArChen': lambda: _model_doc_argon_LL(chen=True),
               'ArChenD': lambda: _model_doc_argon_LL(chen=False)}


def _format_model_doc(key, *, full=True):
    """Render one material's model doc as plain text.

    full=False gives the slim hover form (title + summary + equations + a pointer);
    full=True adds constants, references and notes for the info window.
    """
    mk = _MODEL_DOCS.get(key)
    if mk is None:
        return ''
    d = mk()
    out = [d['title'], '=' * len(d['title']), '', d['summary'], '']
    out += d['equations']
    if not full:
        out += ['', 'Constants and references: View → Refractive index models.']
        return '\n'.join(out)
    for head, items in (('Constants', d['constants']), ('References', d['refs']),
                        ('Notes', d['notes'])):
        if items:
            out += ['', head + ':'] + ['  ' + s if s else '' for s in items]
    return '\n'.join(out)


def _reference_pmax(pressure_medium):
    """Max pressure (GPa) across all reference datasets for a pressure medium.
    Used to size the n_mean "reference range" column.  Add new reference sources
    here when extending the reference library for additional materials.
    """
    _p_values = []
    if pressure_medium == 'LiF':
        # Balzaretti 1996: linear fit, measured to 7.35 GPa
        _p_values.append(7.35)
        # Spataru 2015: convert density points to pressure via BM3
        for _rho, _ in _LIF_SPATARU_RHO_N:
            _p_values.append(_bm3_P_from_v_ratio(_LIF_RHO0 / _rho,
                                                  _LIF_K0, _LIF_K0P))
        # Hawreliak 2024 L-L model: range we plot it over
        _p_values.append(250.0)
    elif pressure_medium == 'KCl':
        _p_values.extend(p for p, _ in _KCL_PROCTOR_RAW)
        _p_values.extend(p for p, _ in _KCL_PROCTOR_LL)
    if not _p_values:
        return None
    return max(_p_values)


T_BOUNDS_NM     = (1_000, 200_000)   # thickness: 1-200 um in nm

# Unit-conversion factor used at every fitter-zone → user-zone boundary.
# Values that pair with wn[1/nm] / wl[nm] live in nm; values stored, written
# to CSV, or shown to a human live in µm. Multiplying by `_NM_TO_UM` is the
# single idiom for that boundary crossing — see the "Unit zones" block at
# the top of the module for the full list of helper sites.
_NM_TO_UM = 1e-3

# FFT / fit wavelength range and fringe detection constraints
FIT_WL_MIN_NM    = 600.0    # wavelength range used for FFT and optimizer
FIT_WL_MAX_NM    = 800.0    #   (local)
FRINGE_NT_MIN_NM = 8_000   # minimum n*t for FFT peak search (nm); = 10 um
FRINGE_NT_MAX_NM = 300_000   # maximum n*t for FFT peak search (nm); = 30 um
FRINGE_PVALUE_MAX = 1E-4#0.05    # Fisher g-test p-value; above -> no fringe detected

WIDE_LO = 11000.0e-7   # 11000 cm⁻¹ in nm⁻¹
WIDE_HI = 18000.0e-7   # 18000 cm⁻¹ in nm⁻¹
FULL_WN_LO  =  None #10000.0e-7  # lower wn cap for full spectrum (nm⁻¹)
FULL_WN_CAP = 21500.0e-7#22500.0e-7  # upper wn cap for full spectrum (nm⁻¹)

# Fine window: 2000 cm⁻¹ wide, date-dependent center.
FINE_WIDTH_CM               = 2000.0
FINE_CENTER_PRE_NOV2025_CM  = 13500.0   # May/Jun 2025 datasets
FINE_CENTER_NOV2025_PLUS_CM = 11200.0   # Nov 2025 onward
FINE_CUTOVER_YEAR_MONTH     = (2025, 11)
# Per-folder fine window (nm⁻¹); main() updates these before processing each folder.
FINE_WN_LO    = (FINE_CENTER_PRE_NOV2025_CM - FINE_WIDTH_CM / 2) * 1e-7
FINE_WN_HI    = (FINE_CENTER_PRE_NOV2025_CM + FINE_WIDTH_CM / 2) * 1e-7
FINE_DATE_TAG = None
NOTCH_HALFWIDTH_UM = 3.0  # default notch HALF-width (±reach) in n·t µm — the shaded band spans
                          # centre ± this value, and the Gaussian ±1σ = ± this value. The FFT
                          # freq σ is 2000·hw since the n·t axis = freqs/2000. Replaces the old
                          # "% of fundamental" fraction; the same absolute ±reach at every peak.
NT_AGREE_TOL = 0.15       # cross-validation tolerance: two windows must agree on n·t within this
                          # RELATIVE fraction to accept a fringe (NOT a notch width)
LP_CUTOFF_UM_DEFAULT = 15.0  # default low-pass cutoff in n·t µm (above the fundamental → no-op
                          # until lowered); the low-pass augments the notches in the same mask
LP_ROLLOFF_UM = 2.0       # low-pass tanh roll-off width in n·t µm (soft edge; avoids ringing)
BAND_RES_FLOOR = True      # band-integral: floor the integration Δ at the FFT main-lobe
                           # width so a short window's coarse resolution can't clip the peak
                           # (anti-clipping; GUI-toggleable, on by default)
SAVE_CSV = False          # write defringed CSVs (enable via --save-csv)
SAVE_FIGS = True          # write PNG figures (disable via --no-figs)
PLOT_MULTISCALE = False   # render per-channel multiscale/ figures (enable via --plot-multiscale)

# Multi-scale variance analysis
MULTISCALE_WIDTHS_CM = [1000, 1500, 2000, 2500, 3000, 4000, 5000]  # window widths in cm⁻¹

# -- Optics helpers -----------------------------------------------------------

def cauchy_n(wl_nm, A, B):
    """Cauchy dispersion: n(lam) = A + B/lam^2,  lam in nm."""
    return A + B / (wl_nm ** 2)


def _n_diamond_oscillator(wl_nm, P_gpa):
    """Single-oscillator diamond n at pressure P.

    Eggert (1990) ambient parameters + Eremets (1992) pressure shift.
    n² - 1 = F1(P) / (ω1(P)² - ω²)
    """
    wl = np.asarray(wl_nm, float)
    wn = 1.0e7 / wl                                   # photon wavenumber, cm⁻¹
    w1 = _DIAMOND_W0 + _DIAMOND_K * P_gpa             # resonance at pressure
    rho = _vinet_density(P_gpa)
    F1 = _DIAMOND_C * w1 * rho
    n_sq = 1.0 + F1 / (w1**2 - wn**2)
    return np.sqrt(np.clip(n_sq, 1.0, None))


def n_diamond(wl_nm):
    """Diamond refractive index — dispatches to DIAMOND_MODEL."""
    wl = np.asarray(wl_nm, float)
    if DIAMOND_MODEL == 'constant':
        return np.full_like(wl, N_DIAMOND_CONST)
    elif DIAMOND_MODEL == 'cauchy':
        return N_DIAMOND_A + N_DIAMOND_B / wl**2
    elif DIAMOND_MODEL == 'oscillator':
        return _n_diamond_oscillator(wl, 0.0)
    elif DIAMOND_MODEL == 'eremets':
        return _n_diamond_oscillator(wl, DIAMOND_PRESSURE_GPA)
    else:
        raise ValueError(f"Unknown DIAMOND_MODEL: {DIAMOND_MODEL}")


def cauchy_n_diamond(wl_nm):
    """Diamond refractive index — delegates to n_diamond() dispatcher."""
    return n_diamond(wl_nm)


def fresnel_V(n_sample, wl_nm):
    """Fringe visibility from Fresnel (low-finesse, equal mirrors):
       R = ((nd - ns)/(nd + ns))^2,  V = 2R.  nd from Cauchy dispersion of diamond.
    """
    nd = cauchy_n_diamond(wl_nm)
    R  = ((nd - n_sample) / (nd + n_sample)) ** 2
    return 2.0 * R


def fresnel_n_from_V(V, wl_nm):
    """Infer n_sample from fringe visibility V via inverse Fresnel.
    Accepts scalar or array V; wl_nm is a scalar reference wavelength.
    """
    nd     = float(cauchy_n_diamond(wl_nm))
    scalar = np.ndim(V) == 0
    V = np.atleast_1d(np.asarray(V, dtype=float))
    R = np.clip(V / 2.0, 0.0, 0.9999)
    r = np.sqrt(R)
    n = nd * (1.0 - r) / (1.0 + r)
    return float(n[0]) if scalar else n


def solve_paths(A, C, iii, n_layer2, n_medium):
    """Closed-form peak solve — the pure core shared by the live GUI solve and the Results-plot
    re-derivation under alternative material indices. Given the three measured optical paths (µm)
        A   = nₛ·t                              (sample)
        C   = n_layer2·(d₁+d₂) + nₛ·t           (loaded sample-diamond)
        iii = n_medium·L,  L = d₁+t+d₂          (medium etalon)
    and the fixed indices n_layer2, n_medium, returns dict(n_s, t_s, t_layer2, L, warns) with the physical-bound
    clamps applied as an A-CONSERVING CASCADE: each clamp recomputes downstream so the returned
    tuple stays mutually consistent AND conserves the sample optical path A = nₛ·tₛ wherever
    possible. Clamp order / semantics:
        t_layer2 ≥ 0  (A ≤ C): floor t_layer2, recompute t_s = L − t_layer2.
        t_s ≥ 0        : floor t_s. This is the ONE unavoidable loss — t_s=0 makes A=nₛ·tₛ=0,
                         so A cannot be recovered (a zero-thickness sample has no peak).
        n_s ≥ 1        : floor n_s, then recompute t_s = A/n_s so nₛ·tₛ = A still holds (absorb
                         the floor into the geometric thickness, keep the measured path A).
    Because A is conserved (except the t_s=0 case), the stored solved tuple is a lossless encoding
    of (A, C, iii) at the recorded n_layer2/n_medium, so it can be re-solved exactly under a new medium index.
    `warns` is a list of the clamp messages that fired. Returns None on a non-positive index."""
    if n_layer2 <= 0 or n_medium <= 0:
        return None
    L = iii / n_medium                       # d₁+t+d₂, the whole gap (iii, n_medium > 0 → L ≥ 0)
    t_layer2 = (C - A) / n_layer2                 # d₁+d₂, the medium alone
    t_s = L - t_layer2                       # t, the sample
    warns = []
    if t_layer2 < 0.0:
        t_layer2 = 0.0
        t_s = L - t_layer2                   # recompute t_s against the clamped medium thickness
        warns.append('rectangle right of sample-diamond → t_layer2 floored to 0')
    if t_s < 0.0:
        t_s = 0.0                       # unrecoverable: A = n_s·t_s is now 0 (see docstring)
        warns.append('t_s floored to 0')
    # n_s from the (possibly clamped) t_s. Floor to 1 conserving A: t_s = A/n_s = A.
    n_s = (A / t_s) if t_s > 0 else 1.0
    if n_s < 1.0:
        n_s = 1.0
        t_s = A / n_s                   # = A; keeps n_s·t_s = A (t_s stays < L since A < t_s ≤ L)
        warns.append('n_s floored to 1')
    return dict(n_s=n_s, t_s=t_s, t_layer2=t_layer2, L=L, warns=warns)


# ── Qualitative line/overlay colours ─────────────────────────────────────────────────────────────
# A LOCAL table of qualitative (categorical) colour palettes, taken in INDEX ORDER — no continuous
# colormap, no value-sampling. Frozen hex so there's no runtime matplotlib/colormaps.py dependency
# to build them. Order matches the qualitative set the user picked. Colours 0,1,2,… map to items
# 0,1,2,…; when a plot needs more than one palette supplies, callers continue into the next palette
# (overlay) or wrap (stems).
_QUAL_MAPS = {
    'Pastel1': ['#fbb4ae', '#b3cde3', '#ccebc5', '#decbe4', '#fed9a6', '#ffffcc', '#e5d8bd',
                '#fddaec', '#f2f2f2'],
    'Pastel2': ['#b3e2cd', '#fdcdac', '#cbd5e8', '#f4cae4', '#e6f5c9', '#fff2ae', '#f1e2cc',
                '#cccccc'],
    'Paired': ['#a6cee3', '#1f78b4', '#b2df8a', '#33a02c', '#fb9a99', '#e31a1c', '#fdbf6f',
               '#ff7f00', '#cab2d6', '#6a3d9a', '#ffff99', '#b15928'],
    'Accent': ['#7fc97f', '#beaed4', '#fdc086', '#ffff99', '#386cb0', '#f0027f', '#bf5b17',
               '#666666'],
    'okabe_ito': ['#000000', '#e69f00', '#56b4e9', '#009e73', '#f0e442', '#0072b2', '#d55e00',
                  '#cc79a7'],
    'Dark2': ['#1b9e77', '#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02', '#a6761d',
              '#666666'],
    'Set1': ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#ffff33', '#a65628',
             '#f781bf', '#999999'],
    'Set2': ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f', '#e5c494',
             '#b3b3b3'],
    'Set3': ['#8dd3c7', '#ffffb3', '#bebada', '#fb8072', '#80b1d3', '#fdb462', '#b3de69',
             '#fccde5', '#d9d9d9', '#bc80bd', '#ccebc5', '#ffed6f'],
    'tab10': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2',
              '#7f7f7f', '#bcbd22', '#17becf'],
    'tab20': ['#1f77b4', '#aec7e8', '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a', '#d62728',
              '#ff9896', '#9467bd', '#c5b0d5', '#8c564b', '#c49c94', '#e377c2', '#f7b6d2',
              '#7f7f7f', '#c7c7c7', '#bcbd22', '#dbdb8d', '#17becf', '#9edae5'],
    'tab20b': ['#393b79', '#5254a3', '#6b6ecf', '#9c9ede', '#637939', '#8ca252', '#b5cf6b',
               '#cedb9c', '#8c6d31', '#bd9e39', '#e7ba52', '#e7cb94', '#843c39', '#ad494a',
               '#d6616b', '#e7969c', '#7b4173', '#a55194', '#ce6dbd', '#de9ed6'],
    'tab20c': ['#3182bd', '#6baed6', '#9ecae1', '#c6dbef', '#e6550d', '#fd8d3c', '#fdae6b',
               '#fdd0a2', '#31a354', '#74c476', '#a1d99b', '#c7e9c0', '#756bb1', '#9e9ac8',
               '#bcbddc', '#dadaeb', '#636363', '#969696', '#bdbdbd', '#d9d9d9'],
}
_QUAL_NAMES = list(_QUAL_MAPS)
_QUAL_DEFAULT = 'tab10'
# Pale-by-design maps: the non-yellow "faint" cutoff is loosened for these so skip-faint thins them
# (drops near-white) instead of emptying them. Yellow stays tough on every map (see _is_faint).
_QUAL_PASTEL = {'Pastel1', 'Pastel2', 'Set3', 'tab20c'}


def _is_faint(c, pastel=False):
    """True when colour `c` (hex str or RGB(A) 0-1 tuple) is hard to see on white. Yellow is a
    human-perception problem, so PURE YELLOW is judged tough on every map; only the non-yellow light
    cutoff loosens for `pastel` maps (else pale palettes would empty). Thresholds validated against
    the real palettes."""
    import colorsys
    import matplotlib.colors as _mc
    r, g, b = _mc.to_rgb(c)
    h, s, _v = colorsys.rgb_to_hsv(r, g, b)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if 0.11 <= h <= 0.20:
        # Yellow is its OWN complete branch (don't fall through to the light rule below, which would
        # re-catch a bright-but-clean yellow). Only PALE yellow is faint — a clean bright yellow like
        # okabe_ito #f0e442 (lum 0.836) survives; the muddy dark yellows are kept too (readable).
        return lum > 0.88
    if pastel:
        return lum > 0.92                        # pale maps: only near-white is faint
    return lum > 0.80 or (lum > 0.70 and s < 0.35)   # strict maps: light or low-sat washout


def _qual_map_colors(name, skip_faint):
    """One palette's colours (hex), optionally skip-faint filtered by its own pastel level. Never
    returns empty: if filtering removes everything, the unfiltered palette is returned."""
    cols = _QUAL_MAPS.get(name) or _QUAL_MAPS[_QUAL_DEFAULT]
    if not skip_faint:
        return list(cols)
    kept = [c for c in cols if not _is_faint(c, name in _QUAL_PASTEL)]
    return kept or list(cols)


def _qual_colors(chain, n, skip_faint):
    """`n` colours in index order, drawn from the palettes named in `chain` (primary first, then any
    overflow maps), each filtered by its own pastel level. `chain` is de-duplicated in order (a
    repeated map adds no new colours). Returns (colors, short) where `short` = how many more colours
    are still needed after exhausting the whole chain (0 if covered). Callers decide what to do with
    a shortfall: stems wrap, the overlay appends another palette."""
    seen, pool = set(), []
    for name in chain:
        if name in seen or name not in _QUAL_MAPS:
            continue
        seen.add(name)
        pool.extend(_qual_map_colors(name, skip_faint))
    short = max(0, n - len(pool))
    return pool[:n], short


def _lstsq_V_n_t_errors(X, norm_u, a, b, wl_ref, nt):
    """Propagate lstsq covariance on (a,b) through V -> n -> t.

    Parameters
    ----------
    X : (N, 2) design matrix used in lstsq
    norm_u : (N,) data vector
    a, b : float, lstsq coefficients
    wl_ref : float, reference wavelength (nm) for Fresnel inversion
    nt : float, n*t product (nm) — internal fit unit

    Returns
    -------
    sigma_n, sigma_t, sigma_V : float
        sigma_t is returned in µm (converted from the nm-internal computation)
        so callers see t-uncertainty in the same unit as the t_um values.
    """
    N = len(norm_u)
    resid = norm_u - X @ np.array([a, b])
    s2 = float(np.sum(resid ** 2)) / max(N - 2, 1)      # residual variance
    XtX = X.T @ X
    try:
        cov_ab = s2 * np.linalg.inv(XtX)                 # 2x2 covariance of (a,b)
    except np.linalg.LinAlgError:
        return 0.0, 0.0, 0.0
    var_a, var_b, cov_ab_01 = cov_ab[0, 0], cov_ab[1, 1], cov_ab[0, 1]

    # V = hypot(a, b)
    V = float(np.hypot(a, b))
    if V < 1e-12:
        return 0.0, 0.0, 0.0
    # sigma_V via error propagation: sigma_V^2 = (dV/da)^2*var_a + (dV/db)^2*var_b + 2*(dV/da)(dV/db)*cov_ab
    dVda, dVdb = a / V, b / V
    var_V = dVda**2 * var_a + dVdb**2 * var_b + 2 * dVda * dVdb * cov_ab_01
    sigma_V = float(np.sqrt(max(var_V, 0.0)))

    # n = nd*(1-r)/(1+r) where r = sqrt(V/2)
    nd = float(cauchy_n_diamond(wl_ref))
    R = min(V / 2.0, 0.9999)
    r = np.sqrt(R)
    if r < 1e-12:
        return 0.0, 0.0, sigma_V
    dr_dV = 1.0 / (4.0 * r)                              # d(sqrt(V/2))/dV
    dn_dr = -2.0 * nd / (1.0 + r) ** 2
    sigma_n = abs(dn_dr * dr_dV) * sigma_V

    # t = nt / n
    n = nd * (1.0 - r) / (1.0 + r)
    if abs(n) < 1e-12:
        return sigma_n, 0.0, sigma_V
    t = nt / n
    sigma_t = t * sigma_n / abs(n)
    sigma_nt = nt * sigma_n / abs(n)                      # nt uncertainty from n uncertainty

    return float(sigma_n), float(sigma_t) * _NM_TO_UM, float(sigma_V)


def airy_factor(wl_nm, A, B, t_nm, phi0=0.0):
    """1 + V(lam)*cos(phi + phi0), with V(lam) from Fresnel and phi = 4*pi*n(lam)*t/lam.

    Both wl and t in nm — fitter-zone helper. Callers in the µm zone convert
    via the boundary helpers documented at the top of the file.
    """
    n   = cauchy_n(wl_nm, A, B)
    V   = fresnel_V(n, wl_nm)
    phi = 4.0 * np.pi * n * t_nm / wl_nm + phi0
    return 1.0 + V * np.cos(phi), V


# -- Noise estimation ---------------------------------------------------------

MAD_TO_SIGMA = 1.0 / (np.sqrt(2) * erfinv(0.5))   # ≈ 1.4826


def local_noise_floor(data, window=7, n_sigma=3.0):
    """Per-pixel noise floor via Hampel filter: median baseline + robust MAD spread."""
    med = median_filter(data, size=window)
    mad = median_filter(np.abs(data - med), size=window)
    return n_sigma * MAD_TO_SIGMA * mad


# -- Fisher's g-test for periodicity ------------------------------------------

def fisher_g_pvalue(periodogram):
    """Fisher's exact test for periodicity in a periodogram.

    Parameters
    ----------
    periodogram : 1-D array
        Power spectral values P_k (must be > 0; typically |FFT|^2 or |FFT|).

    Returns
    -------
    g : float
        Fisher's g-statistic = max(P_k) / sum(P_k).
    pvalue : float
        Exact survival probability P(g > observed_g) under the null of white noise.
        Small p-value => significant periodicity.

    Reference: Fisher (1929); Wichert et al. (2004) Bioinformatics 20(1):5-20, eq. (6).
    """
    P = np.asarray(periodogram, dtype=float)
    n = len(P)
    if n < 2:
        return 1.0, 1.0
    g = float(P.max() / P.sum())
    # Survival function: P(g > x) = sum_{j=1}^{floor(1/x)} (-1)^{j-1} C(n,j) (1-jx)^{n-1}
    p_terms = int(1.0 / g)            # floor(1/g)
    pvalue = 0.0
    for j in range(1, p_terms + 1):
        term = (-1.0) ** (j - 1) * comb(n, j, exact=True) * (1.0 - j * g) ** (n - 1)
        pvalue += term
    pvalue = max(0.0, min(1.0, pvalue))   # clamp to [0, 1] for numerical safety
    return g, pvalue


# -- Dispersion model helpers -------------------------------------------------

def _dispersion_n(params, wl, model):
    """Map optimizer params to n(λ) array, t, phi0.

    model='cauchy':     params = (A, B, t, phi0)      → n = A + B/λ²
    model='linear_n':   params = (n0, n1, t, phi0)    → n = n0 + n1/λ  (linear in wn)
    model='constant_n': params = (n, t, phi0)          → n = const
    model='sellmeier':  params = (B1, C1, B2, C2, t, phi0) → n = sqrt(1 + B1λ²/(λ²-C1) + B2λ²/(λ²-C2))
    Returns (n_array, t, phi0).
    """
    # Accept param vectors with or without trailing phi0
    _expected_len = {'cauchy': 4, 'linear_n': 4, 'constant_n': 3, 'sellmeier': 6}
    if len(params) < _expected_len.get(model, 99):
        params = list(params) + [0.0]
    if model == 'cauchy':
        A, B, t, phi0 = params
        B = float(max(B, 0.0))
        n = A + B / wl ** 2
    elif model == 'linear_n':
        n0, n1, t, phi0 = params
        n = n0 + n1 / wl
    elif model == 'constant_n':
        n_val, t, phi0 = params
        n = np.full_like(wl, float(n_val))
    elif model == 'sellmeier':
        B1, C1, B2, C2, t, phi0 = params
        wl2 = wl ** 2
        n_sq = 1.0 + B1 * wl2 / (wl2 - C1) + B2 * wl2 / (wl2 - C2)
        n = np.sqrt(np.clip(n_sq, 1.0, None))
    else:
        raise ValueError(f"Unknown dispersion model: {model}")
    t = float(np.clip(t, T_BOUNDS_NM[0], T_BOUNDS_NM[1]))
    if not FIT_PHI0:
        phi0 = 0.0
    return n, t, phi0


def _dispersion_initial_guess(fft_info, model):
    """Build initial guess and simplex for a given dispersion model.
    Returns (x0, simplex) where x0 is the initial parameter vector.
    """
    wn_u   = fft_info['wn_u']
    nt0    = fft_info['nt_est']
    V0     = fft_info['peak_amp']
    wl_ctr = 1.0 / float(np.mean(wn_u))
    n0_0   = float(fresnel_n_from_V(V0, wl_ctr))
    t0     = nt0 / n0_0
    phi0_0 = fft_info.get('peak_phase', 0.0) if FIT_PHI0 else 0.0
    t_step = max(t0 * 0.02, 200.0)

    if model == 'cauchy':
        if FIT_PHI0:
            x0 = [n0_0, 0.0, t0, phi0_0]
            simplex = np.array([
                [n0_0,        0.0,    t0,          phi0_0       ],
                [n0_0 + 0.05, 0.0,    t0,          phi0_0       ],
                [n0_0,        2000.0, t0,          phi0_0       ],
                [n0_0,        0.0,    t0 + t_step, phi0_0       ],
                [n0_0,        0.0,    t0,          phi0_0 + 0.5 ],
            ])
        else:
            x0 = [n0_0, 0.0, t0]
            simplex = np.array([
                [n0_0,        0.0,    t0          ],
                [n0_0 + 0.05, 0.0,    t0          ],
                [n0_0,        2000.0, t0          ],
                [n0_0,        0.0,    t0 + t_step ],
            ])
    elif model == 'linear_n':
        if FIT_PHI0:
            x0 = [n0_0, 0.0, t0, phi0_0]
            simplex = np.array([
                [n0_0,        0.0,     t0,          phi0_0       ],
                [n0_0 + 0.05, 0.0,     t0,          phi0_0       ],
                [n0_0,        1e-4,    t0,          phi0_0       ],
                [n0_0,        0.0,     t0 + t_step, phi0_0       ],
                [n0_0,        0.0,     t0,          phi0_0 + 0.5 ],
            ])
        else:
            x0 = [n0_0, 0.0, t0]
            simplex = np.array([
                [n0_0,        0.0,   t0          ],
                [n0_0 + 0.05, 0.0,   t0          ],
                [n0_0,        1e-4,  t0          ],
                [n0_0,        0.0,   t0 + t_step ],
            ])
    elif model == 'constant_n':
        if FIT_PHI0:
            x0 = [n0_0, t0, phi0_0]
            simplex = np.array([
                [n0_0,        t0,          phi0_0       ],
                [n0_0 + 0.05, t0,          phi0_0       ],
                [n0_0,        t0 + t_step, phi0_0       ],
                [n0_0,        t0,          phi0_0 + 0.5 ],
            ])
        else:
            x0 = [n0_0, t0]
            simplex = np.array([
                [n0_0,        t0          ],
                [n0_0 + 0.05, t0          ],
                [n0_0,        t0 + t_step ],
            ])
    elif model == 'sellmeier':
        # Two-term Sellmeier: n² = 1 + B1·λ²/(λ²-C1) + B2·λ²/(λ²-C2)
        # C1 ≈ UV resonance (~73.76 nm)², C2 ≈ IR resonance (~32790 nm)²
        C1_0 = 73.76 ** 2       # ~5441 nm²
        C2_0 = 32790.0 ** 2     # ~1.075e9 nm²
        B2_0 = 0.0              # start single-pole
        B1_0 = (n0_0 ** 2 - 1.0) * (wl_ctr ** 2 - C1_0) / wl_ctr ** 2
        if FIT_PHI0:
            x0 = [B1_0, C1_0, B2_0, C2_0, t0, phi0_0]
            simplex = np.array([
                [B1_0,       C1_0,       B2_0,       C2_0,       t0,          phi0_0       ],
                [B1_0 + 0.3, C1_0,       B2_0,       C2_0,       t0,          phi0_0       ],
                [B1_0,       C1_0 * 1.5, B2_0,       C2_0,       t0,          phi0_0       ],
                [B1_0,       C1_0,       B2_0 + 0.5, C2_0,       t0,          phi0_0       ],
                [B1_0,       C1_0,       B2_0,       C2_0 * 2.0, t0,          phi0_0       ],
                [B1_0,       C1_0,       B2_0,       C2_0,       t0 + t_step, phi0_0       ],
                [B1_0,       C1_0,       B2_0,       C2_0,       t0,          phi0_0 + 0.5 ],
            ])
        else:
            x0 = [B1_0, C1_0, B2_0, C2_0, t0]
            simplex = np.array([
                [B1_0,       C1_0,       B2_0,       C2_0,       t0          ],
                [B1_0 + 0.3, C1_0,       B2_0,       C2_0,       t0          ],
                [B1_0,       C1_0 * 1.5, B2_0,       C2_0,       t0          ],
                [B1_0,       C1_0,       B2_0 + 0.5, C2_0,       t0          ],
                [B1_0,       C1_0,       B2_0,       C2_0 * 2.0, t0          ],
                [B1_0,       C1_0,       B2_0,       C2_0,       t0 + t_step ],
            ])
    return x0, simplex


def _dispersion_result_dict(params, wl, model):
    """Extract named parameters and compute n_mean, nt_um from fitted params.

    Fit math runs in nm (wl is nm); thickness values are converted to µm here
    once at the boundary, so all downstream consumers see t_um / nt_um in µm.
    """
    n, t, phi0 = _dispersion_n(params, wl, model)
    n_mean = float(np.mean(n))
    t_um_v = t * _NM_TO_UM
    nt_um  = n_mean * t_um_v
    d = dict(t_um=t_um_v, phi0=phi0, n_mean=n_mean, nt_um=nt_um)
    if model == 'cauchy':
        d['A'] = params[0]
        d['B'] = float(max(params[1], 0.0))
    elif model == 'linear_n':
        d['n0'] = params[0]
        d['n1'] = params[1]
    elif model == 'constant_n':
        d['n_const'] = params[0]
    elif model == 'sellmeier':
        d['B1'] = params[0]
        d['C1'] = params[1]
        d['B2'] = params[2]
        d['C2'] = params[3]
    return d


# -- Initial guess ------------------------------------------------------------

def fft_initial_guess(wl_nm, intensity):
    """Estimate n*t (nm) via FFT of the raw signal in wavenumber space.

    Returns (nt_est, fft_info).
    nt_est is None when no confident fringe peak is found (SNR too low),
    signalling that fringe removal should be skipped for this signal.
    fft_info is always populated for diagnostic plots.
    """
    fft_info = None
    try:
        # Resample to uniform wavenumber grid (1/lam, nm^-1)
        wn       = 1.0 / wl_nm
        sort_idx = np.argsort(wn)
        wn_s     = wn[sort_idx]
        sig_s    = intensity[sort_idx]
        wn_u     = np.linspace(wn_s[0], wn_s[-1], len(wn_s))
        sig_u    = np.interp(wn_u, wn_s, sig_s)

        # Polynomial detrend to remove lamp envelope, then Hann window. This is the
        # DETREND-normalised fringe (signal ÷ smooth 4th-order poly − 1), used ONLY for
        # FFT peak-finding; the fits use a separate notch-baseline norm_u built later.
        trend   = np.polyval(np.polyfit(wn_u, sig_u, deg=4), wn_u)
        trend  = np.maximum(trend, 0.01 * float(trend.max()))
        norm_u_detrend = sig_u/trend - 1              # (I-trend)/trend
        window  = np.hanning(len(norm_u_detrend))
        sig_win = norm_u_detrend * window

        # FFT: fringe peak is at freq = 2*n*t  (nm)
        dw          = wn_u[1] - wn_u[0]
        fft_complex = np.fft.rfft(sig_win)
        fft_amp     = np.abs(fft_complex)
        freqs       = np.fft.rfftfreq(len(sig_win), d=dw)

        # Search window: 10-_0 um n*t range
        freq_min = 2.0 * FRINGE_NT_MIN_NM
        freq_max = 2.0 * FRINGE_NT_MAX_NM
        valid    = (freqs >= freq_min) & (freqs <= freq_max)
        if not valid.any():
            raise ValueError("no valid frequencies in physical range")

        # Find all prominent local maxima in the valid range, sorted by amplitude
        peaks, _ = find_peaks(fft_amp, prominence=fft_amp[valid].max() * 0.005)
        peaks_in_range = peaks[(freqs[peaks] >= freq_min) & (freqs[peaks] <= freq_max)]
        if len(peaks_in_range) > 0:
            order          = np.argsort(fft_amp[peaks_in_range])[::-1]
            peaks_sorted   = peaks_in_range[order]
            peak_idx       = int(peaks_sorted[0])
        else:
            peaks_sorted = np.array([], dtype=int)
            peak_idx = int(np.argmax(np.where(valid, fft_amp, 0.0)))
        nt_est    = freqs[peak_idx] / 2.0
        peak_phase = float(np.angle(fft_complex[peak_idx]))
        hann_sum   = np.sum(window)
        peak_amp   = 2.0 * fft_amp[peak_idx] / hann_sum

        fisher_g, fisher_pv = fisher_g_pvalue(fft_amp[valid] ** 2)
        fft_info = dict(wn_u=wn_u, norm_u_detrend=norm_u_detrend,
                        freqs=freqs, fft_amp=fft_amp,
                        fft_complex=fft_complex,
                        peak_idx=peak_idx, peaks_sorted=peaks_sorted,
                        nt_est=nt_est, peak_phase=peak_phase,
                        peak_amp=peak_amp,
                        fisher_g=fisher_g, fisher_pv=fisher_pv)

        if fisher_pv > FRINGE_PVALUE_MAX:
            return None, fft_info

        return nt_est, fft_info
    except Exception:
        pass
    return None, fft_info



# PRESERVED: adaptive coherence/fit window functions (currently using fixed ranges)
# May be re-enabled for adaptive window selection.
#
# def find_coherence_window(wn_u, sig_u, nt_est, win_cm=1500.0, frac_thresh=0.10):
#     """Sliding R^2 score to find the wavenumber range where the fringe fits well."""
#     win_nm1 = win_cm * 1e-7
#     half    = win_nm1 / 2.0
#     n_cen   = 80
#     centers = np.linspace(wn_u[0] + half, wn_u[-1] - half, n_cen)
#     freq    = 2.0 * nt_est
#     scores  = np.zeros(n_cen)
#     for i, wc in enumerate(centers):
#         mask = (wn_u >= wc - half) & (wn_u <= wc + half)
#         if mask.sum() < 10:
#             continue
#         wm, sm = wn_u[mask], sig_u[mask]
#         y_c    = sm - sm.mean()
#         hann   = np.hanning(len(wm))
#         y_ch   = y_c * hann
#         ss_tot = float(np.dot(y_ch, y_ch))
#         if ss_tot < 1e-30:
#             continue
#         Cw = np.cos(2.0 * np.pi * freq * wm) * hann
#         Sw = np.sin(2.0 * np.pi * freq * wm) * hann
#         a, b   = np.linalg.lstsq(np.column_stack([Cw, Sw]), y_ch, rcond=None)[0]
#         ss_res = float(np.sum((y_ch - a * Cw - b * Sw) ** 2))
#         scores[i] = max(1.0 - ss_res / ss_tot, 0.0)
#     thresh   = frac_thresh * max(scores.max(), 1e-30)
#     peak_idx = int(np.argmax(scores))
#     lo_idx   = peak_idx
#     while lo_idx > 0 and scores[lo_idx - 1] >= thresh:
#         lo_idx -= 1
#     hi_idx   = peak_idx
#     while hi_idx < len(scores) - 1 and scores[hi_idx + 1] >= thresh:
#         hi_idx += 1
#     wn_lo  = max(float(centers[lo_idx]) - half, float(wn_u[0]))
#     wn_hi  = min(float(centers[hi_idx]) + half, float(wn_u[-1]))
#     return wn_lo, wn_hi
#
#
def find_fit_window(wn_u, norm_u, phase_u, V_u=None, win_cm=2500.0, frac_thresh=0.20):
    """Find the wavenumber window where a fitted model explains the most variance (R^2)."""
    win_nm1 = win_cm * 1e-7
    half    = win_nm1 / 2.0
    n_cen   = 80
    centers = np.linspace(wn_u[0] + half, wn_u[-1] - half, n_cen)
    scores  = np.zeros(n_cen)
    for i, wc in enumerate(centers):
        mask = (wn_u >= wc - half) & (wn_u <= wc + half)
        if mask.sum() < 10:
            continue
        nm, ph = norm_u[mask], phase_u[mask]
        hann   = np.hanning(len(nm))
        y_c    = (nm - nm.mean()) * hann
        ss_tot = float(np.dot(y_c, y_c))
        if ss_tot < 1e-30:
            continue
        Cw     = np.cos(ph) * hann
        Sw     = np.sin(ph) * hann
        if V_u is not None:
            V_win = V_u[mask]
            Cw    = V_win * Cw
            Sw    = V_win * Sw
        a, b   = np.linalg.lstsq(np.column_stack([Cw, Sw]), y_c, rcond=None)[0]
        ss_res = float(np.sum((y_c - a * Cw - b * Sw) ** 2))
        scores[i] = max(1.0 - ss_res / ss_tot, 0.0)
    thresh   = frac_thresh * max(scores.max(), 1e-30)
    peak_idx = int(np.argmax(scores))
    lo_idx   = peak_idx
    while lo_idx > 0 and scores[lo_idx - 1] >= thresh:
        lo_idx -= 1
    hi_idx   = peak_idx
    while hi_idx < len(scores) - 1 and scores[hi_idx + 1] >= thresh:
        hi_idx += 1
    wn_lo  = max(float(centers[lo_idx]) - half, float(wn_u[0]))
    wn_hi  = min(float(centers[hi_idx]) + half, float(wn_u[-1]))
    return wn_lo, wn_hi



# -- Fitting: ConstantN -------------------------------------------------------

def fit_signal_constant_n(fft_info, label="", quiet=False):
    """1-D bounded Brent over n*t; amplitude and phase solved analytically.

    Single-fundamental fit: V=2R from the fundamental amplitude, n from Fresnel(V).
    """
    wn_u   = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    nt0    = fft_info['nt_est']

    def residual(nt):
        nt   = float(nt)
        freq = 2.0 * nt
        C    = np.cos(2.0 * np.pi * freq * wn_u)
        S    = np.sin(2.0 * np.pi * freq * wn_u)
        X    = np.column_stack([C, S])
        coeffs = np.linalg.lstsq(X, norm_u, rcond=None)[0]
        return float(np.mean((norm_u - X @ coeffs) ** 2))

    # Bracket around FFT estimate to stay inside the alias watershed
    half_alias = 1.0 / (4.0 * (wn_u.max() - wn_u.min()))
    half_width = min(0.20 * nt0, 0.9 * half_alias)
    _nt_lo = max(FRINGE_NT_MIN_NM, nt0 - half_width)
    _nt_hi = min(FRINGE_NT_MAX_NM, nt0 + half_width)
    if _nt_hi - _nt_lo < 1.0:
        _nt_lo, _nt_hi = FRINGE_NT_MIN_NM, FRINGE_NT_MAX_NM
    res    = minimize_scalar(residual,
                             bounds=(_nt_lo, _nt_hi),
                             method='bounded',
                             options=dict(maxiter=2000, xatol=1.0))
    nt_fit = float(np.clip(res.x, FRINGE_NT_MIN_NM, FRINGE_NT_MAX_NM))

    freq   = 2.0 * nt_fit
    C      = np.cos(2.0 * np.pi * freq * wn_u)
    S      = np.sin(2.0 * np.pi * freq * wn_u)
    X      = np.column_stack([C, S])
    a, b   = np.linalg.lstsq(X, norm_u, rcond=None)[0]
    V_fit  = float(np.hypot(a, b))
    phi0   = float(np.arctan2(-b, a)) if FIT_PHI0 else 0.0
    fringe_win = a * C + b * S
    wl_ref     = 1.0 / float(np.mean(wn_u))

    n_fit      = fresnel_n_from_V(V_fit, wl_ref)
    assert n_fit >= 1.0, f"n_fit out of range: {n_fit}"
    t_um       = (nt_fit / n_fit) * _NM_TO_UM
    if not quiet:
        print(f"    {label:20s} [ConstantN]  nt={nt_fit/1000:.2f} µm  n_mean={n_fit:.4f}"
              f"  t={t_um:.2f} µm"
              f"  V={V_fit:.4f}  phi0={phi0:.3f}  obj={res.fun:.2e}")
    return nt_fit, V_fit, phi0, fringe_win


# -- Fitting: Cauchy dispersion (A, B, t) -------------------------------------

def fit_signal_cauchy(fft_info, label=""):
    """3-D Nelder-Mead over (A, B, t) with Cauchy dispersion n(lam) = A + B/lam^2."""
    wn_u   = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    nt0    = fft_info['nt_est']
    V0     = fft_info['peak_amp']
    wl_u   = 1.0 / wn_u

    wl_ctr = float(np.mean(wl_u))
    n0_0   = float(fresnel_n_from_V(V0, wl_ctr))
    assert n0_0 >= 1.0, f"FFT-seed n0_0 out of range: {n0_0}"
    t0     = nt0 / n0_0

    def residual(params):
        A, B, t = params
        B = float(max(B, 0.0))
        t = float(np.clip(t, T_BOUNDS_NM[0], T_BOUNDS_NM[1]))
        n_u      = A + B / wl_u ** 2
        phi      = 4.0 * np.pi * n_u * t * wn_u
        C, S     = np.cos(phi), np.sin(phi)
        V_u      = fresnel_V(n_u, wl_u)
        VC, VS   = V_u * C, V_u * S
        a, b     = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
        amp_free = float(np.hypot(a, b))
        assert amp_free > 1e-6, f"amp_free degenerate: {amp_free}"
        model    = (a * VC + b * VS) / amp_free
        return float(np.mean((norm_u - model) ** 2))

    t_step = max(t0 * 0.02, 200.0)
    init_simplex = np.array([
        [n0_0,        0.0,    t0         ],
        [n0_0 + 0.05, 0.0,    t0         ],
        [n0_0,        2000.0, t0         ],
        [n0_0,        0.0,    t0 + t_step],
    ])
    res = minimize(residual, [n0_0, 0.0, t0], method='Nelder-Mead',
                   options=dict(initial_simplex=init_simplex,
                                maxiter=5000, xatol=0.01, fatol=1e-14))
    A_fit, B_fit, t_fit = res.x
    B_fit = float(max(B_fit, 0.0))
    t_fit = float(np.clip(t_fit, T_BOUNDS_NM[0], T_BOUNDS_NM[1]))

    n_u    = A_fit + B_fit / wl_u ** 2
    phi    = 4.0 * np.pi * n_u * t_fit * wn_u
    C, S   = np.cos(phi), np.sin(phi)
    V_u    = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    a, b   = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
    phi0       = float(np.arctan2(-b, a)) if FIT_PHI0 else 0.0
    amp        = float(np.hypot(a, b))
    assert amp > 1e-6, f"amp degenerate: {amp}"
    fringe_win = (a * VC + b * VS) / amp

    rd = _dispersion_result_dict([A_fit, B_fit, t_fit, phi0], wl_u, 'cauchy')
    print(f"    {label:20s} [Cauchy] A={A_fit:.4f} B={B_fit:.0f} nm^2"
          f"  t={rd['t_um']:.2f} µm  n_mean={rd['n_mean']:.4f}  nt={rd['nt_um']:.2f} µm"
          f"  V={float(np.mean(V_u)):.4f}  phi0={phi0:.3f}  obj={res.fun:.2e}")

    # PRESERVED: adaptive fit window (currently using fixed 11000-18000 cm⁻¹)
    # wn_full_m    = fft_info['wn_u_full']
    # norm_full_m  = fft_info['norm_u_full']
    # wl_full_m    = 1.0 / wn_full_m
    # n_full_m     = A_fit + B_fit / wl_full_m ** 2
    # phase_full_m = 4.0 * np.pi * n_full_m * t_fit * wn_full_m
    # V_full_m     = fresnel_V(n_full_m, wl_full_m)
    # wn_lo_m, wn_hi_m = find_fit_window(wn_full_m, norm_full_m, phase_full_m, V_u=V_full_m)
    return A_fit, B_fit, t_fit, phi0, fringe_win, wn_u, None, None


# -- Fitting: linear n(lam) ---------------------------------------------------

def fit_signal_linear_n(fft_info, label=""):
    """3-D Nelder-Mead over (n0, n1, t) with linear dispersion n(wn) = n0 + n1*wn."""
    wn_u   = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    nt0    = fft_info['nt_est']
    V0     = fft_info['peak_amp']

    wl_u   = 1.0 / wn_u
    wl_ctr = float(np.mean(wl_u))
    n0_0   = float(fresnel_n_from_V(V0, wl_ctr))
    assert n0_0 >= 1.0, f"FFT-seed n0_0 out of range: {n0_0}"
    t0     = nt0 / n0_0

    def residual(params):
        n0, n1, t = params
        n1       = float(max(n1, 0.0))
        t        = float(np.clip(t,  T_BOUNDS_NM[0], T_BOUNDS_NM[1]))
        n_u      = n0 + n1 * wn_u
        phi      = 4.0 * np.pi * n_u * t * wn_u
        C, S     = np.cos(phi), np.sin(phi)
        V_u      = fresnel_V(n_u, wl_u)
        VC, VS   = V_u * C, V_u * S
        a, b     = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
        amp_free = float(np.hypot(a, b))
        assert amp_free > 1e-6, f"amp_free degenerate: {amp_free}"
        model    = (a * VC + b * VS) / amp_free
        return float(np.mean((norm_u - model) ** 2))

    t_step = max(t0 * 0.02, 200.0)
    init_simplex = np.array([
        [n0_0,        0.0,   t0         ],
        [n0_0 + 0.05, 0.0,   t0         ],
        [n0_0,        5e-4,  t0         ],
        [n0_0,        0.0,   t0 + t_step],
    ])
    res = minimize(residual, [n0_0, 0.0, t0], method='Nelder-Mead',
                   options=dict(initial_simplex=init_simplex,
                                maxiter=5000, xatol=0.001, fatol=1e-14))
    n0_fit, n1_fit, t_fit = res.x
    n1_fit = float(max(n1_fit, 0.0))
    t_fit  = float(np.clip(t_fit,  T_BOUNDS_NM[0], T_BOUNDS_NM[1]))

    n_u    = n0_fit + n1_fit * wn_u
    phi    = 4.0 * np.pi * n_u * t_fit * wn_u
    C, S   = np.cos(phi), np.sin(phi)
    V_u    = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    a, b   = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
    phi0       = float(np.arctan2(-b, a)) if FIT_PHI0 else 0.0
    amp        = float(np.hypot(a, b))
    assert amp > 1e-6, f"amp degenerate: {amp}"
    fringe_win = (a * VC + b * VS) / amp

    rd = _dispersion_result_dict([n0_fit, n1_fit, t_fit, phi0], wl_u, 'linear_n')
    print(f"    {label:20s} [LinearN] n0={n0_fit:.4f} n1={n1_fit:+.2e}/nm-1"
          f"  t={rd['t_um']:.2f} µm  n_mean={rd['n_mean']:.4f}  nt={rd['nt_um']:.2f} µm"
          f"  V={float(np.mean(V_u)):.4f}  phi0={phi0:.3f}  obj={res.fun:.2e}")

    # PRESERVED: adaptive fit window (currently using fixed 11000-18000 cm⁻¹)
    # wn_full_m   = fft_info['wn_u_full']
    # norm_full_m = fft_info['norm_u_full']
    # wl_full_m   = 1.0 / wn_full_m
    # n_full_m    = n0_fit + n1_fit * wn_full_m
    # phase_full_m = 4.0 * np.pi * n_full_m * t_fit * wn_full_m
    # V_full_m     = fresnel_V(n_full_m, wl_full_m)
    # wn_lo_m, wn_hi_m = find_fit_window(wn_full_m, norm_full_m, phase_full_m, V_u=V_full_m)
    return t_fit, phi0, n0_fit, n1_fit, fringe_win, wn_u, None, None


def _fine_fit_sigma(model_name, params, wn_u, norm_u):
    """Per-parameter 1-σ uncertainties from the LSQ covariance at the fit optimum.

    Builds the physical-model residual vector r(p) = norm_u - V·cos(4π·n(p)·t·wn + φ₀),
    computes a two-sided finite-difference Jacobian J (N × k), and derives
    pcov = σ²_res · pinv(Jᵀ J) with σ²_res = SSE / (N − k).  Returns sigmas for
    the derived quantities (n_mean, t_um, nt_um, phi0) with chain-rule
    propagation.  Units: σ_t_um and σ_nt_um in µm (matching t_um/nt_um values
    elsewhere); internal fit math runs with t in nm against wn in 1/nm.

    params ordering mirrors the fitters:
      - constant_n : [n, t, phi0]
      - cauchy     : [A, B, t, phi0]
      - linear_n   : [n0, n1, t, phi0]
    """
    wn_u   = np.asarray(wn_u, float)
    norm_u = np.asarray(norm_u, float)
    wl_u   = 1.0 / wn_u
    N      = wn_u.size
    nan_out = {'n_mean': np.nan, 't_um': np.nan, 'nt_um': np.nan, 'phi0': np.nan}

    if model_name == 'constant_n':
        n_fit, t_fit, phi0_fit = params
        p0 = np.array([n_fit, t_fit, phi0_fit], float)
        def model_fn(p):
            n, t, phi0 = p
            n_arr = np.full_like(wl_u, float(n))
            V_u   = fresnel_V(n_arr, wl_u)
            phi   = 4.0 * np.pi * float(n) * float(t) * wn_u + float(phi0)
            return V_u * np.cos(phi)
    elif model_name == 'cauchy':
        A_fit, B_fit, t_fit, phi0_fit = params
        p0 = np.array([A_fit, B_fit, t_fit, phi0_fit], float)
        def model_fn(p):
            A, B, t, phi0 = p
            n_u = A + B / wl_u**2
            V_u = fresnel_V(n_u, wl_u)
            phi = 4.0 * np.pi * n_u * float(t) * wn_u + float(phi0)
            return V_u * np.cos(phi)
    elif model_name == 'linear_n':
        n0_fit, n1_fit, t_fit, phi0_fit = params
        p0 = np.array([n0_fit, n1_fit, t_fit, phi0_fit], float)
        def model_fn(p):
            n0, n1, t, phi0 = p
            n_u = n0 + n1 * wn_u
            V_u = fresnel_V(n_u, wl_u)
            phi = 4.0 * np.pi * n_u * float(t) * wn_u + float(phi0)
            return V_u * np.cos(phi)
    else:
        return nan_out

    k = p0.size
    if N <= k:
        return {'n_mean': np.inf, 't_um': np.inf, 'nt_um': np.inf, 'phi0': np.inf}

    r0 = norm_u - model_fn(p0)
    sse = float(np.sum(r0**2))
    sigma2_res = sse / max(N - k, 1)

    J = np.zeros((N, k), dtype=float)
    for i in range(k):
        h = 1e-6 * max(abs(p0[i]), 1.0)
        p_plus  = p0.copy(); p_plus[i]  += h
        p_minus = p0.copy(); p_minus[i] -= h
        # residual = norm_u - model; d_residual/dp_i = -d_model/dp_i
        J[:, i] = -(model_fn(p_plus) - model_fn(p_minus)) / (2.0 * h)

    try:
        inv_JTJ = np.linalg.pinv(J.T @ J, rcond=1e-12)
    except Exception:
        return nan_out
    pcov = sigma2_res * inv_JTJ

    diag = np.diag(pcov)
    if not np.all(np.isfinite(diag)) or np.any(diag < 0):
        sigma_res = float(np.sqrt(max(sigma2_res, 0.0)))
        t_abs = abs(p0[1] if model_name == 'constant_n' else p0[2])
        n_floor = abs(p0[0]) if model_name == 'constant_n' else 1.4
        return {
            'n_mean': sigma_res * n_floor,
            't_um':   sigma_res * t_abs * _NM_TO_UM,
            'nt_um':  sigma_res * t_abs * n_floor * _NM_TO_UM,
            'phi0':   sigma_res,
        }
    sig_raw = np.sqrt(diag)

    wl_bar = float(np.mean(wl_u))
    wn_bar = float(np.mean(wn_u))

    if model_name == 'constant_n':
        n_val, t_val, _ = params
        sig_n  = float(sig_raw[0])
        sig_t  = float(sig_raw[1])
        sig_p0 = float(sig_raw[2])
        cov_nt = float(pcov[0, 1])
        var_nt = (t_val * sig_n)**2 + (n_val * sig_t)**2 + 2.0 * n_val * t_val * cov_nt
    elif model_name == 'cauchy':
        A, B, t_val, _ = params
        sig_t  = float(sig_raw[2])
        sig_p0 = float(sig_raw[3])
        var_nmean = (sig_raw[0]**2
                     + (sig_raw[1] / wl_bar**2)**2
                     + 2.0 * pcov[0, 1] / wl_bar**2)
        sig_n = float(np.sqrt(max(var_nmean, 0.0)))
        n_val = A + B / wl_bar**2
        cov_nmean_t = pcov[0, 2] + pcov[1, 2] / wl_bar**2
        var_nt = ((t_val * sig_n)**2 + (n_val * sig_t)**2
                  + 2.0 * n_val * t_val * cov_nmean_t)
    else:  # linear_n
        n0, n1, t_val, _ = params
        sig_t  = float(sig_raw[2])
        sig_p0 = float(sig_raw[3])
        var_nmean = (sig_raw[0]**2
                     + (wn_bar * sig_raw[1])**2
                     + 2.0 * wn_bar * pcov[0, 1])
        sig_n = float(np.sqrt(max(var_nmean, 0.0)))
        n_val = n0 + n1 * wn_bar
        cov_nmean_t = pcov[0, 2] + wn_bar * pcov[1, 2]
        var_nt = ((t_val * sig_n)**2 + (n_val * sig_t)**2
                  + 2.0 * n_val * t_val * cov_nmean_t)

    sig_nt = float(np.sqrt(max(var_nt, 0.0)))
    return {'n_mean': sig_n,
            't_um':   sig_t * _NM_TO_UM,
            'nt_um':  sig_nt * _NM_TO_UM,
            'phi0':   sig_p0}


# -- Fitting: Sellmeier dispersion (B1, C1, B2, C2, t) -----------------------

def fit_signal_sellmeier(fft_info, label=""):
    """5-D Nelder-Mead over (B1, C1, B2, C2, t) with two-term Sellmeier dispersion."""
    wn_u   = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    nt0    = fft_info['nt_est']
    V0     = fft_info['peak_amp']

    wl_u   = 1.0 / wn_u
    wl_ctr = float(np.mean(wl_u))
    n0_0   = float(fresnel_n_from_V(V0, wl_ctr))
    assert n0_0 >= 1.0, f"FFT-seed n0_0 out of range: {n0_0}"
    t0     = nt0 / n0_0

    C1_0 = 73.76 ** 2       # ~5441 nm² (UV pole)
    C2_0 = 32790.0 ** 2     # ~1.075e9 nm² (IR pole)
    B2_0 = 0.0
    B1_0 = (n0_0 ** 2 - 1.0) * (wl_ctr ** 2 - C1_0) / wl_ctr ** 2

    def residual(params):
        B1, C1, B2, C2, t = params
        t    = float(np.clip(t, T_BOUNDS_NM[0], T_BOUNDS_NM[1]))
        wl2  = wl_u ** 2
        n_sq = 1.0 + B1 * wl2 / (wl2 - C1) + B2 * wl2 / (wl2 - C2)
        n_u  = np.sqrt(np.clip(n_sq, 1.0, None))
        n_mean = float(np.mean(n_u))
        if n_mean < 0.5 or n_mean > 10.0:
            return 1e12
        phi      = 4.0 * np.pi * n_u * t * wn_u
        C, S     = np.cos(phi), np.sin(phi)
        V_u      = fresnel_V(n_u, wl_u)
        VC, VS   = V_u * C, V_u * S
        a, b     = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
        amp_free = float(np.hypot(a, b))
        assert amp_free > 1e-6, f"amp_free degenerate: {amp_free}"
        model    = (a * VC + b * VS) / amp_free
        return float(np.mean((norm_u - model) ** 2))

    t_step = max(t0 * 0.02, 200.0)
    init_simplex = np.array([
        [B1_0,       C1_0,       B2_0,       C2_0,       t0         ],
        [B1_0 + 0.3, C1_0,       B2_0,       C2_0,       t0         ],
        [B1_0,       C1_0 * 1.5, B2_0,       C2_0,       t0         ],
        [B1_0,       C1_0,       B2_0 + 0.5, C2_0,       t0         ],
        [B1_0,       C1_0,       B2_0,       C2_0 * 2.0, t0         ],
        [B1_0,       C1_0,       B2_0,       C2_0,       t0 + t_step],
    ])
    res = minimize(residual, [B1_0, C1_0, B2_0, C2_0, t0], method='Nelder-Mead',
                   options=dict(initial_simplex=init_simplex,
                                maxiter=15000, xatol=0.01, fatol=1e-14))
    B1_fit, C1_fit, B2_fit, C2_fit, t_fit = res.x
    t_fit = float(np.clip(t_fit, T_BOUNDS_NM[0], T_BOUNDS_NM[1]))

    wl2    = wl_u ** 2
    n_sq   = 1.0 + B1_fit * wl2 / (wl2 - C1_fit) + B2_fit * wl2 / (wl2 - C2_fit)
    n_u    = np.sqrt(np.clip(n_sq, 1.0, None))
    phi    = 4.0 * np.pi * n_u * t_fit * wn_u
    C, S   = np.cos(phi), np.sin(phi)
    V_u    = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    a, b   = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
    phi0       = float(np.arctan2(-b, a)) if FIT_PHI0 else 0.0
    amp        = float(np.hypot(a, b))
    assert amp > 1e-6, f"amp degenerate: {amp}"
    fringe_win = (a * VC + b * VS) / amp

    rd = _dispersion_result_dict([B1_fit, C1_fit, B2_fit, C2_fit, t_fit, phi0], wl_u, 'sellmeier')
    print(f"    {label:20s} [Sellmeier] B1={B1_fit:.4f} C1={C1_fit:.0f}"
          f"  B2={B2_fit:.4f} C2={C2_fit:.0f}"
          f"  t={rd['t_um']:.2f} µm  n_mean={rd['n_mean']:.4f}  nt={rd['nt_um']:.2f} µm"
          f"  V={float(np.mean(V_u)):.4f}  phi0={phi0:.3f}  obj={res.fun:.2e}")
    return B1_fit, C1_fit, B2_fit, C2_fit, t_fit, phi0, fringe_win, wn_u, None, None


# -- Multi-scale variance analysis --------------------------------------------

# Map model name → (fit_function, param_names, param_extractor)
# param_extractor: callable(fit_result, fft_info) → dict with param_names keys + 'n_mean', 'nt'
def _msv_extract_constant_n(fit_result, fft_info):
    nt_fit, V_fit, phi0, _fringe_win = fit_result
    wn_u = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    wl_ref = 1.0 / float(np.mean(wn_u))
    n_fit = fresnel_n_from_V(V_fit, wl_ref)
    t_fit = nt_fit / max(float(n_fit), 1e-6)
    # Recompute lstsq to get covariance → σ_n, σ_t (sigma_t already in µm)
    freq = 2.0 * nt_fit
    C = np.cos(2.0 * np.pi * freq * wn_u)
    S = np.sin(2.0 * np.pi * freq * wn_u)
    X = np.column_stack([C, S])
    ab = np.linalg.lstsq(X, norm_u, rcond=None)[0]
    sigma_n, sigma_t, _ = _lstsq_V_n_t_errors(
        X, norm_u, float(ab[0]), float(ab[1]), wl_ref, nt_fit)
    nt_um_v = nt_fit * _NM_TO_UM
    t_um_v = t_fit * _NM_TO_UM
    return dict(nt=nt_um_v, n_mean=float(n_fit), t=t_um_v, phi0=phi0,
                n_mean_err=sigma_n, t_err=sigma_t,
                nt_err=nt_um_v * sigma_n / max(float(n_fit), 1e-6),
                n_mean_lo_edge=float(n_fit), n_mean_hi_edge=float(n_fit),
                nt_lo_edge=nt_um_v, nt_hi_edge=nt_um_v,
                _model='constant_n')

def _msv_extract_cauchy(fit_result, fft_info):
    A, B, t, phi0, _fw, _wn, _, _ = fit_result
    wn_u = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    wl_u = 1.0 / wn_u
    B = max(B, 0.0)
    n_u = A + B / wl_u ** 2
    n_mean = float(np.mean(n_u))
    # Recompute lstsq for covariance
    phi = 4.0 * np.pi * n_u * t * wn_u
    C, S = np.cos(phi), np.sin(phi)
    V_u = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    X = np.column_stack([VC, VS])
    ab = np.linalg.lstsq(X, norm_u, rcond=None)[0]
    wl_ref = float(np.mean(wl_u))
    sigma_n, sigma_t, _ = _lstsq_V_n_t_errors(
        X, norm_u, float(ab[0]), float(ab[1]), wl_ref, n_mean * t)
    t_um_v = t * _NM_TO_UM
    nt_um_v = n_mean * t_um_v
    return dict(A=A, B=B, t=t_um_v, n_mean=n_mean, nt=nt_um_v,
                n_mean_err=sigma_n, t_err=sigma_t,
                nt_err=nt_um_v * sigma_n / max(n_mean, 1e-6),
                n_mean_lo_edge=float(n_u[0]), n_mean_hi_edge=float(n_u[-1]),
                nt_lo_edge=float(n_u[0]) * t_um_v, nt_hi_edge=float(n_u[-1]) * t_um_v,
                phi0=phi0, _model='cauchy')

def _msv_extract_linear_n(fit_result, fft_info):
    # fit_signal_linear_n returns (t, phi0, n0, n1, fringe_win, wn_u, None, None)
    t, phi0, n0, n1, _fw, _wn, _, _ = fit_result
    wn_u = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    wl_u = 1.0 / wn_u
    n_u = n0 + n1 * wn_u
    n_mean = float(np.mean(n_u))
    # Recompute lstsq for covariance
    phi = 4.0 * np.pi * n_u * t * wn_u
    C, S = np.cos(phi), np.sin(phi)
    V_u = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    X = np.column_stack([VC, VS])
    ab = np.linalg.lstsq(X, norm_u, rcond=None)[0]
    wl_ref = float(np.mean(wl_u))
    sigma_n, sigma_t, _ = _lstsq_V_n_t_errors(
        X, norm_u, float(ab[0]), float(ab[1]), wl_ref, n_mean * t)
    t_um_v = t * _NM_TO_UM
    nt_um_v = n_mean * t_um_v
    return dict(n0=n0, n1=n1, t=t_um_v, n_mean=n_mean, nt=nt_um_v,
                n_mean_err=sigma_n, t_err=sigma_t,
                nt_err=nt_um_v * sigma_n / max(n_mean, 1e-6),
                n_mean_lo_edge=float(n_u[0]), n_mean_hi_edge=float(n_u[-1]),
                nt_lo_edge=float(n_u[0]) * t_um_v, nt_hi_edge=float(n_u[-1]) * t_um_v,
                phi0=phi0, _model='linear_n')

def _msv_extract_sellmeier(fit_result, fft_info):
    B1, C1, B2, C2, t, phi0, _fw, _wn, _, _ = fit_result
    wn_u = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    wl_u = 1.0 / wn_u
    wl2 = wl_u ** 2
    n_sq = 1.0 + B1 * wl2 / (wl2 - C1) + B2 * wl2 / (wl2 - C2)
    n_u = np.sqrt(np.clip(n_sq, 1.0, None))
    n_mean = float(np.mean(n_u))
    # Recompute lstsq for covariance
    phi = 4.0 * np.pi * n_u * t * wn_u
    C, S = np.cos(phi), np.sin(phi)
    V_u = fresnel_V(n_u, wl_u)
    VC, VS = V_u * C, V_u * S
    X = np.column_stack([VC, VS])
    ab = np.linalg.lstsq(X, norm_u, rcond=None)[0]
    wl_ref = float(np.mean(wl_u))
    sigma_n, sigma_t, _ = _lstsq_V_n_t_errors(
        X, norm_u, float(ab[0]), float(ab[1]), wl_ref, n_mean * t)
    t_um_v = t * _NM_TO_UM
    nt_um_v = n_mean * t_um_v
    return dict(B1=B1, C1=C1, B2=B2, C2=C2, t=t_um_v, n_mean=n_mean, nt=nt_um_v,
                n_mean_err=sigma_n, t_err=sigma_t,
                nt_err=nt_um_v * sigma_n / max(n_mean, 1e-6),
                n_mean_lo_edge=float(n_u[0]), n_mean_hi_edge=float(n_u[-1]),
                nt_lo_edge=float(n_u[0]) * t_um_v, nt_hi_edge=float(n_u[-1]) * t_um_v,
                phi0=phi0, _model='sellmeier')

def _compute_demod_preprocessing(wn_u_full, sig_u_full, nt):
    """Apply the seven demod preprocessing pipelines used by _run_all_fitters.

    Each pipeline conditions sig_u_full so a Hilbert transform can recover an
    instantaneous V(wn) and phase(wn). Variants differ in how the slow baseline
    is removed before Hilbert. Returns {variant: preprocessed_signal}.
    """
    # Polynomial detrend (degree 4)
    _hb_trend = np.polyval(np.polyfit(wn_u_full, sig_u_full, 4), wn_u_full)
    _hb_trend = np.maximum(_hb_trend, 0.01 * float(_hb_trend.max()))
    hb_detrended = (sig_u_full - _hb_trend) / _hb_trend

    # Fringe-period estimate for peak-finding distances
    _dw = np.median(np.abs(np.diff(wn_u_full)))
    _fringe_period_pts = max(int(round(1.0 / (2.0 * nt * _dw))), 5) if nt > 0 else 30
    _hb_dist = max(_fringe_period_pts * 2 // 3, 5)

    # Envelope normalization
    _midline_u = extract_mean_envelope(wn_u_full, sig_u_full, distance=_hb_dist)
    _midline_u = np.clip(_midline_u, 1e-6, None)
    hb_envelope = (sig_u_full - _midline_u) / _midline_u

    # Detrend + subtract envelope midline
    _midline_det = extract_mean_envelope(wn_u_full, hb_detrended, distance=_hb_dist)
    hb_det_submid = hb_detrended - _midline_det

    # Savitzky-Golay baseline + envelope midline correction
    _sg_win = _fringe_period_pts * 3
    _sg_win = _sg_win + 1 if _sg_win % 2 == 0 else _sg_win
    _sg_win = max(_sg_win, 5)
    _sg_baseline = savgol_filter(sig_u_full, _sg_win, 2)
    _sg_baseline = np.clip(_sg_baseline, 1e-6, None)
    hb_sg_raw = (sig_u_full - _sg_baseline) / _sg_baseline
    _midline_sg = extract_mean_envelope(wn_u_full, hb_sg_raw, distance=_hb_dist)
    hb_sg = hb_sg_raw - _midline_sg

    # Univariate spline baseline
    _us_s = len(sig_u_full) * np.var(sig_u_full - savgol_filter(sig_u_full, _sg_win, 2))
    try:
        _us_spl = UnivariateSpline(wn_u_full, sig_u_full, s=_us_s, k=3)
        _us_baseline = _us_spl(wn_u_full)
        _us_baseline = np.clip(_us_baseline, 1e-6, None)
    except Exception:
        _us_baseline = np.clip(savgol_filter(sig_u_full, _sg_win, 2), 1e-6, None)
    hb_us = (sig_u_full - _us_baseline) / _us_baseline

    # ALS baseline (symmetric midline, p=0.5)
    _als_lam = float(_fringe_period_pts) ** 2
    _als_baseline = als_baseline(sig_u_full, lam=_als_lam, p=0.5, niter=10)
    _als_baseline = np.clip(_als_baseline, 1e-6, None)
    hb_als = (sig_u_full - _als_baseline) / _als_baseline

    # Rolling-ball + SG midline correction
    _rb_size = max(_fringe_period_pts, 5)
    _rb_baseline = grey_opening(sig_u_full, size=_rb_size)
    _rb_baseline = np.clip(_rb_baseline, 1e-6, None)
    _rb_norm = (sig_u_full - _rb_baseline) / _rb_baseline
    _rb_sg_mid = savgol_filter(_rb_norm, _sg_win, 2)
    hb_rb_sg = _rb_norm - _rb_sg_mid

    return {
        'det': hb_detrended,
        'env': hb_envelope,
        'de': hb_det_submid,
        'sg': hb_sg,
        'us': hb_us,
        'als': hb_als,
        'rb': hb_rb_sg,
    }


def _compute_demod_dict(wn_u_full, sig_u_full, wl, raw, nt, norm_u_full=None,
                        cauchy_params=None, linear_n_params=None,
                        constant_n_phase_params=None):
    """Compute the full demod dict matching result['demod'] shape.

    Runs the seven preprocessing variants, applies Hilbert + defringe to each,
    plus the FFT-notch filter (no Hilbert), plus the three model-dispersion
    + DemodV variants when their params are supplied.

    cauchy_params : list [A, B, t, phi0] or None — t in nm (fitter convention)
    linear_n_params : list [n0, n1, t, phi0] or None — t in nm (fitter convention)
    constant_n_phase_params : (nt_nm, phi0) tuple — n*t in nm; constant_n uses
        a different shape than the other dispersion params.
    """
    preprocessed = _compute_demod_preprocessing(wn_u_full, sig_u_full, nt)

    out = {
        # Disabled variants (kept as None placeholders for shape compatibility)
        'nt_raw': 0.0,
        'nt_post_trend': 0.0,
        'nt_post_midline': 0.0,
    }

    # Only the nt_* scalars are consumed downstream (diagnostic print + demod params
    # CSV); the per-variant defringed I_clean arrays were never read, so skip building
    # them (avoids 7 discarded Hilbert+defringe passes per channel). nt_* outputs are
    # exposed in µm (matching nt_um elsewhere); internal phase math runs in nm.
    for variant in ['det', 'env', 'de', 'sg', 'us', 'als', 'rb']:
        sig_pp = preprocessed[variant]
        _V, _phase, nt_v, _phi0_v = hilbert_standalone(wn_u_full, sig_pp, nt_fft_nm=nt)
        out[f'nt_{variant}'] = float(nt_v) * _NM_TO_UM

    # FFT-notch (no Hilbert): only nt_notch is consumed; I_clean here was unread.
    _I_notch, nt_notch, _ = defringe_fft_notch(wn_u_full, sig_u_full, wl, raw, nt)
    out['nt_notch'] = float(nt_notch) * _NM_TO_UM if nt_notch is not None else 0.0

    # Dispersion-phase + demod V variants (only when norm_u_full + params supplied)
    wl_on_wn = 1.0 / wn_u_full
    if norm_u_full is not None and cauchy_params is not None:
        n_hc, t_hc, phi0_hc = _dispersion_n(cauchy_params, wl_on_wn, 'cauchy')
        phase_hc = 4.0 * np.pi * n_hc * t_hc / wl_on_wn + phi0_hc
        V_hc, phi0_hc_dm = demod_extract_V(wn_u_full, norm_u_full, phase_hc)
        out['I_clean_cauchy'] = defringe_with_demod_V(V_hc, phase_hc, phi0_hc_dm, wn_u_full, wl, raw)
        out['nt_cauchy'] = float(np.mean(n_hc) * t_hc) * _NM_TO_UM
    else:
        out['I_clean_cauchy'] = None
        out['nt_cauchy'] = None

    if norm_u_full is not None and linear_n_params is not None:
        n_hl, t_hl, phi0_hl = _dispersion_n(linear_n_params, wl_on_wn, 'linear_n')
        phase_hl = 4.0 * np.pi * n_hl * t_hl / wl_on_wn + phi0_hl
        V_hl, phi0_hl_dm = demod_extract_V(wn_u_full, norm_u_full, phase_hl)
        out['I_clean_linear'] = defringe_with_demod_V(V_hl, phase_hl, phi0_hl_dm, wn_u_full, wl, raw)
        out['nt_linear'] = float(np.mean(n_hl) * t_hl) * _NM_TO_UM
    else:
        out['I_clean_linear'] = None
        out['nt_linear'] = None

    if norm_u_full is not None and constant_n_phase_params is not None:
        nt_cw, phi0_cw = constant_n_phase_params
        phase_hw = 4.0 * np.pi * nt_cw / wl_on_wn + phi0_cw
        V_hw, phi0_hw_dm = demod_extract_V(wn_u_full, norm_u_full, phase_hw)
        out['I_clean_constant'] = defringe_with_demod_V(V_hw, phase_hw, phi0_hw_dm, wn_u_full, wl, raw)
        out['nt_constant'] = float(nt_cw) * _NM_TO_UM
    else:
        out['I_clean_constant'] = None
        out['nt_constant'] = None

    return out


def _msv_n_from_wl(wr, wl):
    """Compute n(wl) array from per-window result dict and wavelength array (nm).
    Delegates to _dispersion_n for the actual model evaluation.

    `wr['t']` / `wr['nt']` are stored in µm; _dispersion_n expects t in nm
    (paired with wl in nm), so we scale up at this boundary. This is parallel
    to `_params_from_singlewindow_row`, which does the same conversion for the
    CSV-row shape; this helper exists separately because `wr` carries an
    extra `_model` key and a constant_n nt-fallback that the row helper lacks.
    """
    m = wr.get('_model', 'constant_n')
    phi0 = wr.get('phi0', 0.0)
    _t_um = wr.get('t')
    _t_nm = float(_t_um) * 1000.0 if _t_um is not None else 0.0
    if m == 'cauchy':
        params = (wr['A'], wr['B'], _t_nm, phi0)
    elif m == 'linear_n':
        params = (wr['n0'], wr['n1'], _t_nm, phi0)
    elif m == 'sellmeier':
        params = (wr['B1'], wr['C1'], wr['B2'], wr['C2'], _t_nm, phi0)
    else:  # constant_n
        if _t_um is None:
            _nt_um = wr.get('nt', 0.0)
            _t_nm = (float(_nt_um) * 1000.0
                     / max(wr.get('n_mean', 1.0), 1e-6))
        params = (wr.get('n_mean', np.nan), _t_nm, phi0)
    n, _, _ = _dispersion_n(
        params, wl, m if m in ('cauchy', 'linear_n', 'sellmeier') else 'constant_n')
    return n


def fit_signal_band_integral(fft_info, label=""):
    """MSV 'fit' = nt+φ₀ from the LSQ (the band integral has no phase), amplitude V swapped
    for the band-integrated value. Returns the constant_n tuple shape (nt, V, phi0,
    fringe_win) so the defringe reconstruction is correctly phased. Downstream the extract
    turns V into n_band = fresnel_n_from_V(V), so the rendered curve uses n_band's OWN
    Fresnel envelope — it differs from the constant_n curve by amplitude AND that envelope,
    not by height alone. Band width comes from the template (per _run_all_fitters)."""
    nt_fit, _V_lsq, phi0, fringe_win = fit_signal_constant_n(fft_info, label=label, quiet=True)
    V_band = band_integrated_amplitude(
        fft_info['wn_u'], fft_info['norm_u'], nt_fit,
        halfwidth_um=float(fft_info.get('band_halfwidth_um', NOTCH_HALFWIDTH_UM)))
    return nt_fit, V_band, phi0, fringe_win


def _msv_extract_band_integral(fit_result, fft_info):
    nt_fit, V_band, phi0, _fw = fit_result
    wn_u = fft_info['wn_u']
    wl_ref = 1.0 / float(np.mean(wn_u))
    n_fit = fresnel_n_from_V(min(float(V_band), 0.9999), wl_ref)
    t_fit = nt_fit / max(float(n_fit), 1e-6)
    nt_um_v = nt_fit * _NM_TO_UM
    t_um_v = t_fit * _NM_TO_UM
    return dict(nt=nt_um_v, n_mean=float(n_fit), t=t_um_v, phi0=phi0,
                n_mean_err=0.0, t_err=0.0, nt_err=0.0,
                n_mean_lo_edge=float(n_fit), n_mean_hi_edge=float(n_fit),
                nt_lo_edge=nt_um_v, nt_hi_edge=nt_um_v,
                _model='band_integral')


_MSV_MODELS = {
    'constant_n': dict(
        fit_func=fit_signal_constant_n,
        param_names=['nt'],
        extract=_msv_extract_constant_n,
    ),
    'band_integral': dict(
        fit_func=fit_signal_band_integral,
        param_names=['nt'],
        extract=_msv_extract_band_integral,
    ),
    'cauchy': dict(
        fit_func=fit_signal_cauchy,
        param_names=['A', 'B', 't'],
        extract=_msv_extract_cauchy,
    ),
    'linear_n': dict(
        fit_func=fit_signal_linear_n,
        param_names=['n0', 'n1', 't'],
        extract=_msv_extract_linear_n,
    ),
    'sellmeier': dict(
        fit_func=fit_signal_sellmeier,
        param_names=['B1', 'C1', 'B2', 'C2', 't'],
        extract=_msv_extract_sellmeier,
    ),
}


def multiscale_variance_analysis(wn_u, norm_u, fft_info_template, model,
                                  widths_cm=None, label=""):
    """Tile spectrum into non-overlapping windows at multiple scales and fit each.

    Parameters
    ----------
    wn_u : 1-D array
        Uniform wavenumber grid (nm⁻¹).
    norm_u : 1-D array
        Normalized fringe signal on that grid.
    fft_info_template : dict
        Base fft_info dict (must contain 'nt_est', 'peak_amp', etc.).
    model : str
        One of 'constant_n', 'cauchy', 'linear_n', 'sellmeier'.
    widths_cm : list of float, optional
        Window widths in cm⁻¹ to sweep.  Defaults to MULTISCALE_WIDTHS_CM.
    label : str
        Label for print output.

    Returns
    -------
    dict with keys:
        widths_cm, model, param_names, derived_names,
        param_variance, derived_variance, param_means, derived_means,
        per_window, n_windows
    """
    if widths_cm is None:
        widths_cm = MULTISCALE_WIDTHS_CM
    minfo = _MSV_MODELS[model]
    fit_func = minfo['fit_func']
    param_names = minfo['param_names']
    extract = minfo['extract']
    derived_names = ['n_mean', 't', 'nt']
    if FIT_PHI0:
        derived_names.append('phi0')
    all_names = param_names + [d for d in derived_names if d not in param_names]

    wn_min, wn_max = float(wn_u[0]), float(wn_u[-1])
    wn_span_cm = (wn_max - wn_min) * 1e7  # convert nm⁻¹ to cm⁻¹

    result = dict(
        widths_cm=[], model=model,
        param_names=list(param_names), derived_names=list(derived_names),
        param_variance={k: [] for k in param_names},
        derived_variance={k: [] for k in derived_names},
        param_means={k: [] for k in param_names},
        derived_means={k: [] for k in derived_names},
        per_window={},
        n_windows=[],
    )

    for width_cm in widths_cm:
        width_wn = width_cm * 1e-7   # cm⁻¹ → nm⁻¹
        if width_wn > (wn_max - wn_min):
            # Window wider than spectrum — skip
            continue

        # Tile non-overlapping windows
        edges = np.arange(wn_min, wn_max, width_wn)
        window_results = []
        window_centers_cm = []
        for wn_lo in edges:
            wn_hi = wn_lo + width_wn
            if wn_hi > wn_max + 1e-12:
                break
            mask = (wn_u >= wn_lo) & (wn_u <= wn_hi)
            if mask.sum() < 20:
                continue
            sub_wn = wn_u[mask]
            sub_norm = norm_u[mask]
            sub_fi = {**fft_info_template,
                      'wn_u': sub_wn, 'norm_u': sub_norm,
                      'wn_u_full': sub_wn, 'norm_u_full': sub_norm}
            wn_center_cm = float((wn_lo + wn_hi) / 2.0) * 1e7  # nm⁻¹ → cm⁻¹
            try:
                fit_result = fit_func(sub_fi, label=f'{label} msv {width_cm}cm')
                params = extract(fit_result, sub_fi)
                params['wn_center_cm'] = wn_center_cm
                params['wn_lo_cm'] = float(wn_lo) * 1e7
                params['wn_hi_cm'] = float(wn_hi) * 1e7
                window_results.append(params)
                window_centers_cm.append(wn_center_cm)
            except Exception:
                continue  # fit failed — exclude this window

        n_win = len(window_results)
        if n_win < 2:
            # Not enough windows for variance — skip this width
            continue

        result['widths_cm'].append(width_cm)
        result['n_windows'].append(n_win)
        result['per_window'][width_cm] = window_results

        for name in all_names:
            vals = np.array([wr[name] for wr in window_results])
            var = float(np.var(vals, ddof=1))
            mean = float(np.mean(vals))
            if name in param_names:
                result['param_variance'][name].append(var)
                result['param_means'][name].append(mean)
            else:
                result['derived_variance'][name].append(var)
                result['derived_means'][name].append(mean)

    # Convert lists to arrays
    result['widths_cm'] = np.array(result['widths_cm'])
    result['n_windows'] = np.array(result['n_windows'])
    for name in param_names:
        result['param_variance'][name] = np.array(result['param_variance'][name])
        result['param_means'][name] = np.array(result['param_means'][name])
    for name in derived_names:
        result['derived_variance'][name] = np.array(result['derived_variance'][name])
        result['derived_means'][name] = np.array(result['derived_means'][name])

    if len(result['widths_cm']) > 0:
        print(f"    {label:20s}  [{model}] multiscale: "
              f"{len(result['widths_cm'])} widths, "
              f"{result['n_windows'][0]}-{result['n_windows'][-1]} windows")
        for name in all_names:
            d = result['param_variance'] if name in param_names else result['derived_variance']
            m = result['param_means'] if name in param_names else result['derived_means']
            if len(d[name]) > 0:
                std_at_largest = float(np.sqrt(d[name][-1])) if d[name][-1] > 0 else 0.0
                print(f"      {name:10s}  mean={m[name][-1]:.4g}  "
                      f"std(largest win)={std_at_largest:.4g}")
        # Per-window values at every width
        hdr_names = [n for n in all_names if n != 'wn_center_cm']
        hdr = '  wn_center(cm-1)  ' + '  '.join(f'{n:>12s}' for n in hdr_names)
        for pw_width in sorted(result['per_window'].keys()):
            pw = result['per_window'][pw_width]
            if not pw:
                continue
            print(f"      Per-window @ {pw_width:.0f} cm-1:")
            print(f"      {hdr}")
            for wr in pw:
                vals = '  '.join(f'{wr.get(n, 0):>12.4g}' for n in hdr_names)
                wn_ctr = wr['wn_center_cm']
                print(f"      {wn_ctr:>18.0f}  {vals}")
    else:
        print(f"    {label:20s}  [{model}] multiscale: no valid widths (spectrum too narrow?)")

    return result


_MSV_MODEL_COLORS = {'constant_n': 'darkred', 'cauchy': 'darkorange',
                     'linear_n': 'seagreen', 'sellmeier': 'magenta'}

# Cross-dataset / multiscale plot color overrides. Keys are substring-matched
# against folder names. Picks aim for colorblind-friendly separation within
# each pressure-medium plot and no shared color across plots.
_CROSS_DATASET_COLOR_OVERRIDES = {
    # KCl plot
    'Boba_ch114':    'tab:olive',
    'Chewy_KBO':     'tab:pink',
    'Chewy_ch29':    'tab:brown',
    'Luke_KBO':      'tab:gray',
    'Y04_Fo481':     'tab:cyan',
    # LiF plot
    'Boba_Alm100':   'tab:blue',
    'Chewy_Alm100G': 'tab:green',
    'Y03_ch29':      'tab:purple',
    'Y04_ch114':     'tab:orange',
}
# Per-dataset marker shapes for cross-dataset plots, mirroring the color
# overrides above so a given dataset keeps its marker across the KCl/LiF and
# grid/standalone variants. Square ('s') is reserved for the Proctor/Spataru
# reference traces, 'D' for narrow-fit overlays, and '*' for EoS stars, so the
# cycle and overrides steer clear of them.
_CROSS_DATASET_MARKER_CYCLE = ['p', 'h', 'v', '^', 'd']
_CROSS_DATASET_MARKER_OVERRIDES = {
    # KCl plot
    'Boba_ch114':    'p',
    'Chewy_KBO':     'h',
    'Chewy_ch29':    'v',
    'Luke_KBO':      '^',
    'Y04_Fo481':     'd',
    # LiF plot
    'Boba_Alm100':   'p',
    'Chewy_Alm100G': 'h',
    'Y03_ch29':      'v',
    'Y04_ch114':     '^',
}


# Shapes that read visually larger at a given markersize and so are drawn one
# step smaller than the others in the publish per-dataset marker swap.
_CROSS_DATASET_SMALL_MARKERS = {'d', 'v', '^'}


def _cross_dataset_marker(folder_name, ds_idx):
    """Marker shape for one dataset in the cross-dataset plots.

    Mirrors the color-assignment logic: a per-name override wins, else fall
    back to the index-based cycle (distinct within any single plot of up to
    len(cycle) datasets).
    """
    for _key, _m in _CROSS_DATASET_MARKER_OVERRIDES.items():
        if _key in folder_name:
            return _m
    return _CROSS_DATASET_MARKER_CYCLE[ds_idx % len(_CROSS_DATASET_MARKER_CYCLE)]


def _cross_dataset_zorder_map(datasets, base=5.0):
    """Map folder_name -> base data zorder so datasets with FEWER points draw
    on top (higher zorder), keeping sparse series from hiding behind dense ones.

    Datasets are ranked by point count (descending), so the densest gets `base`
    and the sparsest the highest offset. Callers use the returned value for
    filled markers and value+0.5 for open/decomp markers. All values stay above
    the overlay zorders (narrow-fit=4, EoS=3, Proctor refs=1).
    """
    _counts = {fn: len(ds['series']) for fn, ds in datasets.items()}
    _ranked = sorted(datasets, key=lambda fn: _counts[fn], reverse=True)
    return {fn: base + i for i, fn in enumerate(_ranked)}
_MSV_UNITS = {'n_mean': '', 't': ' (\u00b5m)', 'nt': ' (\u00b5m)', 'phi0': ' (rad)',
              'A': '', 'B': ' (nm\u00b2)', 'n0': '', 'n1': ' (nm\u00b2)',
              'B1': '', 'C1': ' (nm\u00b2)', 'B2': '', 'C2': ' (nm\u00b2)'}
_MSV_DISP = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
             'phi0': '$\\phi_0$', 'n0': '$n_0$', 'n1': '$n_1$'}


_MSV_PLOT_PARAMS = ['n_mean', 't', 'nt', 'phi0',
                    'A', 'B', 'n0', 'n1', 'B1', 'C1', 'B2', 'C2']


def prepare_multiscale_variance(fits_multiscale_df, channel=None):
    """Aggregate per-(width_cm, model) std() across windows for each plot param.

    Returns {param_name: DataFrame} where each DataFrame has one row per width
    and columns: width_cm, <model>_std, <model>_n_windows, <model>_ref.
    Models with no data for a given param are absent from that param's DataFrame.
    """
    if fits_multiscale_df is None or len(fits_multiscale_df) == 0:
        return {}
    df = fits_multiscale_df
    if channel is not None and 'channel' in df.columns:
        df = df[df['channel'] == channel]
    if df.empty:
        return {}

    rows = {}
    for param in _MSV_PLOT_PARAMS:
        if param not in df.columns:
            continue
        valid = df[df[param].notna()]
        if valid.empty:
            continue
        # std, count, and mean per (width_cm, model)
        agg = (valid.groupby(['width_cm', 'model'])[param]
                    .agg(std='std', n='count', mean='mean')
                    .reset_index())
        if agg.empty:
            continue
        # Pivot to wide: one row per width, columns per (model, stat)
        pivoted = (agg.pivot(index='width_cm', columns='model', values=['std', 'n', 'mean'])
                      .reset_index())
        _stat_suffix = {'std': 'std', 'n': 'n_windows', 'mean': 'mean'}
        pivoted.columns = ['width_cm' if c[0] == 'width_cm'
                           else f'{c[1]}_{_stat_suffix[c[0]]}'
                           for c in pivoted.columns.to_flat_index()]
        pivoted = pivoted.sort_values('width_cm').reset_index(drop=True)
        # Add 1/sqrt(N) reference column per model, anchored to the first valid std
        models = sorted({c.removesuffix('_std') for c in pivoted.columns if c.endswith('_std')})
        for model in models:
            std_col, n_col = f'{model}_std', f'{model}_n_windows'
            std_arr = pivoted[std_col].values
            n_arr = pivoted[n_col].values
            valid_mask = ~np.isnan(std_arr) & (std_arr > 0)
            if valid_mask.any():
                first = int(np.argmax(valid_mask))
                ref = std_arr[first] * np.sqrt(np.maximum(n_arr, 1)) / np.sqrt(n_arr[first])
            else:
                ref = np.full_like(std_arr, np.nan, dtype=float)
            pivoted[f'{model}_ref'] = ref
        rows[param] = pivoted
    return rows


def render_multiscale_variance(rows, out_path, label=""):
    """Draw the variance-vs-width figure from prepared rows. No data computation.

    One std(param)-vs-width panel per parameter (log-log), plus a final panel
    showing the n_mean VALUE vs width on a LINEAR y-axis (mean across windows per
    width) so n can be read off on a fine scale instead of the compressed log axis.
    """
    if not rows:
        return
    add_nmean_value = 'n_mean' in rows
    n_plots = len(rows) + (1 if add_nmean_value else 0)
    fig, axes = plt.subplots(n_plots, 1, figsize=(8, 3 * n_plots), squeeze=False)
    axes = axes[:, 0]

    for ax_idx, (name, df) in enumerate(rows.items()):
        ax = axes[ax_idx]
        widths = df['width_cm'].values
        scale = 1.0  # t / nt already in µm
        models = sorted({c.removesuffix('_std') for c in df.columns if c.endswith('_std')})
        for model in models:
            std_col = f'{model}_std'
            ref_col = f'{model}_ref'
            color = _MSV_MODEL_COLORS.get(model, 'C4')
            std = df[std_col].values * scale
            mask = ~np.isnan(std)
            if not mask.any():
                continue
            ax.plot(widths[mask], std[mask], 'o-', color=color, label=model, markersize=4)
            if ref_col in df.columns:
                ref = df[ref_col].values * scale
                rmask = ~np.isnan(ref)
                if rmask.any():
                    ax.plot(widths[rmask], ref[rmask], '--', color=color, alpha=0.4, linewidth=1)

        _u = _MSV_UNITS.get(name, '')
        _dn = _MSV_DISP.get(name, name)
        ax.set_ylabel(f'std({_dn}){_u}')
        ax.set_xlabel('Window width (cm\u207b\u00b9)')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        ax.tick_params(which='minor', length=2, direction='in')
        ax.tick_params(which='major', length=4, direction='in')

    # Final panel: n_mean VALUE vs window width on a LINEAR y-axis (fine scale).
    if add_nmean_value:
        ax = axes[len(rows)]
        df = rows['n_mean']
        widths = df['width_cm'].values
        models = sorted({c.removesuffix('_mean') for c in df.columns if c.endswith('_mean')})
        for model in models:
            mean_col = f'{model}_mean'
            if mean_col not in df.columns:
                continue
            mval = df[mean_col].values
            mask = ~np.isnan(mval)
            if not mask.any():
                continue
            color = _MSV_MODEL_COLORS.get(model, 'C4')
            ax.plot(widths[mask], mval[mask], 'o-', color=color, label=model, markersize=4)
        ax.set_ylabel(f'{_MSV_DISP.get("n_mean", "n_mean")} (value)')
        ax.set_xlabel('Window width (cm⁻¹)')
        ax.set_xscale('log')   # x stays log; y stays LINEAR for a fine n scale
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        ax.tick_params(which='minor', length=2, direction='in')
        ax.tick_params(which='major', length=4, direction='in')

    fig.suptitle(f'Multi-scale variance analysis  {label}', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    _snap_axis_lims_to_ticks(fig, axes)
    fig.savefig(_winlong(out_path), dpi=150)
    plt.close(fig)
    print(f"    -> multiscale variance: {Path(out_path).name}")


def plot_multiscale_variance(fits_multiscale_df, out_path, label="", channel=None):
    """Thin wrapper: prepare per-(width, model) std aggregations, then render.

    fits_multiscale_df : DataFrame matching fits_multiscale schema (must have
        columns: channel, model, width_cm, plus the per-window value columns).
    channel : optional filter (e.g. 'Background').
    """
    rows = prepare_multiscale_variance(fits_multiscale_df, channel=channel)
    if not rows:
        return
    render_multiscale_variance(rows, out_path, label=label)


_PERWINDOW_FWN_STYLES = {'full': '-', 'wide': '--', 'narrow': ':'}


def prepare_multiscale_perwindow(fits_multiscale_df, fits_singlewindow_df=None, channel=None):
    """Slice per-window fits + reference fits into a render-ready structure.

    Returns dict with keys:
      'per_window': {(width_cm, model): [wr_dicts]} — wr dicts include `_model`
                                                     so `_msv_n_from_wl` works
      'fwn_refs':   {model: {range: ref_dict}}      — range in {full, wide, narrow}
      'widths':     sorted list of widths_cm
    """
    out = {'per_window': {}, 'fwn_refs': {}, 'widths': []}
    if fits_multiscale_df is None or len(fits_multiscale_df) == 0:
        return out
    df = fits_multiscale_df
    if channel is not None and 'channel' in df.columns:
        df = df[df['channel'] == channel]
    if df.empty:
        return out

    per_window = {}
    for (w, m), group in df.groupby(['width_cm', 'model']):
        group_sorted = group.sort_values('wn_center_cm')
        wrs = group_sorted.to_dict('records')
        for wr in wrs:
            wr['_model'] = m
        per_window[(float(w), m)] = wrs

    fwn_refs = {}
    if fits_singlewindow_df is not None and len(fits_singlewindow_df) > 0:
        sw_df = fits_singlewindow_df
        if channel is not None and 'channel' in sw_df.columns:
            sw_df = sw_df[sw_df['channel'] == channel]
        for (model, rng), group in sw_df.groupby(['model', 'range']):
            if rng not in ('full', 'wide', 'narrow'):
                continue
            row = group.iloc[0].to_dict()
            row['_model'] = model
            fwn_refs.setdefault(model, {})[rng] = row

    out['per_window'] = per_window
    out['fwn_refs'] = fwn_refs
    out['widths'] = sorted({w for (w, m) in per_window.keys()})
    return out


def _snap_axis_lims_to_ticks(fig, axes_iter, which=('x', 'y')):
    """Round each axis's view limits outward so they land on a tick increment.
    Bounds within one major-tick step of zero use the minor-tick step instead,
    so e.g. an x-axis lower bound of -1 with major step 10 / minor step 2.5
    snaps to -2.5 rather than -10. Skips log-scale axes.  Pass
    ``which=('y',)`` (or ``('x',)``) to limit the snap to one axis — useful
    when the x-axis has already been aligned by `_apply_pressure_xaxis_policy`.
    """
    fig.canvas.draw()
    for ax in axes_iter:
        for axis_name, axis_obj, set_lim, get_lim, get_scale in (
            ('x', ax.xaxis, ax.set_xlim, ax.get_xlim, ax.get_xscale),
            ('y', ax.yaxis, ax.set_ylim, ax.get_ylim, ax.get_yscale),
        ):
            if axis_name not in which:
                continue
            if get_scale() != 'linear':
                continue
            major = axis_obj.get_majorticklocs()
            if len(major) < 2:
                continue
            major_step = major[1] - major[0]
            if major_step <= 0:
                continue
            minor = axis_obj.get_minorticklocs()
            minor_step = (minor[1] - minor[0]) if len(minor) >= 2 else None
            if minor_step is not None and minor_step <= 0:
                minor_step = None

            def _step(b):
                if minor_step is not None and -major_step < b < major_step:
                    return minor_step
                return major_step

            lo, hi = get_lim()
            lo_step, hi_step = _step(lo), _step(hi)
            new_lo = np.floor(lo / lo_step) * lo_step
            new_hi = np.ceil(hi / hi_step) * hi_step
            if not (np.isclose(new_lo, lo) and np.isclose(new_hi, hi)):
                set_lim(new_lo, new_hi)


def _apply_windowed_yaxis(ax, bot, top, *, major, minor_div=None, clamp=False):
    """Constrain a panel's y-axis to the window [bot, top] with edge-aligned
    fixed ticks (major every `major`; optional `minor_div` minor subdivisions).

    Two modes:

    * ``clamp=True`` (publish): hard-pin the limits to exactly [bot, top] and
      suppress the autoscale margin, so the bounds and edge-aligned ticks always
      hold.  Any data outside the window is clipped — these axes are
      deliberately constrained.
    * ``clamp=False`` (regular): treat [bot, top] as a minimum view.  Decide
      whether the data fits using the *un-margined* data extent
      (``ax.dataLim.intervaly``) rather than the margin-inflated view limits —
      otherwise a point sitting just inside an edge inflates ``get_ylim()`` past
      the bound and spuriously defeats the pinning.  An edge the data crosses
      expands outward (keeping the margined breathing room); fixed ticks apply
      only while both edges stay on the window bounds.
    """
    if clamp:
        ax.margins(y=0)
        _lo, _hi, _fixed = bot, top, True
    else:
        _d_lo, _d_hi = ax.dataLim.intervaly
        _cur_lo, _cur_hi = ax.get_ylim()
        if not (np.isfinite(_d_lo) and np.isfinite(_d_hi)):
            # No data extent to test against — fall back to the window.
            _lo, _hi, _fixed = bot, top, True
        else:
            _lo = bot if _d_lo >= bot else _cur_lo
            _hi = top if _d_hi <= top else _cur_hi
            _fixed = (_lo == bot and _hi == top)
    ax.set_ylim(_lo, _hi)
    if _fixed:
        ax.yaxis.set_major_locator(
            FixedLocator(np.round(np.arange(bot, top + 1e-9, major), 2)))
        if minor_div is not None:
            ax.yaxis.set_minor_locator(AutoMinorLocator(minor_div))


# Per-medium n_mean y-axis windows.  Both spans are multiples of 0.1
# (LiF 1.2 = 12×0.1, KCl 1.1 = 11×0.1) so 0.1 major ticks land on both edges.
_NMEAN_YAXIS_RANGE = {'KCl': (1.4, 2.5), 'LiF': (1.3, 2.5)}


def _apply_nmean_yaxis_floor(ax, pressure_medium, *, step=0.1, clamp=False):
    """Apply the per-medium n_mean window (KCl [1.4, 2.5], LiF [1.3, 2.5]) with
    0.1 major ticks.

    Thin wrapper over `_apply_windowed_yaxis`; see it for the clamp/expand
    semantics.  Regular saves use the minimum-view-with-expansion mode; publish
    saves pass ``clamp=True`` to hard-pin to the window.
    """
    _rng = _NMEAN_YAXIS_RANGE.get(pressure_medium)
    if _rng is None:
        return
    _bot, _top = _rng
    _apply_windowed_yaxis(ax, _bot, _top, major=step, clamp=clamp)


# Per-medium thickness (t, µm) y-axis windows for the value/t panels. Both
# spans are multiples of 6 (KCl 18 = 3×6, LiF 36 = 6×6) so 6 µm major ticks
# land on both edges; 6 minor subdivisions per major give 1 µm minor ticks.
_T_YAXIS_RANGE = {'KCl': (10.0, 28.0), 'LiF': (8.0, 44.0)}


def _apply_t_yaxis_range(ax, pressure_medium, *, major=6.0, minor_div=6,
                         clamp=False):
    """Apply the LiF/KCl thickness (t, µm) window (KCl [10, 28], LiF [8, 44])
    with 6 µm major / 1 µm minor ticks.

    Thin wrapper over `_apply_windowed_yaxis`; see it for the clamp/expand
    semantics.  Regular saves use the minimum-view-with-expansion mode; publish
    saves pass ``clamp=True`` to hard-pin to the window.
    """
    _rng = _T_YAXIS_RANGE.get(pressure_medium)
    if _rng is None:
        return
    _bot, _top = _rng
    _apply_windowed_yaxis(ax, _bot, _top, major=major, minor_div=minor_div,
                          clamp=clamp)


def _row_dir_tag(width_cm):
    if width_cm == 'fine':
        return 'fine'
    try:
        return f'{int(round(float(width_cm)))}cm'
    except (TypeError, ValueError):
        return str(width_cm).replace(' ', '_')


def _col_dir_tag(stat, name):
    s = f"{stat}_{name}"
    return (s.replace('/', '_per_')
             .replace('₀', '0')
             .replace('²', 'sq')
             .replace(' ', '_'))


def _apply_pressure_xaxis_policy(fig, ax, *, stat, name, pressure_medium,
                                  data_xhi):
    """Apply unified x-axis lower/upper policy for one pressure-summary panel.

    Lower bound  → exactly 0.
    Upper bound  → first minor tick strictly above the data extent.

    For (stat='value_ref', name='n_mean'), the data extent is the reference
    range (`_reference_pmax`).  Returns the final upper bound so callers can
    re-sample curves out to that limit.
    """
    if ax.get_xscale() != 'linear':
        return None
    is_ref = (stat == 'value_ref' and name == 'n_mean')
    ref_pmax = _reference_pmax(pressure_medium) if is_ref else None
    _data = float(data_xhi) if data_xhi is not None else 0.0
    if is_ref and ref_pmax is not None:
        target_hi = float(ref_pmax)
    else:
        target_hi = max(_data, 1.0)
    # Provisional xlim drives AutoLocator's tick choice on ref panels.
    ax.set_xlim(0, max(target_hi, 1.0))
    fig.canvas.draw()
    major = ax.xaxis.get_majorticklocs()
    minor = ax.xaxis.get_minorticklocs()
    if len(major) < 2:
        return None
    major_step = float(major[1] - major[0])
    # `get_minorticklocs()` filters minor ticks that coincide with major
    # ticks, leaving gaps in the array — so consecutive diffs aren't always
    # the true minor step.  Use the smallest positive diff instead.
    if len(minor) >= 2:
        _diffs = np.diff(minor)
        _diffs = _diffs[_diffs > 0]
        minor_step = float(np.min(_diffs)) if len(_diffs) else major_step / 5.0
    else:
        minor_step = major_step / 5.0
    if major_step <= 0 or minor_step <= 0:
        return None
    # First minor tick strictly above target_hi (always one step past, so
    # data sitting exactly on a tick still gets breathing room on the right).
    new_hi = (np.floor(target_hi / minor_step) + 1) * minor_step
    ax.set_xlim(0.0, new_hi)
    return float(new_hi)


def _apply_below_figure_legend(fig, axes, ncol_cap=8, fontsize=7):
    """Collect unique labelled artists across `axes` and add a figure-level
    legend below the figure.  Used for single-row pressure-summary figures."""
    _seen, _uh, _ul = set(), [], []
    _axes_iter = axes.flat if hasattr(axes, 'flat') else axes
    for _ax in _axes_iter:
        for _h, _l in zip(*_ax.get_legend_handles_labels()):
            if _l in _seen or _l.startswith('_'):
                continue
            _seen.add(_l)
            _uh.append(_h)
            _ul.append(_l)
    if _uh:
        fig.legend(_uh, _ul, loc='upper center', bbox_to_anchor=(0.5, 0.0),
                   ncol=min(len(_ul), ncol_cap), fontsize=fontsize,
                   frameon=False)


def _draw_pressure_medium_refs(ax, *, pressure_medium, n_amb,
                                 label_artists=True):
    """Draw ambient n band/line + LiF (Balzaretti + Spataru + Hawreliak L-L)
    or KCl (Proctor raw + L-L) reference curves on a single n_mean panel.

    Shared by both cross_dataset and multiscale plot pipelines so the
    reference traces stay in lockstep.  `label_artists=False` keeps the
    artists on the axis but suppresses legend entries (for non-leading
    rows in a multi-row grid).
    """
    if n_amb is None:
        return
    def _lbl(s):
        return s if label_artists else '_'
    _mauve = '#9B59B6'
    _mauve_lt = '#D2B4DE'
    ax.axhspan(n_amb['n_min'], n_amb['n_max'], color=_mauve_lt,
               alpha=0.3, zorder=0)
    ax.axhline(n_amb['n_mean'], color=_mauve, linewidth=1, alpha=0.7,
               zorder=0,
               label=_lbl(f'$n_{{amb}}$={n_amb["n_mean"]:.2f} ({pressure_medium})'))
    if pressure_medium == 'LiF':
        _lif_pmax = 7.35
        # Dashed extrapolation extends to a large pressure so matplotlib
        # clips it to whatever x-axis upper the panel ends at.  500 GPa is
        # the largest endpoint that keeps the upper error band below the
        # LiF/KCl y-cap of 2.5 (band hi at 500 GPa ≈ 2.43 for n_amb=1.39).
        _lif_pmax_far = 500.0
        _n0 = n_amb['n_mean']
        _pr_lo = np.linspace(0, _lif_pmax, 50)
        _pr_hi = np.linspace(_lif_pmax, _lif_pmax_far, 200)
        _slope, _err = 1.3e-3, 0.2e-3
        _n_lo = _n0 * (1 + _slope * _pr_lo)
        _n_hi = _n0 * (1 + _slope * _pr_hi)
        _n_lo_err_hi = _n0 * (1 + (_slope + _err) * _pr_lo)
        _n_lo_err_lo = _n0 * (1 + (_slope - _err) * _pr_lo)
        _n_hi_err_hi = _n0 * (1 + (_slope + _err) * _pr_hi)
        _n_hi_err_lo = _n0 * (1 + (_slope - _err) * _pr_hi)
        ax.fill_between(_pr_lo, _n_lo_err_lo, _n_lo_err_hi,
                        color='#8D6E63', alpha=0.3, zorder=0)
        ax.fill_between(_pr_hi, _n_hi_err_lo, _n_hi_err_hi,
                        color='#8D6E63', alpha=0.2, zorder=0)
        ax.plot(_pr_lo, _n_lo, '-', color='#3E2723', linewidth=1.2,
                alpha=0.8, zorder=1,
                label=_lbl('LiF n(P) Balzaretti 1996'))
        ax.plot(_pr_hi, _n_hi, '--', color='#3E2723', linewidth=1.2,
                alpha=0.8, zorder=1)
        _sp_p, _sp_n = [], []
        for _rho, _nv in _LIF_SPATARU_RHO_N:
            _vr = _LIF_RHO0 / _rho
            _sp_p.append(_bm3_P_from_v_ratio(_vr, _LIF_K0, _LIF_K0P))
            _sp_n.append(_nv)
        ax.plot(_sp_p, _sp_n, 's-', color='red', markersize=4,
                linewidth=1.2, alpha=0.8, zorder=1,
                label=_lbl('LiF n(P) Spataru 2015'))
        _pr_ll = np.linspace(0, 250, 400)
        _n_ll = _lif_n_lorentz_lorenz(_pr_ll, _n0)
        _n_ll_hi = _lif_n_lorentz_lorenz(
            _pr_ll, _n0, _LIF_HAWRELIAK_LAMBDA + _LIF_HAWRELIAK_LAMBDA_ERR)
        _n_ll_lo = _lif_n_lorentz_lorenz(
            _pr_ll, _n0, _LIF_HAWRELIAK_LAMBDA - _LIF_HAWRELIAK_LAMBDA_ERR)
        ax.fill_between(_pr_ll, _n_ll_lo, _n_ll_hi,
                        color='#4DB6AC', alpha=0.25, zorder=0)
        ax.plot(_pr_ll, _n_ll, '-', color='#006064', linewidth=1.2,
                alpha=0.8, zorder=1,
                label=_lbl('LiF n(P) Hawreliak 2024 (L-L, Λ=0.73)'))
    elif pressure_medium == 'KCl':
        _kcl_raw_p = [p for p, _ in _KCL_PROCTOR_RAW]
        _kcl_raw_n = [n for _, n in _KCL_PROCTOR_RAW]
        _kcl_ll_p  = [p for p, _ in _KCL_PROCTOR_LL]
        _kcl_ll_n  = [n for _, n in _KCL_PROCTOR_LL]
        ax.plot(_kcl_raw_p, _kcl_raw_n, 's', color='#004586',
                markersize=4, zorder=1,
                label=_lbl('KCl n(P) Proctor 2024 raw'))
        ax.plot(_kcl_ll_p, _kcl_ll_n, 's', color='#ff420e',
                markersize=4, zorder=1,
                label=_lbl('KCl n(P) Proctor 2024 (L-L fit)'))


def _summary_output_paths(out_path, width_cm=None, inner_name=None):
    """Return tiered output paths for a pressure-summary plot.

    Historical `out_path` like ``…/multiscale_pressure_summary_X.png`` is
    redirected to the new layout::

        {parent}/{stem}/{stem}.png                       (grid)
        {parent}/{stem}/row_{tag}/row_{tag}.png          (row split)
        {parent}/{stem}/row_{tag}/row_{tag}_cols/        (col split dir)

    When `inner_name` is provided, the grid file uses that name instead of
    `{stem}` — lets per-pressure callers drop the redundant parent-name
    duplication that otherwise pushes Windows paths past MAX_PATH.

    A trailing ``_brief`` on the stem (only used at the top-level grid call;
    brief variants don't recurse into rows) routes the brief grid PNG into
    the extended version's directory so it sits next to it, e.g.
    ``…/X/X_brief.png`` alongside ``…/X/X.png``.

    Returns a dict with keys: 'grid', 'root_dir', 'row_dir', 'row_path',
    'col_dir' (the last three are None unless `width_cm` is provided).
    """
    op = Path(out_path)
    parent = op.parent
    stem = op.stem
    suffix = op.suffix
    base_stem = stem[:-len('_brief')] if stem.endswith('_brief') else stem
    root_dir = parent / base_stem
    grid_stem = inner_name if inner_name is not None else stem
    out = {'grid': root_dir / f'{grid_stem}{suffix}',
           'root_dir': root_dir,
           'row_dir': None, 'row_path': None, 'col_dir': None}
    if width_cm is not None:
        tag = _row_dir_tag(width_cm)
        row_dir = root_dir / f'row_{tag}'
        out['row_dir'] = row_dir
        out['row_path'] = row_dir / f'row_{tag}{suffix}'
        out['col_dir'] = row_dir / f'row_{tag}_cols'
    return out


def render_multiscale_perwindow(prepared, out_path, label="",
                                pressure_medium=None, width_indices=None,
                                inner_name=None):
    """Render the per-window parameter trends figure from prepared data."""
    per_window = prepared.get('per_window', {})
    fwn_refs = prepared.get('fwn_refs', {})
    all_widths = list(prepared.get('widths', []))
    if not per_window or not all_widths:
        return

    plot_names = ['n_mean', 't', 'nt']
    if FIT_PHI0:
        plot_names.append('phi0')

    if width_indices is not None:
        if isinstance(width_indices, int):
            width_indices = [width_indices]
        all_widths = [all_widths[i] for i in width_indices if i < len(all_widths)]
        if not all_widths:
            return

    n_rows = len(all_widths)
    n_cols = len(plot_names)
    _fig_h = 3 * n_rows + (1.5 if n_rows == 1 else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, _fig_h),
                              squeeze=False, layout='constrained')

    _model_count = {}  # (row_idx, col_idx) -> count, for stacked text labels

    for row_idx, width_cm in enumerate(all_widths):
        models_at_width = sorted({m for (w, m) in per_window.keys() if w == width_cm})
        for model in models_at_width:
            color = _MSV_MODEL_COLORS.get(model, 'C4')
            pw = per_window.get((width_cm, model), [])
            if not pw:
                continue
            centers = np.array([wr['wn_center_cm'] for wr in pw])

            for col_idx, name in enumerate(plot_names):
                ax = axes[row_idx, col_idx]
                _scale = 1.0  # t / nt already in µm
                y = np.array([wr.get(name, np.nan) for wr in pw], dtype=float) * _scale
                if np.all(np.isnan(y)):
                    continue

                err_key = name + '_err'
                first_seg = True
                for wr in pw:
                    wn_lo = wr.get('wn_lo_cm')
                    wn_hi = wr.get('wn_hi_cm')
                    if wn_lo is None or wn_hi is None:
                        continue
                    sigma = wr.get(err_key, 0.0) * _scale
                    # Evaluate model curve at 30 points across the window
                    wn_pts = np.linspace(wn_lo, wn_hi, 30)
                    wl_nm = 1.0 / (wn_pts / 1e7)  # cm⁻¹ → nm
                    n_pts = _msv_n_from_wl(wr, wl_nm)
                    if name == 'n_mean':
                        y_pts = n_pts
                    elif name == 'nt':
                        t_val = wr.get('t', wr.get('nt', np.nan) / max(wr.get('n_mean', 1.0), 1e-6))
                        y_pts = n_pts * t_val * _scale
                    else:  # t is constant within window
                        y_pts = np.full_like(wn_pts, wr.get(name, np.nan) * _scale)
                    if np.all(np.isnan(y_pts)):
                        continue
                    # Main curve
                    lbl = model if first_seg else '_'
                    ax.plot(wn_pts, y_pts,
                            '-', color=color, lw=1.2, alpha=0.85, label=lbl)
                    # σ envelope
                    if sigma > 0:
                        ax.plot(wn_pts, y_pts - sigma,
                                '-', color=color, lw=0.8, alpha=0.4)
                        ax.plot(wn_pts, y_pts + sigma,
                                '-', color=color, lw=0.8, alpha=0.4)
                    first_seg = False

                # Small dots at window centers for n_mean values
                if name == 'n_mean':
                    ax.scatter(centers, y, s=12, color=color, alpha=0.7,
                               zorder=4, edgecolors='none')

                # --- Unweighted linear trend + σ band ---
                valid = ~np.isnan(y)
                std_res = 0.0
                if valid.sum() >= 3:
                    slope, intercept = np.polyfit(centers[valid], y[valid], 1)
                    y_pred = slope * centers[valid] + intercept
                    residuals = y[valid] - y_pred
                    ss_res = np.sum(residuals ** 2)
                    ss_tot = np.sum((y[valid] - np.mean(y[valid])) ** 2)
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                    nu = valid.sum() - 2
                    std_res = float(np.sqrt(ss_res / nu)) if nu > 0 else 0.0
                    trend_x_full = np.linspace(centers[valid][0], centers[valid][-1], 100)
                    trend_y_full = slope * trend_x_full + intercept
                    ax.plot(trend_x_full, trend_y_full, '--',
                            color=color, alpha=0.5, linewidth=1)
                    if std_res > 0:
                        ax.fill_between(trend_x_full,
                                        trend_y_full - std_res,
                                        trend_y_full + std_res,
                                        color=color, alpha=0.08)
                    _key = (row_idx, col_idx)
                    _mi = _model_count.get(_key, 0)
                    _model_count[_key] = _mi + 1
                    ax.text(0.02, 0.98 - 0.14 * _mi,
                            f'{model}: {slope:.2e}x+{intercept:.4g}\n'
                            f'  R\u00b2={r2:.3f}  \u03c3={std_res:.3g}',
                            transform=ax.transAxes, fontsize=10, color=color,
                            va='top', ha='left')

        # Full/wide/narrow reference overlays from singlewindow fits
        for model, refs in fwn_refs.items():
            color = _MSV_MODEL_COLORS.get(model, 'C4')
            for fwn_name, lstyle in _PERWINDOW_FWN_STYLES.items():
                ref = refs.get(fwn_name)
                if not ref:
                    continue
                ref_wn_lo = ref.get('wn_lo_cm')
                ref_wn_hi = ref.get('wn_hi_cm')
                for col_idx, name in enumerate(plot_names):
                    val = ref.get(name)
                    if val is None or (isinstance(val, float) and np.isnan(val)):
                        continue
                    ax = axes[row_idx, col_idx]
                    lbl = f'{model} {fwn_name}' if row_idx == 0 else '_'
                    has_bounds = (ref_wn_lo is not None and ref_wn_hi is not None
                                  and not (isinstance(ref_wn_lo, float) and np.isnan(ref_wn_lo))
                                  and not (isinstance(ref_wn_hi, float) and np.isnan(ref_wn_hi)))
                    if name in ('n_mean', 'nt') and has_bounds:
                        wn_ref = np.linspace(ref_wn_lo, ref_wn_hi, 60)
                        wl_ref = 1.0 / (wn_ref / 1e7)
                        n_ref = _msv_n_from_wl(ref, wl_ref)
                        if name == 'nt':
                            y_ref = n_ref * ref.get('t', val / max(ref.get('n_mean', 1.0), 1e-6))
                        else:
                            y_ref = n_ref
                        ax.plot(wn_ref, y_ref, ls=lstyle, color=color,
                                lw=0.7, alpha=0.4, label=lbl)
                    else:
                        ax.axhline(val, color=color, ls=lstyle,
                                   lw=0.7, alpha=0.4, label=lbl)

        # Ambient n reference curve for pressure medium
        if pressure_medium:
            _n_func = _AMBIENT_N_FUNC.get(pressure_medium)
            if _n_func is not None:
                _mauve = '#9B59B6'
                _n_amb_stats = _ambient_n_stats(pressure_medium)
                _n_amb_mean = _n_amb_stats['n_mean'] if _n_amb_stats else 0

                # Collect nt values at window centers per model (from prepared per_window)
                _amb_by_model = {}
                for _model in models_at_width:
                    _pw = per_window.get((width_cm, _model), [])
                    if _pw:
                        _c = np.array([wr['wn_center_cm'] for wr in _pw])
                        _nt = np.array([wr.get('nt', np.nan) for wr in _pw])
                        _amb_by_model[_model] = (_c, _nt)

                for col_idx, name in enumerate(plot_names):
                    ax = axes[row_idx, col_idx]
                    if name == 'n_mean':
                        # Full dispersion curve across x range
                        _xlo, _xhi = ax.get_xlim()
                        if _xlo <= 0:
                            _xlo = 5000
                        _wn_cm = np.linspace(_xlo, _xhi, 300)
                        _wl_nm_amb = 1e7 / _wn_cm
                        _n_amb_curve = _n_func(_wl_nm_amb)
                        ax.plot(_wn_cm, _n_amb_curve, '-', color=_mauve, linewidth=1.5,
                                alpha=0.5, zorder=0,
                                label=f'$n_{{amb}}$={_n_amb_mean:.2f} ({pressure_medium})' if row_idx == 0 else '_')
                    elif name == 't':
                        _first_t = True
                        for _msv_model, (_c, _nt) in _amb_by_model.items():
                            if len(_c) == 0:
                                continue
                            _wl_at_c = 1e7 / _c
                            _n_at_c = _n_func(_wl_at_c)
                            _t_amb = _nt / _n_at_c
                            _mc = _MSV_MODEL_COLORS.get(_msv_model, 'gray')
                            ax.plot(_c, _t_amb, 's-', color=_mauve, markersize=3,
                                    markeredgecolor=_mc, markeredgewidth=0.8,
                                    linewidth=1, alpha=0.5, zorder=0,
                                    label=(f'$nt/n_{{amb}}$ ({pressure_medium})' if row_idx == 0 and _first_t else '_'))
                            _first_t = False

        # Diamond refractive index — overlay on n_mean column
        _nmean_col = plot_names.index('n_mean') if 'n_mean' in plot_names else None
        if _nmean_col is not None:
            ax = axes[row_idx, _nmean_col]
            _nd = _diamond_n_stats()
            ax.axhspan(_nd['n_min'], _nd['n_max'], color='lightsteelblue', alpha=0.25, zorder=0)
            ax.axhline(_nd['n_mean'], color='royalblue', linewidth=0.8, alpha=0.6, zorder=1,
                       label=f'$n_{{diamond}}$ ({DIAMOND_MODEL})'
                       if row_idx == 0 else '_')

        # Label axes
        _pw_units = {'n_mean': '', 't': ' (\u00b5m)', 'nt': ' (\u00b5m)', 'phi0': ' (rad)'}
        _pw_disp = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
                    'phi0': '$\\phi_0$'}
        for col_idx, name in enumerate(plot_names):
            ax = axes[row_idx, col_idx]
            ax.set_ylabel(f'{_pw_disp.get(name, name)}{_pw_units.get(name, "")}')
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))
            ax.tick_params(which='minor', length=2, direction='in')
            ax.tick_params(which='major', length=4, direction='in')
            ax.set_xlabel('Window center (cm\u207b\u00b9)')
            # Row label on left column
            if col_idx == 0:
                ax.set_title(f'{width_cm:.0f} cm\u207b\u00b9 windows', fontsize=9, loc='left')

    # --- Shared y-axis limits per column ---
    for col_idx in range(n_cols):
        col_ymin = np.inf
        col_ymax = -np.inf
        for row_idx in range(n_rows):
            ax = axes[row_idx, col_idx]
            ylo, yhi = ax.get_ylim()
            col_ymin = min(col_ymin, ylo)
            col_ymax = max(col_ymax, yhi)
        if np.isfinite(col_ymin) and np.isfinite(col_ymax):
            pad = 0.03 * (col_ymax - col_ymin)
            for row_idx in range(n_rows):
                axes[row_idx, col_idx].set_ylim(col_ymin - pad, col_ymax + pad)

    # --- Shared x-axis limits hugging the window data extent ---
    x_lo = np.inf
    x_hi = -np.inf
    for (_w, _m), _pw in per_window.items():
        if _w not in all_widths:
            continue
        for _wr in _pw:
            _c = _wr.get('wn_center_cm')
            _lo = _wr.get('wn_lo_cm', _c)
            _hi = _wr.get('wn_hi_cm', _c)
            if _lo is not None and not (isinstance(_lo, float) and np.isnan(_lo)):
                x_lo = min(x_lo, float(_lo))
            if _hi is not None and not (isinstance(_hi, float) and np.isnan(_hi)):
                x_hi = max(x_hi, float(_hi))
    if np.isfinite(x_lo) and np.isfinite(x_hi) and x_hi > x_lo:
        x_pad = 0.01 * (x_hi - x_lo)
        for ax in axes.flat:
            ax.set_xlim(x_lo - x_pad, x_hi + x_pad)

    fig.suptitle(f'Per-window parameter trends  {label}', fontsize=11)
    _snap_axis_lims_to_ticks(fig, axes.flat, which=('y',))

    # Legend strategy: figure-level below for single-row figures (matches
    # pressure-summary layout); per-axis right-side on top row for multi-row
    # grids.
    if n_rows == 1:
        _apply_below_figure_legend(fig, axes)
    else:
        for col_idx in range(n_cols):
            axes[0, col_idx].legend(fontsize=5, bbox_to_anchor=(1.02, 0.5),
                                     loc='center left', borderaxespad=0,
                                     frameon=False)

    # Tiered output paths (mirrors pressure-summary plots).
    _is_top = (width_indices is None)
    if _is_top and n_rows > 1:
        _paths = _summary_output_paths(out_path, inner_name=inner_name)
        _paths['root_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['grid']
    elif _is_top and n_rows == 1:
        _paths = _summary_output_paths(out_path, width_cm=all_widths[0],
                                        inner_name=inner_name)
        _paths['row_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['row_path']
    else:
        _grid_target = Path(out_path)
        _grid_target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_winlong(_grid_target), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> multiscale per-window: {_grid_target.name}")

    # Per-column splits when this is a single-row figure (top-level n_rows=1
    # or a recursive row split).
    if n_rows == 1 and n_cols > 1:
        _col_dir = _grid_target.parent / f'{_grid_target.stem}_cols'
        _col_dir.mkdir(parents=True, exist_ok=True)
        _w = all_widths[0]
        for _ci, _nm in enumerate(plot_names):
            _col_path = _col_dir / (
                f"col_{_ci:02d}_{_nm}{_grid_target.suffix}")
            plot_multiscale_perwindow_panel_standalone(
                prepared, _col_path, width_cm=_w, name=_nm,
                label=label, pressure_medium=pressure_medium)
        print(f"  -> per-column splits: {len(plot_names)} files in "
              f"{_col_dir.name}/")

    # Per-row recursion (top-level multi-row figure only).
    if _is_top and n_rows > 1:
        for _ri, _w in enumerate(all_widths):
            _row_paths = _summary_output_paths(out_path, width_cm=_w)
            _row_paths['row_dir'].mkdir(parents=True, exist_ok=True)
            render_multiscale_perwindow(
                prepared, _row_paths['row_path'], label=label,
                pressure_medium=pressure_medium, width_indices=[_ri])


def plot_multiscale_perwindow(fits_multiscale_df, out_path, label="",
                              pressure_medium=None, width_indices=None,
                              fits_singlewindow_df=None, channel=None,
                              inner_name=None):
    """Thin wrapper: prepare per-window structure, then render."""
    prepared = prepare_multiscale_perwindow(
        fits_multiscale_df,
        fits_singlewindow_df=fits_singlewindow_df,
        channel=channel,
    )
    if not prepared.get('per_window'):
        return
    render_multiscale_perwindow(prepared, out_path, label=label,
                                 pressure_medium=pressure_medium,
                                 width_indices=width_indices,
                                 inner_name=inner_name)


def plot_multiscale_perwindow_panel_standalone(prepared, out_path, *,
                                                width_cm, name, label="",
                                                pressure_medium=None):
    """Render one perwindow panel (single width_cm × single `name`) as a
    standalone figure with a right-side legend and no col-0 row title.

    Used by render_multiscale_perwindow's per-row split path to emit per-panel
    PNGs — no pixel cropping. The drawing pipeline is the single-cell version
    of the grid renderer.
    """
    per_window = prepared.get('per_window', {})
    fwn_refs = prepared.get('fwn_refs', {})
    if not per_window:
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')

    models_at_width = sorted({m for (w, m) in per_window.keys() if w == width_cm})
    _scale = 1.0
    _mi = 0  # stacked trend-label counter (per panel)

    for model in models_at_width:
        color = _MSV_MODEL_COLORS.get(model, 'C4')
        pw = per_window.get((width_cm, model), [])
        if not pw:
            continue
        centers = np.array([wr['wn_center_cm'] for wr in pw])
        y = np.array([wr.get(name, np.nan) for wr in pw], dtype=float) * _scale
        if np.all(np.isnan(y)):
            continue

        err_key = name + '_err'
        first_seg = True
        for wr in pw:
            wn_lo = wr.get('wn_lo_cm')
            wn_hi = wr.get('wn_hi_cm')
            if wn_lo is None or wn_hi is None:
                continue
            sigma = wr.get(err_key, 0.0) * _scale
            wn_pts = np.linspace(wn_lo, wn_hi, 30)
            wl_nm = 1.0 / (wn_pts / 1e7)
            n_pts = _msv_n_from_wl(wr, wl_nm)
            if name == 'n_mean':
                y_pts = n_pts
            elif name == 'nt':
                t_val = wr.get('t', wr.get('nt', np.nan) / max(wr.get('n_mean', 1.0), 1e-6))
                y_pts = n_pts * t_val * _scale
            else:
                y_pts = np.full_like(wn_pts, wr.get(name, np.nan) * _scale)
            if np.all(np.isnan(y_pts)):
                continue
            lbl = model if first_seg else '_'
            ax.plot(wn_pts, y_pts, '-', color=color, lw=1.2, alpha=0.85, label=lbl)
            if sigma > 0:
                ax.plot(wn_pts, y_pts - sigma, '-', color=color, lw=0.8, alpha=0.4)
                ax.plot(wn_pts, y_pts + sigma, '-', color=color, lw=0.8, alpha=0.4)
            first_seg = False

        if name == 'n_mean':
            ax.scatter(centers, y, s=12, color=color, alpha=0.7,
                       zorder=4, edgecolors='none')

        valid = ~np.isnan(y)
        if valid.sum() >= 3:
            slope, intercept = np.polyfit(centers[valid], y[valid], 1)
            y_pred = slope * centers[valid] + intercept
            residuals = y[valid] - y_pred
            ss_res = np.sum(residuals ** 2)
            ss_tot = np.sum((y[valid] - np.mean(y[valid])) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            nu = valid.sum() - 2
            std_res = float(np.sqrt(ss_res / nu)) if nu > 0 else 0.0
            trend_x_full = np.linspace(centers[valid][0], centers[valid][-1], 100)
            trend_y_full = slope * trend_x_full + intercept
            ax.plot(trend_x_full, trend_y_full, '--', color=color, alpha=0.5, linewidth=1)
            if std_res > 0:
                ax.fill_between(trend_x_full, trend_y_full - std_res,
                                trend_y_full + std_res, color=color, alpha=0.08)
            ax.text(0.02, 0.98 - 0.14 * _mi,
                    f'{model}: {slope:.2e}x+{intercept:.4g}\n'
                    f'  R²={r2:.3f}  σ={std_res:.3g}',
                    transform=ax.transAxes, fontsize=10, color=color,
                    va='top', ha='left')
            _mi += 1

    for model, refs in fwn_refs.items():
        color = _MSV_MODEL_COLORS.get(model, 'C4')
        for fwn_name, lstyle in _PERWINDOW_FWN_STYLES.items():
            ref = refs.get(fwn_name)
            if not ref:
                continue
            ref_wn_lo = ref.get('wn_lo_cm')
            ref_wn_hi = ref.get('wn_hi_cm')
            val = ref.get(name)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            lbl = f'{model} {fwn_name}'
            has_bounds = (ref_wn_lo is not None and ref_wn_hi is not None
                          and not (isinstance(ref_wn_lo, float) and np.isnan(ref_wn_lo))
                          and not (isinstance(ref_wn_hi, float) and np.isnan(ref_wn_hi)))
            if name in ('n_mean', 'nt') and has_bounds:
                wn_ref = np.linspace(ref_wn_lo, ref_wn_hi, 60)
                wl_ref = 1.0 / (wn_ref / 1e7)
                n_ref = _msv_n_from_wl(ref, wl_ref)
                if name == 'nt':
                    y_ref = n_ref * ref.get('t', val / max(ref.get('n_mean', 1.0), 1e-6))
                else:
                    y_ref = n_ref
                ax.plot(wn_ref, y_ref, ls=lstyle, color=color,
                        lw=0.7, alpha=0.4, label=lbl)
            else:
                ax.axhline(val, color=color, ls=lstyle,
                           lw=0.7, alpha=0.4, label=lbl)

    if pressure_medium:
        _n_func = _AMBIENT_N_FUNC.get(pressure_medium)
        if _n_func is not None:
            _mauve = '#9B59B6'
            _n_amb_stats = _ambient_n_stats(pressure_medium)
            _n_amb_mean = _n_amb_stats['n_mean'] if _n_amb_stats else 0
            if name == 'n_mean':
                _xlo, _xhi = ax.get_xlim()
                if _xlo <= 0:
                    _xlo = 5000
                _wn_cm = np.linspace(_xlo, _xhi, 300)
                _wl_nm_amb = 1e7 / _wn_cm
                _n_amb_curve = _n_func(_wl_nm_amb)
                ax.plot(_wn_cm, _n_amb_curve, '-', color=_mauve, linewidth=1.5,
                        alpha=0.5, zorder=0,
                        label=f'$n_{{amb}}$={_n_amb_mean:.2f} ({pressure_medium})')
            elif name == 't':
                _first_t = True
                for _msv_model in models_at_width:
                    _pw_m = per_window.get((width_cm, _msv_model), [])
                    if not _pw_m:
                        continue
                    _c = np.array([wr['wn_center_cm'] for wr in _pw_m])
                    _nt = np.array([wr.get('nt', np.nan) for wr in _pw_m])
                    if len(_c) == 0:
                        continue
                    _wl_at_c = 1e7 / _c
                    _n_at_c = _n_func(_wl_at_c)
                    _t_amb = _nt / _n_at_c
                    _mc = _MSV_MODEL_COLORS.get(_msv_model, 'gray')
                    ax.plot(_c, _t_amb, 's-', color=_mauve, markersize=3,
                            markeredgecolor=_mc, markeredgewidth=0.8,
                            linewidth=1, alpha=0.5, zorder=0,
                            label=(f'$nt/n_{{amb}}$ ({pressure_medium})' if _first_t else '_'))
                    _first_t = False

    if name == 'n_mean':
        _nd = _diamond_n_stats()
        ax.axhspan(_nd['n_min'], _nd['n_max'], color='lightsteelblue',
                   alpha=0.25, zorder=0)
        ax.axhline(_nd['n_mean'], color='royalblue', linewidth=0.8, alpha=0.6,
                   zorder=1, label=f'$n_{{diamond}}$ ({DIAMOND_MODEL})')

    _pw_units = {'n_mean': '', 't': ' (µm)', 'nt': ' (µm)', 'phi0': ' (rad)'}
    _pw_disp = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
                'phi0': '$\\phi_0$'}
    ax.set_ylabel(f'{_pw_disp.get(name, name)}{_pw_units.get(name, "")}')
    ax.set_xlabel('Window center (cm⁻¹)')
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which='minor', length=2, direction='in')
    ax.tick_params(which='major', length=4, direction='in')

    # Tight x-axis hugging the window data extent for this width.
    _pw_x_lo = np.inf
    _pw_x_hi = -np.inf
    for _msv_model in models_at_width:
        for _wr in per_window.get((width_cm, _msv_model), []):
            _c = _wr.get('wn_center_cm')
            _lo = _wr.get('wn_lo_cm', _c)
            _hi = _wr.get('wn_hi_cm', _c)
            if _lo is not None and not (isinstance(_lo, float) and np.isnan(_lo)):
                _pw_x_lo = min(_pw_x_lo, float(_lo))
            if _hi is not None and not (isinstance(_hi, float) and np.isnan(_hi)):
                _pw_x_hi = max(_pw_x_hi, float(_hi))
    if np.isfinite(_pw_x_lo) and np.isfinite(_pw_x_hi) and _pw_x_hi > _pw_x_lo:
        _pad = 0.01 * (_pw_x_hi - _pw_x_lo)
        ax.set_xlim(_pw_x_lo - _pad, _pw_x_hi + _pad)

    _snap_axis_lims_to_ticks(fig, [ax], which=('y',))

    _h, _l = ax.get_legend_handles_labels()
    _seen, _uh, _ul = set(), [], []
    for _hi, _li in zip(_h, _l):
        if _li in _seen or _li.startswith('_'):
            continue
        _seen.add(_li)
        _uh.append(_hi); _ul.append(_li)
    if _uh:
        ax.legend(_uh, _ul, loc='center left', bbox_to_anchor=(1.02, 0.5),
                  borderaxespad=0, frameon=False, fontsize=7)

    _row_tag = _row_dir_tag(width_cm)
    fig.suptitle(f'{label}  [{_row_tag} · {name}]', fontsize=10)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_winlong(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)


def _parse_pressure(filename):
    """Extract pressure from filename like 'Boba_Alm100_13p7_absorbance.csv' -> 13.7.

    A trailing 'D' on the pressure field marks a DECOMPRESSION point ('..._13p7D_...' -> 13.7);
    the pressure itself is the same quantity either way, so it parses identically. Use
    _is_decompression to tell the two apart."""
    import re
    m = re.search(r'_(\d+p\d+)[Dd]?_', filename)
    if m:
        return float(m.group(1).replace('p', '.'))
    return None


def _is_decompression(filename):
    """True when the filename's pressure field carries the decompression marker ('..._13p7D_...').

    Decompression points are measured on the way back DOWN from the peak, so a series can hold two
    spectra at one pressure that are physically different states (hysteresis). They are ordered
    after the compression run and drawn with their own marker."""
    import re
    return bool(re.search(r'_\d+p\d+[Dd]_', filename))


def _pressure_key(s):
    """THE ordering for a folder's spectra, everywhere. Accepts a Path or a str.

    Sorts by (1) compression before decompression, (2) pressure — ASCENDING through the
    compression run and DESCENDING through the decompression run, (3) shortest filename,
    (4) case-insensitive name. Files with no parseable pressure sort LAST as a block rather than
    mixing into the pressure-ordered run.

    The compression/decompression split comes first so the ◀ ▶ arrows trace the experiment's
    actual path: up to the peak, then back down. Negating the pressure for decompression points is
    what reverses that leg — sorting them ascending would walk the run backwards.

        0 GPa → 3.9 → 12.4 → 24.4 (peak) → 12.4 (D) → 3.9 (D) → 0 (D)

    The rest only breaks ties, but it has to exist: a folder can hold several spectra at ONE
    pressure (different samples at ambient, variant measurements, or a compression/decompression
    pair), and without a tiebreaker their order came from glob order, which is
    filesystem-dependent and can change between runs.

    Length before alphabetical: a base name and its variants ('..._gasket', '..._gasket2',
    '..._gasket2parallel10s') otherwise interleave, because '0' and '1' sort before '_' — which
    puts the bare base name LAST, after every variant derived from it. Shortest-first also matches
    the tie-break used when picking the nearest point on the Results plot, so one rule covers both.

    Unparseable-pressure files sorting last is deliberate: the older inline key
    (`_parse_pressure(name) or 0`) mapped them to 0.0, which both scattered them among the genuine
    0 GPa files and made a real 0.0 indistinguishable from "no pressure in the name"."""
    name = s.name if hasattr(s, 'name') else str(s)
    pr = _parse_pressure(name)
    tie = (len(name), name.lower())
    if pr is None:
        return (2, 0.0) + tie
    return (1, -pr) + tie if _is_decompression(name) else (0, pr) + tie


# Folder prefix → xlsx lookup alias.  None means skip xlsx entirely.
_FOLDER_XLSX_ALIASES = {
    'Chewy_Alm100G': 'Chewy_Alm100',   # G variant → matches "Chewy Alm100 unh"
    'Chewy_Alm100': None,                # no xlsx data for non-G
}

# Manual pressure medium keyed by folder prefix.  Takes precedence over the
# xlsx "Pressure Medium" cell — useful when the cell says TBD or when there is
# no xlsx sheet to read from at all.
_PRESSURE_MEDIUM_ALIASES = {
    'Boba_ch114':   'KCl',
    'Boba_Alm100':  'LiF',
    'Chewy_Alm100': 'LiF',
}

# Files whose fine-window single-window fit is unreliable (e.g. fringes fade
# at high pressure or are dominated by broadband structure that biases the
# narrow fine-window fit). Matching files still run normal fringe analysis
# and produce their full per-file outputs (PNG, _row0.png, defringed CSV).
# In the shared pressure-summary plots, only their fine/designated-row
# contribution is suppressed and replaced with a diamond marker on the
# diamond-n reference line; their multiscale-window fits and full/wide/narrow
# single-window fits remain plotted on the numeric-width rows.
#
# Keys: folder name (exact).
# Values: dict with any combination of:
#   'files':      list of csv basenames to exclude (exact match)
#   'from_file':  csv basename; exclude this file and every later file
#                 (by xlsx step number). Requires xlsx step data.
#   'until_file': optional companion to 'from_file'; exclusion STOPS once
#                 this file (and later steps) is reached. Useful when
#                 fringes return on decompression.
_FRINGE_EXCLUDES = {
    'Vis_Boba_ch114_Jun2025_Absorbance': {
        'files': [
            'Boba_ch114_21p1_absorbance.csv',
            'Boba_ch114_47p8_absorbance.csv',
        ],
    },
    'Vis_Chewy_ch29_Jun2025_Absorbance': {
        'files': [
            'Chewy_ch29_25p7_absorbance.csv',
            'Chewy_ch29_28p5_absorbance.csv',
        ],
    },
    'Chewy_Alm100G_Jan2026_ProcessedCSV': {
        'files': [
            'Chewy_Alm100G_10p3_absorbance.csv',
            'Chewy_Alm100G_14p0_absorbance.csv',
            'Chewy_Alm100G_17p3_absorbance.csv',
            'Chewy_Alm100G_48p2_absorbance.csv',
        ],
    },
    'Vis_Y04_Fo481_Jun2025_Absorbance': {
        'files': ['Y04_Fo481_22p0_absorbance.csv'],
    },
    'Y03_ch29_Nov2025_ProcessedCSV': {
        'from_file': 'Y03_ch29_16p9_absorbance.csv',
    },
    'Y04_ch114_Nov2025_ProcessedCSV': {
        'from_file':  'Y04_ch114_27p1_absorbance.csv',
        'until_file': 'Y04_ch114_27p0_absorbance.csv',
    },
}


def _resolve_fringe_excludes(folder_name, csvs, pre_match):
    """Return the set of csv Paths excluded from the summary plots.

    Looks up `folder_name` in `_FRINGE_EXCLUDES` and applies its rules.
    Unresolvable names produce a WARNING and are silently skipped.
    """
    rule = _FRINGE_EXCLUDES.get(folder_name)
    if not rule:
        return set()
    excluded = set()
    by_name = {c.name: c for c in csvs}

    for fname in rule.get('files', []):
        c = by_name.get(fname)
        if c is None:
            print(f"  WARNING: _FRINGE_EXCLUDES file {fname!r} not found in {folder_name}")
            continue
        excluded.add(c)

    from_name  = rule.get('from_file')
    until_name = rule.get('until_file')
    if from_name is None:
        return excluded

    from_csv = by_name.get(from_name)
    if from_csv is None:
        print(f"  WARNING: _FRINGE_EXCLUDES from_file {from_name!r} not found in {folder_name}")
        return excluded
    from_step = pre_match.get(from_csv)
    if from_step is None:
        print(f"  WARNING: _FRINGE_EXCLUDES from_file {from_name!r} has no xlsx step match "
              f"(step-range exclusion skipped)")
        return excluded

    until_step = None
    if until_name is not None:
        until_csv = by_name.get(until_name)
        if until_csv is None:
            print(f"  WARNING: _FRINGE_EXCLUDES until_file {until_name!r} not found in {folder_name}")
        else:
            until_step = pre_match.get(until_csv)
            if until_step is None:
                print(f"  WARNING: _FRINGE_EXCLUDES until_file {until_name!r} has no xlsx step match")

    for c in csvs:
        step = pre_match.get(c)
        if step is None:
            continue
        if step >= from_step and (until_step is None or step < until_step):
            excluded.add(c)
    return excluded


_MONTH_ABBR_TO_INT = {abbr: i + 1 for i, abbr in enumerate(
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}


def _parse_folder_date(folder_name):
    """Extract (year, month) from a folder name like 'Foo_Jun2025_ProcessedCSV'."""
    import re as _re
    m = _re.search(r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)(\d{4})_', folder_name)
    if not m:
        return None
    return int(m.group(2)), _MONTH_ABBR_TO_INT[m.group(1)]


def _load_folder_date(xlsx_path, folder_name):
    """Read the 'Date:' field from NSLSII_Experiments Data.xlsx for a folder.

    Returns (year, month, day) tuple, or None if the sheet/field is missing
    or the cell cannot be parsed.
    """
    import pandas as pd
    import re as _re
    from datetime import datetime, date
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        return None
    try:
        xls = pd.ExcelFile(xlsx_path)
    except Exception:
        return None
    prefix = _re.sub(
        r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*', '',
        folder_name)
    prefix = _re.sub(r'^Vis_', '', prefix)
    if prefix in _FOLDER_XLSX_ALIASES:
        alias = _FOLDER_XLSX_ALIASES[prefix]
        if alias is None:
            return None
        prefix = alias
    prefix_clean = prefix.replace('_', ' ').lower()
    matched_sheet = None
    for sheet in xls.sheet_names:
        if all(w in sheet.lower() for w in prefix_clean.split()):
            matched_sheet = sheet
            break
    if matched_sheet is None:
        return None
    try:
        df = pd.read_excel(xlsx_path, sheet_name=matched_sheet, header=None)
        for i, row in df.iterrows():
            for j, val in enumerate(row):
                if pd.isna(val):
                    continue
                s = str(val)
                s_lower = s.lower()
                if 'date' in s_lower and 'gasket' not in s_lower:
                    # Value may be after ':' in the same cell
                    candidate = None
                    if ':' in s:
                        after = s.split(':', 1)[1].strip()
                        if after:
                            candidate = after
                    if candidate is None and j + 1 < len(row):
                        nxt = row.iloc[j + 1]
                        if pd.notna(nxt):
                            candidate = nxt
                    if candidate is None:
                        continue
                    # Timestamp / datetime / date → direct attribute access
                    if hasattr(candidate, 'year') and hasattr(candidate, 'month'):
                        return int(candidate.year), int(candidate.month), int(getattr(candidate, 'day', 1))
                    # String formats
                    s_candidate = str(candidate).strip()
                    if not s_candidate or s_candidate.lower() in ('tbd', 'nan'):
                        continue
                    for fmt in ('%m/%d/%Y', '%-m/%-d/%Y', '%m/%d/%y',
                                '%Y-%m-%d', '%Y/%m/%d', '%d-%b-%Y'):
                        try:
                            dt = datetime.strptime(s_candidate, fmt)
                            return dt.year, dt.month, dt.day
                        except ValueError:
                            continue
                    # pandas is lenient; last resort
                    try:
                        dt = pd.to_datetime(s_candidate)
                        return int(dt.year), int(dt.month), int(dt.day)
                    except Exception:
                        return None
        return None
    except Exception:
        return None


def _resolve_folder_date(xlsx_path, folder_name):
    """Prefer xlsx Date field; fall back to folder-name month/year."""
    ymd = _load_folder_date(xlsx_path, folder_name)
    if ymd is not None:
        return ymd[0], ymd[1]
    ym = _parse_folder_date(folder_name)
    if ym is not None:
        return ym
    print(f"  WARNING: could not resolve date for {folder_name}; using pre-Nov-2025 fine window")
    return None


def _fine_window_for_date(year_month):
    """Return (lo, hi) of the fine window in nm⁻¹ for a given (year, month)."""
    if year_month is None or year_month < FINE_CUTOVER_YEAR_MONTH:
        center_cm = FINE_CENTER_PRE_NOV2025_CM
    else:
        center_cm = FINE_CENTER_NOV2025_PLUS_CM
    lo_cm = center_cm - FINE_WIDTH_CM / 2
    hi_cm = center_cm + FINE_WIDTH_CM / 2
    return lo_cm * 1e-7, hi_cm * 1e-7


def _load_step_order(xlsx_path, folder_name):
    """Read NSLSII_Experiments Data.xlsx and return {step_number: pressure} for a series.

    Matches folder_name (e.g. 'Boba_Alm100_Jan2026_ProcessedCSV') to the
    corresponding xlsx sheet by checking if the folder prefix is contained in
    the sheet name (case-insensitive, underscores treated as spaces).

    Returns dict mapping step number (int) to pressure (float), or empty dict
    if no matching sheet is found.  Keyed by step (unique) so that duplicate
    pressures from compression + decompression are preserved.
    """
    import pandas as pd
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        return {}
    try:
        xls = pd.ExcelFile(xlsx_path)
    except Exception:
        return {}
    # Build folder prefix: strip _Jan2026_ProcessedCSV / _Nov2025_ProcessedCSV etc.
    import re
    prefix = re.sub(r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*', '',
                    folder_name)
    prefix = re.sub(r'^Vis_', '', prefix)  # strip Vis_ prefix
    if prefix in _FOLDER_XLSX_ALIASES:
        alias = _FOLDER_XLSX_ALIASES[prefix]
        if alias is None:
            return {}
        prefix = alias
    prefix_clean = prefix.replace('_', ' ').lower()
    # Find matching sheet
    matched_sheet = None
    for sheet in xls.sheet_names:
        # Check if folder prefix words are all in sheet name
        sheet_lower = sheet.lower()
        if all(w in sheet_lower for w in prefix_clean.split()):
            matched_sheet = sheet
            break
    if matched_sheet is None:
        return {}
    # Parse step table from the sheet
    try:
        df = pd.read_excel(xlsx_path, sheet_name=matched_sheet, header=None)
        # Find the row containing 'Step #' to locate the table start
        step_row = None
        for i, row in df.iterrows():
            vals = [str(v).strip() for v in row.values if pd.notna(v)]
            if any('Step' in v and '#' in v for v in vals):
                step_row = i
                break
        if step_row is None:
            return {}
        # Data starts on the row after the header
        data = df.iloc[step_row + 1:].copy()
        data.columns = df.iloc[step_row].values
        # Find the pressure column
        p_col = None
        for c in data.columns:
            if pd.notna(c) and 'P' in str(c) and 'GPa' in str(c):
                p_col = c
                break
        if p_col is None:
            return {}
        step_col = [c for c in data.columns if pd.notna(c) and 'Step' in str(c)]
        if not step_col:
            return {}
        step_col = step_col[0]
        result = {}
        for _, row in data.iterrows():
            try:
                step = int(row[step_col])
                pressure = float(row[p_col])
                result[step] = pressure
            except (ValueError, TypeError):
                continue
        return result
    except Exception:
        return {}


def _match_step_order(file_pressure, step_pressures, _used=None):
    """Find the step number and precise pressure for a file pressure by nearest match.

    Parameters
    ----------
    file_pressure : float
        Pressure parsed from filename (e.g. 13.7)
    step_pressures : dict
        {step_number: pressure} from _load_step_order
    _used : set or None
        Step numbers already claimed by earlier files.  Mutated in-place:
        the matched step is added before returning.

    Returns (step_number, matched_pressure) tuple, or (None, None).
    """
    if not step_pressures or file_pressure is None:
        return None, None
    if _used is None:
        _used = set()
    best_step = None
    best_pressure = None
    best_dist = float('inf')
    for step, p in step_pressures.items():
        if step in _used:
            continue
        dist = abs(p - file_pressure)
        if dist < best_dist:
            best_dist = dist
            best_step = step
            best_pressure = p
    # Only match if within 10% or 1 GPa
    if best_step is not None and best_dist <= max(0.1 * file_pressure, 1.0):
        _used.add(best_step)
        return best_step, best_pressure
    return None, None


def _load_gasket_t0(xlsx_path, folder_name):
    """Read Gasket t₀ (µm) from NSLSII_Experiments Data.xlsx for a series.

    Returns the value in µm as a float, or None if not found or placeholder
    (e.g. 'TBD').
    """
    import pandas as pd
    import re as _re
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        return None
    try:
        xls = pd.ExcelFile(xlsx_path)
    except Exception:
        return None
    prefix = _re.sub(
        r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*', '',
        folder_name)
    prefix = _re.sub(r'^Vis_', '', prefix)
    if prefix in _FOLDER_XLSX_ALIASES:
        alias = _FOLDER_XLSX_ALIASES[prefix]
        if alias is None:
            return None
        prefix = alias
    prefix_clean = prefix.replace('_', ' ').lower()
    matched_sheet = None
    for sheet in xls.sheet_names:
        if all(w in sheet.lower() for w in prefix_clean.split()):
            matched_sheet = sheet
            break
    if matched_sheet is None:
        return None
    try:
        df = pd.read_excel(xlsx_path, sheet_name=matched_sheet, header=None)
        for i, row in df.iterrows():
            for j, val in enumerate(row):
                if pd.isna(val):
                    continue
                s = str(val)
                s_lower = s.lower()
                if ('gasket' in s_lower
                        and ('t₀' in s or 't0' in s_lower or 't\u2080' in s)):
                    # Value may be after ':' in the same cell
                    if ':' in s:
                        after = s.split(':', 1)[1].strip()
                        if after:
                            try:
                                return float(after)
                            except ValueError:
                                return None  # 'TBD' or similar placeholder
                    # Otherwise check the next column
                    if j + 1 < len(row):
                        nxt = row.iloc[j + 1]
                        if pd.notna(nxt):
                            try:
                                return float(nxt)
                            except (ValueError, TypeError):
                                return None
                    return None
        return None
    except Exception:
        return None


def _load_pressure_medium(xlsx_path, folder_name):
    """Read Pressure Medium from NSLSII_Experiments Data.xlsx for a series.

    Returns string (e.g. 'KCl', 'LiF') or None.
    """
    import pandas as pd
    import re as _re
    prefix = _re.sub(
        r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*', '',
        folder_name)
    prefix = _re.sub(r'^Vis_', '', prefix)
    if prefix in _PRESSURE_MEDIUM_ALIASES:
        return _PRESSURE_MEDIUM_ALIASES[prefix]
    xlsx_path = Path(xlsx_path)
    if not xlsx_path.exists():
        return None
    try:
        xls = pd.ExcelFile(xlsx_path)
    except Exception:
        return None
    if prefix in _FOLDER_XLSX_ALIASES:
        alias = _FOLDER_XLSX_ALIASES[prefix]
        if alias is None:
            return None
        prefix = alias
    prefix_clean = prefix.replace('_', ' ').lower()
    matched_sheet = None
    for sheet in xls.sheet_names:
        if all(w in sheet.lower() for w in prefix_clean.split()):
            matched_sheet = sheet
            break
    if matched_sheet is None:
        return None
    try:
        df = pd.read_excel(xlsx_path, sheet_name=matched_sheet, header=None)
        for i, row in df.iterrows():
            for j, val in enumerate(row):
                if pd.isna(val):
                    continue
                s = str(val)
                s_lower = s.lower()
                if 'pressure' in s_lower and 'medium' in s_lower:
                    # Value after ':' in same cell
                    if ':' in s:
                        after = s.split(':', 1)[1].strip()
                        if after and after.lower() not in ('tbd', ''):
                            return after
                    # Otherwise check next column
                    if j + 1 < len(row):
                        nxt = row.iloc[j + 1]
                        if pd.notna(nxt):
                            nxt_s = str(nxt).strip()
                            if nxt_s.lower() not in ('tbd', ''):
                                return nxt_s
                    return None
        return None
    except Exception:
        return None


def _load_folder_xlsx_context(xlsx_path, folder, verbose=False):
    """Load all per-folder xlsx-derived context in one place.

    Returns a dict with keys:
      step_order, folder_pm, y_m, fine_wn_lo, fine_wn_hi, fine_date_tag,
      all_csvs, pre_match, fringe_excl.

    Caller is responsible for assigning fine_wn_lo/fine_wn_hi/fine_date_tag
    to the FINE_WN_LO/FINE_WN_HI/FINE_DATE_TAG module globals (so downstream
    code that reads those globals sees the correct per-folder values).
    """
    step_order = _load_step_order(xlsx_path, folder.name)
    if verbose and step_order:
        print(f"  Loaded {len(step_order)} steps from xlsx for ordering")
    folder_pm = _load_pressure_medium(xlsx_path, folder.name)
    y_m = _resolve_folder_date(xlsx_path, folder.name)
    fine_wn_lo, fine_wn_hi = _fine_window_for_date(y_m)
    fine_date_tag = f"{y_m[0]}-{y_m[1]:02d}" if y_m else "unknown-date"
    if verbose:
        print(f"  Fine window: {fine_wn_lo*1e7:.0f}-{fine_wn_hi*1e7:.0f} cm^-1 (date={fine_date_tag})")
    all_csvs = sorted(folder.glob('*.csv'))
    # Pre-match CSVs to xlsx steps in pressure-sorted order so greedy
    # consumed-matching assigns low-pressure files to low steps.
    pre_match = {}
    used_steps = set()
    for c in sorted(all_csvs, key=_pressure_key):
        p = _parse_pressure(c.name)
        if p is not None:
            step, _ = _match_step_order(p, step_order, used_steps)
            if step is not None:
                pre_match[c] = step
    fringe_excl = _resolve_fringe_excludes(folder.name, all_csvs, pre_match)
    if verbose and fringe_excl:
        print(f"  Excluding {len(fringe_excl)} file(s) from summary plots "
              f"(per _FRINGE_EXCLUDES)")
    return dict(step_order=step_order, folder_pm=folder_pm, y_m=y_m,
                fine_wn_lo=fine_wn_lo, fine_wn_hi=fine_wn_hi,
                fine_date_tag=fine_date_tag,
                all_csvs=all_csvs, pre_match=pre_match,
                fringe_excl=fringe_excl)


def _extract_msv_trends_from_df(fits_multiscale_df, fits_singlewindow_df=None, channel=None):
    """Compute per-window trend tuples per (model, width, param) from disk-shaped DataFrames.

    Parallel to `_extract_msv_trends`. Reads `fits_multiscale_df` (rows = per-window
    fits) and optionally `fits_singlewindow_df` (rows containing the `fine` range,
    used to inject the synthetic 'fine' top row). Returns the same
    `(trends, fwn_refs_all)` shape so callers can swap data sources.
    """
    trends = {}
    fwn_refs_all = {}

    plot_names = ['n_mean', 't', 'nt']
    if FIT_PHI0:
        plot_names.append('phi0')

    if fits_multiscale_df is not None and len(fits_multiscale_df) > 0:
        df = fits_multiscale_df
        if channel is not None and 'channel' in df.columns:
            df = df[df['channel'] == channel]
        if not df.empty:
            for (model, width), group in df.groupby(['model', 'width_cm']):
                group_sorted = group.sort_values('wn_center_cm')
                pw = group_sorted.to_dict('records')
                if len(pw) < 3:
                    continue
                trends.setdefault(model, {})
                key = float(width)
                trends[model][key] = {}
                centers = np.array([wr['wn_center_cm'] for wr in pw])
                for name in plot_names:
                    y = np.array([wr.get(name, np.nan) for wr in pw], dtype=float)
                    valid = ~np.isnan(y)
                    if valid.sum() < 3:
                        continue
                    slope, intercept = np.polyfit(centers[valid], y[valid], 1)
                    y_pred = slope * centers[valid] + intercept
                    ss_res = float(np.sum((y[valid] - y_pred) ** 2))
                    ss_tot = float(np.sum((y[valid] - np.mean(y[valid])) ** 2))
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                    nu = int(valid.sum() - 2)
                    s_res = float(np.sqrt(ss_res / nu)) if nu > 0 else 0.0
                    ss_xx = float(np.sum((centers[valid] - np.mean(centers[valid])) ** 2))
                    slope_err = s_res / np.sqrt(ss_xx) if ss_xx > 0 else 0.0
                    mean_val = float(np.mean(y[valid]))
                    std_val = float(np.std(y[valid], ddof=1)) if valid.sum() > 1 else 0.0
                    trends[model][key][name] = (slope, intercept, r2, int(valid.sum()),
                                                 mean_val, std_val, float(slope_err))

    if fits_singlewindow_df is not None and len(fits_singlewindow_df) > 0:
        sw_df = fits_singlewindow_df
        if channel is not None and 'channel' in sw_df.columns:
            sw_df = sw_df[sw_df['channel'] == channel]
        # Synthetic 'fine' row from the fine-range singlewindow fits
        fine_rows = sw_df[sw_df['range'] == 'fine'] if 'range' in sw_df.columns else sw_df.iloc[0:0]
        for model, group in fine_rows.groupby('model'):
            row = group.iloc[0]
            trends.setdefault(model, {})
            trends[model]['fine'] = {}
            for name in plot_names:
                val = row.get(name)
                if val is None or pd.isna(val):
                    continue
                sig = row.get(f'{name}_err', 0.0)
                sig = float(sig) if sig is not None and not pd.isna(sig) else 0.0
                trends[model]['fine'][name] = (np.nan, float(val), np.nan, 1,
                                                float(val), sig, np.nan)
        # fwn_refs from narrow/wide/full singlewindow rows
        fwn_rows = sw_df[sw_df['range'].isin(['full', 'wide', 'narrow'])] if 'range' in sw_df.columns else sw_df.iloc[0:0]
        for (model, rng), group in fwn_rows.groupby(['model', 'range']):
            row = group.iloc[0].to_dict()
            row['_model'] = model
            fwn_refs_all.setdefault(model, {})[rng] = row

    return trends, fwn_refs_all


def _extract_msv_trends(msv_results, fine_results=None):
    """Compute per-window linear trend slope/intercept/R2 for each model at each width.

    Parameters
    ----------
    msv_results : dict or None
        {model: msv_dict} from multiscale_variance_analysis.
    fine_results : dict or None
        {model: {'n_mean': (val, sigma), 't': (val_um, sigma_um),
                 'nt': (val_um, sigma_um), 'phi0': (val, sigma)}}
        Single-window fine-scale results to inject as a synthetic top row.
        Values in `t` / `nt` should be in µm (same units as per-window msv).

    Returns (trends, fwn_refs_all) where `trends[model]['fine']` carries the
    injected fine-scale entry with width key string 'fine'.
    """
    trends = {}
    fwn_refs_all = {}  # model -> fwn_refs dict
    if msv_results:
        for model, msv in msv_results.items():
            if msv is None or len(msv.get('widths_cm', [])) == 0:
                continue
            trends[model] = {}
            fwn_refs_all[model] = msv.get('fwn_refs', {})
            plot_names = ['n_mean', 't', 'nt']
            if FIT_PHI0:
                plot_names.append('phi0')
            for pw_width, pw in msv['per_window'].items():
                if len(pw) < 3:
                    continue
                trends[model][pw_width] = {}
                centers = np.array([wr['wn_center_cm'] for wr in pw])
                for name in plot_names:
                    y = np.array([wr.get(name, np.nan) for wr in pw])
                    valid = ~np.isnan(y)
                    if valid.sum() < 3:
                        continue
                    slope, intercept = np.polyfit(centers[valid], y[valid], 1)
                    y_pred = slope * centers[valid] + intercept
                    ss_res = np.sum((y[valid] - y_pred) ** 2)
                    ss_tot = np.sum((y[valid] - np.mean(y[valid])) ** 2)
                    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
                    nu = valid.sum() - 2
                    s_res = float(np.sqrt(ss_res / nu)) if nu > 0 else 0.0
                    ss_xx = np.sum((centers[valid] - np.mean(centers[valid])) ** 2)
                    slope_err = s_res / np.sqrt(ss_xx) if ss_xx > 0 else 0.0
                    mean_val = float(np.mean(y[valid]))
                    std_val = float(np.std(y[valid], ddof=1)) if valid.sum() > 1 else 0.0
                    trends[model][pw_width][name] = (slope, intercept, r2, int(valid.sum()),
                                                      mean_val, std_val, float(slope_err))

    # Inject synthetic 'fine' row from single-window fine-scale fits
    if fine_results:
        for model, params in fine_results.items():
            if params is None:
                continue
            trends.setdefault(model, {})
            trends[model]['fine'] = {}
            for name, val_sig in params.items():
                if val_sig is None:
                    continue
                val, sig = val_sig
                if val is None or not np.isfinite(val):
                    continue
                sig = float(sig) if sig is not None and np.isfinite(sig) else 0.0
                # Tuple: (slope, intercept, r2, n_pts, mean_val, std_val, slope_err)
                trends[model]['fine'][name] = (np.nan, float(val), np.nan, 1,
                                                float(val), sig, np.nan)
    return trends, fwn_refs_all


_MULTISCALE_MODEL_COLORS = {'constant_n': 'darkred', 'cauchy': 'darkorange',
                             'linear_n': 'seagreen', 'sellmeier': 'magenta'}


def _compute_decomp_set(series_data):
    """Indices of decompression points (pressure below running max in chronological order)."""
    if not series_data:
        return set()
    _all_orders = np.array([sd.get('order', 0) for sd in series_data])
    _all_press  = np.array([sd['pressure'] for sd in series_data])
    _ord_idx    = np.argsort(_all_orders)
    decomp_set = set()
    _pmax = -np.inf
    for i in _ord_idx:
        if _all_press[i] < _pmax - 0.05:
            decomp_set.add(i)
        _pmax = max(_pmax, _all_press[i])
    return decomp_set


def _compute_row_t0_tend(series_data, models, width_cm, n_amb_for_t0,
                          strict_nt_anchor=False):
    """Anchors for the t/t₀ and t/t_end normalization columns of one width row.

    Iterates `models` in order; the first model with any `t` trend at this
    width sets the anchors and the loop returns. row_t0_um comes from the
    lowest-pressure point: nt/n_amb when `n_amb_for_t0` is set (gives t in µm),
    else raw `tr[4]`. row_tend_um is the latest-order point's raw `tr[4]`.

    strict_nt_anchor=True (cross-dataset) returns (None, tend) when the
    lowest-P point lacks nt; strict_nt_anchor=False (multiscale) falls back
    to raw `tr[4]`.
    """
    for model in models:
        t_vals, nt_vals, t_press, t_ords = [], [], [], []
        for sd in series_data:
            tr = sd['trends'].get(model, {}).get(width_cm, {}).get('t')
            tr_nt = sd['trends'].get(model, {}).get(width_cm, {}).get('nt')
            if tr is not None:
                t_vals.append(tr[4])
                nt_vals.append(tr_nt[4] if tr_nt is not None else np.nan)
                t_press.append(sd['pressure'])
                t_ords.append(sd.get('order', 0))
        if not t_vals:
            continue
        pi = np.argsort(t_press)
        lp = pi[0]
        if n_amb_for_t0 is not None:
            if not np.isnan(nt_vals[lp]):
                row_t0_um = nt_vals[lp] / n_amb_for_t0
            elif strict_nt_anchor:
                row_t0_um = None
            else:
                row_t0_um = t_vals[lp]
        else:
            row_t0_um = t_vals[lp]
        oi = np.argsort(t_ords)
        row_tend_um = t_vals[oi[-1]]
        return row_t0_um, row_tend_um
    return None, None


def _compute_diamond_curve(p_max, n_points=80):
    """80-point n_diamond mean/min/max curve over pressure [0, max(p_max, 1)].

    Returns {'p_grid', 'n_mean', 'n_min', 'n_max'} with numpy arrays.
    Preserves DIAMOND_PRESSURE_GPA by save/restore — _diamond_n_stats reads
    that module-level global on each call.
    """
    p_grid = np.linspace(0.0, max(p_max, 1.0), n_points)
    saved_P = DIAMOND_PRESSURE_GPA
    n_mean, n_min, n_max = [], [], []
    for _p in p_grid:
        globals()['DIAMOND_PRESSURE_GPA'] = float(_p)
        s = _diamond_n_stats()
        n_mean.append(s['n_mean'])
        n_min.append(s['n_min'])
        n_max.append(s['n_max'])
    globals()['DIAMOND_PRESSURE_GPA'] = saved_P
    return {
        'p_grid': p_grid,
        'n_mean': np.array(n_mean),
        'n_min':  np.array(n_min),
        'n_max':  np.array(n_max),
    }


def _compute_excluded_diamond_markers(series_data, width_cm, decomp_set):
    """Diamond n_mean values at excluded-entry pressures, or None.

    Selects entries marked `excluded` (plus `fine_excluded` when width_cm ==
    'fine'). Returns {'excl_p', 'excl_n', 'excl_is_d'} as numpy arrays, or
    None when no excluded entries exist for this row.
    """
    if width_cm == 'fine':
        excl_idx = [si for si, sd in enumerate(series_data)
                    if sd.get('excluded') or sd.get('fine_excluded')]
    else:
        excl_idx = [si for si, sd in enumerate(series_data)
                    if sd.get('excluded')]
    if not excl_idx:
        return None
    excl_p = np.array([series_data[si]['pressure'] for si in excl_idx])
    excl_is_d = np.array([si in decomp_set for si in excl_idx])
    saved_P = DIAMOND_PRESSURE_GPA
    excl_n = []
    for _p in excl_p:
        globals()['DIAMOND_PRESSURE_GPA'] = float(_p)
        excl_n.append(_diamond_n_stats()['n_mean'])
    globals()['DIAMOND_PRESSURE_GPA'] = saved_P
    return {
        'excl_p':    excl_p,
        'excl_n':    np.array(excl_n),
        'excl_is_d': excl_is_d,
    }


def _compute_eos_base(series_data, width_cm, decomp_set):
    """Base EoS arrays for one width row, sorted chronologically by `order`.

    Pulls per-entry constant_n nt fits (mean, slope, R²). Returns dict with
    p_arr, nt_v_arr, nt_sl_arr, nt_r2_arr, d_arr, c_mask — or None when no
    constant_n nt data exists at this width.

    Variant-specific computation (Re/LiF/KCl) is left to each caller because
    multiscale and cross-dataset use different unit conventions.
    """
    p, ord_, nt_v, nt_sl, nt_r2, is_d = [], [], [], [], [], []
    for si, sd in enumerate(series_data):
        tr_nt = sd['trends'].get('constant_n', {}).get(width_cm, {}).get('nt')
        if tr_nt is None:
            continue
        slope_nt, _, r2_nt, _, mean_nt, _, _ = tr_nt
        p.append(sd['pressure'])
        ord_.append(sd.get('order', 0))
        nt_v.append(mean_nt)
        nt_sl.append(slope_nt)
        nt_r2.append(r2_nt)
        is_d.append(si in decomp_set)
    if not p:
        return None
    eidx = np.argsort(ord_)
    p_arr = np.array(p)[eidx]
    d_arr = np.array(is_d)[eidx]
    return {
        'p_arr':     p_arr,
        'nt_v_arr':  np.array(nt_v)[eidx],
        'nt_sl_arr': np.array(nt_sl)[eidx],
        'nt_r2_arr': np.array(nt_r2)[eidx],
        'd_arr':     d_arr,
        'c_mask':    ~d_arr,
    }


def _build_multiscale_row_context(series_data, width_cm, *, pressure_medium,
                                   year_month, gasket_t0_um, brief, plot_stars,
                                   decomp_set):
    """Pre-compute per-row state shared by every panel in a width row.

    Includes: model list at this width; shared t₀ (low-P) and t_end (last
    chronological); ambient n; cached EoS arrays (Re/LiF/KCl), ambient
    t-curve per model, and diamond n grid + excluded-point overlay data.
    """
    all_models = sorted(set(
        m for sd in series_data for m in sd['trends'].keys()
        if width_cm in sd['trends'].get(m, {})))

    n_amb_for_t0 = None
    if pressure_medium:
        _stats_t0 = _ambient_n_stats(pressure_medium)
        if _stats_t0 is not None:
            n_amb_for_t0 = _stats_t0['n_mean']
    row_t0_um, row_tend_um = _compute_row_t0_tend(
        series_data, all_models, width_cm, n_amb_for_t0)

    # EoS preamble: base arrays from _compute_eos_base, then Re/LiF/KCl
    # variants built inline. The LiF/KCl ×1e3 unit convention is specific to
    # the multiscale path and differs from the cross-dataset formula.
    eos = None
    _base = _compute_eos_base(series_data, width_cm, decomp_set)
    if _base is not None:
        _eos_p_arr     = _base['p_arr']
        _eos_nt_v_arr  = _base['nt_v_arr']
        _eos_nt_sl_arr = _base['nt_sl_arr']
        _t0_eos_um = row_t0_um if row_t0_um is not None else 1.0
        _v_ratios = np.array([_bm3_v_ratio(p, _RE_K0, _RE_K0P) for p in _eos_p_arr])
        _t_eos_um = _t0_eos_um * _v_ratios**(1.0/3.0)
        _n_eos    = _eos_nt_v_arr / _t_eos_um
        _n_slope_eos = _eos_nt_sl_arr / _t_eos_um
        _v_ratios_lif = np.array([_bm3_v_ratio(p, _LIF_K0, _LIF_K0P) for p in _eos_p_arr])
        _t_lif_um = _t0_eos_um * _v_ratios_lif**(1.0/3.0)
        _n_lif = _eos_nt_v_arr / (_t_lif_um * 1e3)
        _n_slope_lif = _eos_nt_sl_arr / (_t_lif_um * 1e3)
        _v_ratios_kcl = np.array([_bm3_v_ratio(p, _KCL_K0, _KCL_K0P) for p in _eos_p_arr])
        _t_kcl_um = _t0_eos_um * _v_ratios_kcl**(1.0/3.0)
        _n_kcl = _eos_nt_v_arr / (_t_kcl_um * 1e3)
        _n_slope_kcl = _eos_nt_sl_arr / (_t_kcl_um * 1e3)
        eos = {
            **_base,
            't0_eos_um':   _t0_eos_um,
            'variants':    [
                ('EoS (Re)',  'steelblue', _t_eos_um, _n_eos,  _n_slope_eos),
                ('EoS (LiF)', 'hotpink',   _t_lif_um, _n_lif,  _n_slope_lif),
                ('EoS (KCl)', 'cyan',      _t_kcl_um, _n_kcl,  _n_slope_kcl),
            ],
        }

    # Ambient n preamble: per-model t_ambient = nt/n_amb arrays
    ambient = None
    _n_amb = _ambient_n_stats(pressure_medium) if pressure_medium else None
    if _n_amb is not None:
        _amb_t_by_model = {}
        for _m in all_models:
            _amb_nt_um, _amb_p, _amb_ord, _amb_isd = [], [], [], []
            for si, sd in enumerate(series_data):
                tr_nt = sd['trends'].get(_m, {}).get(width_cm, {}).get('nt')
                if tr_nt is not None:
                    _amb_nt_um.append(tr_nt[4])
                    _amb_p.append(sd['pressure'])
                    _amb_ord.append(sd.get('order', 0))
                    _amb_isd.append(si in decomp_set)
            if _amb_nt_um:
                _ai = np.argsort(_amb_ord)
                _amb_t_by_model[_m] = (
                    np.array(_amb_p)[_ai],
                    np.array(_amb_nt_um)[_ai] / _n_amb['n_mean'],
                    np.array(_amb_isd)[_ai])
        ambient = {'n_amb': _n_amb, 'amb_t_by_model': _amb_t_by_model}

    # Diamond n preamble: dense grid for the n_mean reference curve, plus
    # per-excluded-entry n values (filled markers along the diamond curve).
    # Buffer of 1.10x + 5 GPa puts the rightmost sample past any minor-tick
    # snap of the value_ref axis upper limit, so the curve fills the panel.
    _p_arr_nd = np.array([sd['pressure'] for sd in series_data])
    _p_max_data = float(_p_arr_nd.max()) if _p_arr_nd.size > 0 else 0.0
    _p_max_ref = _reference_pmax(pressure_medium) or 0.0
    _p_max_nd = max(_p_max_data, _p_max_ref) * 1.10 + 5.0
    _curve = _compute_diamond_curve(_p_max_nd)
    _excl = _compute_excluded_diamond_markers(series_data, width_cm, decomp_set)
    diamond = {
        'p_grid':    _curve['p_grid'],
        'n_mean':    _curve['n_mean'],
        'n_min':     _curve['n_min'],
        'n_max':     _curve['n_max'],
        'excl_p':    _excl['excl_p']    if _excl else None,
        'excl_n':    _excl['excl_n']    if _excl else None,
        'excl_is_d': _excl['excl_is_d'] if _excl else None,
    }

    return {
        'width_cm':           width_cm,
        'all_models':         all_models,
        'row_t0_um':          row_t0_um,
        'row_tend_um':        row_tend_um,
        'n_amb_for_t0':       n_amb_for_t0,
        'pressure_medium':    pressure_medium,
        'year_month':         year_month,
        'gasket_t0_um':       gasket_t0_um,
        'brief':              brief,
        'plot_stars':         plot_stars,
        'decomp_set':         decomp_set,
        'is_designated_row':  (width_cm == 'fine'),
        'is_new_lamp':        (year_month is not None
                               and year_month >= FINE_CUTOVER_YEAR_MONTH),
        'eos':                eos,
        'ambient':            ambient,
        'diamond':            diamond,
    }


def _build_cross_dataset_grid_context(datasets, all_widths, trace_name,
                                       pressure_medium):
    """Pre-compute per-(dataset, width) and grid-level state for cross-dataset.

    Mirrors `_build_multiscale_row_context` but keyed first by `folder_name`,
    since cross-dataset summaries overlay many series in one panel. The
    diamond reference curve is shared across all rows (depends only on the
    global pressure range and pressure_medium), so it lives at the top
    level; `decomp_set` is per-dataset (not per-row), so it lives one level
    above the per-row sub-dict.

    EoS arrays are NOT cached here. The cross-dataset path has a fallback
    (`series_data[_pi[0]]` when row_t0_um is None) whose semantics depend on
    the exact ordering of the inline collection loop; preserving the
    existing behavior is easier than abstracting it. The EoS loop is also
    cheap relative to the diamond curve and per-dataset decomp_set lookups
    that this context already caches.

    Structure:
        {
          'n_amb_for_t0': float | None,
          'diamond_curve': {p_grid, n_mean, n_min, n_max} | None,
          'datasets': {
            folder_name: {
              'decomp_set': set[int],
              'rows': {
                width_cm: {
                  'row_t0_um':        float | None,
                  'row_tend_um':      float | None,
                  'excluded_markers': dict | None,
                }
              }
            }
          }
        }
    """
    n_amb_for_t0 = None
    if pressure_medium:
        _s = _ambient_n_stats(pressure_medium)
        if _s is not None:
            n_amb_for_t0 = _s['n_mean']

    # Diamond curve at the grid level: shared across all rows.
    _all_p = sorted(set(
        sd['pressure'] for ds in datasets.values() for sd in ds['series']))
    diamond_curve = None
    if _all_p:
        _p_max_data = max(_all_p)
        _p_max_ref = _reference_pmax(pressure_medium) or 0.0
        _p_max_nd = max(_p_max_data, _p_max_ref) * 1.10 + 5.0
        diamond_curve = _compute_diamond_curve(_p_max_nd)

    ds_state = {}
    for folder_name, ds in datasets.items():
        series_data = ds['series']
        decomp_set = _compute_decomp_set(series_data)
        rows = {}
        for w in all_widths:
            row_t0_um, row_tend_um = _compute_row_t0_tend(
                series_data, [trace_name], w, n_amb_for_t0,
                strict_nt_anchor=True)
            rows[w] = {
                'row_t0_um':        row_t0_um,
                'row_tend_um':      row_tend_um,
                'excluded_markers': _compute_excluded_diamond_markers(
                                        series_data, w, decomp_set),
            }
        ds_state[folder_name] = {
            'decomp_set': decomp_set,
            'rows':       rows,
        }

    return {
        'n_amb_for_t0':  n_amb_for_t0,
        'diamond_curve': diamond_curve,
        'datasets':      ds_state,
    }


def _fine_err_fallback(sd, model, name):
    """Return (mean, std) of the per-sub-window fitted values from the
    smallest numeric multiscale width for this (sd, model, name), or None
    if unavailable.

    The 'fine' singlewindow fit's formal parameter sigma is unrealistically
    tight, so for plotting we borrow the inter-window distribution from the
    narrowest multiscale row (typically 1000 cm⁻¹). Callers form an
    asymmetric error bar [mean − std, mean + std] around the fine value:
    the bar is centered on the 1000 cm⁻¹ mean rather than v_fine, giving a
    visible asymmetry whenever v_fine ≠ mean.
    """
    _mt = sd.get('trends', {}).get(model, {}) if sd else {}
    _nws = sorted(w for w in _mt if w != 'fine')
    if not _nws:
        return None
    _tr = _mt[_nws[0]].get(name)
    if _tr is None:
        return None
    _mu, _sv = _tr[4], _tr[5]
    if _mu is None or not np.isfinite(_mu):
        return None
    if _sv is None or not np.isfinite(_sv) or _sv <= 0:
        return None
    return float(_mu), float(_sv)


def _draw_multiscale_panel(ax, *, series_data, ctx, stat, name,
                            attach_title=True, attach_legend=False,
                            attach_row_label=True, label_artists=True):
    """Draw one (stat, name) panel of the multiscale pressure summary."""
    width_cm = ctx['width_cm']
    all_models = ctx['all_models']
    row_t0_um = ctx['row_t0_um']
    row_tend_um = ctx['row_tend_um']
    pressure_medium = ctx['pressure_medium']
    year_month = ctx['year_month']
    gasket_t0_um = ctx['gasket_t0_um']
    plot_stars = ctx['plot_stars']
    decomp_set = ctx['decomp_set']
    is_new_lamp = ctx['is_new_lamp']
    model_colors = _MULTISCALE_MODEL_COLORS

    _norm_factors = {}  # model -> {'t0' / 't_end' / 't0_from_data'}

    def _lbl(text):
        return text if label_artists else '_'

    # === Stage 2: Model markers (per-model traces) =========================
    # On the t/t₀ panel, the per-model y is nt/n_amb instead of fitted t so
    # every curve passes through 1 at the lowest-P anchor (t₀ = nt_lowP/n_amb).
    _n_amb_t0 = ctx.get('n_amb_for_t0')
    _use_nt_for_t0 = (stat == 'value/t₀' and name == 't'
                      and _n_amb_t0 is not None and _n_amb_t0 != 0)
    # Measurements that share a pressure get a distinct marker + legend entry
    # (by file stem) so colliding points are tellable apart. Empty when every
    # pressure is unique, so normal multi-pressure plots are unaffected.
    _pr_all = (np.round(np.array([float(sd['pressure']) for sd in series_data]), 3)
               if series_data else np.array([]))
    if _pr_all.size:
        _u_pr, _c_pr = np.unique(_pr_all, return_counts=True)
        _dup_pr = set(_u_pr[_c_pr > 1].tolist())
    else:
        _dup_pr = set()
    _collide_markers = ['s', '^', 'D', 'v', 'P', 'X', '*', '<', '>']
    _stem_marker = {}
    if _dup_pr:
        for sd in series_data:
            if round(float(sd['pressure']), 3) in _dup_pr:
                _st = str(sd.get('stem', '')).replace('_absorbance', '')
                if _st and _st not in _stem_marker:
                    _stem_marker[_st] = _collide_markers[len(_stem_marker)
                                                         % len(_collide_markers)]
    _legended_stems = set()
    for model in all_models:
        color = model_colors.get(model, 'gray')
        vals, errs_lo, errs_hi = [], [], []
        p_vals, orders, is_decomp, stems = [], [], [], []
        for si, sd in enumerate(series_data):
            tr = sd['trends'].get(model, {}).get(width_cm, {}).get(name)
            if tr is None:
                continue
            slope, intercept, r2, npts, mean_val, std_val, slope_err = tr
            if _use_nt_for_t0:
                tr_nt = sd['trends'].get(model, {}).get(width_cm, {}).get('nt')
                if tr_nt is None:
                    continue
                mean_val = tr_nt[4] / _n_amb_t0
                std_val  = tr_nt[5] / _n_amb_t0
            _err_lo = std_val
            _err_hi = std_val
            if width_cm == 'fine':
                _fb = _fine_err_fallback(sd, model,
                                         'nt' if _use_nt_for_t0 else name)
                if _fb is not None:
                    _mu_fb, _sigma_fb = _fb
                    if _use_nt_for_t0:
                        _mu_fb /= _n_amb_t0
                        _sigma_fb /= _n_amb_t0
                    _err_lo = max(0.0, mean_val - (_mu_fb - _sigma_fb))
                    _err_hi = max(0.0, (_mu_fb + _sigma_fb) - mean_val)
            if stat in ('value', 'value_ref', 'value/t₀', 'value/t_end'):
                vals.append(mean_val)
                errs_lo.append(_err_lo)
                errs_hi.append(_err_hi)
            elif stat == 'slope':
                vals.append(slope)
                errs_lo.append(slope_err)
                errs_hi.append(slope_err)
            else:
                vals.append(r2)
                errs_lo.append(0.0)
                errs_hi.append(0.0)
            p_vals.append(sd['pressure'])
            orders.append(sd.get('order', 0))
            is_decomp.append(si in decomp_set)
            stems.append(sd.get('stem', ''))
        if not vals:
            continue
        idx = np.argsort(orders)
        p_arr = np.array(p_vals)[idx]
        v_arr = np.array(vals)[idx]
        e_lo_arr = np.array(errs_lo)[idx]
        e_hi_arr = np.array(errs_hi)[idx]
        d_arr = np.array(is_decomp)[idx]
        stems_arr = np.array(stems)[idx]
        if stat == 'value/t₀' and name == 't':
            _t_ref = row_t0_um if row_t0_um is not None else v_arr[0]
            if _t_ref != 0:
                v_arr = v_arr / _t_ref
                e_lo_arr = e_lo_arr / _t_ref
                e_hi_arr = e_hi_arr / _t_ref
            _norm_factors.setdefault(model, {})['t0'] = _t_ref
            _norm_factors[model]['t0_from_data'] = True
        elif stat == 'value/t_end' and name == 't':
            _t_ref = row_tend_um if row_tend_um is not None else v_arr[-1]
            if _t_ref != 0:
                v_arr = v_arr / _t_ref
                e_lo_arr = e_lo_arr / _t_ref
                e_hi_arr = e_hi_arr / _t_ref
            _norm_factors.setdefault(model, {})['t_end'] = _t_ref
        _comp = ~d_arr
        _model_lbl = f'{model} fine' if width_cm == 'fine' else model
        if np.any(_comp):
            ax.plot(p_arr[_comp], v_arr[_comp], 'o', color=color,
                    label=_model_lbl, markersize=6, zorder=5)
        if np.any(d_arr):
            ax.plot(p_arr[d_arr], v_arr[d_arr], 'o', color=color,
                    label=_model_lbl if not np.any(_comp) else '_',
                    markersize=6, markerfacecolor='none',
                    markeredgewidth=1.2, zorder=6)
        # Overplot colliding points (same pressure) with a per-measurement
        # marker + legend label (file stem) so the two runs are separable in
        # the legend rather than only on the plot.
        if _stem_marker:
            for _xp, _yp, _stm in zip(p_arr, v_arr, stems_arr):
                _st = str(_stm).replace('_absorbance', '')
                _mk = _stem_marker.get(_st)
                if _mk is None or round(float(_xp), 3) not in _dup_pr:
                    continue
                _first = _st not in _legended_stems
                ax.plot([_xp], [_yp], marker=_mk, linestyle='none', color=color,
                        markersize=8, markerfacecolor='none', markeredgewidth=1.5,
                        label=_lbl(_st) if _first else '_', zorder=8)
                _legended_stems.add(_st)
        if stat == 'value/t_end' and name == 't':
            ax.plot(p_arr[-1], v_arr[-1], 'o', color='darkviolet',
                    markersize=12, markerfacecolor='none',
                    markeredgewidth=1.5)
        if np.any((e_lo_arr > 0) | (e_hi_arr > 0)):
            ax.errorbar(p_arr, v_arr, yerr=[e_lo_arr, e_hi_arr], fmt='none',
                        ecolor=color, alpha=0.4, capsize=2)

    # === Stage 3: Narrow-fit diamond overlay (designated row + new lamp) ===
    _hex_ok = (width_cm == 'fine' and is_new_lamp
               and stat not in ('slope', 'R²')
               and not (stat == 'value_ref' and name != 'n_mean')
               and not (stat in ('value/t₀', 'value/t_end') and name != 't'))
    if _hex_ok:
        for model in all_models:
            color = model_colors.get(model, 'gray')
            n_vals, p_vals_h, ord_h, dec_h = [], [], [], []
            for si, sd in enumerate(series_data):
                ref = sd.get('fwn_refs', {}).get(model, {}).get('narrow', {})
                if _use_nt_for_t0:
                    val_nt = ref.get('nt')
                    if val_nt is None or not np.isfinite(val_nt):
                        continue
                    val = float(val_nt) / _n_amb_t0
                else:
                    val = ref.get(name)
                    if val is None or not np.isfinite(val):
                        continue
                n_vals.append(float(val))
                p_vals_h.append(sd['pressure'])
                ord_h.append(sd.get('order', 0))
                dec_h.append(si in decomp_set)
            if not n_vals:
                continue
            _hi = np.argsort(ord_h)
            _ph = np.array(p_vals_h)[_hi]
            _vh = np.array(n_vals)[_hi]
            _dh = np.array(dec_h)[_hi]
            if stat == 'value/t₀' and name == 't' and row_t0_um:
                _vh = _vh / row_t0_um
            elif stat == 'value/t_end' and name == 't' and row_tend_um:
                _vh = _vh / row_tend_um
            _ch = ~_dh
            _hex_lbl = _lbl(f'{model} narrow')
            if np.any(_ch):
                ax.plot(_ph[_ch], _vh[_ch], 'D', color=color,
                        markersize=5, label=_hex_lbl, zorder=4)
            if np.any(_dh):
                ax.plot(_ph[_dh], _vh[_dh], 'D', color=color,
                        markersize=5, markerfacecolor='none',
                        markeredgewidth=1.0, zorder=4,
                        label=_hex_lbl if not np.any(_ch) else '_')

    # === Stage 4: EoS star traces (Re/LiF/KCl) ============================
    eos = ctx.get('eos')
    if eos is not None:
        _eos_p_arr     = eos['p_arr']
        _eos_d_arr     = eos['d_arr']
        _eos_c         = eos['c_mask']
        _eos_nt_r2_arr = eos['nt_r2_arr']
        _t0_eos_um     = eos['t0_eos_um']
        for _elbl, _ec, _t_um, _n_arr, _nsl_arr in eos['variants']:
            _t_end = _t_um[-1]
            _y_all = None
            if stat in ('value', 'value_ref') and name == 'n_mean':
                _y_all = _n_arr
            elif stat == 'slope' and name == 'n_mean':
                _y_all = _nsl_arr
            elif stat == 'R²' and name == 'n_mean':
                _y_all = _eos_nt_r2_arr
            elif stat == 'value' and name == 't':
                _y_all = _t_um
            elif stat == 'slope' and name == 't':
                _y_all = np.zeros_like(_eos_p_arr)
            elif stat == 'value/t₀' and name == 't' and _t0_eos_um != 0:
                _y_all = _t_um / _t0_eos_um
            elif stat == 'value/t_end' and name == 't' and _t_end != 0:
                _y_all = _t_um / _t_end
            if _y_all is None:
                continue
            _eos_lbl = _lbl(_elbl)
            if plot_stars and np.any(_eos_c):
                ax.plot(_eos_p_arr[_eos_c], _y_all[_eos_c], '*',
                        color=_ec, markersize=11, alpha=0.35,
                        markeredgewidth=0.8,
                        label=_eos_lbl, zorder=3)
            if plot_stars and np.any(_eos_d_arr):
                ax.plot(_eos_p_arr[_eos_d_arr], _y_all[_eos_d_arr], '*',
                        color=_ec, markersize=11, markerfacecolor='none',
                        markeredgewidth=0.8, alpha=0.35, zorder=4,
                        label=_eos_lbl if not np.any(_eos_c) else '_')

    # === Stage 5: Ambient n + LiF/KCl reference curves ====================
    ambient = ctx.get('ambient')
    if ambient is not None:
        _n_amb_dict = ambient['n_amb']
        _amb_t_by_model = ambient['amb_t_by_model']
        _mauve = '#9B59B6'
        if stat in ('value', 'value_ref') and name == 'n_mean':
            _draw_pressure_medium_refs(
                ax, pressure_medium=pressure_medium, n_amb=_n_amb_dict,
                label_artists=label_artists)
        elif stat == 'value' and name == 't':
            for _i, _m in enumerate(all_models):
                if _m not in _amb_t_by_model:
                    continue
                _ap, _at, _ad = _amb_t_by_model[_m]
                _mc = model_colors.get(_m, 'gray')
                _ac = ~_ad
                _amb_lbl = _lbl(f'$nt/n_{{amb}}$ ({pressure_medium})')
                _label_used = False
                if np.any(_ac):
                    ax.plot(_ap[_ac], _at[_ac], 's', color=_mauve, markersize=4,
                            markeredgecolor=_mc, markeredgewidth=0.8,
                            alpha=0.6, zorder=2,
                            label=(_amb_lbl if _i == 0 else '_'))
                    _label_used = True
                if np.any(_ad):
                    ax.plot(_ap[_ad], _at[_ad], 's', color=_mauve, markersize=4,
                            markerfacecolor='none',
                            markeredgecolor=_mc, markeredgewidth=0.8,
                            alpha=0.6, zorder=2,
                            label=(_amb_lbl if _i == 0 and not _label_used else '_'))
        elif stat == 'value/t_end' and name == 't' and row_tend_um and row_tend_um != 0:
            for _m in all_models:
                if _m not in _amb_t_by_model:
                    continue
                _ap, _at, _ad = _amb_t_by_model[_m]
                _mc = model_colors.get(_m, 'gray')
                _ac = ~_ad
                if np.any(_ac):
                    ax.plot(_ap[_ac], _at[_ac] / row_tend_um, 's', color=_mauve,
                            markersize=4, markeredgecolor=_mc, markeredgewidth=0.8,
                            alpha=0.6, zorder=2)
                if np.any(_ad):
                    ax.plot(_ap[_ad], _at[_ad] / row_tend_um, 's', color=_mauve,
                            markersize=4, markerfacecolor='none',
                            markeredgecolor=_mc, markeredgewidth=0.8,
                            alpha=0.6, zorder=2)

    # === Stage 7: Diamond n overlay + excluded-point markers (n_mean cols) =
    if stat in ('value', 'value_ref') and name == 'n_mean':
        diamond = ctx['diamond']
        ax.fill_between(diamond['p_grid'], diamond['n_min'], diamond['n_max'],
                        color='lightsteelblue', alpha=0.25, zorder=0)
        ax.plot(diamond['p_grid'], diamond['n_mean'], '-', color='royalblue',
                linewidth=0.8, alpha=0.6, zorder=1,
                label=_lbl(f'$n_{{diamond}}$ ({DIAMOND_MODEL})'))
        # Diamond markers along the diamond reference curve for entries with no
        # fine fringe fit. Tagged so the _publish standalone save can hide them.
        if diamond['excl_p'] is not None and len(diamond['excl_p']) > 0:
            _excl_p_arr = diamond['excl_p']
            _excl_n_arr = diamond['excl_n']
            _excl_is_d  = diamond['excl_is_d']
            _ec_mask = ~_excl_is_d
            if np.any(_ec_mask):
                _ln, = ax.plot(_excl_p_arr[_ec_mask], _excl_n_arr[_ec_mask], 'D',
                               color='royalblue', markersize=5,
                               markeredgewidth=1.2, zorder=3,
                               label=_lbl('no fringe (excluded)'))
                _ln.set_gid('_excluded_diamond_marker')
            if np.any(_excl_is_d):
                _ln, = ax.plot(_excl_p_arr[_excl_is_d], _excl_n_arr[_excl_is_d], 'D',
                               color='royalblue', markersize=5,
                               markerfacecolor='none', markeredgewidth=1.2,
                               zorder=3,
                               label=(_lbl('no fringe (excluded)')
                                      if not np.any(_ec_mask) else '_'))
                _ln.set_gid('_excluded_diamond_marker')

    # === Stage 8: fwn ref traces (full/wide/narrow) — non-fine rows only ===
    _ylim_save = ax.get_ylim()
    _fwn_styles = {'full': '-', 'wide': '--', 'narrow': ':'}
    if width_cm != 'fine' and stat in ('value', 'value_ref',
                                        'value/t₀', 'value/t_end'):
        for model in all_models:
            color = model_colors.get(model, 'gray')
            for fwn_name, lstyle in _fwn_styles.items():
                fwn_vals, fwn_p, fwn_ord = [], [], []
                for sd in series_data:
                    ref = sd.get('fwn_refs', {}).get(model, {}).get(fwn_name, {})
                    if _use_nt_for_t0:
                        val_nt = ref.get('nt')
                        if val_nt is None:
                            continue
                        val = float(val_nt) / _n_amb_t0
                    else:
                        val = ref.get(name)
                        if val is None:
                            continue
                    fwn_vals.append(val)
                    fwn_p.append(sd['pressure'])
                    fwn_ord.append(sd.get('order', 0))
                if not fwn_vals:
                    continue
                idx = np.argsort(fwn_ord)
                p_arr = np.array(fwn_p)[idx]
                v_arr = np.array(fwn_vals)[idx]
                if stat == 'value' and name in ('t', 'nt'):
                    pass
                elif stat == 'value/t₀' and name == 't' and model in _norm_factors:
                    _t_ref = _norm_factors[model].get('t0', 1.0)
                    if _t_ref != 0:
                        v_arr = v_arr / _t_ref
                elif stat == 'value/t_end' and name == 't' and model in _norm_factors:
                    _t_ref = _norm_factors[model].get('t_end', 1.0)
                    if _t_ref != 0:
                        v_arr = v_arr / _t_ref
                ax.plot(p_arr, v_arr, lstyle, color=color, lw=0.7,
                        alpha=0.5, label=_lbl(f'{model} {fwn_name}'))
    ax.set_ylim(_ylim_save)

    # === Stage 9: Axis labels, title, row-label annotation ================
    _disp = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
             'phi0': '$\\phi_0$'}
    _dn = _disp.get(name, name)
    if stat == 'value':
        _unit = ' (µm)' if name in ('t', 'nt') else (' (rad)' if name == 'phi0' else '')
        _ylabel = f'{_dn}{_unit}'
        _title  = f'{_dn}{_unit}'
    elif stat == 'value_ref':
        _unit = ' (µm)' if name in ('t', 'nt') else (' (rad)' if name == 'phi0' else '')
        _ylabel = f'{_dn}{_unit}'
        _title  = f'{_dn}{_unit} (ref range)'
    elif stat == 'value/t₀':
        _ylabel = '$t \\, / \\, t_0$'
        _t0_val = row_t0_um if row_t0_um is not None else 0
        _t0_info = f'$t_0$={_t0_val:.2f} µm, low-P'
        if gasket_t0_um is not None:
            _t0_info += f'  (xlsx: {gasket_t0_um:.1f} µm)'
        _title  = f'$t \\, / \\, t_0$   ({_t0_info})'
    elif stat == 'value/t_end':
        _ylabel = '$t \\, / \\, t_{end}$'
        _tend_val = row_tend_um if row_tend_um is not None else 0
        _title  = f'$t \\, / \\, t_{{end}}$   ($t_{{end}}$={_tend_val:.2f} µm)'
    elif stat == 'slope':
        _sunit = ' (µm/cm⁻¹)' if name in ('t', 'nt') else (' (1/cm⁻¹)' if name == 'n_mean' else '')
        _ylabel = f'slope({_dn}){_sunit}'
        _title  = f'Linear trend with wavenumber of {_dn}{_sunit}'
    else:
        _ylabel = f'R²({_dn})'
        _title  = f'R²({_dn})'
    ax.set_ylabel(_ylabel)
    if stat == 'value_ref':
        ax.xaxis.set_major_locator(AutoLocator())
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    else:
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which='minor', length=2, direction='in')
    ax.tick_params(which='major', length=4, direction='in')
    if attach_title:
        ax.set_title(_title, fontsize=9)
    if attach_legend:
        ax.legend(fontsize=5, bbox_to_anchor=(1.02, 0.5), loc='center left',
                  borderaxespad=0, frameon=False)
    ax.set_xlabel('Pressure (GPa)')
    if attach_row_label:
        ax.annotate(('designated' if width_cm == 'fine' else f'{width_cm:.0f} cm⁻¹'),
                    xy=(0, 0.5), xycoords='axes fraction',
                    xytext=(-45, 0), textcoords='offset points',
                    fontsize=8, va='center', ha='right')


def plot_multiscale_pressure_summary(series_data, out_path, series_name="",
                                     gasket_t0_um=None, brief=False,
                                     pressure_medium=None, width_indices=None,
                                     year_month=None, plot_stars=True,
                                     ctxs=None):
    """Plot trend coefficients vs pressure for a data series.

    Parameters
    ----------
    series_data : list of dict
        Each entry: {'pressure': float, 'label': str, 'trends': _extract_msv_trends output}
    out_path : str or Path
    series_name : str
    width_indices : int, list of int, or None
        Which window-width rows to plot, by index into the sorted width list.
        None means all widths.
    ctxs : dict of {width_cm: ctx} or None
        Pre-built per-width row contexts. The top-level call builds these
        once and threads them through the per-row recursion and per-column
        standalones so `_build_multiscale_row_context` runs once per width,
        not once per width per render pass.
    """
    if not series_data:
        return

    # Collect all (model, width) combos and param names.  'fine' is a string
    # sentinel for the single-window fine-scale fit; sort it to row 0 ahead of
    # the numeric widths.
    _width_sort_key = lambda w: (0, 0) if w == 'fine' else (1, w)
    all_widths = sorted({w for sd in series_data for tr in sd['trends'].values()
                         for w in tr.keys()}, key=_width_sort_key)
    if not all_widths:
        return
    if width_indices is not None:
        if isinstance(width_indices, int):
            width_indices = [width_indices]
        all_widths = [all_widths[i] for i in width_indices if i < len(all_widths)]
        if not all_widths:
            return
    elif not PLOT_MULTISCALE:
        # Top-level call with the multiscale switch off: collapse the grid
        # to the 'fine' row alone. The numeric-width rows would otherwise
        # blow up the single-savefig cost of the multi-row grid PNG. The
        # _brief variant is a grid-only summary, so skip it entirely under
        # this switch.
        if brief:
            return
        all_widths = [w for w in all_widths if w == 'fine']
        if not all_widths:
            return
    if brief:
        plot_names = ['n_mean', 't', 'nt']
    else:
        plot_names = ['n_mean', 't', 'nt']
        if FIT_PHI0:
            plot_names.append('phi0')
    model_colors = {'constant_n': 'darkred', 'cauchy': 'darkorange',
                    'linear_n': 'seagreen', 'sellmeier': 'magenta'}

    # Layout: rows = window widths, cols = [value, slope, R²] for each param
    stat_cols = []
    for name in plot_names:
        stat_cols.append(('value', name))
        if name == 'n_mean':
            # Duplicate n_mean column with unrestricted x-axis (full reference range)
            stat_cols.append(('value_ref', name))
        if not brief:
            if name == 't':
                stat_cols.append(('value/t\u2080', name))
                stat_cols.append(('value/t_end', name))
            stat_cols.append(('slope', name))
            stat_cols.append(('R\u00b2', name))
    n_rows = len(all_widths)
    n_cols = len(stat_cols)
    _fig_h = 2.5 * n_rows + (1.5 if n_rows == 1 else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, _fig_h),
                              squeeze=False, layout='constrained')

    if ctxs is None:
        _decomp_set = _compute_decomp_set(series_data)
        ctxs = {w: _build_multiscale_row_context(
                    series_data, w,
                    pressure_medium=pressure_medium, year_month=year_month,
                    gasket_t0_um=gasket_t0_um, brief=brief,
                    plot_stars=plot_stars, decomp_set=_decomp_set)
                for w in all_widths}
    else:
        # Honor an overridden plot_stars without rebuilding the (expensive)
        # ctx — row-split recursion passes a cached ctxs with the top-level
        # plot_stars baked in, but the recursive call requests plot_stars=False.
        ctxs = {w: ({**c, 'plot_stars': plot_stars}
                    if c.get('plot_stars') != plot_stars else c)
                for w, c in ctxs.items()}

    for row_idx, width_cm in enumerate(all_widths):
        ctx = ctxs[width_cm]
        for col_idx, (stat, name) in enumerate(stat_cols):
            _draw_multiscale_panel(
                axes[row_idx, col_idx], series_data=series_data, ctx=ctx,
                stat=stat, name=name,
                attach_title=(row_idx == 0),
                attach_legend=(row_idx == 0 and n_rows > 1),
                attach_row_label=(col_idx == 0),
                label_artists=(row_idx == 0))

    fig.suptitle(f'Multiscale trend vs pressure  {series_name}', fontsize=11)
    # Data x-extent: max measured pressure (incl. excluded entries — they're
    # still in series_data with valid `pressure`).
    _data_xhi = max((sd['pressure'] for sd in series_data), default=1.0)
    for ax in axes.flat:
        ax.tick_params(axis='x', labelbottom=True)
    for row_idx in range(n_rows):
        for col_idx, (stat, name) in enumerate(stat_cols):
            _apply_pressure_xaxis_policy(
                fig, axes[row_idx, col_idx],
                stat=stat, name=name, pressure_medium=pressure_medium,
                data_xhi=_data_xhi)
    # Reference n_mean y-axis range for LiF/KCl pressure media — used as a
    # minimum view; expanded to include any data (e.g. EoS stars) outside it.
    if pressure_medium in ('LiF', 'KCl'):
        for row_idx in range(n_rows):
            for col_idx, (stat, name) in enumerate(stat_cols):
                if stat in ('value', 'value_ref') and name == 'n_mean':
                    _apply_nmean_yaxis_floor(axes[row_idx, col_idx], pressure_medium)
                elif stat == 'value' and name == 't':
                    _apply_t_yaxis_range(axes[row_idx, col_idx], pressure_medium)
    # x-axis was already snapped by _apply_pressure_xaxis_policy.
    # y-axis tick-snap disabled — keep the autoscaled (and LiF/KCl-floored) range.
    # _snap_axis_lims_to_ticks(fig, axes.flat, which=('y',))
    if n_rows == 1:
        _apply_below_figure_legend(fig, axes)
    # Output paths: top-level calls (width_indices is None) get redirected
    # into the tiered layout; recursive row-split calls already arrive with
    # the final row PNG path and write directly.
    _is_top = (width_indices is None)
    if _is_top and n_rows > 1:
        _paths = _summary_output_paths(out_path)
        _paths['root_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['grid']
    elif _is_top and n_rows == 1:
        _paths = _summary_output_paths(out_path, width_cm=all_widths[0])
        _paths['row_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['row_path']
    else:
        _grid_target = Path(out_path)
        _grid_target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_winlong(_grid_target), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> multiscale pressure summary: {_grid_target.name}")
    if brief:
        # Brief is a top-level-grid-only variant — no row / per-col recursion.
        # The brief grid PNG sits next to the extended one in the shared dir.
        return
    if n_rows == 1 and n_cols > 1:
        # Per-panel splits: each panel is rendered as its own standalone
        # figure (no pixel cropping), reusing the same per-panel drawing
        # pipeline as the grid version.
        _col_dir = _grid_target.parent / f'{_grid_target.stem}_cols'
        _col_dir.mkdir(parents=True, exist_ok=True)
        _w = all_widths[0]
        for _ci, (_st, _nm) in enumerate(stat_cols):
            _col_path = _col_dir / (
                f"col_{_ci:02d}_{_col_dir_tag(_st, _nm)}{_grid_target.suffix}")
            plot_multiscale_panel_standalone(
                series_data, _col_path, width_cm=_w, stat=_st, name=_nm,
                series_name=series_name, gasket_t0_um=gasket_t0_um,
                brief=brief, pressure_medium=pressure_medium,
                year_month=year_month, plot_stars=False,
                ctx=ctxs[_w])
        print(f"  -> per-column splits: {len(stat_cols)} files in "
              f"{_col_dir.name}/")
    if _is_top and n_rows > 1:
        for _ri, _w in enumerate(all_widths):
            if not PLOT_MULTISCALE and _w != 'fine':
                # Compromise: numeric multiscale widths remain in the grid
                # PNG (cheap — they're already drawn), but their per-row and
                # per-column-split PNGs are gated by --plot-multiscale.
                continue
            _row_paths = _summary_output_paths(out_path, width_cm=_w)
            _row_paths['row_dir'].mkdir(parents=True, exist_ok=True)
            plot_multiscale_pressure_summary(
                series_data, _row_paths['row_path'],
                series_name=series_name, gasket_t0_um=gasket_t0_um,
                brief=brief, pressure_medium=pressure_medium,
                width_indices=[_ri], year_month=year_month,
                plot_stars=False, ctxs={_w: ctxs[_w]})


def _apply_publish_panel_style(fig, ax, *, marker_scale=1.5, font_scale=1.5,
                               box_aspect=0.8):
    """Mutate a standalone panel figure in place for its ``_publish`` save.

    Removes the title and legend, enlarges every marker and text element by
    the given factors, and sets the axes box aspect (height/width of the
    drawn box, not equal data scales). The default 0.8 = 5:4 matches the
    row-plot panels (`figsize=(5*n_cols, 4)`), which read less crammed on the
    pressure axis than a square box. Called by the multiscale and cross-dataset
    per-column standalone savers right before the publish ``savefig``; the
    figure is closed immediately after, so the mutations need no restore.
    """
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.set_visible(False)
    ax.set_title('')
    _leg = ax.get_legend()
    if _leg is not None:
        _leg.set_visible(False)
    for _ln in ax.lines:
        _ms = _ln.get_markersize()
        if _ms:
            _ln.set_markersize(_ms * marker_scale)
    _texts = [ax.xaxis.label, ax.yaxis.label]
    _texts += ax.get_xticklabels() + ax.get_yticklabels()
    for _txt in _texts:
        _txt.set_fontsize(_txt.get_fontsize() * font_scale)
    # Box aspect = height/width of the drawn axes box (independent of the very
    # different data ranges on the two axes). 0.8 = 5:4, matching the row plots.
    ax.set_box_aspect(box_aspect)


def plot_multiscale_panel_standalone(series_data, out_path, *,
                                      width_cm, stat, name,
                                      series_name="", gasket_t0_um=None,
                                      brief=False, pressure_medium=None,
                                      year_month=None, plot_stars=True,
                                      ctx=None):
    """Render one (width_cm, stat, name) panel as its own standalone figure.

    Used by plot_multiscale_pressure_summary's per-column split path to
    produce per-panel PNGs by re-rendering — no pixel cropping. Calls the
    same _draw_multiscale_panel helper as the grid version.

    ctx : pre-built row context for this width_cm, or None to build one here.
    """
    if not series_data:
        return
    # Wider canvas leaves room for the right-side legend.
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')
    if ctx is None:
        decomp_set = _compute_decomp_set(series_data)
        ctx = _build_multiscale_row_context(
            series_data, width_cm,
            pressure_medium=pressure_medium, year_month=year_month,
            gasket_t0_um=gasket_t0_um, brief=brief, plot_stars=plot_stars,
            decomp_set=decomp_set)
    elif ctx.get('plot_stars') != plot_stars:
        # Per-col recursion passes a cached ctx built with plot_stars=True;
        # honor the standalone's requested plot_stars without rebuilding.
        ctx = {**ctx, 'plot_stars': plot_stars}
    _draw_multiscale_panel(
        ax, series_data=series_data, ctx=ctx,
        stat=stat, name=name,
        attach_title=False, attach_legend=False, attach_row_label=False,
        label_artists=True)

    _data_xhi = max((sd['pressure'] for sd in series_data), default=1.0)
    ax.tick_params(axis='x', labelbottom=True)
    _apply_pressure_xaxis_policy(
        fig, ax, stat=stat, name=name, pressure_medium=pressure_medium,
        data_xhi=_data_xhi)
    if pressure_medium in ('LiF', 'KCl') and stat in ('value', 'value_ref') \
            and name == 'n_mean':
        _apply_nmean_yaxis_floor(ax, pressure_medium)
    elif pressure_medium in ('LiF', 'KCl') and stat == 'value' and name == 't':
        _apply_t_yaxis_range(ax, pressure_medium)
    # y-axis tick-snap disabled — keep the autoscaled (and LiF/KCl-floored) range.
    # _snap_axis_lims_to_ticks(fig, [ax], which=('y',))

    # Right-side legend (replaces the standalone's old below-figure layout).
    _h, _l = ax.get_legend_handles_labels()
    _seen, _uh, _ul = set(), [], []
    for _hi, _li in zip(_h, _l):
        if _li in _seen or _li.startswith('_'):
            continue
        _seen.add(_li)
        _uh.append(_hi); _ul.append(_li)
    if _uh:
        ax.legend(_uh, _ul, loc='center left', bbox_to_anchor=(1.02, 0.5),
                  borderaxespad=0, frameon=False, fontsize=7)

    _row_tag = _row_dir_tag(width_cm)
    _col_tag = _col_dir_tag(stat, name)
    fig.suptitle(f'{series_name}  [{_row_tag} · {_col_tag}]', fontsize=10)
    fig.savefig(_winlong(out_path), dpi=150, bbox_inches='tight')
    _pub_path = Path(out_path).with_name(
        f'{Path(out_path).stem}_publish{Path(out_path).suffix}')
    for _art in list(ax.lines) + list(ax.collections):
        if _art.get_gid() == '_excluded_diamond_marker':
            _art.set_visible(False)
    # Re-tighten x-axis to non-excluded data extent — excluded entries' only
    # visible artifact (the diamond-curve marker) is now hidden, so the
    # publish view shouldn't reserve space for them.
    _pub_xhi = max(
        (sd['pressure'] for sd in series_data if not sd.get('excluded', False)),
        default=1.0)
    _apply_pressure_xaxis_policy(
        fig, ax, stat=stat, name=name, pressure_medium=pressure_medium,
        data_xhi=_pub_xhi)
    # Publish: hard-clamp the constrained y-windows (regular save expands).
    if pressure_medium in ('LiF', 'KCl') and stat in ('value', 'value_ref') \
            and name == 'n_mean':
        _apply_nmean_yaxis_floor(ax, pressure_medium, clamp=True)
    elif pressure_medium in ('LiF', 'KCl') and stat == 'value' and name == 't':
        _apply_t_yaxis_range(ax, pressure_medium, clamp=True)
    # Publish value panels get a full descriptive y-axis label.
    if stat in ('value', 'value_ref') and name == 'n_mean':
        ax.set_ylabel('Refractive Index $n$')
    elif stat == 'value' and name == 't':
        ax.set_ylabel('Thickness $t$ (µm)')
    _apply_publish_panel_style(fig, ax)
    fig.savefig(_winlong(_pub_path), dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_cross_dataset_pressure_summary(datasets, out_path, trace_name,
                                         pressure_medium='', brief=False,
                                         width_indices=None, plot_stars=True,
                                         xds_ctx=None):
    """Plot a single dispersion model across multiple datasets, with EoS stars.

    Parameters
    ----------
    datasets : dict
        {folder_name: {'series': list_of_series_data_dicts, 'gasket_t0': float_or_None}}
    out_path : str or Path
    trace_name : str
        Dispersion model name (e.g. 'cauchy', 'constant_n', 'linear_n')
    pressure_medium : str
        Pressure medium label for the title
    brief : bool
        If True, only value columns (n_mean, t, nt). If False, full layout with
        slope, R², t/t₀, t/t_end columns.
    width_indices : int, list of int, or None
        Which window-width rows to plot, by index into the sorted width list.
        None means all widths.
    xds_ctx : dict or None
        Pre-built grid context from `_build_cross_dataset_grid_context`. The
        top-level call builds this once and threads it through the per-row
        recursion and per-column standalones so the per-(dataset, width)
        state (decomp_set, t₀/t_end, EoS base, excluded markers) and the
        global diamond curve run once, not once per render pass.
    """
    if not datasets:
        return

    # Collect all widths across all datasets.  'fine' (string) sorts to row 0
    # ahead of numeric widths.
    _width_sort_key = lambda w: (0, 0) if w == 'fine' else (1, w)
    all_widths = sorted({w for ds in datasets.values()
                          for sd in ds['series']
                          for tr in sd['trends'].values()
                          for w in tr.keys()},
                        key=_width_sort_key)
    if not all_widths:
        return
    if width_indices is not None:
        if isinstance(width_indices, int):
            width_indices = [width_indices]
        all_widths = [all_widths[i] for i in width_indices if i < len(all_widths)]
        if not all_widths:
            return
    elif not PLOT_MULTISCALE:
        # Top-level call with the multiscale switch off: collapse the grid
        # to the 'fine' row alone. The numeric-width rows would otherwise
        # blow up the single-savefig cost of the multi-row grid PNG. The
        # _brief variant is a grid-only summary, so skip it entirely under
        # this switch.
        if brief:
            return
        all_widths = [w for w in all_widths if w == 'fine']
        if not all_widths:
            return

    plot_names = ['n_mean', 't', 'nt']
    stat_cols = []
    for name in plot_names:
        stat_cols.append(('value', name))
        if name == 'n_mean':
            # Duplicate n_mean column with unrestricted x-axis
            stat_cols.append(('value_ref', name))
        if not brief:
            if name == 't':
                stat_cols.append(('value/t\u2080', name))
                stat_cols.append(('value/t_end', name))
            stat_cols.append(('slope', name))
            stat_cols.append(('R\u00b2', name))
    n_rows = len(all_widths)
    n_cols = len(stat_cols)
    _fig_h = 2.5 * n_rows + (1.5 if n_rows == 1 else 0)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, _fig_h),
                              squeeze=False, layout='constrained')

    # Assign a distinct color per dataset
    _ds_colors = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 1)))

    if xds_ctx is None:
        xds_ctx = _build_cross_dataset_grid_context(
            datasets, all_widths, trace_name, pressure_medium)
    _n_amb_for_t0 = xds_ctx['n_amb_for_t0']

    # Manual color overrides for specific datasets (by folder prefix match)
    _ds_color_overrides = _CROSS_DATASET_COLOR_OVERRIDES
    # Fewer-points-on-top zorder ordering for the per-dataset data markers.
    _ds_zorder = _cross_dataset_zorder_map(datasets)
    for ds_idx, (folder_name, ds) in enumerate(sorted(datasets.items())):
        series_data = ds['series']
        gasket_t0_um = ds.get('gasket_t0')
        color = _ds_colors[ds_idx % len(_ds_colors)]
        for _key, _col in _ds_color_overrides.items():
            if _key in folder_name:
                color = _col
                break
        # Short display name: strip common suffixes
        import re as _re
        _short = _re.sub(r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*', '',
                         folder_name)
        _short = _re.sub(r'^Vis_', '', _short)

        _ds_state = xds_ctx['datasets'][folder_name]
        _decomp_set = _ds_state['decomp_set']

        for row_idx, width_cm in enumerate(all_widths):
            _row_state = _ds_state['rows'][width_cm]
            _row_t0_um = _row_state['row_t0_um']
            _row_tend_um = _row_state['row_tend_um']

            # On the t/t\u2080 panel, the per-dataset y is nt/n_amb instead of fitted t
            # so every curve passes through 1 at the lowest-P anchor.
            _use_nt_for_t0_xds = (_n_amb_for_t0 is not None and _n_amb_for_t0 != 0)
            # Dispersion model trace
            for col_idx, (stat, name) in enumerate(stat_cols):
                ax = axes[row_idx, col_idx]
                _swap_this_panel = (_use_nt_for_t0_xds
                                    and stat == 'value/t\u2080' and name == 't')
                if _swap_this_panel and _row_t0_um is None:
                    continue
                vals, errs_lo, errs_hi = [], [], []
                p_vals, orders, is_decomp = [], [], []
                for si, sd in enumerate(series_data):
                    tr = sd['trends'].get(trace_name, {}).get(width_cm, {}).get(name)
                    if tr is None:
                        continue
                    slope, intercept, r2, npts, mean_val, std_val, slope_err = tr
                    if _swap_this_panel:
                        tr_nt = sd['trends'].get(trace_name, {}).get(width_cm, {}).get('nt')
                        if tr_nt is None:
                            continue
                        mean_val = tr_nt[4] / _n_amb_for_t0
                        std_val  = tr_nt[5] / _n_amb_for_t0
                    _err_lo = std_val
                    _err_hi = std_val
                    if width_cm == 'fine':
                        _fb = _fine_err_fallback(
                            sd, trace_name,
                            'nt' if _swap_this_panel else name)
                        if _fb is not None:
                            _mu_fb, _sigma_fb = _fb
                            if _swap_this_panel:
                                _mu_fb /= _n_amb_for_t0
                                _sigma_fb /= _n_amb_for_t0
                            _err_lo = max(0.0, mean_val - (_mu_fb - _sigma_fb))
                            _err_hi = max(0.0, (_mu_fb + _sigma_fb) - mean_val)
                    if stat in ('value', 'value_ref', 'value/t₀', 'value/t_end'):
                        vals.append(mean_val)
                        errs_lo.append(_err_lo)
                        errs_hi.append(_err_hi)
                    elif stat == 'slope':
                        vals.append(slope)
                        errs_lo.append(slope_err)
                        errs_hi.append(slope_err)
                    else:  # R²
                        vals.append(r2)
                        errs_lo.append(0.0)
                        errs_hi.append(0.0)
                    p_vals.append(sd['pressure'])
                    orders.append(sd.get('order', 0))
                    is_decomp.append(si in _decomp_set)
                if not vals:
                    continue
                idx = np.argsort(orders)
                _p = np.array(p_vals)[idx]
                _v = np.array(vals)[idx]
                _e_lo = np.array(errs_lo)[idx]
                _e_hi = np.array(errs_hi)[idx]
                _d = np.array(is_decomp)[idx]
                _c = ~_d
                # Normalize for t/t₀ and t/t_end
                if stat == 'value/t₀' and name == 't' and _row_t0_um and _row_t0_um != 0:
                    _v = _v / _row_t0_um
                    _e_lo = _e_lo / _row_t0_um
                    _e_hi = _e_hi / _row_t0_um
                elif stat == 'value/t_end' and name == 't' and _row_tend_um and _row_tend_um != 0:
                    _v = _v / _row_tend_um
                    _e_lo = _e_lo / _row_tend_um
                    _e_hi = _e_hi / _row_tend_um
                _lbl = _short if row_idx == 0 else '_'
                _zo = _ds_zorder.get(folder_name, 5.0)
                if np.any(_c):
                    ax.plot(_p[_c], _v[_c], 'o', color=color,
                            markersize=5, label=_lbl, zorder=_zo)
                if np.any(_d):
                    ax.plot(_p[_d], _v[_d], 'o', color=color,
                            markersize=5, markerfacecolor='none',
                            markeredgewidth=1.0, zorder=_zo + 0.5,
                            label=_lbl if not np.any(_c) else '_')
                if np.any((_e_lo > 0) | (_e_hi > 0)):
                    ax.errorbar(_p, _v, yerr=[_e_lo, _e_hi], fmt='none',
                                ecolor=color, alpha=0.4, capsize=2)

            # Narrow-fit diamond overlay on the designated row.
            # Pulls scalar n_mean / t / nt from each entry's
            # fwn_refs[trace_name]['narrow']. Skipped for pre-Nov-2025
            # datasets where the fine window overlaps the narrow window.
            _ds_ym = ds.get('year_month')
            _is_new_lamp = _ds_ym is not None and _ds_ym >= FINE_CUTOVER_YEAR_MONTH
            if width_cm == 'fine' and _is_new_lamp:
                for col_idx, (stat, name) in enumerate(stat_cols):
                    if stat in ('slope', 'R²'):
                        continue
                    if stat == 'value_ref' and name != 'n_mean':
                        continue
                    if stat in ('value/t₀', 'value/t_end') and name != 't':
                        continue
                    _swap_hex = (_use_nt_for_t0_xds
                                 and stat == 'value/t₀' and name == 't')
                    n_vals, p_vals_h, ord_h, dec_h = [], [], [], []
                    for si, sd in enumerate(series_data):
                        ref = sd.get('fwn_refs', {}).get(trace_name, {}).get('narrow', {})
                        if _swap_hex:
                            val_nt = ref.get('nt')
                            if val_nt is None or not np.isfinite(val_nt):
                                continue
                            val = float(val_nt) / _n_amb_for_t0
                        else:
                            val = ref.get(name)
                            if val is None or not np.isfinite(val):
                                continue
                        n_vals.append(float(val))
                        p_vals_h.append(sd['pressure'])
                        ord_h.append(sd.get('order', 0))
                        dec_h.append(si in _decomp_set)
                    if not n_vals:
                        continue
                    _hi = np.argsort(ord_h)
                    _ph = np.array(p_vals_h)[_hi]
                    _vh = np.array(n_vals)[_hi]
                    _dh = np.array(dec_h)[_hi]
                    if stat == 'value/t₀' and name == 't' and _row_t0_um and _row_t0_um != 0:
                        _vh = _vh / _row_t0_um
                    elif stat == 'value/t_end' and name == 't' and _row_tend_um and _row_tend_um != 0:
                        _vh = _vh / _row_tend_um
                    ax = axes[row_idx, col_idx]
                    _ch = ~_dh
                    _lbl = f'{_short} narrow' if row_idx == 0 else '_'
                    if np.any(_ch):
                        ax.plot(_ph[_ch], _vh[_ch], 'D', color=color,
                                markersize=5, zorder=4, label=_lbl)
                    if np.any(_dh):
                        ax.plot(_ph[_dh], _vh[_dh], 'D', color=color,
                                markersize=5, markerfacecolor='none',
                                markeredgewidth=1.0, zorder=4,
                                label=_lbl if not np.any(_ch) else '_')

            # EoS star traces (behind circles) for this dataset
            _ep, _eord, _ent, _ed = [], [], [], []
            for si, sd in enumerate(series_data):
                tr_nt = sd['trends'].get('constant_n', {}).get(width_cm, {}).get('nt')
                if tr_nt is None:
                    continue
                _ep.append(sd['pressure'])
                _eord.append(sd.get('order', 0))
                _ent.append(tr_nt[4])  # mean_val in µm
                _ed.append(si in _decomp_set)
            if _ep:
                _eidx = np.argsort(_eord)
                _eos_p = np.array(_ep)[_eidx]
                _eos_nt_um = np.array(_ent)[_eidx]
                _eos_d = np.array(_ed)[_eidx]
                _eos_c = ~_eos_d
                # t₀ for EoS: lowest-pressure point (same as model traces)
                if _row_t0_um is not None:
                    _t0_eos = _row_t0_um
                else:
                    _pi = np.argsort(np.array(_ep))
                    tr_t0 = series_data[_pi[0]]['trends'].get(
                        'constant_n', {}).get(width_cm, {}).get('t')
                    _t0_eos = tr_t0[4] if tr_t0 is not None else 1.0

                # Only plot the EoS material matching the pressure medium
                _eos_by_pm = {
                    'KCl': ('KCl', _KCL_K0, _KCL_K0P),
                    'LiF': ('LiF', _LIF_K0, _LIF_K0P),
                }
                _eos_match = _eos_by_pm.get(pressure_medium)
                if _eos_match is not None:
                    _elbl, K0, K0p = _eos_match
                    _vr = np.array([_bm3_v_ratio(p, K0, K0p) for p in _eos_p])
                    _t_um = _t0_eos * _vr**(1.0/3.0)
                    _n_eos = _eos_nt_um / _t_um
                    _t_end_eos = _t_um[-1] if len(_t_um) else 1.0

                    for col_idx, (stat, name) in enumerate(stat_cols):
                        ax = axes[row_idx, col_idx]
                        _y = None
                        if stat in ('value', 'value_ref') and name == 'n_mean':
                            _y = _n_eos
                        elif stat == 'value' and name == 't':
                            _y = _t_um
                        elif stat == 'slope' and name == 't':
                            _y = np.zeros_like(_eos_p)
                        elif stat == 'value/t\u2080' and name == 't' and _t0_eos != 0:
                            _y = _t_um / _t0_eos
                        elif stat == 'value/t_end' and name == 't' and _t_end_eos != 0:
                            _y = _t_um / _t_end_eos
                        if _y is None:
                            continue
                        _slbl = f'EoS ({_elbl})' if row_idx == 0 and ds_idx == 0 else '_'
                        if plot_stars and np.any(_eos_c):
                            ax.plot(_eos_p[_eos_c], _y[_eos_c], '*', color=color,
                                    markersize=8, alpha=0.35, markeredgewidth=0.8,
                                    zorder=3, label=_slbl)
                        if plot_stars and np.any(_eos_d):
                            ax.plot(_eos_p[_eos_d], _y[_eos_d], '*', color=color,
                                    markersize=8, markerfacecolor='none',
                                    markeredgewidth=0.8, alpha=0.35, zorder=4,
                                    label=_slbl if not np.any(_eos_c) else '_')

    # Ambient n + LiF/KCl reference curves on the n_mean panels.
    _n_amb = _ambient_n_stats(pressure_medium) if pressure_medium else None
    if _n_amb is not None:
        for row_idx, width_cm in enumerate(all_widths):
            for col_idx, (stat, name) in enumerate(stat_cols):
                if stat in ('value', 'value_ref') and name == 'n_mean':
                    _draw_pressure_medium_refs(
                        axes[row_idx, col_idx],
                        pressure_medium=pressure_medium, n_amb=_n_amb,
                        label_artists=(row_idx == 0))

    # Diamond n vs pressure — overlay on the n_mean value columns (value + value_ref)
    _nmean_cols = [ci for ci, (st, nm) in enumerate(stat_cols)
                   if st in ('value', 'value_ref') and nm == 'n_mean']
    if _nmean_cols and xds_ctx['diamond_curve'] is not None:
        _curve = xds_ctx['diamond_curve']
        _p_nd     = _curve['p_grid']
        _nd_mean  = _curve['n_mean']
        _nd_min   = _curve['n_min']
        _nd_max   = _curve['n_max']
        for row_idx in range(len(all_widths)):
            for _nmean_col in _nmean_cols:
                ax = axes[row_idx, _nmean_col]
                ax.fill_between(_p_nd, _nd_min, _nd_max, color='lightsteelblue', alpha=0.25, zorder=0)
                ax.plot(_p_nd, _nd_mean, '-', color='royalblue', linewidth=0.8,
                        alpha=0.6, zorder=1,
                        label=f'$n_{{diamond}}$ ({DIAMOND_MODEL})' if row_idx == 0 else '_')

        # Diamond markers along the diamond n curve for entries with no fine
        # fringe fit (full-row uses 'excluded'; fine-row also folds in
        # 'fine_excluded'). Color per-dataset, matched to the main traces.
        for ds_idx, (folder_name, ds) in enumerate(sorted(datasets.items())):
            color = _ds_colors[ds_idx % len(_ds_colors)]
            for _key, _col in _ds_color_overrides.items():
                if _key in folder_name:
                    color = _col
                    break
            _ds_rows = xds_ctx['datasets'][folder_name]['rows']
            for row_idx, _w in enumerate(all_widths):
                _excl = _ds_rows[_w]['excluded_markers']
                if _excl is None:
                    continue
                _excl_p    = _excl['excl_p']
                _excl_n    = _excl['excl_n']
                _excl_is_d = _excl['excl_is_d']
                _ec = ~_excl_is_d
                for _nmean_col in _nmean_cols:
                    ax = axes[row_idx, _nmean_col]
                    if np.any(_ec):
                        ax.plot(_excl_p[_ec], _excl_n[_ec], 'D', color=color,
                                markersize=5, markeredgewidth=1.2,
                                zorder=3, label='_')
                    if np.any(_excl_is_d):
                        ax.plot(_excl_p[_excl_is_d], _excl_n[_excl_is_d], 'D',
                                color=color, markersize=5,
                                markerfacecolor='none', markeredgewidth=1.2,
                                zorder=3, label='_')

    # Axis labels
    _dn = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
            'phi0': '$\\phi_0$', 'n_diamond': '$n_{diamond}$'}
    for row_idx, width_cm in enumerate(all_widths):
        for col_idx, (stat, name) in enumerate(stat_cols):
            ax = axes[row_idx, col_idx]
            _dname = _dn.get(name, name)
            if stat == 'value':
                _unit = ' (\u00b5m)' if name in ('t', 'nt') else ''
                _ylabel = f'{_dname}{_unit}'
                _title = _ylabel
            elif stat == 'value_ref':
                _unit = ' (\u00b5m)' if name in ('t', 'nt') else ''
                _ylabel = f'{_dname}{_unit}'
                _title = f'{_dname}{_unit} (ref range)'
            elif stat == 'value/t\u2080':
                _ylabel = '$t \\, / \\, t_0$'
                _title = _ylabel
            elif stat == 'value/t_end':
                _ylabel = '$t \\, / \\, t_{end}$'
                _title = _ylabel
            elif stat == 'slope':
                _sunit = ' (\u00b5m/cm\u207b\u00b9)' if name in ('t', 'nt') else (' (1/cm\u207b\u00b9)' if name == 'n_mean' else '')
                _ylabel = f'slope({_dname}){_sunit}'
                _title = _ylabel
            else:
                _ylabel = f'R\u00b2({_dname})'
                _title = _ylabel
            ax.set_ylabel(_ylabel)
            if stat == 'value_ref':
                # Auto-scale ticks since ref ranges span 0-7 (KCl) to 0-250 (LiF)
                ax.xaxis.set_major_locator(AutoLocator())
                ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            else:
                ax.xaxis.set_major_locator(MultipleLocator(5))
                ax.xaxis.set_minor_locator(MultipleLocator(2.5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(5))
            ax.tick_params(which='minor', length=2, direction='in')
            ax.tick_params(which='major', length=4, direction='in')
            if row_idx == 0:
                ax.set_title(_title, fontsize=9)
                # Multi-row grids carry a per-axis right-side legend on the
                # top row; single-row splits use a figure-level legend below
                # (added after the axis-finalization loop).
                if n_rows > 1:
                    ax.legend(fontsize=5, bbox_to_anchor=(1.02, 0.5),
                              loc='center left', borderaxespad=0, frameon=False)
            ax.set_xlabel('Pressure (GPa)')
            if col_idx == 0:
                ax.annotate(('designated' if width_cm == 'fine' else f'{width_cm:.0f} cm\u207b\u00b9'),
                            xy=(0, 0.5), xycoords='axes fraction',
                            xytext=(-45, 0), textcoords='offset points',
                            fontsize=8, va='center', ha='right')

    _kind = trace_name
    fig.suptitle(f'Cross-dataset: {_kind}   PM: {pressure_medium or "unknown"}', fontsize=11)
    # Data x-extent: max pressure across all datasets' series.
    _data_xhi = max(
        (sd['pressure'] for ds in datasets.values() for sd in ds['series']),
        default=1.0)
    for ax in axes.flat:
        ax.tick_params(axis='x', labelbottom=True)
    for row_idx in range(n_rows):
        for col_idx, (stat, name) in enumerate(stat_cols):
            _apply_pressure_xaxis_policy(
                fig, axes[row_idx, col_idx],
                stat=stat, name=name, pressure_medium=pressure_medium,
                data_xhi=_data_xhi)
    # Reference n_mean y-axis range for LiF/KCl pressure media — used as a
    # minimum view; expanded to include any data (e.g. EoS stars) outside it.
    if pressure_medium in ('LiF', 'KCl'):
        for row_idx in range(n_rows):
            for col_idx, (stat, name) in enumerate(stat_cols):
                if stat in ('value', 'value_ref') and name == 'n_mean':
                    _apply_nmean_yaxis_floor(axes[row_idx, col_idx], pressure_medium)
                elif stat == 'value' and name == 't':
                    _apply_t_yaxis_range(axes[row_idx, col_idx], pressure_medium)
    # x-axis was already snapped by _apply_pressure_xaxis_policy.
    # y-axis tick-snap disabled — keep the autoscaled (and LiF/KCl-floored) range.
    # _snap_axis_lims_to_ticks(fig, axes.flat, which=('y',))
    if n_rows == 1:
        _apply_below_figure_legend(fig, axes)
    # Output paths: top-level calls (width_indices is None) redirect into
    # the tiered subdir; recursive row-split calls already arrive with the
    # final row PNG path and write directly.
    _is_top = (width_indices is None)
    if _is_top and n_rows > 1:
        _paths = _summary_output_paths(out_path)
        _paths['root_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['grid']
    elif _is_top and n_rows == 1:
        _paths = _summary_output_paths(out_path, width_cm=all_widths[0])
        _paths['row_dir'].mkdir(parents=True, exist_ok=True)
        _grid_target = _paths['row_path']
    else:
        _grid_target = Path(out_path)
        _grid_target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(_winlong(_grid_target), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> cross-dataset: {_grid_target.name}")
    if brief:
        # Brief is a top-level-grid-only variant — no row / per-col recursion.
        # The brief grid PNG sits next to the extended one in the shared dir.
        return
    if n_rows == 1 and n_cols > 1:
        # Per-panel splits live alongside the row plot in row_*_cols/.
        _col_dir = _grid_target.parent / f'{_grid_target.stem}_cols'
        _col_dir.mkdir(parents=True, exist_ok=True)
        _w = all_widths[0]
        for _ci, (_st, _nm) in enumerate(stat_cols):
            _col_path = _col_dir / (
                f"col_{_ci:02d}_{_col_dir_tag(_st, _nm)}{_grid_target.suffix}")
            plot_cross_dataset_panel_standalone(
                datasets, _col_path, trace_name,
                width_cm=_w, stat=_st, name=_nm,
                pressure_medium=pressure_medium, brief=brief,
                plot_stars=False, xds_ctx=xds_ctx)
        print(f"  -> per-column splits: {len(stat_cols)} files in "
              f"{_col_dir.name}/")
    if _is_top and n_rows > 1:
        for _ri, _w in enumerate(all_widths):
            if not PLOT_MULTISCALE and _w != 'fine':
                # Compromise: numeric multiscale widths remain in the grid
                # PNG (cheap — they're already drawn), but their per-row and
                # per-column-split PNGs are gated by --plot-multiscale.
                continue
            _row_paths = _summary_output_paths(out_path, width_cm=_w)
            _row_paths['row_dir'].mkdir(parents=True, exist_ok=True)
            _row_xds_ctx = {
                'n_amb_for_t0':  xds_ctx['n_amb_for_t0'],
                'diamond_curve': xds_ctx['diamond_curve'],
                'datasets': {
                    fn: {
                        'decomp_set': ds_state['decomp_set'],
                        'rows':       {_w: ds_state['rows'][_w]},
                    }
                    for fn, ds_state in xds_ctx['datasets'].items()
                },
            }
            plot_cross_dataset_pressure_summary(
                datasets, _row_paths['row_path'], trace_name,
                pressure_medium=pressure_medium, brief=brief,
                width_indices=[_ri], plot_stars=False,
                xds_ctx=_row_xds_ctx)


def plot_cross_dataset_panel_standalone(datasets, out_path, trace_name, *,
                                          width_cm, stat, name,
                                          pressure_medium='', brief=False,
                                          plot_stars=True, xds_ctx=None):
    """Render one (width_cm, stat, name) cross-dataset panel as its own figure.

    Per-column counterpart to ``plot_multiscale_panel_standalone``; called
    from ``plot_cross_dataset_pressure_summary``'s per-column split path.
    Mirrors the grid's per-dataset rendering but for a single panel, with
    a right-side legend and no left-side row label.

    ``xds_ctx`` carries the pre-built grid context; when None, this function
    rebuilds just the entries it needs for ``width_cm``.
    """
    if not datasets:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout='constrained')

    _ds_colors = plt.cm.tab10(np.linspace(0, 1, max(len(datasets), 1)))
    _ds_color_overrides = _CROSS_DATASET_COLOR_OVERRIDES
    import re as _re

    if xds_ctx is None:
        xds_ctx = _build_cross_dataset_grid_context(
            datasets, [width_cm], trace_name, pressure_medium)
    _n_amb_for_t0 = xds_ctx['n_amb_for_t0']
    _use_nt_for_t0_xds = (_n_amb_for_t0 is not None and _n_amb_for_t0 != 0)
    _swap_this_panel = (_use_nt_for_t0_xds and stat == 'value/t₀'
                        and name == 't')
    # Fewer-points-on-top zorder ordering for the per-dataset data markers.
    _ds_zorder = _cross_dataset_zorder_map(datasets)

    for ds_idx, (folder_name, ds) in enumerate(sorted(datasets.items())):
        series_data = ds['series']
        color = _ds_colors[ds_idx % len(_ds_colors)]
        for _key, _col in _ds_color_overrides.items():
            if _key in folder_name:
                color = _col
                break
        _mk = _cross_dataset_marker(folder_name, ds_idx)
        _short = _re.sub(
            r'_(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{4}_(ProcessedCSV|Absorbance).*',
            '', folder_name)
        _short = _re.sub(r'^Vis_', '', _short)

        _ds_state = xds_ctx['datasets'][folder_name]
        _decomp_set = _ds_state['decomp_set']
        _row_state = _ds_state['rows'][width_cm]
        _row_t0_um = _row_state['row_t0_um']
        _row_tend_um = _row_state['row_tend_um']
        if _swap_this_panel and _row_t0_um is None:
            continue

        # Trend points for this panel
        vals, errs_lo, errs_hi = [], [], []
        p_vals, orders, is_decomp = [], [], []
        for si, sd in enumerate(series_data):
            tr = sd['trends'].get(trace_name, {}).get(width_cm, {}).get(name)
            if tr is None:
                continue
            slope, intercept, r2, npts, mean_val, std_val, slope_err = tr
            if _swap_this_panel:
                tr_nt = sd['trends'].get(trace_name, {}).get(width_cm, {}).get('nt')
                if tr_nt is None:
                    continue
                mean_val = tr_nt[4] / _n_amb_for_t0
                std_val  = tr_nt[5] / _n_amb_for_t0
            _err_lo = std_val
            _err_hi = std_val
            if width_cm == 'fine':
                _fb = _fine_err_fallback(
                    sd, trace_name,
                    'nt' if _swap_this_panel else name)
                if _fb is not None:
                    _mu_fb, _sigma_fb = _fb
                    if _swap_this_panel:
                        _mu_fb /= _n_amb_for_t0
                        _sigma_fb /= _n_amb_for_t0
                    _err_lo = max(0.0, mean_val - (_mu_fb - _sigma_fb))
                    _err_hi = max(0.0, (_mu_fb + _sigma_fb) - mean_val)
            if stat in ('value', 'value_ref', 'value/t₀', 'value/t_end'):
                vals.append(mean_val); errs_lo.append(_err_lo); errs_hi.append(_err_hi)
            elif stat == 'slope':
                vals.append(slope); errs_lo.append(slope_err); errs_hi.append(slope_err)
            else:
                vals.append(r2); errs_lo.append(0.0); errs_hi.append(0.0)
            p_vals.append(sd['pressure'])
            orders.append(sd.get('order', 0))
            is_decomp.append(si in _decomp_set)
        if vals:
            idx = np.argsort(orders)
            _p = np.array(p_vals)[idx]
            _v = np.array(vals)[idx]
            _e_lo = np.array(errs_lo)[idx]
            _e_hi = np.array(errs_hi)[idx]
            _d = np.array(is_decomp)[idx]
            _c = ~_d
            if stat == 'value/t₀' and name == 't' and _row_t0_um and _row_t0_um != 0:
                _v = _v / _row_t0_um
                _e_lo = _e_lo / _row_t0_um
                _e_hi = _e_hi / _row_t0_um
            elif stat == 'value/t_end' and name == 't' and _row_tend_um and _row_tend_um != 0:
                _v = _v / _row_tend_um
                _e_lo = _e_lo / _row_tend_um
                _e_hi = _e_hi / _row_tend_um
            # Plain circles for the regular save; the per-dataset marker is
            # applied only in the publish block below (tagged via gid).
            _zo = _ds_zorder.get(folder_name, 5.0)
            if np.any(_c):
                _ln, = ax.plot(_p[_c], _v[_c], 'o', color=color,
                               markersize=5, label=_short, zorder=_zo)
                _ln.set_gid(f'_xds_pub_marker:{_mk}')
            if np.any(_d):
                _ln, = ax.plot(_p[_d], _v[_d], 'o', color=color, markersize=5,
                               markerfacecolor='none', markeredgewidth=1.0,
                               zorder=_zo + 0.5,
                               label=_short if not np.any(_c) else '_')
                _ln.set_gid(f'_xds_pub_marker:{_mk}')
            if np.any((_e_lo > 0) | (_e_hi > 0)):
                ax.errorbar(_p, _v, yerr=[_e_lo, _e_hi], fmt='none', ecolor=color,
                            alpha=0.4, capsize=2)

        # Narrow-fit diamond overlay on the designated row
        _ds_ym = ds.get('year_month')
        _is_new_lamp = _ds_ym is not None and _ds_ym >= FINE_CUTOVER_YEAR_MONTH
        if width_cm == 'fine' and _is_new_lamp \
                and stat not in ('slope', 'R²') \
                and not (stat == 'value_ref' and name != 'n_mean') \
                and not (stat in ('value/t₀', 'value/t_end') and name != 't'):
            _swap_hex = (_use_nt_for_t0_xds and stat == 'value/t₀'
                         and name == 't')
            n_vals, p_vals_h, ord_h, dec_h = [], [], [], []
            for si, sd in enumerate(series_data):
                ref = sd.get('fwn_refs', {}).get(trace_name, {}).get('narrow', {})
                if _swap_hex:
                    val_nt = ref.get('nt')
                    if val_nt is None or not np.isfinite(val_nt):
                        continue
                    val = float(val_nt) / _n_amb_for_t0
                else:
                    val = ref.get(name)
                    if val is None or not np.isfinite(val):
                        continue
                n_vals.append(float(val))
                p_vals_h.append(sd['pressure'])
                ord_h.append(sd.get('order', 0))
                dec_h.append(si in _decomp_set)
            if n_vals:
                _hi = np.argsort(ord_h)
                _ph = np.array(p_vals_h)[_hi]
                _vh = np.array(n_vals)[_hi]
                _dh = np.array(dec_h)[_hi]
                if stat == 'value/t₀' and name == 't' and _row_t0_um and _row_t0_um != 0:
                    _vh = _vh / _row_t0_um
                elif stat == 'value/t_end' and name == 't' and _row_tend_um and _row_tend_um != 0:
                    _vh = _vh / _row_tend_um
                _ch = ~_dh
                _lbl_h = f'{_short} narrow'
                if np.any(_ch):
                    ax.plot(_ph[_ch], _vh[_ch], 'D', color=color,
                            markersize=5, zorder=4, label=_lbl_h)
                if np.any(_dh):
                    ax.plot(_ph[_dh], _vh[_dh], 'D', color=color, markersize=5,
                            markerfacecolor='none', markeredgewidth=1.0, zorder=4,
                            label=_lbl_h if not np.any(_ch) else '_')

        # EoS star traces for this dataset (BM3 from constant_n nt)
        _ep, _eord, _ent, _ed = [], [], [], []
        for si, sd in enumerate(series_data):
            tr_nt = sd['trends'].get('constant_n', {}).get(width_cm, {}).get('nt')
            if tr_nt is None:
                continue
            _ep.append(sd['pressure'])
            _eord.append(sd.get('order', 0))
            _ent.append(tr_nt[4])
            _ed.append(si in _decomp_set)
        if _ep:
            _eidx = np.argsort(_eord)
            _eos_p = np.array(_ep)[_eidx]
            _eos_nt_um = np.array(_ent)[_eidx]
            _eos_d = np.array(_ed)[_eidx]
            _eos_c = ~_eos_d
            if _row_t0_um is not None:
                _t0_eos = _row_t0_um
            else:
                _pi = np.argsort(np.array(_ep))
                tr_t0 = series_data[_pi[0]]['trends'].get(
                    'constant_n', {}).get(width_cm, {}).get('t')
                _t0_eos = tr_t0[4] if tr_t0 is not None else 1.0
            _eos_by_pm = {
                'KCl': ('KCl', _KCL_K0, _KCL_K0P),
                'LiF': ('LiF', _LIF_K0, _LIF_K0P),
            }
            _eos_match = _eos_by_pm.get(pressure_medium)
            if _eos_match is not None:
                _elbl, K0, K0p = _eos_match
                _vr = np.array([_bm3_v_ratio(p, K0, K0p) for p in _eos_p])
                _t_um = _t0_eos * _vr**(1.0/3.0)
                _n_eos = _eos_nt_um / _t_um
                _t_end_eos = _t_um[-1] if len(_t_um) else 1.0
                _y = None
                if stat in ('value', 'value_ref') and name == 'n_mean':
                    _y = _n_eos
                elif stat == 'value' and name == 't':
                    _y = _t_um
                elif stat == 'slope' and name == 't':
                    _y = np.zeros_like(_eos_p)
                elif stat == 'value/t₀' and name == 't' and _t0_eos != 0:
                    _y = _t_um / _t0_eos
                elif stat == 'value/t_end' and name == 't' and _t_end_eos != 0:
                    _y = _t_um / _t_end_eos
                if _y is not None:
                    _slbl = f'EoS ({_elbl})' if ds_idx == 0 else '_'
                    if plot_stars and np.any(_eos_c):
                        ax.plot(_eos_p[_eos_c], _y[_eos_c], '*', color=color,
                                markersize=8, alpha=0.35, markeredgewidth=0.8,
                                zorder=3, label=_slbl)
                    if plot_stars and np.any(_eos_d):
                        ax.plot(_eos_p[_eos_d], _y[_eos_d], '*', color=color,
                                markersize=8, markerfacecolor='none',
                                markeredgewidth=0.8, alpha=0.35, zorder=4,
                                label=_slbl if not np.any(_eos_c) else '_')

    # Reference curves on n_mean panels
    _is_nmean = (stat in ('value', 'value_ref') and name == 'n_mean')
    _n_amb = _ambient_n_stats(pressure_medium) if pressure_medium else None
    if _is_nmean and _n_amb is not None:
        _draw_pressure_medium_refs(
            ax, pressure_medium=pressure_medium, n_amb=_n_amb,
            label_artists=True)

        # Diamond n curve
        if xds_ctx['diamond_curve'] is not None:
            _curve = xds_ctx['diamond_curve']
            _p_nd, _nd_mean, _nd_min, _nd_max = (
                _curve['p_grid'], _curve['n_mean'],
                _curve['n_min'], _curve['n_max'])
            ax.fill_between(_p_nd, _nd_min, _nd_max,
                            color='lightsteelblue', alpha=0.25, zorder=0)
            ax.plot(_p_nd, _nd_mean, '-', color='royalblue', linewidth=0.8,
                    alpha=0.6, zorder=1,
                    label=f'$n_{{diamond}}$ ({DIAMOND_MODEL})')

        # Diamond markers along the diamond n curve for entries with no fine
        # fringe fit. Tagged so the _publish save can hide them.
        for ds_idx, (folder_name, ds) in enumerate(sorted(datasets.items())):
            _excl = (xds_ctx['datasets'][folder_name]['rows'][width_cm]
                     ['excluded_markers'])
            if _excl is None:
                continue
            color = _ds_colors[ds_idx % len(_ds_colors)]
            for _key, _col in _ds_color_overrides.items():
                if _key in folder_name:
                    color = _col
                    break
            _excl_p_a    = _excl['excl_p']
            _excl_n_a    = _excl['excl_n']
            _excl_is_d_a = _excl['excl_is_d']
            _ec = ~_excl_is_d_a
            if np.any(_ec):
                _ln, = ax.plot(_excl_p_a[_ec], _excl_n_a[_ec], 'D', color=color,
                               markersize=5, markeredgewidth=1.2, zorder=3, label='_')
                _ln.set_gid('_excluded_diamond_marker')
            if np.any(_excl_is_d_a):
                _ln, = ax.plot(_excl_p_a[_excl_is_d_a], _excl_n_a[_excl_is_d_a],
                               'D', color=color, markersize=5,
                               markerfacecolor='none', markeredgewidth=1.2,
                               zorder=3, label='_')
                _ln.set_gid('_excluded_diamond_marker')

    # Axis labels + ticks
    _dn = {'n_mean': '$n_{mean}$', 't': '$t$', 'nt': '$n \\! \\cdot \\! t$',
            'phi0': '$\\phi_0$'}
    _dname = _dn.get(name, name)
    if stat in ('value', 'value_ref'):
        _unit = ' (µm)' if name in ('t', 'nt') else ''
        _ylabel = f'{_dname}{_unit}'
    elif stat == 'value/t₀':
        _ylabel = '$t \\, / \\, t_0$'
    elif stat == 'value/t_end':
        _ylabel = '$t \\, / \\, t_{end}$'
    elif stat == 'slope':
        _sunit = (' (µm/cm⁻¹)' if name in ('t', 'nt')
                  else (' (1/cm⁻¹)' if name == 'n_mean' else ''))
        _ylabel = f'slope({_dname}){_sunit}'
    else:
        _ylabel = f'R²({_dname})'
    ax.set_ylabel(_ylabel)
    ax.set_xlabel('Pressure (GPa)')
    if stat == 'value_ref':
        ax.xaxis.set_major_locator(AutoLocator())
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
    else:
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(2.5))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which='minor', length=2, direction='in')
    ax.tick_params(which='major', length=4, direction='in')

    # X-axis policy + LiF/KCl y-axis floor + tick snap (y only since policy
    # already aligned x exactly).
    _data_xhi = max(
        (sd['pressure'] for ds in datasets.values() for sd in ds['series']),
        default=1.0)
    ax.tick_params(axis='x', labelbottom=True)
    _apply_pressure_xaxis_policy(
        fig, ax, stat=stat, name=name, pressure_medium=pressure_medium,
        data_xhi=_data_xhi)
    if pressure_medium in ('LiF', 'KCl') and _is_nmean:
        _apply_nmean_yaxis_floor(ax, pressure_medium)
    elif pressure_medium in ('LiF', 'KCl') and stat == 'value' and name == 't':
        _apply_t_yaxis_range(ax, pressure_medium)
    # y-axis tick-snap disabled — keep the autoscaled (and LiF/KCl-floored) range.
    # _snap_axis_lims_to_ticks(fig, [ax], which=('y',))

    # Right-side legend
    _h, _l = ax.get_legend_handles_labels()
    _seen, _uh, _ul = set(), [], []
    for _hi, _li in zip(_h, _l):
        if _li in _seen or _li.startswith('_'):
            continue
        _seen.add(_li)
        _uh.append(_hi); _ul.append(_li)
    if _uh:
        ax.legend(_uh, _ul, loc='center left', bbox_to_anchor=(1.02, 0.5),
                  borderaxespad=0, frameon=False, fontsize=7)

    _row_tag = _row_dir_tag(width_cm)
    _col_tag = _col_dir_tag(stat, name)
    fig.suptitle(f'Cross-dataset: {trace_name}  PM: {pressure_medium or "unknown"}  '
                 f'[{_row_tag} · {_col_tag}]', fontsize=10)
    fig.savefig(_winlong(out_path), dpi=150, bbox_inches='tight')
    _pub_path = Path(out_path).with_name(
        f'{Path(out_path).stem}_publish{Path(out_path).suffix}')
    for _art in list(ax.lines) + list(ax.collections):
        _gid = _art.get_gid() or ''
        if _gid == '_excluded_diamond_marker':
            _art.set_visible(False)
        elif _gid.startswith('_xds_pub_marker:'):
            # Publish-only: swap the regular circle for the per-dataset shape.
            _shape = _gid.split(':', 1)[1]
            _art.set_marker(_shape)
            # d/v/^ read larger at a given markersize — knock them down to 4
            # (before the publish 1.5× scale) to match p/h visually.
            if _shape in _CROSS_DATASET_SMALL_MARKERS:
                _art.set_markersize(4)
    # Re-tighten x-axis to non-excluded data extent across all datasets.
    _pub_xhi = max(
        (sd['pressure'] for ds in datasets.values() for sd in ds['series']
         if not sd.get('excluded', False)),
        default=1.0)
    _apply_pressure_xaxis_policy(
        fig, ax, stat=stat, name=name, pressure_medium=pressure_medium,
        data_xhi=_pub_xhi)
    # Publish: hard-clamp the constrained y-windows (regular save expands).
    if pressure_medium in ('LiF', 'KCl') and _is_nmean:
        _apply_nmean_yaxis_floor(ax, pressure_medium, clamp=True)
    elif pressure_medium in ('LiF', 'KCl') and stat == 'value' and name == 't':
        _apply_t_yaxis_range(ax, pressure_medium, clamp=True)
    # Publish value panels get a full descriptive y-axis label.
    if _is_nmean:
        ax.set_ylabel('Refractive Index $n$')
    elif stat == 'value' and name == 't':
        ax.set_ylabel('Thickness $t$ (µm)')
    _apply_publish_panel_style(fig, ax)
    fig.savefig(_winlong(_pub_path), dpi=150, bbox_inches='tight')
    plt.close(fig)


# -- Fitting: log-curvature ---------------------------------------------------

def fit_signal_logcurvature(fft_info, label="", dispersion='cauchy'):
    """Minimise sum of squared second derivatives of log(I_laun).

    I_laun = I_det / clip(1 + V*cos(phi + phi0), 0.02)
    objective = sum( (d^2/dnu^2 log(I_laun))^2 )

    dispersion: 'cauchy', 'linear_n', or 'constant_n'.
    Returns (params, obj_val) where params is the raw optimizer output.
    """
    wn_u   = fft_info['wn_u']
    sig_u  = np.interp(wn_u, fft_info['wn_u_full'], fft_info['sig_u_full'])
    dnu    = float(wn_u[1] - wn_u[0])
    wl_u   = 1.0 / wn_u

    x0, simplex = _dispersion_initial_guess(fft_info, dispersion)

    def objective(params):
        n_u, t, phi0 = _dispersion_n(params, wl_u, dispersion)
        V_u   = fresnel_V(n_u, wl_u)
        phi   = 4.0 * np.pi * n_u * t / wl_u + phi0
        denom = np.clip(1.0 + V_u * np.cos(phi), 0.02, None)
        I_laun = np.clip(sig_u / denom, 1e-10, None)
        d2     = np.diff(np.log(I_laun), 2) / (dnu ** 2)
        return float(np.sum(d2 ** 2))

    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex,
                                maxiter=8000, xatol=0.01, fatol=1e-14))
    rd = _dispersion_result_dict(res.x, wl_u, dispersion)
    _tag = f"[LogCurv-{dispersion}]"
    print(f"    {label:20s} {_tag:<24s}"
          f"t={rd['t_um']:>6.2f} µm  n_mean={rd['n_mean']:.4f}"
          f"  nt={rd['nt_um']:.2f} µm  obj={res.fun:.2e}")
    return res.x, float(res.fun)


# -- Demod V extraction -------------------------------------------------------

def _envelope_normalise(signal, distance=30):
    """Remove the amplitude envelope from an oscillatory signal."""
    max_idx, _ = find_peaks( signal, distance=distance)
    min_idx, _ = find_peaks(-signal, distance=distance)
    if len(max_idx) < 2 or len(min_idx) < 2:
        return signal
    x = np.arange(len(signal))
    upper = np.interp(x, max_idx, signal[max_idx])
    lower = np.interp(x, min_idx, signal[min_idx])
    midline = (upper + lower) / 2.0
    half_amp = np.clip((upper - lower) / 2.0, 1e-10, None)
    return (signal - midline) / half_amp


def demod_extract_V(wn_u, norm_u, phase):
    """Extract V(wn) via complex demodulation using known phase.

    Multiplies norm_u by cos(phase) and sin(phase), lowpass filters
    to remove 2x-frequency terms, recovering V(wn) and phi0.
    """
    a_raw = norm_u * np.cos(phase)
    b_raw = norm_u * np.sin(phase)
    # Lowpass: rolling mean over ~1 fringe period
    dphi = np.median(np.abs(np.diff(phase)))
    period_pts = max(int(round(2 * np.pi / dphi)), 3)
    kernel = np.ones(period_pts) / period_pts
    a_lp = np.convolve(a_raw, kernel, mode='same')
    b_lp = np.convolve(b_raw, kernel, mode='same')
    V_wn = 2.0 * np.sqrt(a_lp**2 + b_lp**2)
    phi0 = float(np.median(np.arctan2(-2 * b_lp, 2 * a_lp))) if FIT_PHI0 else 0.0
    return V_wn, phi0


def hilbert_standalone(wn_u, norm_u, nt_fft_nm=None):
    """Extract instantaneous amplitude and frequency via Hilbert transform.

    If *nt_fft_nm* is provided (from FFT), bandpass-filter the signal around
    the expected fringe frequency before applying Hilbert.  This dramatically
    improves the instantaneous-frequency estimate.

    Returns (V_wn, phase_inst, nt_est, phi0).
    """
    sig = norm_u.copy()

    # ---- Bandpass around FFT fringe frequency (if available) ----
    if nt_fft_nm is not None and nt_fft_nm > 0:
        f_center = 2.0 * nt_fft_nm
        N = len(sig)
        dw = np.median(np.abs(np.diff(wn_u)))
        S = np.fft.rfft(sig)
        freqs = np.fft.rfftfreq(N, d=dw)
        # Gaussian bandpass centred on f_center, width ±50%
        sigma_f = 0.50 * f_center
        bp = np.exp(-0.5 * ((freqs - f_center) / sigma_f) ** 2)
        sig = np.fft.irfft(S * bp, n=N)

    # Remove DC so Hilbert sees only the AC fringe component
    sig = sig - np.mean(sig)
    z = scipy_hilbert(sig)  # analytic signal
    V_wn = np.abs(z)
    phase_inst = np.unwrap(np.angle(z))
    # Instantaneous frequency → n*t estimate
    # Trim 5% from each edge to avoid Hilbert boundary artifacts
    n = len(wn_u)
    trim = max(n // 20, 2)
    f_inst = np.gradient(phase_inst, wn_u) / (2 * np.pi)
    f_core = f_inst[trim:-trim]
    # Filter to positive frequencies (fringes always have positive frequency)
    f_pos = f_core[f_core > 0]
    nt_est = float(np.median(f_pos)) / 2.0 if len(f_pos) > 0 else 0.0
    # Compute phi0 from midpoint (more stable than edge)
    phi0 = float(phase_inst[n // 2] - 2 * np.pi * 2 * nt_est * wn_u[n // 2]) if FIT_PHI0 else 0.0
    return V_wn, phase_inst, nt_est, phi0


def defringe_with_demod_V(V_wn, phase_on_wn, phi0, wn_u, wl, raw):
    """Defringe using demod-extracted V(wn) and a phase array on wn grid.

    Interpolates V and phase to the wavelength grid, then uses the same
    Airy-factor defringing as _defringe_from_params.
    """
    wn_wl = 1.0 / wl
    V_on_wl = np.interp(wn_wl, wn_u, np.clip(V_wn, 0, None))
    phase_on_wl = np.interp(wn_wl, wn_u, phase_on_wn)
    denom = np.clip(1.0 + V_on_wl * np.cos(phase_on_wl + phi0), 0.02, None)
    I_laun = raw / denom
    fringe = V_on_wl * I_laun * np.cos(phase_on_wl + phi0)
    I_clean = raw - fringe
    return I_clean


# def hilbert_iterative(wn_u_full, sig_u_full, normalize_fn, wl, raw, nt, niter=3):
#     """Iteratively refine Hilbert defringing.
#     normalize_fn(target, ref) -> normalized signal
#     """
#     wn_wl = 1.0 / wl
#     sidx = np.argsort(wl)
#     I_clean = None
#     V_best = phase_best = nt_best = phi0_best = None
#     for i in range(niter):
#         if i == 0:
#             ref = sig_u_full
#         else:
#             ref = np.interp(wn_u_full, wn_wl[sidx], I_clean[sidx])
#         normalized = normalize_fn(sig_u_full, ref)
#         V, phase, nt_est, phi0 = hilbert_standalone(wn_u_full, normalized, nt_fft_nm=nt)
#         I_clean_new = defringe_with_demod_V(V, phase, phi0, wn_u_full, wl, raw)
#         if I_clean is not None:
#             if np.std(raw - I_clean_new) > np.std(raw - I_clean) * 1.5:
#                 break
#         V_best, phase_best, nt_best, phi0_best = V, phase, nt_est, phi0
#         I_clean = I_clean_new
#     return V_best, phase_best, nt_best, phi0_best, I_clean


def defringe_fft_notch(wn_u, sig_u, wl, raw, nt_fft_nm, halfwidth_um=NOTCH_HALFWIDTH_UM,
                       notch_centers_nm=None, notch_halfwidths_um=None,
                       lowpass=False, lp_cutoff_um=None, lp_rolloff_um=None):
    """Defringe by zeroing the fringe peak in Fourier space.

    Works on the uniform-wn signal: FFT, apply Gaussian notch at the fringe
    frequency (and its mirror), inverse FFT.  The correction is then mapped
    back to the wavelength grid.

    Parameters
    ----------
    wn_u : 1-d array   – uniform wavenumber grid
    sig_u : 1-d array  – signal on that grid (raw interpolated)
    wl : 1-d array     – original wavelength grid
    raw : 1-d array    – original signal on wl grid
    nt_fft_nm : float  – n*t from FFT peak (nm); fringe freq = 2*nt in 1/cm⁻¹
    halfwidth_um : float – notch HALF-width (±reach) in n·t µm (absolute, position-independent).
                         The Gaussian σ in freq units is sigma_f = 2000·halfwidth_um (the n·t
                         axis is freqs/2000, so a ±hw µm band = a ±2000·hw freq band → ±1σ=±hw µm).
    notch_centers_nm : list|None – explicit list of n·t centers (nm) to notch, each at
                         f = 2·n·t. When given it OVERRIDES the single-fundamental notch: the
                         caller supplies the exact set of centers, e.g. the fundamental plus
                         user-selected peaks. None → notch the fundamental only.
    notch_halfwidths_um : list|None – per-centre half-widths in n·t µm, parallel to
                         notch_centers_nm; missing entries fall back to halfwidth_um.
    lowpass, lp_cutoff_um, lp_rolloff_um : optional soft high-cut ON TOP of the notches — a
                         single logistic mask multiplied into the same rfft mask (see below),
                         cutoff/rolloff in n·t µm.

    Returns (I_clean_wl, nt_est, sig_filtered_wn)
      sig_filtered_wn is the notch-filtered signal on the wn grid (≈ I_laun).
    """
    N = len(sig_u)
    dw = np.median(np.abs(np.diff(wn_u)))
    f_center = 2.0 * nt_fft_nm            # fringe frequency in wn⁻¹ space

    # Mirror-pad to make signal periodic (avoids spectral leakage at edges)
    pad = N // 2
    sig_padded = np.concatenate([sig_u[pad:0:-1], sig_u, sig_u[-2:-pad-2:-1]])
    N_pad = len(sig_padded)

    S = np.fft.rfft(sig_padded)
    freqs = np.fft.rfftfreq(N_pad, d=dw)

    # Gaussian notch(es): attenuate around the fringe frequency.
    # An explicit center list (n·t in nm) notches exactly those centers (each f = 2·n·t);
    # otherwise notch just the fundamental at f_center. Half-widths are ABSOLUTE (µm ±reach),
    # so sigma_f = 2000·halfwidth_um (→ ±1σ = ±hw µm) is the same at every centre regardless of
    # position — matching real FFT fringe peaks, whose width is ~constant across n·t.
    notch = np.ones_like(freqs)
    if notch_centers_nm is not None:
        for idx, c in enumerate(notch_centers_nm):
            fc = 2.0 * float(c)
            if fc <= 0.0:
                continue
            hw = (notch_halfwidths_um[idx] if (notch_halfwidths_um is not None
                                               and idx < len(notch_halfwidths_um))
                  else halfwidth_um)
            sigma_f = 2000.0 * float(hw)
            notch *= 1.0 - np.exp(-0.5 * ((freqs - fc) / sigma_f) ** 2)
    else:
        sigma_f = 2000.0 * float(halfwidth_um)
        notch *= 1.0 - np.exp(-0.5 * ((freqs - f_center) / sigma_f) ** 2)
    # Optional soft low-pass composed into the same mask (applied once). tanh edge, not a hard
    # cut, so the mirror-padded irfft doesn't ring. cutoff/rolloff are n·t µm → freq via ·2000.
    if lowpass and lp_cutoff_um and lp_cutoff_um > 0:
        f_cut = 2000.0 * float(lp_cutoff_um)
        roll  = 2000.0 * float(lp_rolloff_um or LP_ROLLOFF_UM)
        notch = notch * 0.5 * (1.0 - np.tanh((freqs - f_cut) / max(roll, 1e-9)))
    sig_filtered_padded = np.fft.irfft(S * notch, n=N_pad)

    # Trim padding to recover filtered signal on original grid
    sig_filtered = sig_filtered_padded[pad:pad + N]

    # The removed component (fringe) on the wn grid
    fringe_wn = sig_u - sig_filtered

    # Map fringe correction to wavelength grid
    wn_wl = 1.0 / wl
    sidx = np.argsort(wl)
    fringe_on_wl = np.interp(wn_wl, wn_u, fringe_wn)
    I_clean = raw - fringe_on_wl

    # Estimate n*t from the notch centre
    nt_est = f_center / 2.0

    return I_clean, nt_est, sig_filtered


def notch_width_sweep(wn_u, sig_u, nt_fft_nm, wl=None, raw=None, halfwidth_ums=None,
                      notch_centers_nm=None, notch_halfwidths_um=None, factors=None):
    """Sweep notch width and measure residual fringe power.

    Two modes (half-widths are ABSOLUTE n·t µm ±reach → sigma_f = 2000·halfwidth):
      * Cascade (notch_centers_nm AND notch_halfwidths_um given): sweep `factors` and notch
        each centre i at half-width notch_halfwidths_um[i]·factor.  factor=1.0 reproduces the
        chosen per-peak widths, so the 1× curve == the actual notch result.
      * Absolute (default): sweep `halfwidth_ums` (µm ±reach), notching the fundamental.

    Returns dict: width_fracs (the swept values — factors in cascade mode), residual_power,
    labels (per-curve tag, '×' in cascade else '±µm'), factors (cascade only), and I_clean_wl
    (if wl/raw given).  A sharp drop with width ⇒ narrowband (constant n); gradual ⇒ dispersive.
    """
    cascade = (notch_centers_nm is not None and notch_halfwidths_um is not None)
    if cascade:
        sweep_vals = np.asarray([0.2, 0.4, 0.6, 0.8, 1.0]
                                if factors is None else factors, dtype=float)
    else:
        sweep_vals = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
                                if halfwidth_ums is None else halfwidth_ums, dtype=float)

    N = len(sig_u)
    dw = np.median(np.abs(np.diff(wn_u)))
    f_center = 2.0 * nt_fft_nm

    # Mirror-pad once (reused for all curves)
    pad = N // 2
    sig_padded = np.concatenate([sig_u[pad:0:-1], sig_u, sig_u[-2:-pad-2:-1]])
    N_pad = len(sig_padded)
    S = np.fft.rfft(sig_padded)
    freqs = np.fft.rfftfreq(N_pad, d=dw)

    # Frequency grid for the unpadded signal (used to measure residuals)
    freqs_orig = np.fft.rfftfreq(N, d=dw)
    band_mask = (freqs_orig > f_center * 0.8) & (freqs_orig < f_center * 1.2)

    wn_wl = 1.0 / wl if wl is not None else None
    has_wl = wl is not None and raw is not None
    I_clean_wl = np.empty((len(sweep_vals), len(wl))) if has_wl else None

    residual_power = np.empty(len(sweep_vals))
    for i, v in enumerate(sweep_vals):
        notch = np.ones_like(freqs)
        if cascade:
            for idx, c in enumerate(notch_centers_nm):
                fc = 2.0 * float(c)
                if fc <= 0.0:
                    continue
                sigma_f = 2000.0 * (float(notch_halfwidths_um[idx]) * v)
                notch *= 1.0 - np.exp(-0.5 * ((freqs - fc) / sigma_f) ** 2)
        elif notch_centers_nm is not None:
            for c in notch_centers_nm:
                fc = 2.0 * float(c)
                if fc <= 0.0:
                    continue
                sigma_f = 2000.0 * v
                notch *= 1.0 - np.exp(-0.5 * ((freqs - fc) / sigma_f) ** 2)
        else:
            sigma_f = 2000.0 * v
            notch *= 1.0 - np.exp(-0.5 * ((freqs - f_center) / sigma_f) ** 2)
        S_filt = S * notch
        sig_filt_padded = np.fft.irfft(S_filt, n=N_pad)
        sig_filt = sig_filt_padded[pad:pad + N]

        # FFT of filtered signal to measure residual power in fringe band
        S_resid = np.fft.rfft(sig_filt)
        residual_power[i] = np.sum(np.abs(S_resid[band_mask]) ** 2)

        # Map fringe correction to wavelength grid
        if has_wl:
            fringe_wn = sig_u - sig_filt
            fringe_on_wl = np.interp(wn_wl, wn_u, fringe_wn)
            I_clean_wl[i] = raw - fringe_on_wl

    labels = ([f'{v:g}×' for v in sweep_vals] if cascade
              else [f'±{v:g} µm' for v in sweep_vals])
    result = dict(width_fracs=sweep_vals, residual_power=residual_power, labels=labels)
    if cascade:
        result['factors'] = sweep_vals
    if I_clean_wl is not None:
        result['I_clean_wl'] = I_clean_wl
    return result


def band_integrated_amplitude(wn_u, norm_u, nt, halfwidth_um=NOTCH_HALFWIDTH_UM,
                              res_floor=None):
    """Spread-aware fringe amplitude V by integrating the fundamental-band power.

    The single-cosine LSQ fit under-reads V when the fundamental's energy is spread
    over σ in n·t (chirp/dispersion). This integrates *all* the band energy instead:
        V = √( Σ_band |FFT(hann·norm_u)|² / K )
    calibrated against a windowed unit cosine K (which cancels the window mean-square
    ⟨w²⟩ and all FFT/grid constants — no hand-derived factor). No noise-floor
    subtraction: measured moot (in-band peak/floor SNR ~65; skipping it costs <1% in V).

    The band is centred at f₁ = 2·nt with absolute freq half-width 2000·halfwidth_um
    (halfwidth_um is the n·t µm ±reach; ±hw µm → freq half-width 2000·hw) — i.e. the
    *identical* window the notch removes (`defringe_fft_notch`) and the GUI shades.

    res_floor (None → global BAND_RES_FLOOR): floor the band half-width at the Hann
    main-lobe width (~2 bins = 2/(N·dw)). A short window (e.g. the fine 700-900 nm range)
    has coarse FFT resolution, so a narrow band can be narrower than the main lobe and *clip*
    the peak → V under-read. Flooring removes that instrumental bias; the climb that
    remains as halfwidth_um grows past the floor is genuine spread.
    """
    norm_u = np.asarray(norm_u, dtype=float)
    wn_u = np.asarray(wn_u, dtype=float)
    N = len(norm_u)
    if N < 8 or nt is None or float(nt) <= 0.0:
        return 0.0
    dw = float(np.median(np.abs(np.diff(wn_u))))
    if not np.isfinite(dw) or dw <= 0.0:
        return 0.0
    f1 = 2.0 * float(nt)
    half = 2000.0 * float(halfwidth_um)
    if (BAND_RES_FLOOR if res_floor is None else res_floor):
        half = max(half, 2.0 / (N * dw))   # never narrower than the Hann main lobe (~2 bins)
    w = np.hanning(N)
    freqs = np.fft.rfftfreq(N, d=dw)
    X = np.fft.rfft(norm_u * w)
    ref = np.fft.rfft(np.cos(2.0 * np.pi * f1 * wn_u) * w)   # unit-amplitude calibrator
    K = float(np.sum(np.abs(ref) ** 2))
    if K <= 0.0:
        return 0.0
    band = (freqs >= f1 - half) & (freqs <= f1 + half)
    if int(band.sum()) < 1:
        return 0.0
    return float(np.sqrt(np.sum(np.abs(X[band]) ** 2) / K))


# -- Fitting: variable-lag autocorrelation ------------------------------------

def fit_signal_autocorr(fft_info, label="", dispersion='cauchy'):
    """Maximise variable-lag autocorrelation of log(I_det).

    Phase-offset independent: phi0 is recovered post-fit via LSQ projection.
    dispersion: 'cauchy', 'linear_n', or 'constant_n'.
    Returns (params_with_phi0, obj_val).
    """
    wn_u   = fft_info['wn_u']
    sig_u  = np.interp(wn_u, fft_info['wn_u_full'], fft_info['sig_u_full'])
    wl_u   = 1.0 / wn_u
    log_sig = np.log(np.clip(sig_u, 1e-10, None))
    log_sig = log_sig - np.mean(log_sig)   # DC removal — preserves fringe structure

    # Initial guess — strip phi0 (autocorr is phase-offset independent)
    x0_full, _ = _dispersion_initial_guess(fft_info, dispersion)
    x0  = x0_full[:-1] if FIT_PHI0 else list(x0_full)   # drop phi0 only if it's present
    # FFT-estimated thickness for bounding
    t_idx = {'constant_n': 1, 'cauchy': 2, 'linear_n': 2, 'sellmeier': 4}[dispersion]
    t0 = x0_full[t_idx]
    t_lo, t_hi = t0 * 0.5, t0 * 1.1#t0 * 0.7, t0 * 1.5
    nt0 = fft_info['nt_est']
    nt_lo, nt_hi = nt0 * 0.7, nt0 * 1.5
    # Build simplex without phi0 dimension
    n_params = len(x0)
    simplex = np.tile(x0, (n_params + 1, 1))
    _step_map = {
        'cauchy':     [0.05, 2000.0],
        'linear_n':   [0.05, 1e-4],
        'constant_n': [0.05],
        'sellmeier':  [0.3, None, 0.5, None],  # B1, C1, B2, C2 — None → use default
    }
    _steps = _step_map[dispersion]
    for i in range(n_params):
        if i < len(_steps) and _steps[i] is not None:
            step = _steps[i]
        else:
            step = max(x0[i] * 0.02, 200.0)
        simplex[i + 1, i] += step

    def objective(params_no_phi0):
        params_with_phi0 = list(params_no_phi0) + [0.0]  # phi0=0 placeholder
        n_u, t, _ = _dispersion_n(params_with_phi0, wl_u, dispersion)
        n_mean = float(np.mean(n_u))
        if n_mean < 1.0 or n_mean > 4.0 or np.any(n_u < 0):
            return 1e30
        if t < t_lo or t > t_hi:
            return 1e30
        nt = n_mean * t
        if nt < nt_lo or nt > nt_hi:
            return 1e30
        # Accumulated phase for variable-lag lookup
        phi = 4.0 * np.pi * n_u * t * wn_u   # = 4*pi*n*t*nu (since wn_u = 1/wl = nu)
        # Multi-period differential autocorrelation:
        # Sum R at full-period lags (1,2,3) minus R at half-period lags (0.5,1.5,2.5)
        # Correct nt aligns at ALL full periods, anti-aligns at ALL halves.
        # Harmonics satisfy some but not all → lower score.
        R_align = 0.0
        R_anti  = 0.0
        n_terms = 0
        for k in range(1, 4):       # full-period lags: 1, 2, 3
            phi_k = phi + k * 2.0 * np.pi
            valid_k = phi_k <= phi[-1]
            if valid_k.sum() < 10:
                break
            shifted_k = np.interp(phi_k[valid_k], phi, log_sig)
            R_align += float(np.mean(log_sig[valid_k] * shifted_k))
            n_terms += 1
        if n_terms == 0:
            return 1e30
        for k in range(3):           # half-period lags: 0.5, 1.5, 2.5
            phi_k = phi + (k + 0.5) * 2.0 * np.pi
            valid_k = phi_k <= phi[-1]
            if valid_k.sum() < 10:
                break
            shifted_k = np.interp(phi_k[valid_k], phi, log_sig)
            R_anti += float(np.mean(log_sig[valid_k] * shifted_k))
        return -(R_align - R_anti)

    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex,
                                maxiter=8000, xatol=0.01, fatol=1e-14))

    # Recover phi0 via LSQ projection onto cos/sin
    if FIT_PHI0:
        params_no_phi0 = list(res.x) + [0.0]
        n_u, t_fit, _ = _dispersion_n(params_no_phi0, wl_u, dispersion)
        phi  = 4.0 * np.pi * n_u * t_fit / wl_u
        C, S = np.cos(phi), np.sin(phi)
        # Use log_sig (same grid as wn_u, already centered) — fft_info['norm_u'] may have different length
        a, b   = np.linalg.lstsq(np.column_stack([C, S]), log_sig, rcond=None)[0]
        phi0_fit = float(np.arctan2(-b, a))
    else:
        phi0_fit = 0.0

    # Build full param vector with phi0
    full_params = list(res.x) + [phi0_fit]
    rd = _dispersion_result_dict(full_params, wl_u, dispersion)
    _tag = f"[AutoCorr-{dispersion}]"
    print(f"    {label:20s} {_tag:<24s}"
          f"t={rd['t_um']:>6.2f} µm  n_mean={rd['n_mean']:.4f}"
          f"  nt={rd['nt_um']:.2f} µm  obj={res.fun:.2e}")
    return full_params, float(res.fun)


# -- Fitting: phase-matched projection ---------------------------------------

def _plot_phase_proj_landscape(fft_info, dispersion, out_path,
                                fitted_params=None, label=""):
    """2D (n, t) heatmap of the phase-projection objective with phi0 swept.

    Generates a diagnostic figure showing the objective landscape the
    Nelder-Mead optimizer navigates, plus 1-D slices along n and t.
    """
    wn_u = fft_info['wn_u']
    sig_u = np.interp(wn_u, fft_info['wn_u_full'], fft_info['sig_u_full'])
    wl_u = 1.0 / wn_u

    x0, _ = _dispersion_initial_guess(fft_info, dispersion)
    n0_init, t0_init = float(x0[0]), float(x0[2])   # works for cauchy & linear_n

    N_N, N_T, N_PHI = 80, 80, 16
    n_lo, n_hi = max(n0_init - 0.5, 1.01), n0_init + 0.5
    t_lo, t_hi = t0_init * 0.85, t0_init * 1.15
    n_grid = np.linspace(n_lo, n_hi, N_N)
    t_grid = np.linspace(t_lo, t_hi, N_T)
    phi0_vals = np.linspace(0, 2 * np.pi, N_PHI, endpoint=False)
    obj_map = np.full((N_N, N_T), np.nan)

    for i, n_val in enumerate(n_grid):
        V_u = fresnel_V(np.full_like(wl_u, n_val), wl_u)
        for j, t_val in enumerate(t_grid):
            phi_base = 4.0 * np.pi * n_val * t_val / wl_u
            phi_tmpl_c = np.cos(phi_base)
            phi_tmpl_s = np.sin(phi_base)
            best = np.inf
            for phi0 in phi0_vals:
                phi = phi_base + phi0
                denom = np.clip(1.0 + V_u * np.cos(phi), 0.02, None)
                log_I = np.log(np.clip(sig_u / denom, 1e-10, None))
                P_c = float(np.sum(log_I * phi_tmpl_c))
                P_s = float(np.sum(log_I * phi_tmpl_s))
                val = P_c ** 2 + P_s ** 2
                if val < best:
                    best = val
            obj_map[i, j] = best

    # -- Plot --
    t_um = t_grid / 1000.0
    t0_um = t0_init / 1000.0
    log_obj = np.log10(np.clip(obj_map, 1e-30, None))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8),
                              gridspec_kw={'height_ratios': [3, 1],
                                           'width_ratios': [3, 1]})
    ax_map = axes[0, 0]
    ax_t   = axes[1, 0]   # t-slice at fixed n
    ax_n   = axes[0, 1]   # n-slice at fixed t
    axes[1, 1].set_visible(False)

    # 2-D heatmap
    im = ax_map.pcolormesh(t_um, n_grid, log_obj, shading='auto', cmap='viridis')
    fig.colorbar(im, ax=ax_map, label='log10(objective)')
    ax_map.set_xlabel('t  (µm)')
    ax_map.set_ylabel('n')
    ax_map.set_title(f'Phase-projection landscape [{dispersion}]  {label}')
    ax_map.plot(t0_um, n0_init, 'rx', ms=10, mew=2, label='FFT init')
    if fitted_params is not None:
        n_fit, t_fit, _ = _dispersion_n(fitted_params, wl_u, dispersion)
        n_fit_mean = float(np.mean(n_fit))
        t_fit_um = t_fit / 1000.0
        ax_map.plot(t_fit_um, n_fit_mean, 'g+', ms=12, mew=2, label='NM result')
    ax_map.legend(fontsize=7)

    # 1-D slice along t at n closest to n0
    i_n0 = int(np.argmin(np.abs(n_grid - n0_init)))
    ax_t.plot(t_um, log_obj[i_n0, :], 'k-', lw=0.8)
    ax_t.axvline(t0_um, color='r', ls='--', lw=0.7, label='FFT init')
    ax_t.set_xlabel('t  (µm)')
    ax_t.set_ylabel('log10(obj)')
    ax_t.set_title(f't-slice at n={n_grid[i_n0]:.3f}', fontsize=9)
    ax_t.legend(fontsize=7)

    # 1-D slice along n at t closest to t0
    j_t0 = int(np.argmin(np.abs(t_grid - t0_init)))
    ax_n.plot(log_obj[:, j_t0], n_grid, 'k-', lw=0.8)
    ax_n.axhline(n0_init, color='r', ls='--', lw=0.7, label='FFT init')
    ax_n.set_xlabel('log10(obj)')
    ax_n.set_ylabel('n')
    ax_n.set_title(f'n-slice at t={t_um[j_t0]:.2f}µm', fontsize=9)
    ax_n.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(_winlong(out_path), dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> landscape: {Path(out_path).name}")


def _plot_logcurv_landscape(fft_info, dispersion, out_path,
                             fitted_params=None, label=""):
    """2D (n, t) heatmap of the log-curvature objective with phi0 swept.

    Generates a diagnostic figure analogous to _plot_phase_proj_landscape
    but using the log-curvature objective: sum( (d^2/dnu^2 log(I_laun))^2 ).
    """
    wn_u = fft_info['wn_u']
    sig_u = np.interp(wn_u, fft_info['wn_u_full'], fft_info['sig_u_full'])
    wl_u = 1.0 / wn_u
    dnu = float(wn_u[1] - wn_u[0])

    x0, _ = _dispersion_initial_guess(fft_info, dispersion)
    n0_init, t0_init = float(x0[0]), float(x0[2])

    N_N, N_T, N_PHI = 80, 80, 16
    n_lo, n_hi = max(n0_init - 0.5, 1.01), n0_init + 0.5
    t_lo, t_hi = t0_init * 0.85, t0_init * 1.15
    n_grid = np.linspace(n_lo, n_hi, N_N)
    t_grid = np.linspace(t_lo, t_hi, N_T)
    phi0_vals = np.linspace(0, 2 * np.pi, N_PHI, endpoint=False)
    obj_map = np.full((N_N, N_T), np.nan)

    for i, n_val in enumerate(n_grid):
        V_u = fresnel_V(np.full_like(wl_u, n_val), wl_u)
        for j, t_val in enumerate(t_grid):
            phi_base = 4.0 * np.pi * n_val * t_val / wl_u
            best = np.inf
            for phi0 in phi0_vals:
                phi = phi_base + phi0
                denom = np.clip(1.0 + V_u * np.cos(phi), 0.02, None)
                I_laun = np.clip(sig_u / denom, 1e-10, None)
                d2 = np.diff(np.log(I_laun), 2) / (dnu ** 2)
                val = float(np.sum(d2 ** 2))
                if val < best:
                    best = val
            obj_map[i, j] = best

    # -- Plot --
    t_um = t_grid / 1000.0
    t0_um = t0_init / 1000.0
    log_obj = np.log10(np.clip(obj_map, 1e-30, None))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8),
                              gridspec_kw={'height_ratios': [3, 1],
                                           'width_ratios': [3, 1]})
    ax_map = axes[0, 0]
    ax_t   = axes[1, 0]
    ax_n   = axes[0, 1]
    axes[1, 1].set_visible(False)

    im = ax_map.pcolormesh(t_um, n_grid, log_obj, shading='auto', cmap='viridis')
    fig.colorbar(im, ax=ax_map, label='log10(objective)')
    ax_map.set_xlabel('t  (µm)')
    ax_map.set_ylabel('n')
    ax_map.set_title(f'Log-curvature landscape [{dispersion}]  {label}')
    ax_map.plot(t0_um, n0_init, 'rx', ms=10, mew=2, label='FFT init')
    if fitted_params is not None:
        n_fit, t_fit, _ = _dispersion_n(fitted_params, wl_u, dispersion)
        n_fit_mean = float(np.mean(n_fit))
        t_fit_um = t_fit / 1000.0
        ax_map.plot(t_fit_um, n_fit_mean, 'g+', ms=12, mew=2, label='NM result')
    ax_map.legend(fontsize=7)

    i_n0 = int(np.argmin(np.abs(n_grid - n0_init)))
    ax_t.plot(t_um, log_obj[i_n0, :], 'k-', lw=0.8)
    ax_t.axvline(t0_um, color='r', ls='--', lw=0.7, label='FFT init')
    ax_t.set_xlabel('t  (µm)')
    ax_t.set_ylabel('log10(obj)')
    ax_t.set_title(f't-slice at n={n_grid[i_n0]:.3f}', fontsize=9)
    ax_t.legend(fontsize=7)

    j_t0 = int(np.argmin(np.abs(t_grid - t0_init)))
    ax_n.plot(log_obj[:, j_t0], n_grid, 'k-', lw=0.8)
    ax_n.axhline(n0_init, color='r', ls='--', lw=0.7, label='FFT init')
    ax_n.set_xlabel('log10(obj)')
    ax_n.set_ylabel('n')
    ax_n.set_title(f'n-slice at t={t_um[j_t0]:.2f}µm', fontsize=9)
    ax_n.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(_winlong(out_path), dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> landscape: {Path(out_path).name}")


def _plot_detrend_landscape(fft_info, out_path,
                             fitted_params=None, label=""):
    """2D (n, t) heatmap of the detrend/LSQ Cauchy objective.

    Uses the same objective as fit_signal_cauchy: Fresnel-weighted cos/sin
    templates projected onto norm_u, with unit-amplitude normalization.
    """
    wn_u = fft_info['wn_u']
    norm_u = fft_info['norm_u']
    wl_u = 1.0 / wn_u

    x0, _ = _dispersion_initial_guess(fft_info, 'cauchy')
    n0_init, t0_init = float(x0[0]), float(x0[2])

    N_N, N_T = 80, 80
    n_lo, n_hi = max(n0_init - 0.5, 1.01), n0_init + 0.5
    t_lo, t_hi = t0_init * 0.85, t0_init * 1.15
    n_grid = np.linspace(n_lo, n_hi, N_N)
    t_grid = np.linspace(t_lo, t_hi, N_T)
    obj_map = np.full((N_N, N_T), np.nan)

    for i, n_val in enumerate(n_grid):
        n_u = np.full_like(wl_u, n_val)
        V_u = fresnel_V(n_u, wl_u)
        for j, t_val in enumerate(t_grid):
            phi = 4.0 * np.pi * n_val * t_val * wn_u
            C, S = np.cos(phi), np.sin(phi)
            VC, VS = V_u * C, V_u * S
            a, b = np.linalg.lstsq(np.column_stack([VC, VS]), norm_u, rcond=None)[0]
            amp_free = float(np.hypot(a, b))
            model = (a * VC + b * VS) / max(amp_free, 1e-10)
            obj_map[i, j] = float(np.mean((norm_u - model) ** 2))

    # -- Plot --
    t_um = t_grid / 1000.0
    t0_um = t0_init / 1000.0
    log_obj = np.log10(np.clip(obj_map, 1e-30, None))

    fig, axes = plt.subplots(2, 2, figsize=(10, 8),
                              gridspec_kw={'height_ratios': [3, 1],
                                           'width_ratios': [3, 1]})
    ax_map = axes[0, 0]
    ax_t   = axes[1, 0]
    ax_n   = axes[0, 1]
    axes[1, 1].set_visible(False)

    im = ax_map.pcolormesh(t_um, n_grid, log_obj, shading='auto', cmap='viridis')
    fig.colorbar(im, ax=ax_map, label='log10(objective)')
    ax_map.set_xlabel('t  (µm)')
    ax_map.set_ylabel('n')
    ax_map.set_title(f'Detrend/LSQ landscape [cauchy]  {label}')
    ax_map.plot(t0_um, n0_init, 'rx', ms=10, mew=2, label='FFT init')
    if fitted_params is not None:
        n_fit, t_fit, _ = _dispersion_n(fitted_params, wl_u, 'cauchy')
        n_fit_mean = float(np.mean(n_fit))
        t_fit_um = t_fit / 1000.0
        ax_map.plot(t_fit_um, n_fit_mean, 'g+', ms=12, mew=2, label='NM result')
    ax_map.legend(fontsize=7)

    i_n0 = int(np.argmin(np.abs(n_grid - n0_init)))
    ax_t.plot(t_um, log_obj[i_n0, :], 'k-', lw=0.8)
    ax_t.axvline(t0_um, color='r', ls='--', lw=0.7, label='FFT init')
    ax_t.set_xlabel('t  (µm)')
    ax_t.set_ylabel('log10(obj)')
    ax_t.set_title(f't-slice at n={n_grid[i_n0]:.3f}', fontsize=9)
    ax_t.legend(fontsize=7)

    j_t0 = int(np.argmin(np.abs(t_grid - t0_init)))
    ax_n.plot(log_obj[:, j_t0], n_grid, 'k-', lw=0.8)
    ax_n.axhline(n0_init, color='r', ls='--', lw=0.7, label='FFT init')
    ax_n.set_xlabel('log10(obj)')
    ax_n.set_ylabel('n')
    ax_n.set_title(f'n-slice at t={t_um[j_t0]:.2f}µm', fontsize=9)
    ax_n.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(_winlong(out_path), dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> landscape: {Path(out_path).name}")


def fit_signal_phase_projection(fft_info, label="", dispersion='cauchy'):
    """Minimise phase-matched projection of log(I_laun) onto fringe template.

    I_laun = I_det / clip(1 + V*cos(phi + phi0), 0.02)
    objective = P_c^2 + P_s^2  where P_c/P_s project log(I_laun) onto cos/sin

    dispersion: 'cauchy', 'linear_n', or 'constant_n'.
    Returns (params, obj_val).
    """
    wn_u   = fft_info['wn_u']
    sig_u  = np.interp(wn_u, fft_info['wn_u_full'], fft_info['sig_u_full'])
    wl_u   = 1.0 / wn_u

    x0, simplex = _dispersion_initial_guess(fft_info, dispersion)

    def objective(params):
        n_u, t, phi0 = _dispersion_n(params, wl_u, dispersion)
        V_u   = fresnel_V(n_u, wl_u)
        phi   = 4.0 * np.pi * n_u * t / wl_u + phi0
        denom = np.clip(1.0 + V_u * np.cos(phi), 0.02, None)
        log_I = np.log(np.clip(sig_u / denom, 1e-10, None))
        phi_template = 4.0 * np.pi * n_u * t / wl_u
        P_c = float(np.sum(log_I * np.cos(phi_template)))
        P_s = float(np.sum(log_I * np.sin(phi_template)))
        return P_c ** 2 + P_s ** 2

    res = minimize(objective, x0, method='Nelder-Mead',
                   options=dict(initial_simplex=simplex,
                                maxiter=8000, xatol=0.01, fatol=1e-14))
    rd = _dispersion_result_dict(res.x, wl_u, dispersion)
    _tag = f"[PhaseProj-{dispersion}]"
    print(f"    {label:20s} {_tag:<24s}"
          f"t={rd['t_um']:>6.2f} µm  n_mean={rd['n_mean']:.4f}"
          f"  nt={rd['nt_um']:.2f} µm  obj={res.fun:.2e}")
    return res.x, float(res.fun)


# -- Envelope helper ----------------------------------------------------------

def extract_mean_envelope(wl, raw, distance=30):
    """Return the mean of upper and lower peak envelopes (the midline)."""
    max_idx, _ = find_peaks( raw, distance=distance)
    min_idx, _ = find_peaks(-raw, distance=distance)
    if len(max_idx) < 2 or len(min_idx) < 2:
        return np.full_like(raw, np.mean(raw))
    upper = np.interp(wl, wl[max_idx], raw[max_idx])
    lower = np.interp(wl, wl[min_idx], raw[min_idx])
    return (upper + lower) / 2.0


def als_baseline(y, lam=1e6, p=0.5, niter=10):
    """Asymmetric least squares baseline estimation (Eilers & Boelens 2005).

    p=0.5 gives symmetric (midline) fit; p<0.5 biases toward lower envelope.
    lam controls smoothness — larger = smoother.
    """
    N = len(y)
    D = sparse.diags([1, -2, 1], [0, 1, 2], shape=(N - 2, N))
    w = np.ones(N)
    for _ in range(niter):
        W = sparse.diags(w)
        z = spsolve(W + lam * D.T @ D, w * y)
        w = np.where(y > z, p, 1 - p)
    return z


# -- Fringe subtraction -------------------------------------------------------

def defringe(wl_nm, intensity, A, B, t_nm):
    """Returns (I_clean, I_laun). Both wl and t in nm — fitter-zone helper."""
    af, V = airy_factor(wl_nm, A, B, t_nm)
    denom  = np.clip(af, 0.02, None)
    I_laun = intensity / denom
    n      = cauchy_n(wl_nm, A, B)
    phi    = 4.0 * np.pi * n * t_nm / wl_nm
    fringe = I_laun * V * np.cos(phi)
    return intensity - fringe, I_laun


# -- Plotting -----------------------------------------------------------------

_METHOD_YLABEL = {
    'lsq':        '(I - notch_base) / notch_base',
    'detrend':    '(I - trend) / trend',
    'envelope':   '(I - midline) / midline',
    'logcurv':    '(I - midline) / midline',
    'autocorr':   '(I - midline) / midline',
    'phasematch': '(I - midline) / midline',
}


# ---- Overview helpers ------------------------------------------------------
# plot_overview (full plot) and plot_row_standalone (single row) compose the
# per-row drawing helpers below.  Each `_draw_rowX` takes the axes it needs
# plus a `_ChannelState` (built once per channel by `_build_channel_state`).

def _draw_limit_lines(ax, edges, ls, xl=None, xr=None):
    """Draw vertical limit lines with horizontal displacement for overlap.

    `edges` is a list of `(x_cm, color, is_lo)` tuples.  When multiple edges
    land at the same x, lo-edges are nudged left and hi-edges right by ~one
    typographic point so they stay individually visible."""
    if not edges:
        return
    _sp = (xr - xl) if (xl is not None and xr is not None) else (ax.get_xlim()[1] - ax.get_xlim()[0])
    _pt2d = _sp / (6.0 * 72.0) if _sp > 0 else 0
    _ndg = 0.8 * _pt2d
    placed = []
    for _x, _col, _is_lo in edges:
        if xl is not None and xr is not None:
            if not (xl <= _x <= xr):
                continue
        same = [p for p in placed if abs(p[0] - _x) < _ndg * 0.5]
        sgn = -1 if _is_lo else 1
        dx = sgn * len(same) * _ndg
        placed.append((_x, _x + dx, _col))
    for _, xd, col in placed:
        ax.axvline(xd, color=col, lw=0.8, ls=ls, alpha=0.5, label='_')


def _full_range_edges(lo_cm, hi_cm, colors):
    """Edges for the shared full-range lo/hi, replicated per active model color."""
    edges = []
    for col in colors:
        if lo_cm is not None:
            edges.append((lo_cm, col, True))
        if hi_cm is not None:
            edges.append((hi_cm, col, False))
    return edges


def _cw_edges_from_spans(cw_spans):
    """Edges for per-model coherence-window spans."""
    edges = []
    for cw_lo, cw_hi, cw_color, _ in cw_spans:
        edges.append((cw_lo, cw_color, True))
        edges.append((cw_hi, cw_color, False))
    return edges


def _compute_chunk_edges(wn_full_cm):
    """Return (n_chunks, xlims_r1) for Row 1's chunked panels."""
    wn_lo = wn_full_cm.min()
    wn_hi = wn_full_cm.max()
    CHUNK_WN     = 3000.0
    LAST_EDGE_WN = 22500.0
    wn_s_c  = np.floor(wn_lo / CHUNK_WN) * CHUNK_WN
    wn_cap  = min(LAST_EDGE_WN, wn_hi)
    c_edges = np.arange(wn_s_c, wn_cap + 1.0, CHUNK_WN)
    if wn_hi > wn_cap:
        c_edges = np.append(c_edges, wn_hi)
    n_chunks = len(c_edges) - 1
    xlims_r1 = [(c_edges[i], c_edges[i + 1]) for i in range(n_chunks)]
    return n_chunks, xlims_r1


class _ChannelState:
    """Per-channel state shared across the row drawing helpers.

    Built once per channel by `_build_channel_state`.  When the channel has no
    entry in `fits` (fit failed upstream), `fit_failed` is True and the other
    attributes are not populated."""
    __slots__ = (
        'label', 'fit_failed', 'wl', 'wn_full_cm', 'raw', 'fft_info', 'no_fringe',
        'f_dict',
        'peak_waves', 'color1', 'raw_u',
        'nt_w', 'amp_w', 'phi_w', 'wn0_w',
        'nt_f', 'amp_f', 'phi_f', 'wn0_f',
        'fc', 'fl', 'fw', 'fs', 'fdm',
        'cw_full', 'cw_wide', 'cw_narrow', 'cw_fine',
        'active_model_colors',
        'raw_mean', 'norm_u_full', 'wn_u_full', 'wn_u_full_cm', 'raw_c',
        'trend_u_full',
        'fringe_c_norm', 'fringe_l_norm', 'fringe_w_norm', 'fringe_s_norm',
        'cw_spans', 'sine1_c',
    )


def _build_channel_state(wl, fits, label):
    """Compute per-channel state for the row drawing helpers."""
    st = _ChannelState()
    st.label = label
    st.wl = wl
    st.wn_full_cm = 1e7 / wl
    if label not in fits:
        st.fit_failed = True
        return st
    st.fit_failed = False
    f = fits[label]
    st.f_dict = f
    st.raw = f['raw']
    st.fft_info = f.get('fft_info')
    st.no_fringe = f.get('no_fringe', False)

    # FFT peak waves: rainbow-coloured sinusoids for top FFT peaks
    st.peak_waves = []
    st.raw_u = None
    if st.fft_info is not None and not st.no_fringe:
        wn_u_p         = st.fft_info['wn_u']
        peaks_sorted_p = st.fft_info.get('peaks_sorted', np.array([], dtype=int))
        n_pts_p        = len(wn_u_p)
        wn_raw         = 1.0 / wl
        sort_idx       = np.argsort(wn_raw)
        st.raw_u       = np.interp(wn_u_p, wn_raw[sort_idx], st.raw[sort_idx])
        n_peaks        = min(len(peaks_sorted_p), 10)
        spectral_colors = plt.cm.rainbow(np.linspace(0, 1, max(n_peaks, 1)))
        for rank, pidx in enumerate(peaks_sorted_p[:10], start=1):
            nt_i    = st.fft_info['freqs'][pidx] / 2.0
            amp_i   = 4.0 * st.fft_info['fft_amp'][pidx] / n_pts_p * np.mean(st.raw_u)
            color_i = spectral_colors[rank - 1]
            phase_i = float(np.angle(st.fft_info['fft_complex'][pidx]))
            st.peak_waves.append((rank, color_i, nt_i, amp_i, phase_i, wn_u_p[0]))
    st.color1 = st.peak_waves[0][1] if st.peak_waves else None

    # Wide/full FFT sine params for Row 0 overlays
    st.nt_w = st.amp_w = st.phi_w = st.wn0_w = None
    st.nt_f = st.amp_f = st.phi_f = st.wn0_f = None
    if st.fft_info is not None and not st.no_fringe:
        wn_raw    = 1.0 / wl
        sort_idx  = np.argsort(wn_raw)
        fft_w = st.fft_info.get('fft_wide')
        if fft_w and fft_w.get('nt_est') and fft_w.get('fisher_pv', 1.0) <= FRINGE_PVALUE_MAX:
            st.nt_w  = fft_w['nt_est']
            raw_w    = np.interp(fft_w['wn_u'], wn_raw[sort_idx], st.raw[sort_idx])
            st.amp_w = fft_w['peak_amp'] * float(np.mean(raw_w))
            st.phi_w = fft_w.get('peak_phase', 0.0)
            st.wn0_w = fft_w['wn_u'][0]
        # Full overlay rides along with the narrow one: this block is already
        # gated on `not st.no_fringe` (the narrow p-value), so don't re-gate on
        # the full-range FFT's own p-value — it almost always fails (broadband
        # lamp residual swamps any single peak) and would silently drop "FFT full".
        fft_f = st.fft_info.get('fft_full')
        if fft_f and fft_f.get('nt_est'):
            st.nt_f  = fft_f['nt_est']
            raw_f    = np.interp(fft_f['wn_u'], wn_raw[sort_idx], st.raw[sort_idx])
            st.amp_f = fft_f['peak_amp'] * float(np.mean(raw_f))
            st.phi_f = fft_f.get('peak_phase', 0.0)
            st.wn0_f = fft_f['wn_u'][0]

    # Model fits
    st.fc  = f.get('cauchy')        if not st.no_fringe else None
    st.fl  = f.get('linear_n')      if not st.no_fringe else None
    st.fw  = f.get('constant_n_cw') if not st.no_fringe else None
    st.fs  = f.get('sellmeier')     if not st.no_fringe else None
    st.fdm = f.get('demod')         if not st.no_fringe else None

    # Coherence-window masks
    wn_wl = 1.0 / wl
    def _make_cw_mask(lo_nm1, hi_nm1):
        mask = np.ones(len(wl), dtype=bool)
        if lo_nm1 is not None:
            mask &= (wn_wl >= lo_nm1)
        if hi_nm1 is not None:
            mask &= (wn_wl <= hi_nm1)
        def _cw(arr):
            out = arr.astype(float).copy()
            out[~mask] = np.nan
            return out
        return _cw
    st.cw_full   = _make_cw_mask(FULL_WN_LO, FULL_WN_CAP)
    st.cw_wide   = _make_cw_mask(WIDE_LO, WIDE_HI)
    st.cw_narrow = _make_cw_mask(1.0 / FIT_WL_MAX_NM, 1.0 / FIT_WL_MIN_NM)
    st.cw_fine   = _make_cw_mask(FINE_WN_LO, FINE_WN_HI)

    st.active_model_colors = []
    if st.fc: st.active_model_colors.append('darkorange')
    if st.fl: st.active_model_colors.append('seagreen')
    if st.fw: st.active_model_colors.append('darkred')
    if st.fs: st.active_model_colors.append('magenta')

    # Row 1 / 1b shared normalised signal
    st.raw_mean = float(np.mean(st.raw_u)) if st.raw_u is not None else float(np.mean(st.raw))
    st.norm_u_full  = st.fft_info.get('norm_u_full')  if st.fft_info is not None else None
    st.wn_u_full    = st.fft_info.get('wn_u_full')    if st.fft_info is not None else None
    st.trend_u_full = st.fft_info.get('trend_u_full') if st.fft_info is not None else None
    if st.norm_u_full is not None and st.wn_u_full is not None:
        st.wn_u_full_cm = st.wn_u_full * 1e7
        st.raw_c        = st.norm_u_full
    else:
        _mx, _ = find_peaks( st.raw, distance=30)
        _mn, _ = find_peaks(-st.raw, distance=30)
        if len(_mx) >= 2 and len(_mn) >= 2:
            _up = np.interp(wl, wl[_mx], st.raw[_mx])
            _lo = np.interp(wl, wl[_mn], st.raw[_mn])
            signal_midline = (_up + _lo) / 2.0
        else:
            signal_midline = np.full_like(st.raw, np.mean(st.raw))
        st.wn_u_full_cm = st.wn_full_cm
        st.raw_c        = (st.raw - signal_midline) / st.raw_mean

    # Per-model normalised fringe traces for Row 1 / 1b
    st.fringe_c_norm = st.fringe_l_norm = st.fringe_w_norm = st.fringe_s_norm = None
    if st.fft_info is not None and 'notch_baseline' in st.fft_info:
        _norm_denom = st.fft_info['notch_baseline']
    elif st.trend_u_full is not None:
        _norm_denom = np.clip(st.trend_u_full, 1e-6, None)
    else:
        _norm_denom = None
    if st.norm_u_full is not None and st.wn_u_full is not None and _norm_denom is not None:
        _sidx  = np.argsort(1.0 / wl)
        _wn_wl_s = (1.0 / wl)[_sidx]
        st.fringe_c_norm = np.interp(st.wn_u_full, _wn_wl_s, st.fc['fringe'][_sidx]) / _norm_denom if st.fc else None
        st.fringe_l_norm = np.interp(st.wn_u_full, _wn_wl_s, st.fl['fringe'][_sidx]) / _norm_denom if st.fl else None
        st.fringe_w_norm = np.interp(st.wn_u_full, _wn_wl_s, st.fw['fringe'][_sidx]) / _norm_denom if st.fw else None
        st.fringe_s_norm = np.interp(st.wn_u_full, _wn_wl_s, st.fs['fringe'][_sidx]) / _norm_denom if st.fs else None
    else:
        st.fringe_c_norm = st.fc['fringe'] / st.raw_mean if st.fc else None
        st.fringe_l_norm = st.fl['fringe'] / st.raw_mean if st.fl else None
        st.fringe_w_norm = st.fw['fringe'] / st.raw_mean if st.fw else None
        st.fringe_s_norm = st.fs['fringe'] / st.raw_mean if st.fs else None

    st.cw_spans = []
    if st.fc and 'wn_fit_lo' in st.fc and 'wn_fit_hi' in st.fc:
        st.cw_spans.append((st.fc['wn_fit_lo'] * 1e7, st.fc['wn_fit_hi'] * 1e7, 'darkorange', 'Cauchy CW'))
    if st.fl and 'wn_fit_lo' in st.fl and 'wn_fit_hi' in st.fl:
        st.cw_spans.append((st.fl['wn_fit_lo'] * 1e7, st.fl['wn_fit_hi'] * 1e7, 'seagreen', 'LinearN CW'))
    if st.fw and 'wn_fit_lo' in st.fw and 'wn_fit_hi' in st.fw:
        st.cw_spans.append((st.fw['wn_fit_lo'] * 1e7, st.fw['wn_fit_hi'] * 1e7, 'darkred', 'ConstantN CW'))
    if st.fs and 'wn_fit_lo' in st.fs and 'wn_fit_hi' in st.fs:
        st.cw_spans.append((st.fs['wn_fit_lo'] * 1e7, st.fs['wn_fit_hi'] * 1e7, 'magenta', 'Sellmeier CW'))

    st.sine1_c = None
    if st.peak_waves and st.wn_u_full is not None:
        _, _color1, nt1, amp1, phi1, wn0_narrow = st.peak_waves[0]
        st.sine1_c = (amp1 / st.raw_mean) * np.cos(
            4.0 * np.pi * nt1 * st.wn_u_full + phi1
            - 4.0 * np.pi * nt1 * wn0_narrow)

    return st


def _underline_text(ax, txt, drop_frac=0.18):
    """Draw an underline beneath a Text artist.

    Mathtext has no ``\\underline`` (that needs a LaTeX install). We can't
    measure the text at call time — the axes limits aren't final yet (x-lim is
    set later, y autoscales at draw) — so converting a bbox to data coords now
    would freeze the line in stale coordinates. Instead we (re)position the line
    on every draw from the text's actual rendered extent, when limits are final,
    and store it in *data* coordinates (transData) so it survives the
    ``bbox_inches='tight'`` crop the saves apply, exactly as the text does."""
    fig = ax.figure
    line, = ax.plot([], [], color=txt.get_color(),
                    lw=0.1 * txt.get_fontsize(),
                    clip_on=False, zorder=txt.get_zorder(),
                    solid_capstyle='butt')
    cid = None

    def _place(_event=None):
        # Once the text/line have been removed (e.g. an interactive ax.clear() in the
        # --FFT-GUI redraw), txt.figure is None and get_window_extent would crash on
        # fig.dpi. Disconnect this stale draw callback so it doesn't accumulate or fire.
        if txt.figure is None or line.figure is None:
            if cid is not None:
                fig.canvas.mpl_disconnect(cid)
            return
        rend = fig.canvas.get_renderer()
        bb = txt.get_window_extent(renderer=rend)
        yb = bb.y0 - drop_frac * bb.height
        inv = ax.transData.inverted()
        (x0, y0d) = inv.transform((bb.x0, yb))
        (x1, _y1) = inv.transform((bb.x1, yb))
        line.set_data([x0, x1], [y0d, y0d])

    cid = fig.canvas.mpl_connect('draw_event', _place)
    return line


def _row_top_axis(ax, shade=True, fscale=1.0):
    """Standard wavelength-on-top secondary axis + yellow visible-band shading.

    `shade=False` skips the yellow visible-band axvspan (used for publish row0)."""
    if shade:
        ax.axvspan(1e7 / 800.0, 1e7 / 600.0, alpha=0.80, color='lightyellow', zorder=0)
    _ax_top = ax.secondary_xaxis('top',
                                 functions=(lambda x: 1e7 / x, lambda x: 1e7 / x))
    _ax_top.set_xlabel('Wavelength (nm)', fontsize=7 * fscale)
    _ax_top.tick_params(labelsize=6 * fscale, direction='in', which='both')


def _draw_signals(ax, st):
    """Standalone Row 0 baseline-signals view: dark + noise floor + raw + raw-dark."""
    _row_top_axis(ax)
    if st.fit_failed:
        ax.text(0.5, 0.5, 'fit failed', transform=ax.transAxes,
                ha='center', va='center', color='red')
        return
    wn_full_cm     = st.wn_full_cm
    raw            = st.raw
    f              = st.f_dict
    dark_arr       = f.get('dark')
    nf             = f.get('noise_floor')
    raw_minus_dark = f.get('raw_minus_dark')
    if dark_arr is not None:
        ax.plot(wn_full_cm, dark_arr, color='darkblue', lw=0.3,
                label='dark', zorder=4)
    if nf is not None:
        ax.fill_between(wn_full_cm, 0, nf, color='darkblue', alpha=0.2,
                        label='noise floor', zorder=3)
    ax.plot(wn_full_cm, raw, color='steelblue', lw=0.3,
            label='raw', zorder=5)
    if raw_minus_dark is not None:
        ax.plot(wn_full_cm, raw_minus_dark, color='teal', lw=0.3, alpha=0.7,
                label='$\\Delta$(raw, dark)', zorder=5)
    for _wl_nm, _col in [(580, '#FFC200'), (640, '#FF2000'),
                         (766, 'darkred'), (905, '#550000')]:
        ax.axvline(1e7 / _wl_nm, color=_col, lw=1.0, ls='--', zorder=1)
        ax.text(1e7 / _wl_nm + 40, 0.995, str(_wl_nm),
                transform=ax.get_xaxis_transform(),
                fontsize=5.5, color=_col, ha='left', va='top', clip_on=True)
    ax.set_title(st.label, fontsize=9)
    ax.set_xlabel('Wavenumber  (cm⁻¹)', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6, loc='upper right', ncol=1)


def _draw_row0(ax_sig, st, method_tag, show_demodv=False, publish=False, dump_path=None,
               legend=True, show_sweep=True, tiers=True, show_clean=True):
    """Row 0: raw signal + FFT/notch/dispersion/multiscale cascade overlays.

    `tiers=False` (the GUI's default flat view): draw ONLY raw + the FFT-filtered spectrum, both at
    true intensity (NO vertical offsets), so the y-axis reads real values. `tiers=True` restores the
    offset waterfall (FFT cosine-fit residuals, notch/sweep, dispersion cascade). Batch/publish
    renders keep the default tiers=True.

    `publish` modes:
      False        — full content, x-axis 9000–26500 (default).
      'regular'    — clipped to 9000–21500, multiscale curves/dots hidden.
      'multiscale' — clipped to 9000–21500, only multiscale curves/dots shown.

    `dump_path`: when set (non-publish), the actual plotted curves (raw, ConstantN model
    I_clean per window, multiscale per-window I_clean, notch curves) are written to this CSV
    on the same wavenumber grid as the black raw curve — no offsets, no reconstruction."""
    _fscale = 1.5 if publish else 1.0    # bump all fonts in the publish renders
    _lbl_fs = 6 * _fscale                # font size for the stacked-sweep value tags
    _chw    = 0.6 * _lbl_fs              # ~avg char width (pt) for title alignment
    _gap    = 3 + 2 * _chw               # gap right of curves: base + ~2 chars over
    _row_top_axis(ax_sig, shade=not publish, fscale=_fscale)
    if st.fit_failed:
        ax_sig.text(0.5, 0.5, 'fit failed', transform=ax_sig.transAxes,
                    ha='center', va='center', color='red')
        return

    wl         = st.wl
    wn_full_cm = st.wn_full_cm
    raw        = st.raw
    fft_info   = st.fft_info
    no_fringe  = st.no_fringe
    peak_waves = st.peak_waves
    fc, fl, fw, fs, fdm = st.fc, st.fl, st.fw, st.fs, st.fdm
    cw_full, cw_wide, cw_narrow, cw_fine = st.cw_full, st.cw_wide, st.cw_narrow, st.cw_fine
    nt_f, amp_f, phi_f, wn0_f = st.nt_f, st.amp_f, st.phi_f, st.wn0_f

    # Optional export of the exact plotted curves (raw + each defringe) for direct inspection.
    _dump = ({'Wavenumber_cm': np.asarray(wn_full_cm), 'raw': np.asarray(raw)}
             if (dump_path and not publish and not no_fringe) else None)

    ptp        = np.ptp(raw)
    inner_step = 0.10 * ptp
    outer_step = 0.35 * ptp
    # Curves are plotted out to wn_full_cm.max(), but their meaningful content
    # ends at the full limit; the stacked-sweep labels are placed just right of
    # it (the publish frame extends past it to leave room). Anchor on the
    # nearest sample at-or-below the limit: cw_full NaNs everything above
    # FULL_WN_CAP (=21500), so the plain argmin-nearest index can land just
    # above the cap → NaN label y → labels silently dropped (see Boba vs Chewy).
    _full_lim_cm = 21500.0
    _at_or_below = np.flatnonzero(wn_full_cm <= _full_lim_cm)
    _idx_full = (int(_at_or_below[np.argmax(wn_full_cm[_at_or_below])])
                 if _at_or_below.size
                 else int(np.argmin(np.abs(wn_full_cm - _full_lim_cm))))
    y = 0.0
    _raw_lbl = ['raw']

    def _raw_label():
        return _raw_lbl.pop() if _raw_lbl else '_'

    _show_other      = publish != 'multiscale'
    _show_multiscale = publish != 'regular'

    # Bottom fallback: when no fringes were detected, the FFT/fitting/sweep
    # blocks below are all skipped, leaving Row 0 empty. Show dark + raw +
    # noise-floor diagnostics at y=0 in that case.
    if no_fringe and _show_other:
        f_dict = st.f_dict
        label = st.label
        dark_arr = f_dict.get('dark')
        if dark_arr is not None:
            ax_sig.plot(wn_full_cm, dark_arr, color='darkblue', lw=0.3, label='dark', zorder=4)
        nf = f_dict.get('noise_floor')
        if nf is not None and label == 'Sample':
            ax_sig.fill_between(wn_full_cm, 0, nf, color='darkblue', alpha=0.2,
                                label='noise floor', zorder=3)
        ax_sig.plot(wn_full_cm, raw, color='steelblue', lw=0.3, label='raw', zorder=5)
        raw_minus_dark = f_dict.get('raw_minus_dark')
        if raw_minus_dark is not None and label == 'Sample':
            ax_sig.plot(wn_full_cm, raw_minus_dark, color='teal', lw=0.3,
                        label='$\\Delta$(raw, dark)', zorder=5, alpha=0.7)

    # Flat view (GUI default): raw + the FFT-filtered spectrum, both at TRUE intensity (no offset),
    # so the y-axis reads real values. The offset tier blocks below are all gated on `tiers`, so
    # flat mode draws just these two curves and then falls through to the common axis setup (title,
    # xlabel, xlim, legend) at the bottom. The no_fringe fallback above already handled the
    # fringe-free case (raw/dark only); nothing more to draw there.
    if not tiers and _show_other and not no_fringe:
        # raw (black) then the FFT-filtered (red) ON TOP. The caller only sets show_clean when
        # something is actually filtered, so the red curve genuinely differs from raw and won't just
        # hide it — drawing it in front is correct.
        ax_sig.plot(wn_full_cm, raw, color='black', lw=0.3, label='raw', zorder=4)
        _I_notch_flat = fft_info.get('I_notch_1x') if fft_info is not None else None
        if _I_notch_flat is not None and show_clean:
            ax_sig.plot(wn_full_cm, cw_full(np.asarray(_I_notch_flat)),
                        color='#FF2020', lw=0.5, label='FFT filtered', zorder=5)

    # FFT overlays (bottom→top: narrow, full; topmost black raw lands at y=0)
    if tiers and peak_waves and _show_other:
        _, color1, nt1, amp1, phi1, wn0_narrow = peak_waves[0]
        sine_narrow = amp1 * np.cos(4.0 * np.pi * nt1 / wl + phi1 - 4.0 * np.pi * nt1 * wn0_narrow)
        has_full = (nt_f is not None)
        y_raw = y
        y_full = y_raw - inner_step if has_full else None
        y_narr = (y_full if has_full else y_raw) - inner_step
        ax_sig.plot(wn_full_cm, cw_narrow(raw - sine_narrow) + y_narr, color=color1, lw=0.3,
                    label=f'$\\Delta$(raw, cosine fit)  n*t={nt1/1000:.1f} µm')
        if has_full:
            sine_full = amp_f * np.cos(4.0 * np.pi * nt_f / wl + phi_f - 4.0 * np.pi * nt_f * wn0_f)
            ax_sig.plot(wn_full_cm, cw_full(raw - sine_full) + y_full, color=color1, lw=0.3, alpha=0.4,
                        label=f'$\\Delta$(raw, cosine fit)  n*t={nt_f/1000:.1f} µm')
        ax_sig.plot(wn_full_cm, raw + y_raw, color='black', lw=0.2, label=_raw_label())
        y = y_raw

    # Notch-cleaned overlay.
    #  * GUI (show_sweep=False): draw ONLY the actual notch-cleaned spectrum, taken straight from
    #    fft_info['I_notch_1x'] (computed once in compute_channel_fit with the real notch
    #    centres/widths AND the low-pass) — no width sweep is run or consulted.
    #  * Batch (show_sweep=True): the full 0.2×…1× width-sweep stack below (diagnostic).
    sweep = fft_info.get('notch_sweep') if fft_info is not None else None
    _I_notch = fft_info.get('I_notch_1x') if fft_info is not None else None
    if tiers and _I_notch is not None and _show_other and not show_sweep:
        y_clean = y + outer_step
        if show_clean:
            ax_sig.plot(wn_full_cm, cw_full(np.asarray(_I_notch)) + y_clean,
                        color='#FF2020', lw=0.4, label='FFT filtered')
        y_raw_top = y_clean + inner_step
        ax_sig.plot(wn_full_cm, raw + y_raw_top, color='black', lw=0.2, label=_raw_label())
        y = y_raw_top
    if tiers and sweep is not None and 'I_clean_wl' in sweep and _show_other and show_sweep:
        sweep_wf = sweep['width_fracs']
        sweep_I  = sweep['I_clean_wl']
        n_sw = len(sweep_wf)
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.transforms import offset_copy
        _pr_cmap = LinearSegmentedColormap.from_list('pr', ['#7B2FBE', '#FF2020'], N=n_sw)
        sweep_colors = [_pr_cmap(i / max(n_sw - 1, 1)) for i in range(n_sw)]
        # Per-curve value tags (black) sit just right of where the curves end (the full limit),
        # level with each curve's height there. Right-justified to a shared column edge so the
        # units line up regardless of digit count; the title shares that same right edge.
        _wf_labels = sweep['labels']       # '±N µm' (absolute) or 'N×' (cascade factors)
        _wf_col_trans = offset_copy(
            ax_sig.transData, fig=ax_sig.figure,
            x=_gap + max((len(p) for p in _wf_labels), default=0) * _chw, y=0,
            units='points')
        for j in range(n_sw):
            y_j = y + outer_step + (n_sw - 1 - j) * inner_step
            _cwv = cw_full(sweep_I[j])
            ax_sig.plot(wn_full_cm, _cwv + y_j,
                        color=sweep_colors[j], lw=0.3,
                        label=f'notch width {_wf_labels[j]}')
            ax_sig.text(_full_lim_cm, y_j + _cwv[_idx_full],
                        _wf_labels[j],
                        transform=_wf_col_trans,
                        color='black',
                        fontsize=_lbl_fs, ha='right', va='center',
                        clip_on=False, zorder=6)
        # Column title — right edge aligned with the number column, raised one
        # tier above the top curve so it clears the black raw line.
        _wf_ttl = ax_sig.text(_full_lim_cm,
                    y + outer_step + (n_sw - 1) * inner_step + 2.5 * inner_step,
                    ('Notch width (× set)' if sweep.get('factors') is not None
                     else 'Notch half-width (±µm)'),
                    transform=_wf_col_trans,
                    color='black', fontsize=_lbl_fs, ha='right', va='bottom',
                    clip_on=False, zorder=6)
        _underline_text(ax_sig, _wf_ttl)
        y_raw_top = y + outer_step + n_sw * inner_step
        ax_sig.plot(wn_full_cm, raw + y_raw_top, color='black', lw=0.2, label=_raw_label())
        y = y_raw_top

    # Dispersion model cascades — bottom→top: fine (primary), narrow, full
    def _fine_label(model, d, fallback_key):
        nt = d.get('nt_um_fine')
        if nt is None:
            nt = d.get(fallback_key, 0)
        return f'{model} fine  n*t={nt:.1f} µm'

    for mdl, mcol, mname in [(fw, 'darkred',    'ConstantN'),
                              (fl, 'seagreen',   'LinearN'),
                              (fc, 'darkorange', 'Cauchy'),
                              (fs, 'magenta',    'Sellmeier')]:
        if not tiers or not mdl or not _show_other:
            continue
        # Build tiers bottom-up; missing ranges collapse so there's no gap.
        tiers = []
        if mdl.get('I_clean_fine') is not None:
            tiers.append((cw_fine(mdl['I_clean_fine']), 0.5, 1.0,
                          _fine_label(mname, mdl, 'nt_um_wide')))
        if mdl.get('I_clean_narrow') is not None:
            tiers.append((cw_narrow(mdl['I_clean_narrow']), 0.3, 0.55,
                          f'{mname} narrow  n*t={mdl["nt_um_narrow"]:.1f} µm'))
        if mdl.get('I_clean_full') is not None:
            tiers.append((cw_full(mdl['I_clean_full']), 0.3, 0.25,
                          f'{mname} full  n*t={mdl["nt_um_full"]:.1f} µm'))
        for _i, (_data, _lw, _alpha, _label) in enumerate(tiers):
            _y_tier = y + outer_step + _i * inner_step
            ax_sig.plot(wn_full_cm, _data + _y_tier,
                        color=mcol, lw=_lw, alpha=_alpha, label=_label)
        y_raw = y + outer_step + len(tiers) * inner_step
        ax_sig.plot(wn_full_cm, raw + y_raw, color='black', lw=0.2, label=_raw_label())
        y = y_raw

        # Band-integrated amplitude overlay on the ConstantN FINE tier (idea 1). Rebuilt at
        # the band-integrated index n_band = fresnel_n_from_V(V_band) — same construction as
        # the multiscale tier: its OWN Fresnel envelope V_wl = fresnel_V(n_band, wl) and the
        # fine fit's phase (nt+φ₀). So both the amplitude AND n match the band integral (and
        # the title label). The difference from the red fine tier is then the real, intended
        # one (amplitude + the n_band envelope), not an artifact.
        _ba = (fft_info or {}).get('band_amp') if mname == 'ConstantN' else None
        if (_ba and mdl.get('I_clean_fine') is not None and tiers
                and mdl.get('nt_um_fine') is not None):
            _Vb = float(_ba.get('V_band_fine', _ba.get('V_band', 0.0)))
            _nb = float(fresnel_n_from_V(min(_Vb, 0.9999),
                                         1.0 / (0.5 * (FINE_WN_LO + FINE_WN_HI))))
            _nt_b_nm = float(mdl['nt_um_fine']) * 1000.0
            _t_b = _nt_b_nm / max(_nb, 1e-6)
            _Vwl_b = fresnel_V(_nb, wl)
            _phase_b = 4.0 * np.pi * _nb * _t_b / wl + float(mdl.get('phi0_fine', 0.0) or 0.0)
            _Iclean_b = raw / np.clip(1.0 + _Vwl_b * np.cos(_phase_b), 0.02, None)
            _y_fine = y_raw - len(tiers) * inner_step              # fine tier is tiers[0]
            ax_sig.plot(wn_full_cm, cw_fine(_Iclean_b) + _y_fine,
                        color='royalblue', lw=0.5, alpha=0.9,
                        label=f'ConstantN band-int (fine)  V={_Vb:.4f}')

    # Dispersion + DemodV (optional)
    if tiers and fdm and show_demodv and _show_other:
        y_w = y + outer_step
        if fdm.get('I_clean_constant') is not None:
            ax_sig.plot(wn_full_cm, cw_full(fdm['I_clean_constant']) + y_w, color='darkred', lw=0.3,
                        label=f'ConstantN+DemodV  n*t={fdm["nt_constant"]:.1f} µm')
            y_w += inner_step
        if fdm.get('I_clean_linear') is not None:
            ax_sig.plot(wn_full_cm, cw_full(fdm['I_clean_linear']) + y_w, color='seagreen', lw=0.3,
                        label=f'LinearN+DemodV  n*t={fdm["nt_linear"]:.1f} µm')
            y_w += inner_step
        if fdm.get('I_clean_cauchy') is not None:
            ax_sig.plot(wn_full_cm, cw_full(fdm['I_clean_cauchy']) + y_w, color='darkorange', lw=0.3,
                        label=f'Cauchy+DemodV  n*t={fdm["nt_cauchy"]:.1f} µm')
            y_w += inner_step
        ax_sig.plot(wn_full_cm, raw + y_w, color='black', lw=0.2, label=_raw_label())
        y = y_w

    # Multiscale window-defringed overlay
    fmsv = st.f_dict.get('multiscale')
    if tiers and fmsv and not no_fringe and _show_multiscale:
        msv_model_colors = {'constant_n': 'darkred', 'cauchy': 'darkorange',
                            'linear_n': 'seagreen', 'sellmeier': 'magenta',
                            'band_integral': 'royalblue'}   # integration-V second tier
        # Window-width value tags (black) sit just right of where the curves
        # end (the full limit), level with the raw signal there.
        from matplotlib.transforms import offset_copy
        _msv_lbl_trans = offset_copy(ax_sig.transData,
                                     fig=ax_sig.figure, x=_gap, y=0, units='points')
        _msv_any = False
        _msv_strs = []
        for msv_model_name, msv_data in fmsv.items():
            if msv_data is None or len(msv_data.get('widths_cm', [])) == 0:
                continue
            pw_keys = sorted(msv_data['per_window'].keys())
            if not pw_keys:
                continue
            msv_color = msv_model_colors.get(msv_model_name, 'gray')
            for wi, pw_width in enumerate(pw_keys):
                pw = msv_data['per_window'][pw_width]
                if len(pw) < 2:
                    continue
                y_tier = y + outer_step + wi * inner_step * 0.75
                for wr in pw:
                    wn_lo_cm = wr.get('wn_lo_cm')
                    wn_hi_cm = wr.get('wn_hi_cm')
                    if wn_lo_cm is None or wn_hi_cm is None:
                        continue
                    w_mask = (wn_full_cm >= wn_lo_cm) & (wn_full_cm <= wn_hi_cm)
                    if w_mask.sum() < 5:
                        continue
                    wl_seg  = wl[w_mask]
                    raw_seg = raw[w_mask]
                    n_seg = _msv_n_from_wl(wr, wl_seg)
                    nt_nm = float(wr['nt']) * 1000.0
                    t_seg = nt_nm / max(float(np.mean(n_seg)), 1e-6)
                    V_seg = fresnel_V(n_seg, wl_seg)
                    phi_seg = 4.0 * np.pi * n_seg * t_seg / wl_seg + wr.get('phi0', 0.0)
                    denom = np.clip(1.0 + V_seg * np.cos(phi_seg), 0.02, None)  # fundamental only
                    I_laun = raw_seg / denom
                    fringe_seg = raw_seg - I_laun     # the removed fundamental fringe
                    I_clean_seg = I_laun
                    if _dump is not None and msv_model_name == 'constant_n':
                        _k = f'multiscale_{pw_width:.0f}cm'
                        _a = _dump.get(_k)
                        if _a is None:
                            _a = np.full(len(wl), np.nan); _dump[_k] = _a
                        _a[w_mask] = I_clean_seg
                    wn_seg_cm = wn_full_cm[w_mask]
                    alpha_val = 0.3 + 0.5 * wi / max(len(pw_keys) - 1, 1)
                    ax_sig.plot(wn_seg_cm, I_clean_seg + y_tier,
                                color=msv_color, lw=0.3, alpha=alpha_val,
                                label='_')
                    ax_sig.plot(wn_seg_cm[0], float(I_clean_seg[0] + y_tier),
                                'o', color=msv_color, markersize=1.5,
                                alpha=0.9, zorder=5, label='_')
                    ax_sig.plot(wn_seg_cm[-1], float(I_clean_seg[-1] + y_tier),
                                'o', color=msv_color, markersize=1.5,
                                alpha=0.9, zorder=5, label='_')
                # Per-tier value tag: window width, just right of where the
                # curves end, level with the raw signal at the full limit.
                _msv_lbl = f'{pw_width:.0f}'
                _msv_strs.append(_msv_lbl)
                ax_sig.text(_full_lim_cm, y_tier + raw[_idx_full],
                            _msv_lbl,
                            transform=_msv_lbl_trans,
                            color='black',
                            fontsize=_lbl_fs, ha='left', va='center',
                            clip_on=False, zorder=6)
                _msv_any = True
            y = y_tier + inner_step * 0.75
            ax_sig.plot(wn_full_cm, raw + y, color='black', lw=0.2, label=_raw_label())
        # Column title — right edge aligned with the number column, raised one
        # tier so it clears the black raw curve.
        if _msv_any:
            _msv_ttl_trans = offset_copy(
                ax_sig.transData, fig=ax_sig.figure,
                x=_gap + max((len(s) for s in _msv_strs), default=0) * _chw, y=0,
                units='points')
            _msv_ttl = ax_sig.text(_full_lim_cm, y + 1.25 * inner_step,
                        'Window width (cm⁻¹)',
                        transform=_msv_ttl_trans, color='black',
                        fontsize=_lbl_fs, ha='right', va='bottom',
                        clip_on=False, zorder=6)
            _underline_text(ax_sig, _msv_ttl)
    # Vertical wavelength reference lines
    if not publish:
        for _wl_nm, _col in [(580, '#FFC200'), (640, '#FF2000'), (766, 'darkred'), (905, '#550000')]:
            ax_sig.axvline(1e7 / _wl_nm, color=_col, lw=1.0, ls='--', zorder=1)
            ax_sig.text(1e7 / _wl_nm + 40, 0.995, str(_wl_nm),
                        transform=ax_sig.get_xaxis_transform(),
                        fontsize=5.5, color=_col, ha='left', va='top', clip_on=True)

    # Title — dynamically aligned columns: label, n̄, t, n̄*t, p1, p2, n∈
    label = st.label
    if publish:
        pass
    elif not no_fringe:
        _nb = r'$\bar{n}$'                    # mathtext n̄
        def _pick(d, key_fine, key_wide, default=0):
            v = d.get(key_fine)
            if v is not None:
                return v
            return d.get(key_wide, default)
        _trows = []
        if fc:
            _A_c = _pick(fc, 'A_fine', 'A')
            _B_c = _pick(fc, 'B_fine', 'B')
            _nrange_c = ''
            _lo_c = 1.0 / fc['wn_fit_hi'] if fc.get('wn_fit_hi') else None
            _hi_c = 1.0 / fc['wn_fit_lo'] if fc.get('wn_fit_lo') else None
            if _lo_c is not None and _hi_c is not None:
                _n_c_lo = _A_c + _B_c / _lo_c ** 2
                _n_c_hi = _A_c + _B_c / _hi_c ** 2
                _nrange_c = f"n∈[{min(_n_c_lo,_n_c_hi):.4f}–{max(_n_c_lo,_n_c_hi):.4f}]"
            _phi0_c = f"φ0={_pick(fc, 'phi0_fine', 'phi0_wide', 0):.2f}" if FIT_PHI0 else ''
            _trows.append(('Cauchy:', _pick(fc, 'n_mean_fine', 'n_mean_wide'),
                           _pick(fc, 't_um_fine', 't_um_wide'),
                           _pick(fc, 'nt_um_fine', 'nt_um_wide'),
                           'A', f'{_A_c:.4f}', 'B', f'{_B_c:.0f}', _phi0_c, _nrange_c))
        if fl:
            _n0_l = _pick(fl, 'n0_fine', 'n0_wide', None)
            _n1_l = _pick(fl, 'n1_fine', 'n1_wide', None)
            _nrange_l = ''
            _lo_l = 1.0 / fl['wn_fit_hi'] if fl.get('wn_fit_hi') else None
            _hi_l = 1.0 / fl['wn_fit_lo'] if fl.get('wn_fit_lo') else None
            if _n0_l is not None and _n1_l is not None \
                    and _lo_l is not None and _hi_l is not None:
                _n_l_lo = _n0_l + _n1_l * _lo_l
                _n_l_hi = _n0_l + _n1_l * _hi_l
                _nrange_l = f"n∈[{min(_n_l_lo,_n_l_hi):.4f}–{max(_n_l_lo,_n_l_hi):.4f}]"
            _n0_str = f"{_n0_l:.4f}" if _n0_l is not None else "?"
            _n1_str = f"{_n1_l:+.2e}/nm" if _n1_l is not None else "?"
            _phi0_l = f"φ0={_pick(fl, 'phi0_fine', 'phi0_wide', 0):.2f}" if FIT_PHI0 else ''
            _trows.append(('LinearN:', _pick(fl, 'n_mean_fine', 'n_mean_wide'),
                           _pick(fl, 't_um_fine', 't_um_wide'),
                           _pick(fl, 'nt_um_fine', 'nt_um_wide'),
                           'n0', _n0_str, 'n1', _n1_str, _phi0_l, _nrange_l))
        if fs:
            _B1_s, _C1_s = fs.get('B1', 0), fs.get('C1', 0)
            _B2_s, _C2_s = fs.get('B2', 0), fs.get('C2', 0)
            _nrange_s = ''
            _lo_s = 1.0 / fs['wn_fit_hi'] if fs.get('wn_fit_hi') else None
            _hi_s = 1.0 / fs['wn_fit_lo'] if fs.get('wn_fit_lo') else None
            if _lo_s is not None and _hi_s is not None:
                def _sell_n(wl_nm):
                    wl2 = wl_nm ** 2
                    return np.sqrt(max(1.0 + _B1_s * wl2 / (wl2 - _C1_s) + _B2_s * wl2 / (wl2 - _C2_s), 1.0))
                _n_s_lo = _sell_n(_lo_s)
                _n_s_hi = _sell_n(_hi_s)
                _nrange_s = f"n∈[{min(_n_s_lo,_n_s_hi):.4f}–{max(_n_s_lo,_n_s_hi):.4f}]"
            _phi0_s = f"φ0={_pick(fs, 'phi0_fine', 'phi0_wide', 0):.2f}" if FIT_PHI0 else ''
            _trows.append(('Sellmeier:', _pick(fs, 'n_mean_fine', 'n_mean_wide'),
                           _pick(fs, 't_um_fine', 't_um_wide'),
                           _pick(fs, 'nt_um_fine', 'nt_um_wide'),
                           'B1', f'{_B1_s:.4f}', 'C1', f'{_C1_s:.0f}', _phi0_s, _nrange_s))
        if fw:
            _cw_scales = []
            if fw.get('n_mean_fine') is not None:
                _cw_scales.append(('fine',   'n_mean_fine',   't_um_fine',   'nt_um_fine',   'phi0_fine'))
            if fw.get('n_mean_narrow') is not None:
                _cw_scales.append(('narrow', 'n_mean_narrow', 't_um_narrow', 'nt_um_narrow', 'phi0_narrow'))
            if not _cw_scales:
                _cw_scales.append(('wide', 'n_mean_wide', 't_um_wide', 'nt_um_wide', 'phi0_wide'))
            def _scale_range_cm(_scale):
                """Wavenumber window (cm⁻¹) for a fit scale, for the row label."""
                if _scale == 'fine':
                    return f'{FINE_WN_LO*1e7:.0f}-{FINE_WN_HI*1e7:.0f} cm⁻¹'
                if _scale == 'narrow':
                    return f'{1e7/FIT_WL_MAX_NM:.0f}-{1e7/FIT_WL_MIN_NM:.0f} cm⁻¹'
                # full/wide: prefer the model's actual fit window; else the full-spectrum cap.
                _lo = fw.get('wn_fit_lo'); _hi = fw.get('wn_fit_hi')
                if _lo and _hi:
                    return f'{min(_lo,_hi)*1e7:.0f}-{max(_lo,_hi)*1e7:.0f} cm⁻¹'
                _fl = FULL_WN_LO*1e7 if FULL_WN_LO else 9000.0
                return f'{_fl:.0f}-{FULL_WN_CAP*1e7:.0f} cm⁻¹'
            for _scale, _nk, _tk, _ntk, _pk in _cw_scales:
                _phi0_w = f"φ0={fw.get(_pk, 0):.2f}" if FIT_PHI0 else ''
                _trows.append((f'cos-fit  ({_scale_range_cm(_scale)}):',
                               fw.get(_nk, 0), fw.get(_tk, 0), fw.get(_ntk, 0),
                               '', '', '', '', _phi0_w, ''))
            # Band-integrated amplitude → n (idea 2): the spread-aware n (fine window, to
            # match the fine overlay) beside the LSQ ones.
            _ba_t = (fft_info or {}).get('band_amp')
            if _ba_t and (_ba_t.get('V_band_fine') or _ba_t.get('V_band')):
                _Vb_t = float(_ba_t.get('V_band_fine') or _ba_t.get('V_band') or 0.0)
                _nb_t = float(fresnel_n_from_V(min(_Vb_t, 0.9999),
                                               1.0 / (0.5 * (FINE_WN_LO + FINE_WN_HI))))
                _ntum_t = float(fw.get('nt_um_fine') or (_ba_t.get('nt', 0.0) / 1000.0))
                _trows.append((f'band-int ({FINE_WN_LO*1e7:.0f}-{FINE_WN_HI*1e7:.0f} cm⁻¹):', _nb_t,
                               _ntum_t / max(_nb_t, 1e-6), _ntum_t,
                               '', '', '', '', f'V={_Vb_t:.4f}', ''))
        if not _trows:
            # No fitted model yet (the --FFT-GUI live notch view, before 'Recompute fits'): no
            # title (the channel is already named on the LEFT forward-model panel).
            pass
        else:
            _wL  = max(len(r[0]) for r in _trows)
            _wNm = max(len(f'{r[1]:.4f}') for r in _trows)
            _wT  = max(len(f'{r[2]:.2f}') for r in _trows)
            _wNt = max(len(f'{r[3]:.2f}') for r in _trows)
            _wP1n = max((len(r[4]) for r in _trows if r[4]), default=0)
            _wP1v = max((len(r[5]) for r in _trows if r[5]), default=0)
            _wP2n = max((len(r[6]) for r in _trows if r[6]), default=0)
            _wP2v = max((len(r[7]) for r in _trows if r[7]), default=0)
            parts = []
            for _lbl, _nm, _t, _nt, _p1n, _p1v, _p2n, _p2v, _phi, _nr in _trows:
                _line = (f"{_lbl:<{_wL}} {_nb}={_nm:>{_wNm}.4f}"
                         f"  t={_t:>{_wT}.2f}µm"
                         f"  {_nb}*t={_nt:>{_wNt}.2f}µm")
                if _p1n:
                    _line += (f"  {_p1n:<{_wP1n}}={_p1v:<{_wP1v}}"
                              f"  {_p2n:<{_wP2n}}={_p2v:<{_wP2v}}")
                if _phi:
                    _line += f"  {_phi}"
                if _nr:
                    _line += f"  {_nr}"
                parts.append(_line.rstrip())
            ax_sig.set_title("\n".join(parts),
                             fontsize=7 * _fscale, family='DejaVu Sans Mono',
                             loc='left', x=-0.1)
    else:
        pv = fft_info.get('fisher_pv', 1.0) if fft_info else 1.0
        ax_sig.set_title(f"{label}  no fringe detected (p={pv:.2g})", fontsize=9 * _fscale)
    if not publish and legend:
        # Put the plain 'raw' trace first in the legend (it's plotted last, so it would
        # otherwise sort to the bottom); keep every other entry in its plotted order.
        _h, _l = ax_sig.get_legend_handles_labels()
        _order = sorted(range(len(_l)), key=lambda i: (_l[i] != 'raw', i))
        ax_sig.legend([_h[i] for i in _order], [_l[i] for i in _order],
                      fontsize=6, loc='upper right', ncol=1)
    ax_sig.set_xlabel('Wavenumber  (cm⁻¹)', fontsize=8 * _fscale)
    ax_sig.tick_params(labelsize=7 * _fscale, direction='in', which='both')
    if publish:
        ax_sig.set_xlim(9000, 23000)
        ax_sig.set_xticks(np.arange(9000, 23001, 2000))
        ax_sig.set_ylabel('Transmitted Intensity', fontsize=8 * _fscale)
        ax_sig.tick_params(axis='y', which='both',
                           left=False, right=False,
                           labelleft=False, labelright=False)
    else:
        ax_sig.set_xlim(9000, 26500)
        ax_sig.set_xticks(np.arange(9000, 26501, 2500))

    if _dump is not None:
        # ConstantN model defringe (exact I_clean arrays as plotted, full wavelength grid)
        if fw:
            for _rng in ('full', 'wide', 'narrow', 'fine'):
                _v = fw.get(f'I_clean_{_rng}')
                if _v is not None:
                    _dump[f'ConstantN_{_rng}'] = np.asarray(_v)
            # the fit's OWN best-fit fringe (a*cos+b*sin, normalized) interpolated to the wl grid,
            # so we can compare it directly to the reconstruction's modulation (raw/I_clean - 1).
            _wn_wl = 1.0 / wl
            for _rng in ('full', 'wide', 'fine'):
                _fwv = fw.get(f'fringe_win_{_rng}'); _fwwn = fw.get(f'fringe_win_wn_{_rng}')
                if _fwv is not None and _fwwn is not None:
                    _order = np.argsort(_fwwn)
                    _dump[f'fringewin_{_rng}'] = np.interp(_wn_wl, np.asarray(_fwwn)[_order],
                                                           np.asarray(_fwv)[_order],
                                                           left=np.nan, right=np.nan)
        # notch-width-sweep defringed curves (one per width fraction)
        _sweep = fft_info.get('notch_sweep') if fft_info else None
        if _sweep and 'I_clean_wl' in _sweep:
            for _j, _wfv in enumerate(_sweep['width_fracs']):
                _dump[f'notch_wf{_wfv:.2f}'] = np.asarray(_sweep['I_clean_wl'][_j])
        try:
            from pathlib import Path as _P
            _P(dump_path).parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(_dump).to_csv(dump_path, index=False)
            print(f"    row0 curves dumped -> {_P(dump_path).name}")
        except Exception as _e:
            print(f"    row0 dump FAILED: {_e!r}")


def _draw_row1(axfs, st, xlims_r1, method_tag, publish=False):
    """Row 1: wide-fit normalised signal, split into wavenumber chunks."""
    if not axfs:
        return
    _row_top_axis(axfs[0])  # only the first chunk gets the wavelength top axis
    if st.fit_failed:
        for ax_f in axfs:
            ax_f.text(0.5, 0.5, 'fit failed', transform=ax_f.transAxes,
                      ha='center', va='center', color='red')
        return
    raw_c = st.raw_c
    wn_u_full_cm = st.wn_u_full_cm
    sine1_c = st.sine1_c
    color1 = st.color1
    for pi, ax_f in enumerate(axfs):
        ax_f.plot(wn_u_full_cm, raw_c, color='steelblue', lw=0.6,
                  label='data' if pi == 0 else '_')
        ax_f.axhline(0, color='k', lw=0.4, linestyle=':')
        if st.fringe_c_norm is not None:
            ax_f.plot(wn_u_full_cm, st.fringe_c_norm, color='darkorange', lw=0.8,
                      label='Cauchy fringe' if pi == 0 else '_')
        if st.fringe_l_norm is not None:
            ax_f.plot(wn_u_full_cm, st.fringe_l_norm, color='seagreen', lw=0.8,
                      label='LinearN fringe' if pi == 0 else '_')
        if st.fringe_w_norm is not None:
            ax_f.plot(wn_u_full_cm, st.fringe_w_norm, color='darkred', lw=0.8,
                      label='ConstantN fringe' if pi == 0 else '_')
        if st.fringe_s_norm is not None:
            ax_f.plot(wn_u_full_cm, st.fringe_s_norm, color='magenta', lw=0.8,
                      label='Sellmeier fringe' if pi == 0 else '_')
        if sine1_c is not None:
            ax_f.plot(wn_u_full_cm, sine1_c, color=color1, lw=0.8, alpha=0.7,
                      label='#1 FFT peak' if pi == 0 else '_', zorder=1)
        _draw_limit_lines(ax_f, _cw_edges_from_spans(st.cw_spans), '--',
                          xl=xlims_r1[pi][0], xr=xlims_r1[pi][1])
        _flo_cm = FULL_WN_LO * 1e7 if FULL_WN_LO is not None else None
        _fhi_cm = FULL_WN_CAP * 1e7 if FULL_WN_CAP is not None else None
        _draw_limit_lines(ax_f, _full_range_edges(_flo_cm, _fhi_cm, st.active_model_colors), '-.',
                          xl=xlims_r1[pi][0], xr=xlims_r1[pi][1])
        xl, xr = xlims_r1[pi]
        ax_f.set_xlim(xl, xr)
        ref = (wn_u_full_cm >= xl) & (wn_u_full_cm <= xr)
        if ref.any():
            all_y = [raw_c[ref]]
            for _fr in (st.fringe_c_norm, st.fringe_l_norm, st.fringe_w_norm, st.fringe_s_norm):
                if _fr is not None:
                    all_y.append(_fr[ref])
            all_y = np.concatenate(all_y)
            ylo, yhi = all_y.min(), all_y.max()
            pad = max(0.15 * (yhi - ylo), 1e-6)
            ax_f.set_ylim(ylo - pad, yhi + pad)
        if pi == 0:
            if not publish:
                ax_f.set_title(f'Wide fit  ({int(WIDE_LO*1e7)}–{int(WIDE_HI*1e7)} cm⁻¹) [{method_tag}]', fontsize=7)
            ax_f.set_ylabel(_METHOD_YLABEL.get(method_tag, 'normalised signal'), fontsize=7)
        ax_f.set_xlabel('Wavenumber  (cm⁻¹)', fontsize=7)
        ax_f.tick_params(labelsize=6)
    if not publish:
        axfs[0].legend(fontsize=5, loc='upper right')


def _draw_row1b(ax_full, st, method_tag, publish=False):
    """Row 1b: full-range normalised signal (single panel)."""
    _row_top_axis(ax_full)
    if st.fit_failed:
        ax_full.text(0.5, 0.5, 'fit failed', transform=ax_full.transAxes,
                     ha='center', va='center', color='red')
        return
    # Fall through to plot raw_c even when notch normalization is unavailable:
    # _build_channel_state's envelope fallback populates raw_c and wn_u_full_cm
    # so no_fringe channels still get a meaningful raw-signal trace.
    raw_c = st.raw_c
    wn_u_full_cm = st.wn_u_full_cm
    ax_full.plot(wn_u_full_cm, raw_c, color='steelblue', lw=0.6, label='data')
    ax_full.axhline(0, color='k', lw=0.4, linestyle=':')
    if st.fringe_c_norm is not None:
        ax_full.plot(wn_u_full_cm, st.fringe_c_norm, color='darkorange', lw=0.8, label='Cauchy fringe')
    if st.fringe_l_norm is not None:
        ax_full.plot(wn_u_full_cm, st.fringe_l_norm, color='seagreen', lw=0.8, label='LinearN fringe')
    if st.fringe_w_norm is not None:
        ax_full.plot(wn_u_full_cm, st.fringe_w_norm, color='darkred', lw=0.8, label='ConstantN fringe')
    if st.fringe_s_norm is not None:
        ax_full.plot(wn_u_full_cm, st.fringe_s_norm, color='magenta', lw=0.8, label='Sellmeier fringe')
    if st.sine1_c is not None:
        ax_full.plot(wn_u_full_cm, st.sine1_c, color=st.color1, lw=0.8, alpha=0.7, label='#1 FFT peak', zorder=1)
    _draw_limit_lines(ax_full, _cw_edges_from_spans(st.cw_spans), '--')
    _flo_cm = FULL_WN_LO * 1e7 if FULL_WN_LO is not None else None
    _fhi_cm = FULL_WN_CAP * 1e7 if FULL_WN_CAP is not None else None
    _draw_limit_lines(ax_full, _full_range_edges(_flo_cm, _fhi_cm, st.active_model_colors), '-.')
    ax_full.set_xlim(wn_u_full_cm.min(), wn_u_full_cm.max())
    all_y_full = [raw_c]
    for _fr in (st.fringe_c_norm, st.fringe_l_norm, st.fringe_w_norm, st.fringe_s_norm):
        if _fr is not None:
            all_y_full.append(_fr)
    all_y_full = np.concatenate(all_y_full)
    ylo, yhi = all_y_full.min(), all_y_full.max()
    pad = max(0.15 * (yhi - ylo), 1e-6)
    ax_full.set_ylim(ylo - pad, yhi + pad)
    if not publish:
        ax_full.set_title(f'Full range  ({int(wn_u_full_cm.min())}–{int(wn_u_full_cm.max())} cm⁻¹) [{method_tag}]', fontsize=7)
    ax_full.set_ylabel(_METHOD_YLABEL.get(method_tag, 'normalised signal'), fontsize=7)
    ax_full.set_xlabel('Wavenumber  (cm⁻¹)', fontsize=7)
    ax_full.tick_params(labelsize=6)
    if not publish:
        ax_full.legend(fontsize=5, loc='upper right')


def _draw_row2(ax_fringe, st, method_tag, publish=False):
    """Row 2: narrow-fit detail (700-900 nm)."""
    _row_top_axis(ax_fringe)
    if st.fit_failed:
        ax_fringe.text(0.5, 0.5, 'fit failed', transform=ax_fringe.transAxes,
                       ha='center', va='center', color='red')
        return
    fft_info = st.fft_info
    fc, fl, fw, fs = st.fc, st.fl, st.fw, st.fs
    if fft_info is not None:
        wn_u_r2 = st.f_dict.get('wn_u_narrow', fft_info['wn_u'])
        wn_cm   = wn_u_r2 * 1e7
        norm_u_r2 = st.f_dict.get('norm_u_narrow', fft_info['norm_u_detrend'])
        ax_fringe.plot(wn_cm, norm_u_r2, color='steelblue', lw=0.6, label='data')
        ax_fringe.axhline(0, color='k', lw=0.4, linestyle=':')
        if not st.no_fringe:
            if fc and 'fringe_win_narrow' in fc:
                wn_cv = fc.get('fringe_win_wn_narrow', wn_u_r2)
                ax_fringe.plot(wn_cv * 1e7, fc['fringe_win_narrow'], color='darkorange',
                               lw=1.0, alpha=0.85, label='Cauchy (narrow)')
            if fl and 'fringe_win_narrow' in fl:
                wn_lv = fl.get('fringe_win_wn_narrow', wn_u_r2)
                ax_fringe.plot(wn_lv * 1e7, fl['fringe_win_narrow'], color='seagreen',
                               lw=1.0, alpha=0.85, label='LinearN (narrow)')
            if fw and 'fringe_win_narrow' in fw:
                wn_fv = fw.get('wn_u_narrow', wn_u_r2)
                ax_fringe.plot(wn_fv * 1e7, fw['fringe_win_narrow'], color='darkred',
                               lw=1.0, alpha=0.85, label='ConstantN (narrow)')
            if fs and 'fringe_win_narrow' in fs:
                wn_sv = fs.get('fringe_win_wn_narrow', wn_u_r2)
                ax_fringe.plot(wn_sv * 1e7, fs['fringe_win_narrow'], color='magenta',
                               lw=1.0, alpha=0.85, label='Sellmeier (narrow)')
        for rank, color_i, nt_i, amp_i, phase_i, wn0_i in st.peak_waves[:3]:
            amp_norm = amp_i / np.mean(st.raw_u) if st.raw_u is not None else 0.0
            sine_i   = amp_norm * np.cos(2.0 * np.pi * 2.0 * nt_i * wn_u_r2 + phase_i - 4.0 * np.pi * nt_i * wn0_i)
            ax_fringe.plot(wn_cm, sine_i, color=color_i, lw=0.6, alpha=0.5,
                           label=f'FFT #{rank} n*t={nt_i/1000:.1f} µm')
        _wl_lo, _wl_hi = 1e7 / wn_cm[-1], 1e7 / wn_cm[0]
        _fit_range = f'{_wl_lo:.0f}-{_wl_hi:.0f} nm'
    else:
        ax_fringe.text(0.5, 0.5, 'no FFT data', transform=ax_fringe.transAxes,
                       ha='center', va='center', color='gray')
        _fit_range = '?'
    if not publish:
        ax_fringe.legend(fontsize=6, loc='upper right', ncol=2)
    if not publish:
        ax_fringe.set_title(f'Narrow fit  ({_fit_range})', fontsize=9)
    ax_fringe.set_ylabel(_METHOD_YLABEL.get(method_tag, 'normalised signal'), fontsize=7)
    ax_fringe.set_xlabel('Wavenumber  (cm⁻¹)', fontsize=8)
    ax_fringe.tick_params(labelsize=7)


def _fft_amp_as_V(sub):
    """Convert a raw FFT-magnitude array to the physical fringe contrast V.

    A single real cosine of amplitude V, Hann-windowed and rfft'd, peaks at
    |FFT| = V*hann_sum/2, so V = 2*|FFT|/hann_sum (this is exactly the
    `peak_amp` calibration at the peak bin, applied to the whole curve). Each
    overlaid window (narrow/wide/full) is an independent fft_initial_guess with
    its OWN length, so hann_sum is recovered per-curve from that sub-dict's
    `norm_u` — no shared factor, no FFT recompute. Falls back to the raw array
    if `norm_u` is missing/empty so a malformed sub-dict degrades gracefully."""
    amp = np.asarray(sub.get('fft_amp'))
    norm_u = sub.get('norm_u_detrend')
    if norm_u is None or len(norm_u) == 0:
        return amp
    hann_sum = float(np.sum(np.hanning(len(norm_u))))
    return 2.0 * amp / hann_sum if hann_sum > 0 else amp


def _draw_row3(ax_fft, st, publish=False):
    """Row 3: FFT amplitude diagnostic (narrow + wide + full overlays).

    Y-axis is the physical fringe contrast V (= 2*|FFT|/hann_sum, per curve),
    not raw a.u., so the fundamental's height reads R = V/2 directly."""
    if st.fit_failed:
        ax_fft.text(0.5, 0.5, 'fit failed', transform=ax_fft.transAxes,
                    ha='center', va='center', color='red')
        return
    fft_info = st.fft_info
    if fft_info is not None:
        freqs_fi = fft_info['freqs']
        nt_axis  = freqs_fi / 2000.0
        # Each curve is V-scaled by its OWN hann_sum so all three windows share
        # the same physical V axis and should agree on the fundamental's height.
        ax_fft.plot(nt_axis, _fft_amp_as_V(fft_info), color='steelblue', lw=0.6, label='narrow')
        fft_w = fft_info.get('fft_wide')
        if fft_w is not None:
            nt_ax_w = fft_w['freqs'] / 2000.0
            ax_fft.plot(nt_ax_w, _fft_amp_as_V(fft_w), color='mediumorchid', lw=0.6, alpha=0.7, label='wide')
        fft_f = fft_info.get('fft_full')
        if fft_f is not None:
            nt_ax_f = fft_f['freqs'] / 2000.0
            ax_fft.plot(nt_ax_f, _fft_amp_as_V(fft_f), color='gray', lw=0.6, alpha=0.5, label='full')
        peaks_sorted = fft_info.get('peaks_sorted', np.array([], dtype=int))
        selected_idx = fft_info.get('peak_idx')
        rank_color   = {rank: c for rank, c, _, _, _, _ in st.peak_waves}
        # Top-10 peaks: a rank-coloured vertical line at each peak. Near the TOP of
        # the plot, offset ~1 µm (one x-tick) right of its line, a sideways box holds
        # the n·t value; the rank sits horizontally just beneath that box.
        _xtr = ax_fft.get_xaxis_transform()   # x in data (µm), y in axes fraction
        for rank, pidx in enumerate(peaks_sorted[:10], start=1):
            nt_p  = freqs_fi[pidx] / 2000.0
            color = rank_color.get(rank, 'gray') if not st.no_fringe else 'gray'
            ls    = '--' if pidx == selected_idx else ':'
            ax_fft.axvline(nt_p, color=color, lw=0.8, linestyle=ls)
            # Box and rank share the same x-centre (nt_p + ~1 tick) so they stay
            # vertically aligned regardless of box width; the rank sits just below.
            _lx = nt_p + 4.0
            ax_fft.text(_lx, 0.985, f'{nt_p:.1f} µm',
                        transform=_xtr, rotation=90, fontsize=7, color='black',
                        ha='center', va='top', clip_on=True,
                        bbox=dict(boxstyle='round,pad=0.25', fc='white',
                                  ec=color, lw=1.0, alpha=0.95))
            ax_fft.text(_lx, 0.74, f'{rank}',
                        transform=_xtr, fontsize=9, color='black', fontweight='bold',
                        ha='center', va='top', clip_on=True)
        pv_str = f'p={fft_info.get("fisher_pv", 1.0):.2g}'
        if not publish:
            ax_fft.set_title(f'FFT  ({pv_str}, narrow peaks)', fontsize=9)
        ax_fft.set_xlabel(r'Optical Path  $n{\cdot}t$  (µm)', fontsize=8)
        ax_fft.set_ylabel(r'Fringe amplitude $V_m$  ($=2R^{m}$)', fontsize=8)
        if not publish:
            ax_fft.legend(fontsize=5, loc='upper right')
        ax_fft.set_xlim(0, FRINGE_NT_MAX_NM / 1000.0)
        # Fine x-ticks: a labelled tick every 5 µm and a minor tick at every 1 µm
        # so individual µm of optical path are resolvable across the full range.
        ax_fft.xaxis.set_major_locator(MultipleLocator(5))
        ax_fft.xaxis.set_minor_locator(MultipleLocator(1))
        ylims = ax_fft.get_ylim()
        ax_fft.set_ylim(np.array(ylims) / 6)
        if not publish:
            # V is read off the single windowed peak bin, so it under-reads the
            # true contrast by up to ~15% worst-case (Hann scalloping) — a floor.
            ax_fft.text(0.015, 0.55, 'R = V/2 (fund.);  V ≤~15% low (windowed)',
                        transform=ax_fft.transAxes, fontsize=5, color='dimgray',
                        ha='left', va='center')

    else:
        ax_fft.text(0.5, 0.5, 'no data', transform=ax_fft.transAxes,
                    ha='center', va='center')
    ax_fft.tick_params(labelsize=7)
    if fft_info is not None:
        # Many 5-µm labels span 0–300 µm; shrink them so the horizontal labels
        # stay legible without crowding.
        ax_fft.tick_params(axis='x', which='major', labelsize=5, rotation=0)


def _draw_row3b(ax, st, publish=False):
    """Row 3b: residual fringe spectrum after subtracting the best single cosine.

    Shows what a parametric (cosine) defringe canNOT remove but the band-notch can: the
    fundamental smeared across optical paths (n·t drift) + a broadband noise floor, all inside
    the ±NOTCH_HALFWIDTH_UM notch band. This is the visual of the ~9× cosine vs ~112× notch gap —
    a broad low hump + floor, *not* a single second spike (it's a smear, not a 2nd path).
    """
    if st.fit_failed:
        ax.text(0.5, 0.5, 'fit failed', transform=ax.transAxes, ha='center', va='center', color='red')
        return
    fft_info = st.fft_info
    if fft_info is None or st.no_fringe:
        ax.text(0.5, 0.5, 'no fringe', transform=ax.transAxes, ha='center', va='center', color='gray')
        ax.tick_params(labelsize=7)
        return
    wn_u    = fft_info.get('wn_u')
    norm_u  = fft_info.get('norm_u_detrend')
    freqs   = fft_info.get('freqs')
    fft_amp = fft_info.get('fft_amp')
    if any(v is None for v in (wn_u, norm_u, freqs, fft_amp)):
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes, ha='center', va='center')
        return

    # Fundamental optical path (µm): prefer the ConstantN fit's n*t, else the selected FFT peak.
    nt_fund = None
    cw   = getattr(st, 'fw', None)
    if isinstance(cw, dict):
        nt_fund = cw.get('nt_um_wide') or cw.get('nt_um_full') or cw.get('nt_um_fine')
    if nt_fund is None and fft_info.get('peak_idx') is not None:
        nt_fund = float(freqs[fft_info['peak_idx']]) / 2000.0
    if not nt_fund or nt_fund <= 0:
        ax.text(0.5, 0.5, 'no peak', transform=ax.transAxes, ha='center', va='center')
        return

    # Best single cosine at the fundamental fringe frequency (f1 = 2*n*t in nm^-1), subtract.
    f1 = 2.0 * nt_fund * 1000.0
    C  = np.cos(2.0 * np.pi * f1 * wn_u)
    S  = np.sin(2.0 * np.pi * f1 * wn_u)
    a, b  = np.linalg.lstsq(np.column_stack([C, S]), norm_u, rcond=None)[0]
    resid = norm_u - (a * C + b * S)
    F_res = np.abs(np.fft.rfft(resid * np.hanning(len(resid))))   # same window as fft_amp
    nt_axis = freqs / 2000.0
    nF = min(len(nt_axis), len(F_res))

    ax.axvspan(nt_fund - NOTCH_HALFWIDTH_UM, nt_fund + NOTCH_HALFWIDTH_UM,
               color='orange', alpha=0.15, lw=0, label=f'notch ±{NOTCH_HALFWIDTH_UM:g} µm')
    ax.axvline(nt_fund, color='red', lw=0.8, alpha=0.6, label='cosine target (1 freq)')
    # Original envelope-normalized signal WITH baseline (1 + fringe): its DC / low-frequency
    # content towers ~1/V × the fringe (off the top near n·t→0) — the scale the fringe rides on.
    F_orig = np.abs(np.fft.rfft((1.0 + norm_u) * np.hanning(len(norm_u))))
    nO = min(len(nt_axis), len(F_orig))
    ax.plot(nt_axis[:nO], F_orig[:nO], color='0.6', lw=0.6, alpha=0.7, zorder=1,
            label='original (envelope-norm + DC)')
    ax.plot(nt_axis, fft_amp, color='steelblue', lw=0.7, label='raw fringe')
    ax.plot(nt_axis[:nF], F_res[:nF], color='crimson', lw=0.9, label='residual after best cosine')

    lo, hi = nt_fund * 0.5, nt_fund * 1.6
    ax.set_xlim(0.0, hi)                        # include n·t→0 so the DC tower (scale) is visible
    sel = (nt_axis >= lo) & (nt_axis <= hi)     # y-scale still set by the fringe band
    if np.any(sel):
        ax.set_ylim(0, float(np.max(fft_amp[sel])) * 1.1)

    band  = (nt_axis > nt_fund * 0.85) & (nt_axis < nt_fund * 1.15)
    fr_pk = float(np.max(fft_amp[band])) if np.any(band) else 0.0
    _dcsel = nt_axis[:nO] < lo
    dc_pk = float(np.max(F_orig[:nO][_dcsel])) if np.any(_dcsel) else 0.0
    if not publish and np.any(band):
        pk1 = float(np.max(F_res[band[:nF]])) if np.any(band[:nF]) else 0.0
        red = fr_pk / max(pk1, 1e-12)
        ax.text(0.97, 0.95,
                f'best single cosine: ~{red:.0f}× on fundamental\n'
                f'residual = n·t-drift smear + noise floor\n(notch removes the whole shaded band)',
                transform=ax.transAxes, fontsize=5.5, ha='right', va='top',
                bbox=dict(boxstyle='round', fc='white', ec='crimson', alpha=0.75))
        if dc_pk > 0 and fr_pk > 0:
            ax.text(0.015, 0.97, f'← baseline DC ≈ {dc_pk/fr_pk:.0f}× fringe (off top)',
                    transform=ax.transAxes, fontsize=5, ha='left', va='top', color='0.4')
    if not publish:
        ax.set_title('Residual after best single cosine  (why notch ≫ cosine)', fontsize=8)
        ax.legend(fontsize=5, loc='center right')
    ax.set_xlabel(r'Optical Path  $n{\cdot}t$  (µm)', fontsize=8)
    ax.set_ylabel('FFT Magnitude (a.u.)', fontsize=8)
    ax.tick_params(labelsize=7)


def _draw_row4(ax_sweep, st, publish=False):
    """Row 4: notch-width sweep + per-model residual-power curves."""
    if st.fit_failed:
        ax_sweep.text(0.5, 0.5, 'fit failed', transform=ax_sweep.transAxes,
                      ha='center', va='center', color='red')
        return
    fft_info = st.fft_info
    sweep = fft_info.get('notch_sweep') if fft_info is not None else None
    if sweep is not None:
        wf = sweep['width_fracs']
        rp = sweep['residual_power']
        rp_norm = rp / rp[0] if rp[0] > 0 else rp
        from matplotlib.colors import LinearSegmentedColormap
        _pr_cmap_sw = LinearSegmentedColormap.from_list('pr', ['#7B2FBE', '#FF2020'], N=len(wf))
        for si in range(len(wf)):
            ax_sweep.plot(wf[si], rp_norm[si], 'o',
                          color=_pr_cmap_sw(si / max(len(wf) - 1, 1)),
                          markersize=5, zorder=5)
        _is_factor = sweep.get('factors') is not None
        _sw_labels = sweep.get('labels') or [f'±{v:g} µm' for v in wf]
        ax_sweep.axvline(1.0 if _is_factor else NOTCH_HALFWIDTH_UM, color='gray', lw=0.6,
                        ls=':', alpha=0.6,
                        label=('set (1×)' if _is_factor else f'default (±{NOTCH_HALFWIDTH_UM:g} µm)'))
        ax_sweep.set_xticks(wf)
        ax_sweep.set_xticklabels(_sw_labels, rotation=45, ha='right')
        wl = st.wl
        _sidx_sw = np.argsort(1.0 / wl)
        _wn_wl_sw = (1.0 / wl)[_sidx_sw]
        for model, m_color, m_label in [
            (st.fc, 'darkorange', 'Cauchy'),
            (st.fl, 'seagreen',   'LinearN'),
            (st.fw, 'darkred',    'ConstantN'),
        ]:
            if model is None:
                continue
            for win, ls in [('full', '-'), ('wide', '--'), ('narrow', ':')]:
                wn_key = f'fringe_win_wn_{win}'
                nt_key = f'nt_um_{win}'
                if wn_key in model and nt_key in model:
                    sig_on_wn = np.interp(model[wn_key], fft_info['wn_u_full'], fft_info['sig_u_full'])
                    _mnt = model[nt_key] / _NM_TO_UM
                    sw = notch_width_sweep(model[wn_key], sig_on_wn, _mnt,
                                           notch_centers_nm=[_mnt],
                                           notch_halfwidths_um=[NOTCH_HALFWIDTH_UM])
                    rp_m = sw['residual_power']
                    rp_m_norm = rp_m / rp_m[0] if rp_m[0] > 0 else rp_m
                    ax_sweep.plot(sw['width_fracs'], rp_m_norm,
                                 color=m_color, ls=ls, lw=0.8, alpha=0.7,
                                 label=f'{m_label} {win}')
        ax_sweep.set_xlabel('Notch width (× set window)' if _is_factor
                            else 'Notch half-width (±n·t µm)', fontsize=7)
        ax_sweep.set_ylabel('Residual Fringe Power (Normalized)', fontsize=7)
        if not publish:
            ax_sweep.set_title('Notch width sweep (dispersion diagnostic)', fontsize=8)
            ax_sweep.legend(fontsize=5, loc='upper right', ncol=2)
    else:
        ax_sweep.text(0.5, 0.5, 'no sweep data', transform=ax_sweep.transAxes,
                      ha='center', va='center')
    ax_sweep.tick_params(labelsize=6)


def _draw_abs(ax_abs, wl, fits, abs_df, method_tag):
    """Absorbance row — spans both channels; takes raw `fits` + `abs_df`."""
    wn_full_cm = 1e7 / wl
    abs_orig          = abs_df['orig'].values
    abs_orig_bestcase = abs_df['orig_bestcase'].values
    abs_notch          = abs_df['notch'].values if 'notch' in abs_df.columns else None
    abs_notch_bestcase = abs_df['notch_bestcase'].values if 'notch_bestcase' in abs_df.columns else None
    displacer = -1

    if abs_orig is not None:
        finite = np.isfinite(abs_orig)
        ax_abs.plot(wn_full_cm[finite], displacer + abs_orig[finite],
                    color='steelblue', lw=0.6, alpha=0.7, label=f'original {displacer:+d}')
    if abs_orig_bestcase is not None:
        finite = np.isfinite(abs_orig_bestcase)
        ax_abs.plot(wn_full_cm[finite], displacer + abs_orig_bestcase[finite],
                    color='steelblue', lw=0.4, ls=':', alpha=0.5, label=f'original bestcase {displacer:+d}')
    if abs_notch is not None:
        finite = np.isfinite(abs_notch)
        ax_abs.plot(wn_full_cm[finite], abs_notch[finite],
                    color='darkorange', lw=0.8, label=f'notch ±{NOTCH_HALFWIDTH_UM:g} µm')
    if abs_notch_bestcase is not None:
        finite = np.isfinite(abs_notch_bestcase)
        ax_abs.plot(wn_full_cm[finite], abs_notch_bestcase[finite],
                    color='darkorange', lw=0.4, ls=':', alpha=0.5,
                    label=f'notch ±{NOTCH_HALFWIDTH_UM:g} µm bestcase')
    if abs_notch is not None and abs_orig is not None:
        diff = abs_orig - abs_notch
        finite = np.isfinite(diff)
        ax_abs.plot(wn_full_cm[finite], diff[finite],
                    color='red', lw=0.6, alpha=0.7, label='diff (orig - notch)')
    if abs_notch_bestcase is not None and abs_orig_bestcase is not None:
        diff_bc = abs_orig_bestcase - abs_notch_bestcase
        finite = np.isfinite(diff_bc)
        ax_abs.plot(wn_full_cm[finite], diff_bc[finite],
                    color='red', lw=0.4, ls=':', alpha=0.5, label='diff bestcase')

    # Cascaded notch-width sweep diffs (purple=narrow → red=wide)
    bg_fits = fits.get('Background', {})
    bg_fft_info = bg_fits.get('fft_info')
    bg_sweep = bg_fft_info.get('notch_sweep') if bg_fft_info else None
    s_raw_plot = fits.get('Sample', {}).get('raw')
    dark_arr_abs = fits.get('Sample', {}).get('dark')
    if bg_sweep is not None and 'I_clean_wl' in bg_sweep and s_raw_plot is not None:
        sweep_wf = bg_sweep['width_fracs']
        sweep_I  = bg_sweep['I_clean_wl']
        n_sw = len(sweep_wf)
        from matplotlib.colors import LinearSegmentedColormap
        _pr_cmap = LinearSegmentedColormap.from_list('pr', ['#7B2FBE', '#FF2020'], N=n_sw)
        sweep_colors = [_pr_cmap(i / max(n_sw - 1, 1)) for i in range(n_sw)]
        sweep_step = 0.10
        sweep_base = 0.15
        s_for_abs = s_raw_plot - dark_arr_abs if dark_arr_abs is not None else s_raw_plot
        for j in range(n_sw):
            bg_wf = sweep_I[j] - dark_arr_abs if dark_arr_abs is not None else sweep_I[j]
            ok = (bg_wf > 1e-6) & (s_for_abs > 1e-6)
            abs_wf = np.full_like(bg_wf, np.nan)
            abs_wf[ok] = np.log10(bg_wf[ok] / s_for_abs[ok])
            diff_wf = abs_orig - abs_wf
            y_off = sweep_base + (n_sw - 1 - j) * sweep_step
            fin = np.isfinite(diff_wf)
            ax_abs.plot(wn_full_cm[fin], diff_wf[fin] + y_off,
                        color=sweep_colors[j], lw=0.4, alpha=0.6,
                        label=f'diff wf={sweep_wf[j]:.2f}')

    ax_abs.set_xlabel('Wavenumber (cm⁻¹)', fontsize=8)
    ax_abs.set_ylabel('Absorbance', fontsize=8)
    _ax_abs_top = ax_abs.secondary_xaxis('top',
                                         functions=(lambda x: 1e7 / x, lambda x: 1e7 / x))
    _ax_abs_top.set_xlabel('Wavelength (nm)', fontsize=7)
    _ax_abs_top.tick_params(labelsize=6)
    ax_abs.set_title(f'Absorbance: before vs notch filter [{method_tag}]', fontsize=9)
    ax_abs.legend(fontsize=6, loc='upper right', ncol=2)
    ax_abs.tick_params(labelsize=7)


def _build_full_figure(n_chunks, title, method_tag):
    """Build the 8-row full diagnostic figure.  Returns (fig, axes) where
    axes is a dict with keys r0, r1, r1b, r2, r3, r3b, r4, abs."""
    fig = plt.figure(figsize=(14, 3 + n_chunks * 1.6 * 2 + 16))
    gs  = fig.add_gridspec(8, 2, height_ratios=[7, n_chunks, 2, 2, 2, 2, 1.5, 3],
                           hspace=0.45, wspace=0.3)
    axes = {
        'r0':  [fig.add_subplot(gs[0, c]) for c in range(2)],
        'r1b': [fig.add_subplot(gs[2, c]) for c in range(2)],
        'r2':  [fig.add_subplot(gs[3, c]) for c in range(2)],
        'r3':  [fig.add_subplot(gs[4, c]) for c in range(2)],
        'r3b': [fig.add_subplot(gs[5, c]) for c in range(2)],
        'r4':  [fig.add_subplot(gs[6, c]) for c in range(2)],
        'abs': fig.add_subplot(gs[7, :]),
    }
    gs_r1 = [gs[1, c].subgridspec(n_chunks, 1, hspace=0.35) for c in range(2)]
    axes['r1'] = [[fig.add_subplot(gs_r1[c][i, 0]) for i in range(n_chunks)] for c in range(2)]
    fig.suptitle(f'{title}  [{method_tag}]', fontsize=11)
    gs.update(top=0.94)
    return fig, axes


def _build_standalone_figure(row_name, ncols, n_chunks, title, method_tag):
    """Build a minimal one-row figure.  Returns (fig, ax_or_list).

    For 'abs': returns the single ax (channel-spanning).
    For per-channel rows: returns a list of length `ncols`.  For 'row1' each
    element is itself a list of `n_chunks` chunked subplots."""
    if row_name == 'abs':
        fig = plt.figure(figsize=(14, 4))
        gs  = fig.add_gridspec(1, 1)
        ax_abs = fig.add_subplot(gs[0, 0])
        fig.suptitle(f'{title}  [{method_tag}]', fontsize=11)
        return fig, ax_abs
    if row_name in ('row0', 'signals'):
        fig = plt.figure(figsize=(7 * ncols, 12))
        gs  = fig.add_gridspec(1, ncols)
        axs = [fig.add_subplot(gs[0, c]) for c in range(ncols)]
        for _ax in axs:
            _ax.set_box_aspect(1.5)
            _ax.set_anchor('N')
        fig.suptitle(f'{title}  [{method_tag}]', fontsize=11)
        gs.update(top=0.90)
        return fig, axs
    if row_name == 'row1':
        fig = plt.figure(figsize=(7 * ncols, 1.5 + n_chunks * 1.4))
        gs  = fig.add_gridspec(1, ncols, wspace=0.3)
        gs_r1 = [gs[0, c].subgridspec(n_chunks, 1, hspace=0.35) for c in range(ncols)]
        axs = [[fig.add_subplot(gs_r1[c][i, 0]) for i in range(n_chunks)] for c in range(ncols)]
        fig.suptitle(f'{title}  [{method_tag}]', fontsize=11)
        return fig, axs
    # row1b / row2 / row3 / row4 — single panel per channel
    fig = plt.figure(figsize=(7 * ncols, 4))
    gs  = fig.add_gridspec(1, ncols, wspace=0.3)
    axs = [fig.add_subplot(gs[0, c]) for c in range(ncols)]
    fig.suptitle(f'{title}  [{method_tag}]', fontsize=11)
    return fig, axs


def plot_overview(wl, fits, abs_df, out_path, title, method_tag,
                  channels=None, show_demodv=False):
    """Full diagnostic figure: Row 0..4 + Row 1b + Absorbance, per channel.

    For a single-row standalone PNG (per-channel Row 0..4/1b or the
    channel-spanning Absorbance row), use `plot_row_standalone` instead."""
    labels     = channels if channels else ['Background', 'Sample']
    wn_full_cm = 1e7 / wl
    n_chunks, xlims_r1 = _compute_chunk_edges(wn_full_cm)

    fig, axes = _build_full_figure(n_chunks, title, method_tag)

    for col, label in enumerate(labels):
        st = _build_channel_state(wl, fits, label)
        _r0dump = None
        _dump_dir = os.environ.get('ROW0_DUMP_DIR')
        if _dump_dir:
            _r0dump = str(Path(_dump_dir) / f"{Path(out_path).stem}__{label}__row0.csv")
        _draw_row0(axes['r0'][col],  st, method_tag, show_demodv=show_demodv, dump_path=_r0dump)
        _draw_row1(axes['r1'][col],  st, xlims_r1, method_tag)
        _draw_row1b(axes['r1b'][col], st, method_tag)
        _draw_row2(axes['r2'][col],  st, method_tag)
        _draw_row3(axes['r3'][col],  st)
        _draw_row3b(axes['r3b'][col], st)
        _draw_row4(axes['r4'][col],  st)

    _draw_abs(axes['abs'], wl, fits, abs_df, method_tag)

    fig.savefig(_winlong(out_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> {out_path.name}")


def plot_row_standalone(wl, fits, abs_df, out_path, title, method_tag,
                        row_name, channels=None, show_demodv=False, publish=False):
    """Render one row of the diagnostic as a standalone figure.

    `row_name` is one of:
      'row0', 'row1', 'row1b', 'row2', 'row3', 'row3b', 'row4' — per-channel rows,
          plotted for each label in `channels` (default ['Background','Sample']).
      'signals' — per-channel baseline view: dark + noise floor + raw + raw−dark.
      'abs' — channel-spanning absorbance row; `channels` is ignored.

    `abs_df` may be None when row_name != 'abs'."""
    wn_full_cm = 1e7 / wl

    if row_name == 'abs':
        fig, ax_abs = _build_standalone_figure('abs', 1, 0, title, method_tag)
        _draw_abs(ax_abs, wl, fits, abs_df, method_tag)
        fig.savefig(_winlong(out_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"    -> {out_path.name}")
        return

    labels = channels if channels else ['Background', 'Sample']
    ncols  = len(labels)
    n_chunks, xlims_r1 = (_compute_chunk_edges(wn_full_cm)
                          if row_name == 'row1' else (0, None))

    fig, ax_list = _build_standalone_figure(row_name, ncols, n_chunks, title, method_tag)
    if publish:
        fig.suptitle('')

    for col, label in enumerate(labels):
        st = _build_channel_state(wl, fits, label)
        if row_name == 'row0':
            _draw_row0(ax_list[col], st, method_tag, show_demodv=show_demodv, publish=publish)
        elif row_name == 'signals':
            _draw_signals(ax_list[col], st)
        elif row_name == 'row1':
            _draw_row1(ax_list[col], st, xlims_r1, method_tag, publish=publish)
        elif row_name == 'row1b':
            _draw_row1b(ax_list[col], st, method_tag, publish=publish)
        elif row_name == 'row2':
            _draw_row2(ax_list[col], st, method_tag, publish=publish)
        elif row_name == 'row3':
            _draw_row3(ax_list[col], st, publish=publish)
        elif row_name == 'row3b':
            _draw_row3b(ax_list[col], st, publish=publish)
        elif row_name == 'row4':
            _draw_row4(ax_list[col], st, publish=publish)
        else:
            raise ValueError(f"Unknown row_name: {row_name!r}")

    fig.savefig(_winlong(out_path), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> {out_path.name}")


def plot_row3_compare(wl, fits, out_path, title, method_tag, channels=None):
    """Stack each channel's Row 3 (FFT diagnostic) in a single column so the
    Background and Sample fringe spectra can be compared peak-for-peak.

    Unlike `plot_row_standalone(row_name='row3')`, which lays the channels out
    side-by-side (one per column), this puts them in the SAME column (one per
    row) and shares the x-axis, so a peak at a given n·t lines up vertically
    between the two panels."""
    labels = channels if channels else ['Background', 'Sample']
    nrows  = len(labels)
    fig    = plt.figure(figsize=(14, 3.4 * nrows))
    gs     = fig.add_gridspec(nrows, 1, hspace=0.55)
    ax0    = None
    for row, label in enumerate(labels):
        ax = (fig.add_subplot(gs[row, 0], sharex=ax0) if ax0 is not None
              else fig.add_subplot(gs[row, 0]))
        if ax0 is None:
            ax0 = ax
        st = _build_channel_state(wl, fits, label)
        _draw_row3(ax, st)
        cur = ax.get_title()
        ax.set_title(f'{label}  —  {cur}' if cur else label, fontsize=9)
    fig.suptitle(f'{title}  [{method_tag}]  — Row 3 FFT (Background vs Sample)',
                 fontsize=11)
    fig.savefig(_winlong(out_path), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f"    -> {out_path.name}")


# ----------------------------------------------------------------------------
# --FFT-GUI : interactive thin-film forward-model FFT diagnostic
# ----------------------------------------------------------------------------
# A standalone tkinter tool that draws the *predicted* Row-3 picture directly in
# Fourier (optical-path n·t) space. The cell diamond|layer2(d1)|sample(t)|layer2(d2)|
# diamond is a sum of pure cosines, one per interface pair, so its Fourier content
# is a set of discrete lines: position = the pair's optical path n·t, height = the
# cosine coefficient 2·sqrt(Ii·Ij). We compute those analytically (exact, no window
# blur). The only thing that goes through the real FFT pipeline (fft_initial_guess)
# is a measured spectrum loaded for overlay, since that carries a real lamp envelope
# + finite window. See the model derivation in the project notes.

def _matsym(name):
    r"""mathtext 'n_{\mathrm{<name>}}' with a sanitised, upright subscript so a
    material name (e.g. 'Ar', 'KCl') renders as a real subscript on n."""
    safe = ''.join(ch for ch in str(name) if ch.isalnum() or ch in '()+-/')
    return r'n_{\mathrm{' + (safe or 'x') + r'}}'


def _matplain(name):
    """Plain-text 'n_<name>' for CSV / non-mathtext contexts."""
    return 'n_' + (str(name).strip() or 'x')


def _thinfilm_sample_lines(p):
    """Predicted Fourier-space lines for anvil|layer2(d1)|sample(t)|layer2(d2)|anvil.

    Returns a list of dicts {id, desc, formula, plain, nt, coeff} for the six
    interface pairs. nt is the optical path n·t (µm); coeff = 2·s·sqrt(Ii·Ij) carries
    the Fresnel sign (pairs odd in rho2 — 12,13,24,34 — flip when n_s>n_layer2). 'formula'
    is a mathtext string built from the material names; 'plain' is its CSV form."""
    n_dia, n_layer2, n_s = p['n_diamond'], p['n_layer2'], p['n_sample']
    d1, t, d2 = p['d1_um'], p['t_um'], p['d2_um']          # µm
    M = p.get('layer2_name', 'layer2')
    S = p.get('sample_name', 'sample')
    R_dm = ((n_dia - n_layer2) / (n_dia + n_layer2)) ** 2
    R_ms = ((n_layer2 - n_s) / (n_layer2 + n_s)) ** 2
    I1 = R_dm
    I2 = (1.0 - R_dm) ** 2 * R_ms
    I3 = (1.0 - R_dm) ** 2 * (1.0 - R_ms) ** 2 * R_ms
    I4 = (1.0 - R_dm) ** 2 * (1.0 - R_ms) ** 4 * R_dm
    f = 1.0 if n_s < n_layer2 else -1.0        # rho2-odd pairs flip when n_s>n_layer2
    a = n_layer2 * d1        # interface 1<->2 round trip (µm)
    b = n_s * t         # interface 2<->3
    c = n_layer2 * d2        # interface 3<->4
    nm, ns = _matsym(M), _matsym(S)       # mathtext n-symbols
    pm, ps = _matplain(M), _matplain(S)   # plain n-symbols (CSV)

    def co(s, Ii, Ij):
        return 2.0 * s * np.sqrt(Ii * Ij)

    # Only thicknesses that are actually present get a term in the label: with
    # d1=0 the '13' pair reads '$n_s t$', not '$n_{L2} d_1 + n_s t$'.
    terms = {'d1': (d1, f'{nm}d_1', f'{pm}*d1'),
             't':  (t,  f'{ns}t',   f'{ps}*t'),
             'd2': (d2, f'{nm}d_2', f'{pm}*d2')}

    def lab(*keys):
        kept = [terms[k] for k in keys if terms[k][0] != 0.0]
        if not kept:
            return '', ''            # zero optical path: stem still drawn, but unlabelled
        return ('$' + '+'.join(k[1] for k in kept) + '$',
                '+'.join(k[2] for k in kept))

    f12, p12 = lab('d1')
    f23, p23 = lab('t')
    f34, p34 = lab('d2')
    f13, p13 = lab('d1', 't')
    f24, p24 = lab('t', 'd2')
    f14, p14 = lab('d1', 't', 'd2')

    return [
        dict(id='12', desc='lower layer2',  formula=f12,
             plain=p12,                          nt=a,         coeff=co(+f,  I1, I2)),
        dict(id='23', desc='sample',        formula=f23,
             plain=p23,                          nt=b,         coeff=co(-1.0, I2, I3)),
        dict(id='34', desc='upper layer2',  formula=f34,
             plain=p34,                          nt=c,         coeff=co(+f,  I3, I4)),
        dict(id='13', desc='layer2+sample', formula=f13,
             plain=p13,                          nt=a + b,     coeff=co(-f,  I1, I3)),
        dict(id='24', desc='sample+layer2', formula=f24,
             plain=p24,                          nt=b + c,     coeff=co(-f,  I2, I4)),
        dict(id='14', desc='whole cell',    formula=f14,
             plain=p14,                          nt=a + b + c, coeff=co(-1.0, I1, I4)),
    ]


def _thinfilm_medium_lines(p):
    """Predicted line for the anvil|medium(L)|anvil etalon (no sample), L=d1+t+d2,
    index n_medium: a single tone at n_medium·L with coeff -2·R."""
    n_dia, n_medium = p['n_diamond'], p['n_medium']
    L = p['d1_um'] + p['t_um'] + p['d2_um']
    B = p.get('medium_name', 'medium')
    R = ((n_dia - n_medium) / (n_dia + n_medium)) ** 2
    # Drop zero thicknesses from the label, and skip the parentheses if only one survives.
    kept = [(m, pl) for v, m, pl in ((p['d1_um'], 'd_1', 'd1'), (p['t_um'], 't', 't'),
                                     (p['d2_um'], 'd_2', 'd2')) if v != 0.0]
    if not kept:
        return [dict(id='12', desc='etalon', formula='', plain='',   # unlabelled stem at n·t=0
                     nt=n_medium * L, coeff=-2.0 * R)]
    if len(kept) == 1:
        sumtex, sumplain = kept[0][0], kept[0][1]
    else:
        sumtex = '(' + '+'.join(k[0] for k in kept) + ')'
        sumplain = '(' + '+'.join(k[1] for k in kept) + ')'
    return [dict(id='12', desc='etalon', formula=f'${_matsym(B)}{sumtex}$',
                 plain=f'{_matplain(B)}*{sumplain}', nt=n_medium * L, coeff=-2.0 * R)]


def _merge_lines(lines, tol_um=1e-6):
    """Merge tones at coincident optical paths (e.g. d1=0 collapses 13->23 and
    14->24): sum the SIGNED coeffs, take |sum| as the magnitude, and keep the
    most-complete constituent's formula. Returns dicts {ids, desc, formula, plain,
    nt, mag} sorted by optical path."""
    merged = []
    for ln in sorted(lines, key=lambda x: x['nt']):
        if merged and abs(ln['nt'] - merged[-1]['nt']) <= tol_um:
            prev = merged[-1]
            prev['ids'].append(ln['id'])
            prev['coeff'] += ln['coeff']
            if len(ln['plain']) > len(prev['plain']):      # prefer the fuller path
                prev['formula'], prev['plain'], prev['desc'] = ln['formula'], ln['plain'], ln['desc']
        else:
            merged.append(dict(ids=[ln['id']], desc=ln['desc'], formula=ln['formula'],
                               plain=ln['plain'], nt=ln['nt'], coeff=ln['coeff']))
    for m in merged:
        m['mag'] = abs(m['coeff'])
    return merged


def _load_measured_fft(csv_path):
    """Load a *_absorbance.csv and return {'Background': (nt_um, V), 'Sample':
    (nt_um, V)} via the SAME FFT pipeline real data uses (fft_initial_guess over
    the narrow 600-800 nm window). Amplitude is returned as the physical fringe
    contrast V (= 2*|FFT|/hann_sum) so it shares the model stems' V axis. Empty
    arrays for a channel that fails."""
    df = pd.read_csv(csv_path)
    wl = df[_find_col(df, 'Wavelength')].values.astype(float)
    mask = (wl >= FIT_WL_MIN_NM) & (wl <= FIT_WL_MAX_NM)
    out = {}
    for label in ('Background', 'Sample'):
        try:
            inten = df[_find_col(df, label)].values.astype(float)
            _, fi = fft_initial_guess(wl[mask], inten[mask])
            if fi is not None:
                out[label] = (fi['freqs'] / 2000.0, _fft_amp_as_V(fi))
            else:
                out[label] = (np.array([]), np.array([]))
        except Exception:
            out[label] = (np.array([]), np.array([]))
    return out


def _cell_schematic(p, kind):
    """One-line labelled cell stack with interfaces marked by vertical bars '|', drawn
    inline in each plot title. 'sample' has four interfaces; the no-sample etalon (kind
    'background', the sample-free channel) has two."""
    A = p.get('anvil_name', 'diamond')
    if kind == 'sample':
        M, S = p.get('layer2_name', 'layer2'), p.get('sample_name', 'sample')
        return (f"lower {A}  |  lower {M} (d₁)  |  {S} (tₛ)  "
                f"|  upper {M} (d₂)  |  upper {A}")
    B = p.get('medium_name', 'medium')
    return f"lower {A}  |  {B} (d₁+tₛ+d₂)  |  upper {A}"


def _forward_row_xupper(lines, measured=None, fund_nt_um=None):
    """Upper x-limit (µm) for a forward-model FFT panel.

    Reaches to the 2nd Airy harmonic (2·n·t) of the strong forward-model modes, and
    always to ≥2× the found/assigned MEASURED fundamental — a floor, never a cap. The
    3rd harmonic is deliberately NOT covered: A_m = 2R^m, so for a typical R≈0.2 it is
    ~2% of the fundamental and invisible, and sizing for it wasted ~1/3 of the axis.
    Finally clamped to where the measured curve actually ENDS (its Nyquist reach,
    1/(4·dw)), so the panel never shows blank axis past the last real data point."""
    mags = [ln['mag'] for ln in lines]
    mmax = max(mags) if mags else 1.0
    fund_max = max([ln['nt'] for ln in lines] + [1.0])
    strong = [ln['nt'] for ln in lines if ln['mag'] > 0.1 * mmax] or [fund_max]
    _fund_reach = 2.0 * float(fund_nt_um) * 1.08 if fund_nt_um else 0.0
    upper = min(float(FRINGE_NT_MAX_NM) / 1000.0,
                max(80.0, 2.0 * max(strong) * 1.08, _fund_reach))
    # Round the upper limit UP to a 'nice' 1/2/5·10ⁿ multiple so the right edge lands ON a major
    # tick (MaxNLocator picks its step from the range, so an arbitrary upper like 97.2 leaves the
    # last tick at 80 with a ragged gap). Pick the step the way MaxNLocator would (~range/nbins,
    # snapped to 1/2/5·10ⁿ) then ceil upper to it.
    _raw_step = upper / 8.0                       # nbins=8
    _pow = 10 ** np.floor(np.log10(_raw_step)) if _raw_step > 0 else 1.0
    _nice = next(s for s in (1, 2, 5, 10) if s * _pow >= _raw_step)
    _step = _nice * _pow
    upper = float(np.ceil(upper / _step)) * _step
    upper = min(upper, float(FRINGE_NT_MAX_NM) / 1000.0)
    # Never extend past the measured curve's last sample — beyond Nyquist there is no
    # data to draw, only empty axis.
    if measured is not None and len(measured[0]):
        _nyq = float(np.asarray(measured[0])[-1])
        if np.isfinite(_nyq) and _nyq > 0:
            upper = min(upper, _nyq)
    return float(upper)


def _draw_forward_row(ax, lines, channel, schematic, measured=None, note='', fund_nt_um=None,
                      x_upper=None, y_lim=None):
    """Draw model stems at the predicted optical paths over a measured FFT curve,
    both on the physical fringe-contrast axis V (= 2R for a single round trip).
    lines = dicts {ids, desc, formula, nt, mag} where `mag` is the Fresnel/Airy
    reflection coefficient; measured = (nt_um_array, fft_amp_array) or None. The
    measured curve is converted from raw |FFT| to V; stems are plotted at their
    true mag (no rescaling), so each reads its real V directly against the data.
    `channel` is the bold header line; `schematic` the smaller layer-list line."""
    # One shared size for both axis titles AND both tick-label sets (reduced from the originals
    # x 13, y 11, ticks 12) so BOTH stacked left panels fit their own label + tick numbers.
    _AX_FS = 9
    fund_max = max([ln['nt'] for ln in lines] + [1.0])
    # Shared across both stacked panels when the caller passes x_upper (so a peak at a given
    # n·t sits at the same screen x in Background and Sample); otherwise sized to this panel.
    upper = (float(x_upper) if x_upper
             else _forward_row_xupper(lines, measured=measured, fund_nt_um=fund_nt_um))
    ref = None
    if measured is not None and len(measured[0]) and len(measured[1]):
        nt_m, amp_m = measured
        ax.plot(nt_m, amp_m, color='black', lw=1.0, alpha=0.9,
                label=f'measured ({FIT_WL_MIN_NM:.0f}–{FIT_WL_MAX_NM:.0f} nm)')
        sel = np.isfinite(amp_m) & (nt_m >= 3.0) & (nt_m <= min(upper, fund_max * 1.5))
        if sel.any():
            ref = float(np.nanmax(amp_m[sel]))
    # Stems plot at true V — `mag` already IS the reflection coefficient, so no
    # measured-peak anchoring and no normalise-to-1. The y-range still expands to
    # include the measured peak so a model/data mismatch stays visible.
    top = max([ln['mag'] for ln in lines] + ([ref] if ref else []) + [1e-9])
    xtr = ax.get_xaxis_transform()        # x in data (µm), y in axes fraction
    # Fundamental labels (3 lines each) staggered over three y-levels so the taller
    # boxes of neighbouring lines don't collide.
    y_levels = [0.86, 0.62, 0.38]
    pos_order = sorted(range(len(lines)), key=lambda i: lines[i]['nt'])
    level_of = {i: y_levels[k % len(y_levels)] for k, i in enumerate(pos_order)}
    # Anchor every label INWARD: left-half lines extend their box rightward, right-half
    # lines leftward, so a box can never run off the near edge. clip_on=False keeps it
    # fully drawn (not cut at the axes), and _lx nudges the anchor just inside the axes.
    def _ha(x):
        return 'left' if x < 0.5 * upper else 'right'

    def _lx(x):
        return min(max(x, 0.02 * upper), 0.98 * upper)

    # Fundamentals (m=1): solid stem (furthest-behind layer) + a 2-line label
    # (equation / = value) with a transparent (unfilled) box.
    for i, ln in enumerate(lines):
        col = ln.get('color', 'red')
        nt = ln['nt']
        h = ln['mag']                       # true V (= 2R for the fundamental)
        ax.vlines(nt, 0.0, h, color=col, lw=2.4, zorder=0.5)
        ax.plot([nt], [h], 'o', ms=6, color=col, zorder=0.6)
        # A zero-thickness pair (e.g. '12' when d1=0) has no terms left to write, so
        # _thinfilm_*_lines hands back an empty formula: draw the stem, skip the box.
        if not ln['formula']:
            continue
        label = f"{ln['formula']}\n= {nt:.1f} µm"
        ax.text(_lx(nt), level_of[i], label, transform=xtr, rotation=0, fontsize=11,
                color=col, ha=_ha(nt), va='top', clip_on=False, zorder=7,
                bbox=dict(boxstyle='round,pad=0.3', fc='none', ec=col, lw=1.2))

    # Airy harmonics m=2,3 at m·(n·t): unlabelled dashed stems on the furthest-behind layer.
    for ln in lines:
        col = ln.get('color', 'red'); nt = ln['nt']; m1 = ln['mag']
        for m in (2, 3):
            pos = m * nt
            if pos <= 1e-9 or pos > upper:
                continue
            h = m1 * (0.5 * m1) ** (m - 1)          # A_m = 2R^m (true V)
            ax.vlines(pos, 0.0, h, color=col, lw=1.5, ls='--', alpha=0.9, zorder=0.4)
            ax.plot([pos], [h], '.', ms=7, color=col, alpha=0.9, zorder=0.5)
    ax.set_xlim(0, upper)
    # Auto y-range: 0 up to 1.30× the tallest stem / measured peak. A caller-supplied y_lim
    # (lo, hi) overrides per-bound — either entry may be None to KEEP that auto value, so the
    # user can pin just the floor or just the ceiling.
    _y_lo, _y_hi = 0.0, top * 1.30
    if y_lim is not None:
        _ylo_o, _yhi_o = y_lim
        if _ylo_o is not None:
            _y_lo = float(_ylo_o)
        if _yhi_o is not None:
            _y_hi = float(_yhi_o)
    # A non-increasing range (user typed lower ≥ upper) would flip or degenerate the axis —
    # fall back to auto rather than draw an unusable panel.
    if _y_hi > _y_lo:
        ax.set_ylim(_y_lo, _y_hi)
    else:
        ax.set_ylim(0.0, top * 1.30)
    # Dynamic ticks: locators re-space the major/minor ticks (and labels) as the user zooms,
    # instead of a fixed spacing at every zoom level. MaxNLocator(nbins=8) packs in more major
    # LABELS than AutoLocator while staying modest enough that a NARROW zoom doesn't crowd; the
    # steps=[1,2,5,10] restrict spacing to clean powers-of-those values (NO 2.5, which permits
    # 0.25/0.5 sub-steps). The FuncFormatter trims trailing zeros so decimal labels stay compact
    # (e.g. '20.5' not '20.50', '20' not '20.0'). Minor ticks divide each interval into 4 (→ 3
    # minors between majors); they're OFF by default (xtick.minor.visible=False), so enable and
    # size major/minor distinctly (default majors are ~3.5 px, so minors short and majors long).
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f'{v:g}'))
    ax.tick_params(axis='x', which='major', length=6, color='black')
    ax.tick_params(axis='x', which='minor', length=3, color='black')
    # Y-axis: fringe amplitudes get tiny when zoomed (0.0002…), and long decimal tick labels
    # push the rotated y-title off the left edge / over the neighbouring panel. A ScalarFormatter
    # with a shared power-of-ten offset (×10⁻⁴ header) keeps every tick label short and constant
    # width, so the left margin stays stable across zoom levels.
    _yfmt = ScalarFormatter(useMathText=True)
    _yfmt.set_powerlimits((-2, 3))     # switch to the ×10ⁿ offset once numbers get small/large
    ax.yaxis.set_major_formatter(_yfmt)
    # The ×10ⁿ offset header defaults to the top-left ABOVE the axes — exactly where the
    # 'Background'/'Sample' title + schematic sit, so it collides on deep zooms. Move it to the
    # top-RIGHT, just above the frame, where nothing else lives (the legend is INSIDE the axes).
    _off = ax.yaxis.get_offset_text()
    _off.set_ha('right')
    _off.set_va('bottom')
    _off.set_position((1.0, 1.0))
    ax.set_xlabel(r'Optical Path  $n{\cdot}t$  (µm)', fontsize=_AX_FS)
    # Full label kept; the shared _AX_FS keeps the rotated title short so it clears the left edge
    # at any figure width (matplotlib's tight-bbox under-reports the rotated title's extent, so
    # the auto-fit margin alone can't guarantee it).
    ax.set_ylabel(r'Fringe amplitude $V_m$  ($=2R^{m}$)', fontsize=_AX_FS)
    # Two-line header: layer-list schematic on the upper line (smaller), bold channel
    # just below it. Both are offset above the axes top in POINTS so the gap between the
    # two lines stays small and constant regardless of axes height.
    from matplotlib.transforms import offset_copy
    _ch_tr  = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=2,  units='points')
    _sch_tr = offset_copy(ax.transAxes, fig=ax.figure, x=0, y=15, units='points')
    ax.text(0.0, 1.0, channel, transform=_ch_tr, va='bottom', ha='left',
            fontsize=11, fontweight='bold', clip_on=False)
    ax.text(0.0, 1.0, schematic, transform=_sch_tr, va='bottom', ha='left',
            fontsize=7, color='0.25', clip_on=False)
    ax.tick_params(labelsize=_AX_FS)
    if note:
        ax.text(0.99, 0.04, note, transform=ax.transAxes, fontsize=11,
                ha='right', va='bottom', color='dimgray')


def _resolve_gui_csv_dir(args):
    """Dedicated FFT_GUI_CSV directory, resolved from the active run context so it
    lands correctly even when that context is a *_replot_n directory."""
    rf = getattr(args, 'replot_from', None)
    if rf and Path(rf).is_dir():
        return Path(rf) / 'FFT_GUI_CSV'              # inside the replot_n (or any) dir
    folders = getattr(args, 'folders', None)
    base = getattr(args, 'base', None)
    if folders and base:
        f0 = Path(base) / folders[0]
        if f0.is_dir():
            return f0.parent / (f0.name + '_FFT_GUI_CSV')
    if base and Path(base).is_dir():
        return Path(base).parent / (Path(base).name + '_FFT_GUI_CSV')
    return Path.cwd() / 'FFT_GUI_CSV'                # standalone fallback


def load_notch_overrides(csv_dir):
    """Read notch_overrides.csv (written by the --FFT-GUI 'Export notches' button) and
    return {(stem, channel): {'centers': [nt_nm, ...], 'halfwidths': [µm, ...]}} with the
    fundamental first. Half-widths are absolute n·t µm ±reach. Returns {} when the file is
    absent or unreadable, so batch behaviour is unchanged unless a file exists.

    Back-compat, oldest → newest:
      * legacy 'width_frac' (fraction of fundamental) → halfwidth ≈ frac·nt_um (old ±1σ);
      * 'width_um' (absolute FULL-width)              → halfwidth = width_um / 2;
      * 'halfwidth_um' (current)                      → used directly."""
    try:
        fpath = Path(csv_dir) / 'notch_overrides.csv'
        if not fpath.is_file():
            return {}
        df = pd.read_csv(fpath)
    except Exception:
        return {}
    out = {}
    try:
        if 'is_fundamental' in df.columns:        # fundamental first within each group
            df = df.sort_values('is_fundamental', ascending=False)
        for (stem, channel), grp in df.groupby(['stem', 'channel'], sort=False):
            nt_ums  = [float(v) for v in grp['nt_um'].values]
            centers = [v * 1000.0 for v in nt_ums]
            halfwidths = []
            if 'halfwidth_um' in grp.columns:
                for v in grp['halfwidth_um'].values:
                    try:    halfwidths.append(float(v))
                    except Exception: halfwidths.append(NOTCH_HALFWIDTH_UM)
            elif 'width_um' in grp.columns:        # legacy full-width → half
                for v in grp['width_um'].values:
                    try:    halfwidths.append(float(v) / 2.0)
                    except Exception: halfwidths.append(NOTCH_HALFWIDTH_UM)
            elif 'width_frac' in grp.columns:      # legacy fraction → absolute µm half
                for v, ntu in zip(grp['width_frac'].values, nt_ums):
                    try:    halfwidths.append(float(v) * float(ntu))
                    except Exception: halfwidths.append(NOTCH_HALFWIDTH_UM)
            else:
                halfwidths = [NOTCH_HALFWIDTH_UM] * len(centers)
            out[(str(stem), str(channel))] = {'centers': centers, 'halfwidths': halfwidths}
    except Exception:
        return {}
    return out


def launch_fft_gui(args):
    """Interactive thin-film forward-model FFT diagnostic (the --FFT-GUI flag).

    Left panel: index/thickness inputs. Right panel: two stacked Row-3-style axes
    (Background etalon on top, full Sample cell below) showing amplitude-weighted red
    n·t stems, optionally over a measured spectrum's FFT. Save CSV writes the lines,
    inputs and any measured curves to a dedicated FFT_GUI_CSV directory."""
    try:
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
                                                       NavigationToolbar2Tk)
    except Exception as e:
        print(f"--FFT-GUI requires tkinter + the matplotlib Tk backend: {e}")
        return
    import time

    # Pursue only the constant-n reflectivity fit (like the regular pipeline default);
    # the wavelength-dependent dispersion models are not pursued. main() returns at the
    # --FFT-GUI branch before setting this, so pin it here.
    global MSV_MODELS_TO_RUN
    MSV_MODELS_TO_RUN = getattr(args, 'dispersion', None) or ['constant_n']

    csv_dir = _resolve_gui_csv_dir(args)

    # Dataset folder passed on the command line (folders[0] under --base), if any:
    # used to auto-load its spectra on launch and to seed the file dialog.
    dataset_dir = None
    _folders, _base = getattr(args, 'folders', None), getattr(args, 'base', None)
    if _folders and _base:
        _cand = Path(_base) / _folders[0]
        if _cand.is_dir():
            dataset_dir = _cand

    def _stem_fields(stem):
        """Filename stem minus the '_absorbance' suffix and the '_12p4'/'_12p4D' pressure field,
        split on '_'. These are the fields that can tell two spectra at the SAME pressure apart."""
        import re
        s = re.sub(r'_absorbance$', '', str(stem))
        s = re.sub(r'_\d+p\d+[Dd]?(?=_|$)', '', s)
        return [t for t in s.split('_') if t]

    def _sibling_labels(paths):
        """Pressure-dropdown labels for one folder's spectra, guaranteed UNIQUE.

        '12.4 GPa' normally — a series with one spectrum per pressure looks exactly as it always
        has. A decompression point is tagged '12.4 GPa (D)' so it never reads as a duplicate of its
        compression counterpart at the same pressure. When two or more spectra STILL share a label,
        the smallest trailing run of filename fields that tells that group apart is appended:
        '0 GPa (AirKClfoil)'. Uniqueness is what the whole dropdown depends on (see
        §_PLABEL_MARKS), so the fallback appends ' #2', ' #3' rather than ever returning a
        duplicate.

        Pressure-less files keep their stem as the label, as before. A stem is unique within a
        folder by construction, so that group is never disambiguated further — appending a token
        there would just repeat what the label already shows."""
        prs = [_parse_pressure(p.name) for p in paths]
        dec = [_is_decompression(p.name) for p in paths]
        base = [(f'{pr:g} GPa' + (' (D)' if d else '') if pr is not None else Path(p).stem)
                for p, pr, d in zip(paths, prs, dec)]
        # Group by the BASE LABEL, not by pressure: a compression/decompression pair at one
        # pressure already reads differently and must not be forced through disambiguation.
        groups = {}
        for i, lbl in enumerate(base):
            groups.setdefault(lbl if prs[i] is not None else None, []).append(i)
        out = list(base)
        for pr, idxs in groups.items():
            # pr is None => the pressure-less bucket, already stem-labelled and unique.
            if pr is None or len(idxs) < 2:
                continue
            fields = [_stem_fields(Path(paths[i]).stem) for i in idxs]
            _maxn = max((len(f) for f in fields), default=0)
            # Take the LAST field first and prepend preceding ones until the group is distinct, so
            # the shortest label that actually distinguishes wins ('AirKClfoil', not the full stem).
            for take in range(1, _maxn + 1):
                toks = ['_'.join(f[-take:]) if f else '' for f in fields]
                if len(set(toks)) == len(toks) and all(toks):
                    for i, t in zip(idxs, toks):
                        out[i] = f'{base[i]} ({t})'
                    break
            else:
                for i in idxs:                       # identical stems: fall back to the raw stem
                    out[i] = f'{base[i]} ({Path(paths[i]).stem})'
        # Last-resort uniqueness. Nothing above should collide, but a duplicate label silently
        # re-breaks the routing this function exists to fix, so make it impossible by construction.
        seen = {}
        for i, lbl in enumerate(out):
            if lbl in seen:
                seen[lbl] += 1
                out[i] = f'{lbl} #{seen[lbl]}'
            else:
                seen[lbl] = 1
        return out

    # ----- Data-series continuity helpers -------------------------------------
    # A "data series" = the source folder of the loaded spectrum. These identify the series and each
    # dataset (pressure point) within it; they back the per-series Results plot, the seed/restore of
    # inputs between pressure points, and the per-series JSON. `active_series` (defined below with the
    # other GUI state) is the single in-memory series; only one folder is held at a time.
    def _series_id_for(path):
        """Canonical id for the series a spectrum belongs to = its resolved parent folder path.
        Absolute+resolved so two folders that share a leaf name (different locations) stay distinct."""
        return str(Path(path).parent.resolve())

    def _dataset_key(path):
        """Stable key for one pressure point within a series: the file stem. One key space is
        shared by recorded points and input overrides.

        Keyed by STEM, not by pressure: a folder can legitimately hold several spectra at one
        pressure — different samples measured at ambient, or a compression/decompression pair — and
        a 'p<float>' key collapsed them into a single slot, so recording the second silently
        overwrote the first. Stems are unique within a folder by construction.

        The trade-off is that a key now follows the FILENAME: renaming a spectrum orphans its
        recorded point (the row stays in the JSON but no longer matches any file). Existing
        'p<float>' JSONs were converted once by scratchpad/migrate_dataset_keys.py."""
        return f'stem:{Path(path).stem}'

    def _pressure_of_key(dk):
        """Pressure carried by a dataset key, or None when the stem has no parseable pressure.

        Re-parses the stem rather than reading a stored float, so it depends on the '_12p4_' field
        surviving in the filename — see _dataset_key. The trailing '_' is a sentinel: _parse_pressure
        requires underscores on BOTH sides, which a stem ending in its pressure field would not have.

        Callers (_seed_from_preceding, the v1 materials sort in _load_series_json) iterate
        active_series['inputs'], whose values are input snapshots and carry no pressure of their own,
        so the key really is the only source. A None here degrades seeding to "most recent" — never
        a wrong number."""
        if isinstance(dk, str) and dk.startswith('stem:'):
            return _parse_pressure(dk[5:] + '_')
        return None

    def _series_json_path(folder):
        return Path(folder) / 'series_continuity.json'

    # ----- Pressure-dropdown status markers -----------------------------------
    # The Pressure-point dropdown shows each point's state in the folder's series_continuity.json:
    #   '12.4 GPa ✓'  in the JSON on disk, and memory matches it
    #   '12.4 GPa •'  in the JSON, but the in-memory row/inputs differ from disk — OR this is the
    #                 CURRENTLY loaded point and its live input fields have un-plotted edits
    #   '12.4 GPa'    not in the JSON at all
    # These markers are DISPLAY ONLY. state['siblings'] stays keyed by the PLAIN label and every
    # read of pressure_var / pressure_cb['values'] normalises through _plain_pressure_label first,
    # so a marker can never leak into a dict lookup, into the recorded row's 'label' (§_record_point)
    # and from there into the continuity JSON and the exported results CSV.
    #
    # Why plain keys + normalise-on-read, rather than re-keying state['siblings'] by the decorated
    # label: the markers change whenever the user TYPES (live edits count as 'differs'), so decorated
    # keys would have to be rebuilt on every keystroke and every consumer would need to know which
    # decoration was current. Plain keys are stable; only the displayed list changes.
    _PLABEL_MARKS = (' ✓', ' •')

    def _plain_pressure_label(s):
        """Strip any status marker from a pressure-dropdown label → the plain '12.4 GPa' form used
        as the state['siblings'] key and stored on recorded rows."""
        s = str(s or '')
        for _m in _PLABEL_MARKS:
            if s.endswith(_m):
                return s[:-len(_m)]
        return s

    def _decorated_pressure_label(lbl):
        """Plain pressure label → the label with its JSON-status marker appended (see
        _json_point_status). `lbl` may already be decorated: it is normalised first, so this is
        idempotent. Unknown labels (not among the loaded siblings) come back undecorated."""
        lbl = _plain_pressure_label(lbl)
        s = (state.get('siblings') or {}).get(lbl)
        if s is None:
            return lbl
        _st = _json_point_status(_dataset_key(s))
        return lbl + (' ✓' if _st == 'saved' else ' •' if _st == 'differs' else '')

    # Series-wide material seed keys. They live ONCE in the top-level 'materials' block of the
    # continuity JSON and are stripped from every per-point 'inputs' entry — two copies of the seed
    # could disagree. (The per-point RECORDED medium is a separate thing that DOES live on each
    # point's row; see _save_series_json.)
    _MATERIAL_KEYS = ('names', 'layer2', 'layer2_model', 'medium_model')

    def _inputs_for_json(inputs):
        """The per-point inputs projection actually written to series_continuity.json (material seed
        keys stripped). Shared by the writer (_save_series_json) and by the on-disk comparison
        (_json_point_status / _series_differs_from_json), so 'differs from JSON' can never report a
        false difference that is really just a shape mismatch between the two."""
        return {dk: {k: v for k, v in (snap or {}).items() if k not in _MATERIAL_KEYS}
                for dk, snap in inputs.items()}

    def _seed_from_preceding(path):
        """Return the _snapshot_inputs() payload to seed a not-yet-recorded dataset from, drawn
        ONLY from the active series' committed input overrides (never cross-series): the nearest
        committed point EARLIER IN THE DROPDOWN at this same pressure, else the nearest LOWER
        pressure, else the nearest neighbour by pressure, else the most-recently added. None when
        the series has no committed inputs yet (e.g. the lowest pressure / nothing recorded)."""
        inputs = active_series['inputs']
        if not inputs:
            return None
        pr = _parse_pressure(Path(path).name)
        # Same-pressure siblings first. Pressure alone cannot order several spectra taken at ONE
        # pressure (different samples at ambient, or a compression/decompression pair), and the
        # nearest-LOWER rule below is strict, so a sibling never qualifies — such a point would
        # cold-start even though the point just before it in the list is a natural seed. Fall back
        # to dropdown order there, which is the order the user actually steps through.
        paths = state.get('sibling_paths') or []
        if pr is not None and paths:
            try:
                _here = next(i for i, s in enumerate(paths)
                             if Path(s).resolve() == Path(path).resolve())
            except StopIteration:
                _here = -1
            for _j in range(_here - 1, -1, -1):          # walk backwards to the nearest committed
                _sib = paths[_j]
                if abs((_parse_pressure(Path(_sib).name) or 0.0) - pr) > 1e-6:
                    break                                # left this pressure's run: normal rules
                _snap = inputs.get(_dataset_key(_sib))
                if _snap is not None:
                    return _snap
        cand = [(_pressure_of_key(dk), snap) for dk, snap in inputs.items()]
        if pr is not None:
            lower = [c for c in cand if c[0] is not None and c[0] < pr - 1e-6]
            if lower:
                return max(lower, key=lambda c: c[0])[1]          # nearest lower pressure
            withp = [c for c in cand if c[0] is not None]
            if withp:
                return min(withp, key=lambda c: abs(c[0] - pr))[1]  # nearest neighbour
        return cand[-1][1]                                          # fallback: most recent

    # Line/overlay colours come from the LOCAL qualitative table (_QUAL_MAPS), taken in index order
    # — no continuous colormap, no value-sampling, no colormaps.py dependency. tab10 is the default
    # everywhere.
    cmap_names = _QUAL_NAMES
    cmap_default = _QUAL_DEFAULT

    root = tk.Tk()
    root.title('Thin-Film Forward Model — FFT Diagnostic')
    # Hide the window until its geometry + maximized state are applied: a fresh tk.Tk() is
    # first mapped at Tk's default 200x200, and only then does the geometry/zoom below resize
    # it — that brief small-then-maximized paint is the "white window flash" on launch. We
    # deiconify right after the size is set (a few lines down), so the window only ever appears
    # at its final size.
    root.withdraw()
    # Default window size. The left column now lives in a Canvas (for scrolling), and a Canvas
    # has no natural height, so Tk no longer grows the window to fit the tall input column —
    # without an explicit size the window launches too short.
    #
    # Getting the usable area right is the tricky part: winfo_screenwidth()/height() give raw
    # screen pixels and ignore the taskbar; and reading a maximized window back via winfo_x/y
    # is unreliable (Windows reports the maximized frame with an ~8px negative overscan, so the
    # origin and size are off, which skews centring). The clean, taskbar-aware source is
    # root.maxsize(): on Windows it returns the true usable WORK-AREA (width, height) with the
    # taskbar already subtracted — and it re-reads each launch, so moving/resizing the taskbar
    # is picked up automatically.
    # Positioning is deliberately anchored to the UPPER-LEFT with a small fixed margin, NOT
    # centred. Centring needs the exact usable width AND origin, but every Tk work-area API is
    # unreliable across DPI scaling, multi-monitor, and taskbar placement — so centred windows
    # drift. Upper-left only needs "start near the top-left corner," which is always correct.
    # We still cap the height to the taskbar-excluded work area so the bottom can't overshoot.
    root.update_idletasks()
    _scr_w = root.winfo_screenwidth()
    _scr_h = root.winfo_screenheight()
    try:
        _wa_w, _wa_h = root.maxsize()          # taskbar-aware usable SIZE (Windows)
    except tk.TclError:
        _wa_w, _wa_h = 0, 0
    if _wa_w < 400 or _wa_h < 300:             # maxsize() unavailable/bogus -> conservative
        _wa_w, _wa_h = _scr_w, _scr_h - 80
    _usable_w = min(_scr_w, _wa_w)
    _usable_h = min(_scr_h, _wa_h)
    _MARGIN = 4                                # small gap from the left edge
    _TOP_GAP = 10                              # a smidge lower than the top edge
    _win_x = _MARGIN
    _win_y = _TOP_GAP
    _win_w = int(_usable_w * 0.98) - _MARGIN   # 98% wide, from the left margin
    _win_h = int(_usable_h * 0.88) - _MARGIN   # 88% tall, so the bottom clears the taskbar
    # Set the floating (restore) geometry first, THEN maximize: the window opens maximized,
    # and clicking restore drops to this upper-left 98%×88% window rather than a tiny default.
    _float_geom = f'{_win_w}x{_win_h}+{_win_x}+{_win_y}'
    root.geometry(_float_geom)
    try:
        root.state('zoomed')
    except tk.TclError:
        try:
            root.attributes('-zoomed', True)
        except tk.TclError:
            pass
    # Geometry + zoomed state are set; reveal the window now so it appears only at its final
    # size (never at Tk's default 200x200 — that transient is the launch flash).
    root.deiconify()

    # On Windows, restoring a window that launched maximized does NOT return to the geometry
    # set above — the WM places the restored window at its own offset (drifting toward the
    # bottom-right). Re-assert the floating geometry the first time the window leaves the
    # 'zoomed' state, so restore lands at the upper-left size we set. One-shot per maximize so
    # the user can freely move/resize it afterward.
    _restore_state = {'was_zoomed': True}

    def _recenter_on_restore(_e=None):
        try:
            st = root.state()
        except tk.TclError:
            return
        if st == 'zoomed':
            _restore_state['was_zoomed'] = True
        elif st == 'normal' and _restore_state['was_zoomed']:
            _restore_state['was_zoomed'] = False
            root.geometry(_float_geom)         # snap restore back to the centred size/pos

    root.bind('<Configure>', _recenter_on_restore, add='+')
    # Enlarge the default Tk/ttk widget fonts (labels, entries, buttons, combobox).
    import tkinter.font as tkfont
    for _fn in ('TkDefaultFont', 'TkTextFont', 'TkHeadingFont', 'TkMenuFont', 'TkFixedFont'):
        try:
            tkfont.nametofont(_fn).configure(size=12)
        except Exception:
            pass
    cmap_var = tk.StringVar(value=cmap_default)
    skip_var = tk.BooleanVar(value=False)   # skip hard-to-see light colours (tough on yellow) — see _is_faint
    band_floor_var = tk.BooleanVar(value=BAND_RES_FLOOR)   # band-integral resolution floor
    # Low-pass (augments the notches) is PER-CHANNEL: a separate on/off + cutoff for Background and
    # Sample, keyed by channel label. Both default on.
    lowpass_var = {'Background': tk.BooleanVar(value=True),
                   'Sample':     tk.BooleanVar(value=True)}
    lp_cutoff_var = {'Background': tk.StringVar(value=f'{LP_CUTOFF_UM_DEFAULT:g}'),
                     'Sample':     tk.StringVar(value=f'{LP_CUTOFF_UM_DEFAULT:g}')}
    # Right-panel view: False (default) = flat (raw + FFT-filtered, un-offset); True = the offset
    # tier waterfall + crimson/blue residual-FFT overlays on the forward-model panels.
    show_tiers_var = tk.BooleanVar(value=False)
    hide_clean_var = tk.BooleanVar(value=False)   # hide the red 'FFT filtered' curve on the right panels
    # Y-axis range for the two left forward-model FFT panels. Each field blank → auto for that
    # bound (blank lower + blank upper = full auto 0…top·1.30); a number pins that bound. Shared
    # across BG+Sample so they stay on one comparable V scale.
    yaxis_lo_var = tk.StringVar(value='')
    yaxis_hi_var = tk.StringVar(value='')

    def _forward_y_lim():
        """(lo, hi) y-limit for the forward-model panels, or None for full auto.

        Each entry is the parsed float or None (blank/unparseable → keep auto for that
        bound). Both blank collapses to None so nothing overrides."""
        def _f(sv):
            s = sv.get().strip()
            if not s:
                return None
            try:
                return float(s)
            except ValueError:
                return None
        lo, hi = _f(yaxis_lo_var), _f(yaxis_hi_var)
        return None if (lo is None and hi is None) else (lo, hi)

    diamond_p_var = tk.StringVar(value='')                      # pressure (GPa) → n_diamond
    # Layer 2 n(P) model: which material's functional n(P) drives `n layer2` when Layer 2 is
    # present. Selecting a modelled material applies it automatically on every load /
    # pressure step and greys the name + n fields; 'Other' (the default) is the manual override.
    layer2_model_var = tk.StringVar(value=_MEDIUM_MANUAL)
    # Medium n(P) model: the same dropdown/registry as Layer 2, driving `n medium`. The medium
    # (outer material) is always present; when Layer 2 is absent it mirrors this medium.
    medium_model_var = tk.StringVar(value=_MEDIUM_MANUAL)
    # Sample-rectangle fit mode (series-wide, persisted with materials): 'peak' fits the rectangle
    # and sample-diamond as INDEPENDENT peaks each near its own stem; 'shoulder' fits the rectangle
    # as a shoulder on the sample-diamond's peak (one joint hump). Drives the Sample-panel fit
    # strategy in _refine_sample_pair_gaussian.
    rect_fit_mode_var = tk.StringVar(value='peak')
    # Draggable horizontal sash between the input column (left) and the plots (right).
    paned = ttk.PanedWindow(root, orient='horizontal')
    paned.grid(row=0, column=0, sticky='nsew')
    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    # The input column can grow taller than the window (many sections + the bottom
    # status/CSV rows), so it lives inside a scrollable Canvas: the pane holds an outer
    # frame -> Canvas + vertical Scrollbar -> the `left` content frame. `left` keeps its
    # name so every downstream `.grid(... in left)` is unchanged; it's just parented to
    # the canvas now instead of the pane.
    left_outer = ttk.Frame(paned)
    # Give the canvas a requested size so it doesn't collapse to a sliver (a Canvas has no
    # natural size from its scrolled content); the real height comes from the window geometry.
    # Width must fit the input column's natural width (spinbox + Solved value + hint, plus the
    # full-width button/CSV rows) or the right edge (the Solved readout) gets cropped.
    _LEFT_W = 430
    # Startup sash position = canvas width + the sash/scrollbar gutter. A group's usable inner
    # width measures out at (sash - 45) — scrollbar, the left frame's padding and the LabelFrame's
    # own border/padding. +23 puts that at 408 = 6·68, divisible by both 2 and 3, so 2-button AND
    # 3-button rows each split into exactly equal columns (406 gave 203/203 but 135/135/136). Of
    # the multiples of 6, this is the smallest that also leaves the boxed 'fine steps' checkbox
    # its full width — 402 clipped it by 2px.
    # Per-button padx does NOT enter into this: Tk sizes the columns first and then takes padx out
    # of each cell symmetrically, so it shifts every button by the same amount. Referenced by
    # _init_sash and Window ▸ Reset sidebar width — one constant so those two can't drift apart.
    _SASH_X = _LEFT_W + 23
    left_canvas = tk.Canvas(left_outer, highlightthickness=0, borderwidth=0,
                            width=_LEFT_W, height=600)
    left_vsb = ttk.Scrollbar(left_outer, orient='vertical', command=left_canvas.yview)
    left_canvas.configure(yscrollcommand=left_vsb.set)
    left_vsb.pack(side='right', fill='y')
    left_canvas.pack(side='left', fill='both', expand=True)
    left = ttk.Frame(left_canvas, padding=8)
    _left_win = left_canvas.create_window((0, 0), window=left, anchor='nw')
    # Column 1 holds the numeric input spinboxes; column 2 holds the peak-analysis "Solved"
    # readout, row-aligned to the n/t input rows (n_layer2 next to `n medium`, t_s next to
    # `t sample`, …). Give columns 1 and 2 EQUAL weight so the input cell fills HALF the bar
    # (the other half is the Solved column). Inside column 1 the spinbox stretches to fill that
    # half MINUS the small 'µm' suffix — so the box is the same size it always was, just short
    # by the width of 'µm'. The Materials name entries span cols 1–2 (unchanged).
    left.columnconfigure(1, weight=1, uniform='io')
    left.columnconfigure(2, weight=1, uniform='io')

    def _on_left_configure(_e=None):
        # Content resized -> update the scroll region to span all of it.
        left_canvas.configure(scrollregion=left_canvas.bbox('all'))

    def _on_canvas_configure(e):
        # Canvas resized -> set the inner frame's width to EXACTLY the canvas width so its
        # `sticky='ew'` widgets fill the visible width. Do NOT force it wider than the canvas
        # (an earlier max(..., reqwidth) did that and made the content overflow the canvas's
        # right edge, spilling over the sash onto the plots). The sash is pinned at _SASH_X,
        # which is wider than the content's natural width, so the readout isn't cropped.
        left_canvas.itemconfigure(_left_win, width=e.width)

    left.bind('<Configure>', _on_left_configure)
    left_canvas.bind('<Configure>', _on_canvas_configure)

    # Mouse-wheel scrolls the left bar only while the pointer is over it, so it never
    # steals wheel events from the matplotlib canvas / nav toolbar on the right.
    def _on_left_wheel(e):
        left_canvas.yview_scroll(int(-e.delta / 120), 'units')
        return 'break'

    left_canvas.bind('<Enter>', lambda _e: left_canvas.bind_all('<MouseWheel>', _on_left_wheel))
    left_canvas.bind('<Leave>', lambda _e: left_canvas.unbind_all('<MouseWheel>'))

    right = ttk.Frame(paned)
    paned.add(left_outer, weight=0)
    paned.add(right, weight=1)

    _bold = ('TkDefaultFont', 12, 'bold')

    # ---- Material name fields (names propagate into the plot labels) ----
    # Anvils/Medium/Sample are plain. Layer 2 is checkbox-gated: until 'Layer 2'
    # is ticked it is greyed and mirrors the Medium (and its n field is hidden); ticking it
    # makes Layer 2 present as its own material with its own refractive index.
    layer2_present = tk.BooleanVar(value=False)
    # Display order: Anvils (skipped), then Medium, Sample, Layer 2 (the physical stack read
    # outer→sample→inner-layer). Medium is always present; Layer 2 is the checkbox-gated inner layer.
    name_specs = [('anvil_name',  'Anvils', 'diamond'),
                  ('medium_name', 'Medium', 'medium'),
                  ('sample_name', 'Sample', 'sample'),
                  ('layer2_name', 'Layer 2', 'layer2')]
    name_dflt = {'anvil_name': 'diamond', 'layer2_name': 'layer2',
                 'sample_name': 'sample', 'medium_name': 'medium'}
    name_vars = {}
    _row = 0
    # Header row in ONE columnspan=3 frame so the "Reset & drop point" button can sit right-justified
    # beside the bold title without the button width inflating column 0 (same idiom as the numeric
    # section header below). The button restores inputs to defaults AND drops the current pressure
    # point from the Results plot; _reset_and_remove_point is defined later (lambda defers lookup).
    _mat_hdr = ttk.Frame(left)
    _mat_hdr.grid(row=_row, column=0, columnspan=3, sticky='ew', pady=(0, 2)); _row += 1
    ttk.Label(_mat_hdr, text='Materials', font=_bold).pack(side='left')
    _reset_btn = ttk.Button(_mat_hdr, text='Reset & drop point',
                            command=lambda: _reset_and_remove_point())
    _reset_btn.pack(side='right')
    for key, lab, dflt in name_specs:
        nv = tk.StringVar(value=dflt)
        name_vars[key] = nv
        if key == 'anvil_name':
            # Anvils row commented out for now — assume diamond. The StringVar is still created
            # (kept at its 'diamond' default) so everything downstream that reads name_vars/p
            # ['anvil_name'] keeps working; only the visible label + entry are skipped.
            continue
        if key == 'medium_name':
            # Medium: the outer pressure medium (fills the whole gap; its whole-gap etalon is the iii
            # peak, measured in the Background channel). ALWAYS present — a plain labelled row with a
            # dropdown of n(P) models + free-text name. When Layer 2 is absent, Layer 2 mirrors
            # THIS medium.
            ttk.Label(left, text=lab).grid(row=_row, column=0, sticky='w', pady=1)
            _medium_cell = ttk.Frame(left)
            _medium_cell.grid(row=_row, column=1, columnspan=2, sticky='ew', pady=1)
            _medium_cb = ttk.Combobox(_medium_cell, textvariable=medium_model_var, state='readonly',
                                  width=7, values=sorted(_MEDIUM_N_OF_P) + [_MEDIUM_MANUAL])
            _medium_cb.pack(side='left')
            _medium_cb.bind('<<ComboboxSelected>>', lambda e: _on_medium_model_change())
            medium_entry = ttk.Entry(_medium_cell, textvariable=nv, width=12)
            medium_entry.pack(side='left', fill='x', expand=True, padx=(4, 0))
        elif key == 'layer2_name':
            # Layer 2 (the material in the d₁/d₂ layers hugging the sample, e.g. condensed water)
            # is OPTIONAL: its 'Layer 2' checkbox (column 0, replacing the plain label) gates a
            # material. Unticked → Layer 2 is absent and mirrors the Medium and its field/dropdown are
            # hidden by _sync_layer2. Ticked → the dropdown of n(P) models names it and drives n
            # layer2 from the filename pressure (free-text greyed; 'Other' hands both back to manual).
            ttk.Checkbutton(left, text='Layer 2', variable=layer2_present).grid(
                row=_row, column=0, sticky='w', pady=1)
            _layer2_cell = ttk.Frame(left)
            _layer2_cell.grid(row=_row, column=1, columnspan=2, sticky='ew', pady=1)
            _layer2_cb = ttk.Combobox(_layer2_cell, textvariable=layer2_model_var, state='disabled',
                                   width=7,
                                   values=sorted(_MEDIUM_N_OF_P) + [_MEDIUM_MANUAL])
            _layer2_cb.pack(side='left')
            _layer2_cb.bind('<<ComboboxSelected>>', lambda e: _on_layer2_model_change())
            _layer2_entry = ttk.Entry(_layer2_cell, textvariable=nv, width=12, state='disabled')
            _layer2_entry.pack(side='left', fill='x', expand=True, padx=(4, 0))
        else:
            ttk.Label(left, text=lab).grid(row=_row, column=0, sticky='w', pady=1)
            ttk.Entry(left, textvariable=nv, width=12).grid(
                row=_row, column=1, columnspan=2, sticky='ew', pady=1)
        _row += 1

    # ---- Numeric fields (spinboxes) ----
    # (key, fallback label, default, name-key driving the dynamic label or None, increment, unit)
    # Indices step by 0.1; thicknesses by 1. `unit` (e.g. 'µm') is shown INSIDE the field row
    # (a small suffix label after the spinbox) rather than in the field label.
    num_specs = [
        ('n_diamond',    'n  anvils',     2.4168, 'anvil_name',  0.1, ''),
        ('n_medium',     'n  medium',     1.2,    'medium_name', 0.1, ''),
        ('n_sample',     'n  sample',     1.5,    'sample_name', 0.1, ''),
        ('n_layer2',     'n  layer2',     1.0,    'layer2_name', 0.1, ''),
        ('d2_um',        'd₂  upper',     0.0,    None,          1.0, 'µm'),
        ('t_um',         't   sample',    20.0,   None,          1.0, 'µm'),
        ('d1_um',        'd₁  lower',     0.0,    None,          1.0, 'µm'),
    ]
    # 'fine steps' toggle lives right-justified on the section header line; its handler
    # (_apply_fine) is defined below once the spinboxes exist, so command= uses a lambda.
    # The checkbox spans cols 1–2 (not col 2 alone) so its width is absorbed by the combined
    # input+solved span — a checkbox pinned to col 2 alone would (via uniform='io') force BOTH
    # columns as wide as its label, pushing the whole bar right.
    fine_var = tk.BooleanVar(value=False)
    # Header row lives in ONE columnspan=3 frame so the wide bold text does NOT dictate column 0's
    # width — otherwise column 0 stretches to the header's width, leaving a dead gap between the
    # field labels and the spinboxes.
    _idx_hdr = ttk.Frame(left)
    _idx_hdr.grid(row=_row, column=0, columnspan=3, sticky='ew', pady=(8, 2)); _row += 1
    ttk.Label(_idx_hdr, text='Refractive Indices & Thicknesses', font=_bold).pack(side='left')
    # Pressure → n (sits directly above the n_diamond row): type a pressure (GPa) and click
    # "calc n" to set n anvils from the diamond EOS and — when a medium is chosen in the Materials
    # dropdown — n medium from that medium's model. "Ambient n" resets the anvils to the constant.
    # command= uses lambdas so the (later-defined) _refine_n_diamond closure resolves at click.
    _dp_row = ttk.Frame(left)
    _dp_row.grid(row=_row, column=0, columnspan=3, sticky='ew', pady=(0, 2)); _row += 1
    ttk.Label(_dp_row, text='P:').pack(side='left')
    _dp_entry = ttk.Spinbox(_dp_row, textvariable=diamond_p_var, from_=0.0, to=500.0,
                            increment=1.0, width=6)
    _dp_entry.pack(side='left', padx=(4, 0))
    ttk.Label(_dp_row, text='GPa').pack(side='left', padx=(3, 0))
    _dp_entry.bind('<Return>', lambda e: _refine_n_diamond())
    # width in CHARACTERS: without it ttk applies a ~10-char minimum, leaving 'calc n' floating in
    # a button far wider than its label (and wider than it needs beside the longer 'Ambient n').
    # Wider padx than the row's usual 3-4px on BOTH sides, so the button reads as its own thing
    # rather than crowding the P/GPa field it acts on or the 'Ambient n' button after it. The row
    # has ~67px spare at the startup sash width, so this costs nothing.
    _dp_btn = ttk.Button(_dp_row, text='calc n', width=7, command=lambda: _refine_n_diamond())
    _dp_btn.pack(side='left', padx=(12, 12))
    # Clearing the P field restores this spectrum's filename pressure, so a stray delete can't
    # leave it empty (and "calc n" without a pressure). Mirrors _blank_to_zero on the numeric
    # fields; state['file_pressure'] is refreshed by every load.
    def _dp_blank_restore(_e=None):
        if diamond_p_var.get().strip() == '':
            _fp = state.get('file_pressure')
            if _fp is not None:
                diamond_p_var.set(f'{_fp:g}')
    _dp_entry.bind('<FocusOut>', _dp_blank_restore)
    _dp_entry.bind('<Return>', _dp_blank_restore, add='+')
    _dp_def = ttk.Button(_dp_row, text=f'Ambient n ({N_DIAMOND_CONST:g})',
                         command=lambda: (num_vars['n_diamond'].set(f'{N_DIAMOND_CONST:g}'),
                                          _update()))
    _dp_def.pack(side='left')      # its left gap comes from _dp_btn's padx, so don't double it
    # Tooltips for these two are attached below, once _attach_tooltip is defined (the widgets
    # persist in this function scope). Texts stashed here next to the widgets they describe.
    # Slim hover text: what the control does + the model's one-line summary and equations.
    # Constants and references live in View → Refractive index models (_show_model_info), so
    # both come from the same _MODEL_DOCS source and cannot drift from the code.
    _wl_ctr = 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)
    _dp_tip = (
        f'Set the pressure-dependent indices from P, evaluated at {_wl_ctr:.0f} nm '
        '(fringe-window centre).\n'
        '  n anvils — always.\n'
        '  n medium — when a medium is selected in the Materials dropdown.\n'
        'Loading a spectrum pre-fills P from the filename; clearing the field restores it.\n\n'
        + _format_model_doc('diamond', full=False))
    _dp_def_tip = (
        f'Reset n (anvils) to the ambient constant {N_DIAMOND_CONST:g} '
        '(Phillip & Taft 1964, 589 nm),\ninstead of the pressure-dependent model. '
        'Use "calc n" for a value at pressure.')
    _layer2_tip = (
        'Compute n (medium) from the pressure parsed from the filename instead of typing it.\n'
        'Selecting a medium names the material and recomputes n medium on every load and\n'
        'every ◀ ▶ pressure step, locking both fields. "Other" returns them to you.\n\n'
        + _format_model_doc('Ar', full=False))
    num_vars = {}
    num_labels = {}
    num_spins = {}
    num_cells = {}         # the column-1 frame holding each spinbox + unit (for show/hide)
    num_rows = {}          # grid row of each numeric field (for row-aligned solved values)
    num_incs = {}          # base (coarse) increment per field; Fine mode uses inc/10
    _sep_done = {'v': False}
    for key, lab, dflt, _nk, inc, unit in num_specs:
        # Short centred rule between the index block (n …) and the thickness block (d/t, unit µm).
        # A 3-col-spanning container holds a Separator placed at 70% width, centred, so the line
        # is a subtle divider rather than a full-width bar.
        if unit == 'µm' and not _sep_done['v']:
            _sepc = ttk.Frame(left, height=9)
            _sepc.grid(row=_row, column=0, columnspan=3, sticky='ew', pady=(3, 3)); _row += 1
            _sepc.grid_propagate(False)
            ttk.Separator(_sepc, orient='horizontal').place(
                relx=0.5, rely=0.5, relwidth=0.7, anchor='center')
            _sep_done['v'] = True
        wlab = ttk.Label(left, text=lab)
        wlab.grid(row=_row, column=0, sticky='w', pady=1)
        num_labels[key] = wlab
        nv = tk.StringVar(value=str(dflt))
        num_vars[key] = nv
        # Spinbox + a fixed-width unit label share column 1 inside a frame. The cell fills the
        # column ('ew') and the spinbox stretches into it (fill='x', expand). The unit label has
        # a FIXED character width (holds 'µm', or is blank on index rows) so every row reserves
        # the same slot → all spinbox RIGHT edges line up whether or not the row has a unit.
        _fcell = ttk.Frame(left)
        _fcell.grid(row=_row, column=1, sticky='ew', pady=1)
        sb = ttk.Spinbox(_fcell, textvariable=nv, from_=0.0, to=100000.0,
                         increment=inc, width=6, command=lambda: _update())
        sb.pack(side='left', fill='x', expand=True)
        ttk.Label(_fcell, text=unit, width=3, anchor='w').pack(side='left', padx=(3, 0))
        sb.bind('<Return>', lambda e: _update())
        # Clearing a model input (deleting all text) coerces to 0 on focus loss / Return rather than
        # leaving it blank — a blank field otherwise fails _parse and blocks every redraw with an
        # "Invalid number" status. 0 is in-range (from_=0.0) and a sensible neutral value.
        def _blank_to_zero(_e=None, _v=nv):
            if _v.get().strip() == '':
                _v.set('0')
                _update()
        sb.bind('<FocusOut>', _blank_to_zero)
        sb.bind('<Return>', _blank_to_zero, add='+')
        num_spins[key] = sb
        num_cells[key] = _fcell
        num_rows[key] = _row
        num_incs[key] = inc
        if key == 'n_layer2':       # hidden until the 'Layer 2' box is ticked
            wlab.grid_remove(); _fcell.grid_remove()
        _row += 1

    # ---- Solved (this point): peak-analysis outputs, row-aligned to the inputs --------
    # Column 2 of `left` (beside the now-narrow numeric spinboxes in column 1), on the
    # matching input rows: n_s next to `n sample`, t_s next to `t sample`, t_layer2 next to the
    # `d₂ upper` row. Each cell holds a bold solved value.
    # StringVars are filled by _set_solved_readout / _refresh_neighbor_hints (defined below).
    solved_vars = {k: tk.StringVar(value='—') for k in ('n_s', 'n_layer2', 't_s', 't_layer2', 'L')}
    solved_hint_vars = {k: tk.StringVar(value='') for k in ('n_s', 'n_layer2', 't_s', 't_layer2')}
    # t_layer2's prefix is set live by _refresh_solved_symbols (tₘ/t₂ per presence); the value here
    # is its initial text.
    _solved_disp = {'n_s': 'nₛ', 'n_layer2': 'n₂', 't_s': 'tₛ', 't_layer2': 't₂', 'L': 'L'}
    # (solved key, the input-field key whose row it aligns to)
    # t_layer2 aligns to the d₂ row: t_layer2 = (C-A)/n_layer2 = d1+d2, the TOTAL layer2 thickness. The
    # three assigned peaks constrain only that sum (both layer2 paths cross the whole stack), so the
    # lower/upper split is degenerate and neither d1 nor d2 is solved for individually — hence the
    # tooltip below. The d1 row's readout is L (the whole gap), NOT a solved d1.
    # L aligns to the d₁ row. It is the WHOLE gap (d1+t+d2) where t_layer2 = d1+d2 excludes the sample —
    # they differ by t_s, so they are deliberately labelled distinctly here and in the results plot.
    # It sits on d₁ rather than the n_layer2 row because L is solved whether or not a Layer 2
    # is present (with none, L = iii/n_medium and must equal t_s + t_layer2 — a live check on the
    # picks), and the layer2 row hides itself with the checkbox.
    # n_medium is NOT in this list: it is the anchor the peak solve is pinned to (held fixed, not
    # solved for), so its row gets the same bare 'Fixed' marker as the diamond row rather than a
    # readout echoing the value already typed in the input column beside it. n_layer2 is fixed for
    # the same reason, but its marker is created below so it can be hidden with the row.
    _solved_layout = [('n_s', 'n_sample'), ('t_s', 't_um'), ('t_layer2', 'd2_um'),
                      ('L', 'd1_um')]
    for _fixed_fk in ('n_diamond', 'n_medium'):
        ttk.Label(left, text='Fixed', font=_bold).grid(
            row=num_rows[_fixed_fk], column=2, sticky='w', padx=(10, 0))
    # The Layer 2 row's 'Fixed' marker is its own cell so _sync_layer2 can grid/ungrid it with the
    # row itself (the row is hidden entirely when Layer 2 is unticked).
    _layer2_solved_cell = ttk.Frame(left)
    _layer2_solved_cell.grid(row=num_rows['n_layer2'], column=2, sticky='w',
                         padx=(10, 0), pady=1)
    ttk.Label(_layer2_solved_cell, text='Fixed', font=_bold).pack(side='left')
    _layer2_solved_cell.grid_remove()   # hidden until 'Layer 2' is ticked (like the n_layer2 row)
    _solved_cells = {}      # solved key -> its column-2 cell frame (for tooltips attached below)
    _solved_prefix = {}     # solved key -> its 'symbol =' prefix Label (t_layer2's switches m↔L2)
    for _sk, _fk in _solved_layout:
        cell = ttk.Frame(left)
        cell.grid(row=num_rows[_fk], column=2, sticky='w', padx=(10, 0), pady=1)
        _solved_cells[_sk] = cell
        _pfx = ttk.Label(cell, text=f'{_solved_disp[_sk]} =')
        _pfx.pack(side='left')
        _solved_prefix[_sk] = _pfx
        ttk.Label(cell, textvariable=solved_vars[_sk],
                  font=('TkDefaultFont', 12, 'bold')).pack(side='left', padx=(3, 0))
        # The neighbour-pressure "[below – above]" range is no longer shown inline here; it is
        # attached as a hover tooltip on the corresponding input spinbox (see _attach neighbour
        # hint tooltips, after _attach_tooltip is defined). solved_hint_vars are still filled by
        # _refresh_neighbor_hints — the tooltip reads them live.
    # The solve-status message (errors/warnings) is NOT shown inline here — it goes to a
    # dedicated `solve_status` line at the bottom of the bar (created near `status`), a
    # separate slot so it never overwrites the load/record messages. The marker-shape key
    # (▭ Sample / ◨ Sample diamonds / ◇ Medium diamond) lives in View ▸ Info.

    # ---- Total thickness (display when unlocked; driver when 'Lock In' ticked) ----
    # Unlocked: greyed, mirrors d1+t+d2 on every _update(). Locked: editable and
    # drives the three layers via the redistribution rules in _on_total_edit /
    # _on_d_edit. A re-entrancy guard stops programmatic .set() calls from looping
    # back through the spinbox callbacks.
    lock_total = tk.BooleanVar(value=False)
    total_var  = tk.StringVar(value='0.0')
    prev = {'d1_um': None, 't_um': None, 'd2_um': None}   # last-known thicknesses
    _busy = {'v': False}

    def _fmt(v):
        return f'{float(v):.4g}'

    def _snapshot():
        for k in prev:
            try:
                prev[k] = float(num_vars[k].get())
            except ValueError:
                pass

    def _set_thick(k, val):
        num_vars[k].set(_fmt(max(0.0, float(val))))

    # Total row: 'Total' + the 'Lock In' checkbox share the label column (0), so Lock In sits to
    # the LEFT of the spinbox; the box cell (col 1) keeps the same shape as the fields above
    # (stretching spinbox + fixed µm slot) so its box + 'µm' stay aligned with the rows above.
    _tot_lbl = ttk.Frame(left)
    _tot_lbl.grid(row=_row, column=0, sticky='w', pady=1)
    ttk.Label(_tot_lbl, text='Total').pack(side='left')
    ttk.Checkbutton(_tot_lbl, text='Lock In', variable=lock_total).pack(side='left', padx=(6, 0))
    # Spans cols 1-2 so the trailing 'fine steps' box consumes the SOLVED column's width instead
    # of inflating col 1's minimum (cols 1/2 share uniform='io', so anything that widens col 1
    # widens col 2 too and shoves every input field right).
    _tot_cell = ttk.Frame(left)
    _tot_cell.grid(row=_row, column=1, columnspan=2, sticky='ew', pady=1)
    # The box + 'µm' live in an inner frame gridded into col 1 ONLY, so they inherit exactly the
    # geometry of the input cells above (spinbox fill/expand + fixed 3-char unit slot) and stay
    # aligned with them. 'fine steps' then packs into the col-2 half of the outer cell. Keeping
    # the box out of the 2-column span is what preserves the alignment: expanding it across both
    # columns would stretch it well past the fields above.
    _tot_box = ttk.Frame(_tot_cell)
    _tot_box.grid(row=0, column=0, sticky='ew')
    _tot_cell.columnconfigure(0, weight=1, uniform='io')
    _tot_cell.columnconfigure(1, weight=1, uniform='io')
    total_spin = ttk.Spinbox(_tot_box, textvariable=total_var, from_=0.0, to=300000.0,
                             increment=1.0, width=6, state='disabled',
                             command=lambda: _on_total_edit())
    total_spin.pack(side='left', fill='x', expand=True)
    ttk.Label(_tot_box, text='µm', width=3, anchor='w').pack(side='left', padx=(3, 0))
    total_spin.bind('<Return>', lambda e: _on_total_edit())
    # 'fine steps' takes the col-2 half of the outer cell, i.e. right of the Total box's 'µm' and
    # under the solved-value column. It is gridded into _tot_cell (whose own columns mirror the
    # parent's uniform='io' split), NOT into `left` column 2 directly — owning a col-2 cell in the
    # parent would force BOTH parent columns as wide as its label and shove every input field
    # right. _apply_fine is defined below (once every spinbox exists), so command= uses a lambda.
    # Boxed so it reads as a distinct mode switch rather than another row label: a thin solid
    # border around the tick + text (tk.Frame, since ttk.Frame ignores relief under most themes).
    # It affects every numeric spinbox in the panel, so it earns the extra emphasis.
    _fine_box = tk.Frame(_tot_cell, relief='solid', borderwidth=1)
    _fine_box.grid(row=0, column=1, sticky='e', padx=(6, 0))
    ttk.Checkbutton(_fine_box, text='fine steps (÷10)', variable=fine_var,
                    command=lambda: _apply_fine()).pack(padx=2, pady=1)
    _row += 1

    # Row RESERVED for the peak-solve action buttons (Record point / Re-detect peaks / Results ▾),
    # which belong to the section above but are BUILT much further down — their commands
    # (_record_point, _redetect_peaks) and _attach_tooltip don't exist yet at this point. A grid
    # cell's position follows its row NUMBER, not the order widgets are created, so claiming the
    # number here is enough to place them directly under the Total row.
    _nt_btn_row = _row; _row += 1

    # 'Fine Steps' handler (checkbox is on the section header line above): step every numeric
    # spinbox 10× finer (thick 1→0.1, index 0.1→0.01, Total/GPa/low-pass 1→0.1). num_incs holds
    # each field's base increment; reconfigure each spinbox's `increment` live.
    _lp_spins = []   # the per-channel low-pass cutoff spinboxes (populated when their rows are built)

    def _apply_fine(*_):
        _div = 10.0 if fine_var.get() else 1.0
        for _k, _sb in num_spins.items():
            _sb.config(increment=num_incs.get(_k, 0.1) / _div)
        total_spin.config(increment=1.0 / _div)
        _dp_entry.config(increment=1.0 / _div)
        for _sb in _lp_spins:            # both low-pass cutoff spinboxes
            _sb.config(increment=1.0 / _div)

    def _live_total(*_):
        """Refresh the grayed-out Total to d₁+t+d₂ as the thickness fields are TYPED (before
        Enter/focus-out commits them). Unlocked only — when locked the Total field is the driver,
        not a mirror, so _on_total_edit owns it. Cheap: no redraw, just re-sums the three text
        fields (silently ignoring a half-typed value)."""
        if lock_total.get():
            return
        try:
            s = sum(float(num_vars[k].get().strip() or 0) for k in ('d1_um', 't_um', 'd2_um'))
        except ValueError:
            return
        total_var.set(_fmt(s))

    # Route the three thickness spinboxes through the redistribution handler
    # (n-index spinboxes keep their plain _update binding). k=_tk pins the closure.
    # A <KeyRelease> also live-mirrors the Total display while typing (see _live_total).
    for _tk in ('d1_um', 't_um', 'd2_um'):
        num_spins[_tk].config(command=(lambda k=_tk: _on_d_edit(k)))
        num_spins[_tk].bind('<Return>', lambda e, k=_tk: _on_d_edit(k))
        num_spins[_tk].bind('<KeyRelease>', _live_total, add='+')

    def _sync_lock(*_):
        """Enable/disable the Total field with the checkbox. Re-snapshot on toggle
        so the first edit (either direction) has a fresh baseline, and seed the
        Total display from the current sum."""
        total_spin.config(state=('normal' if lock_total.get() else 'disabled'))
        _snapshot()
        s = (prev['d1_um'] or 0.0) + (prev['t_um'] or 0.0) + (prev['d2_um'] or 0.0)
        total_var.set(_fmt(s))

    def _names():
        return {k: (name_vars[k].get().strip() or name_dflt[k]) for k in name_vars}

    # d₁/d₂ thickness symbol: t₂ when Layer 2 is present, tₘ when it's just the medium.
    def _refresh_solved_symbols(*_):
        _pfx = _solved_prefix.get('t_layer2')
        if _pfx is not None:
            _pfx.config(text=('t₂ =' if layer2_present.get() else 'tₘ ='))

    def _refresh_labels(*_):
        nm = _names()
        # The d₁/d₂ rows name whatever fills that region: the Layer 2 material when it's present,
        # else the Medium (with no Layer 2 the d₁/d₂ gap is just medium). Chosen at label time from
        # the presence flag — the two name vars stay independent (layer2_name keeps its own value).
        _d_name = nm['layer2_name'] if layer2_present.get() else nm['medium_name']
        texts = {
            'n_diamond':    f"n  {nm['anvil_name']}",
            'n_sample':     f"n  {nm['sample_name']}",
            'n_layer2':     f"n  {nm['layer2_name']}",
            'n_medium': f"n  {nm['medium_name']}",
            'd1_um':        f"d₁  lower {_d_name}",
            't_um':         f"t   {nm['sample_name']}",
            'd2_um':        f"d₂  upper {_d_name}",
        }
        for key, w in num_labels.items():
            if key in texts:
                w.config(text=texts[key])
        _refresh_solved_symbols()

    def _sync_layer2(*_):
        """Grey/ungrey the Layer 2 field + dropdown and show/hide its n (and the row's 'Fixed'
        marker) per the 'Layer 2' checkbox; when off, the d₁/d₂ region takes the Medium's INDEX (in
        the solve, _parse) and the d₁/d₂ labels show the Medium NAME (at display time, _refresh_labels)
        — the layer2_name var itself is left independent. The dropdown is forced back to manual so a
        stale model can't drive an absent Layer 2. The Medium (outer material) row is ALWAYS shown.
        This runs via the layer2_present trace; the off-state is also the widgets' creation default,
        so no build-time call is needed. L is NOT affected — it is
        solved either way and lives on the d₁ row."""
        present = layer2_present.get()
        _layer2_cb.config(state=('readonly' if present else 'disabled'))
        if present:
            num_labels['n_layer2'].grid(); num_cells['n_layer2'].grid()
            _layer2_solved_cell.grid()
            _sync_layer2_lock()
        else:
            num_labels['n_layer2'].grid_remove(); num_cells['n_layer2'].grid_remove()
            _layer2_solved_cell.grid_remove()
            _layer2_entry.config(state='disabled')
            if layer2_model_var.get() in _MEDIUM_N_OF_P:
                layer2_model_var.set(_MEDIUM_MANUAL)
            # layer2_name is NOT copied from the Medium — the d₁/d₂ labels pick the Medium name at
            # display time when off (see _refresh_labels), so the two name vars stay independent.
        _refresh_labels()
        _update()
        # The flag also decides whether the results plot has its n_layer2 panel, and _update() does
        # not touch that figure — so rebuild it here. Guarded: _sync_layer2 runs during the initial
        # build, before _refresh_results_plot is defined.
        try:
            _refresh_results_plot()
        except NameError:
            pass

    def _on_name_change(*_):
        # A Medium rename shows on the d₁/d₂ rows when Layer 2 is off via _refresh_labels' name pick
        # (no copy into layer2_name needed).
        _refresh_labels()
        _update()

    # 'sibling_paths' + 'sibling_idx' are the pressure dropdown's routing: the ordered spectra of
    # the loaded folder (parallel to pressure_cb['values']) and the position of the loaded one.
    # 'siblings' is the label→path map used ONLY for the ✓/• marker lookups (see §_PLABEL_MARKS).
    state = {'measured': None, 'measured_path': None, 'siblings': {}, 'chan': {},
             'sibling_paths': [], 'sibling_idx': -1,
             'roles': {'sample': None, 'sampledia': None, 'mediumdia': None}, 'solved': None,
             # role -> that role's own fitted Gaussian {'panel','A','mu','sig','c','x0','x1'} from
             # the last auto-detect (the single dotted component drawn under its marker); None when
             # the role has no valid fit. '_sample_pair' holds the joint Sample fit's combined
             # envelope {'A1','mu1','A2','mu2','sig','c','x0','x1'} — stored ONCE (not per role) and
             # drawn once; None unless both Sample roles were just fit jointly.
             'gaussians': {'sample': None, 'sampledia': None, 'mediumdia': None,
                           '_sample_pair': None}}
    # Parent-directory browsing: an ordered list of sibling series folders under a chosen parent,
    # with the index of the one currently loaded, so ◀/▶ can step between series.
    series_nav = {'parent': None, 'folders': [], 'idx': -1}
    # Peak-analysis: recorded (n_s, n_layer2, t_s, t_layer2, ...) per pressure point.
    # `results` is a FLAT list kept only as the plot/export view; it is a *derived* projection of
    # the active series' recorded points, rebuilt by _rebuild_results_view(). The source of truth is
    # `active_series` below — one entry for the folder of the loaded spectrum (continuity is scoped
    # to a single source folder, one series in memory at a time).
    results = []

    # The single active data series = the source folder of the loaded spectrum. Rebuilt on folder
    # switch (_load_into_state). `points`/`inputs` are keyed by _dataset_key(path) (pressure or
    # stem) and are only ever WRITTEN by "Record point" (§ _record_point) or "Reset & drop point";
    # they are persisted to <folder>/series_continuity.json only by "Save session".
    active_series = {
        'id':     None,   # str(folder.resolve()), or None when nothing is loaded
        'label':  '',     # folder leaf name (display)
        'folder': None,   # Path to the source folder
        'json':   None,   # Path(folder) / 'series_continuity.json'
        'points': {},     # dataset_key -> recorded n/t row (shape of _record_point's `row`)
        'inputs': {},     # dataset_key -> committed _snapshot_inputs() payload (for seed/restore)
        'dirty':  False,  # unsaved changes (points/inputs) since the last "Save session"
        # Default material identities SEED for THIS series — applied to the live fields whenever a
        # pressure in the series is loaded, without needing "Record point". A single session-scoped
        # set (name fields, medium-model selection, Layer 2 flag), cleared when the active series
        # changes. It is only the starting default: each recorded point stores the medium it was
        # ACTUALLY solved under on its own row ('layer2_model'/'medium_model'), so a series may mix media
        # across pressures (e.g. Ar → air after a decompression leak).
        'materials': None,   # None until the user first edits a material; else the payload below
    }
    # Display label for the active series (shown in the Session group; set on folder switch).
    _series_lbl_var = tk.StringVar(value='Series: —')
    # Parent-browse navigation: the current selection is shown in a dropdown (series_cb, created at
    # layout time) between the ◀ ▶ arrows. _series_nav_var is that combobox's textvariable; series_cb
    # is a forward reference (created later in _navrow, only touched from post-layout callbacks).
    _series_nav_var = tk.StringVar(value='— (no parent loaded)')
    series_cb = None

    # Fixed margins (NOT constrained_layout): the forward panels' clip_on=False label
    # boxes and long titles would make constrained_layout collapse the axes to slivers
    # in a 2-column layout; explicit margins keep each axis its share and let labels
    # overflow into the gutters instead.
    fig = Figure(figsize=(9.25, 4.05))
    # The left margin must hold the y-axis title + tick labels of the left-column FFT panels.
    # A fixed fraction OR a fixed pixel amount both fail: at narrow figure widths the rotated
    # y-axis TITLE needs more room than any fixed reserve, so the labels clip when the sash is
    # dragged right. The only robust fix is to MEASURE the rendered labels and set the left
    # margin to exactly fit them (see _fit_fig_margins), re-run on every resize. Right/top stay
    # fixed-pixel. The bottom reserve must clear the lower-left panel's x tick numbers AND its
    # 'Optical Path' x-title (both now shown on both left panels) — otherwise the title falls
    # into the navigation toolbar and gets clipped. Measured at the shared axis font, the title's
    # lowest point is ~48 px below the axes spine, so 62 px leaves ~13 px clearance above the
    # canvas edge (50 px left only ~1 px, flush against the toolbar).
    # The top reserve must clear the RIGHT panels' 2-LINE title (cos-fit + band-int) at 7 pt mono,
    # which sits above the "Wavelength (nm)" secondary top axis. Measured, the top title line reaches
    # ~60 px above the axes spine, so 64 px leaves ~4 px clearance above the canvas/toolbar edge (the
    # old 46 px was sized for a single-line title and clipped the top row after the 2nd line was
    # added). Keep this ≥60 if the right-panel title stays multi-line.
    _MARGIN_PX = {'right': 6, 'top': 64, 'bottom': 62, 'left_min': 60, 'left_pad': 8}
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], wspace=0.10, hspace=0.42)
    ax_bg  = fig.add_subplot(gs[0, 0])                  # forward-model FFT (clickable)
    ax_s   = fig.add_subplot(gs[1, 0], sharex=ax_bg)
    ax_r0b = fig.add_subplot(gs[0, 1])                  # real pipeline Row-0 (Background)
    ax_r0s = fig.add_subplot(gs[1, 1], sharex=ax_r0b)   # real pipeline Row-0 (Sample)
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill='both', expand=True)
    NavigationToolbar2Tk(canvas, right)

    _fit_busy = {'v': False}

    def _fit_fig_margins(_e=None):
        """Set the figure margins so the left y-axis labels (title + tick numbers) sit exactly
        `left_pad` px from the figure's left edge — never clipped, never a big empty gutter —
        at ANY figure width. Measuring once doesn't work: the overhang is relative to the
        current margin, and moving the margin moves the axes. So we ITERATE toward the target,
        adjusting the left margin in BOTH directions (grow if labels clip, shrink if there's
        excess room) until the leftmost label edge lands on the pad. Other edges are fixed
        pixels. Guarded against the adjust->redraw->resize feedback loop."""
        if _fit_busy['v']:
            return
        renderer = getattr(canvas, 'get_renderer', lambda: None)()
        if renderer is None:
            return
        _fit_busy['v'] = True
        try:
            w_px = max(1.0, fig.get_figwidth() * fig.dpi)
            h_px = max(1.0, fig.get_figheight() * fig.dpi)
            right = 1.0 - _MARGIN_PX['right'] / w_px
            bottom = _MARGIN_PX['bottom'] / h_px
            top = 1.0 - _MARGIN_PX['top'] / h_px
            pad = _MARGIN_PX['left_pad']
            left = fig.subplotpars.left
            def _left_extent(_ax):
                # Leftmost pixel the Y-AXIS decoration reaches: the y-title, the y tick labels,
                # and the axes' own left spine. Deliberately NOT the whole-axes tightbbox — that
                # also captures in-plot clip_on=False annotations (formula boxes, headers), which
                # when ZOOMED sit far off-screen (huge negative x0) and would blow the left margin
                # out to its cap, shoving the axes right and leaving white space (the zoom bug).
                xs = [_ax.get_window_extent(renderer).x0]      # left spine
                for _t in (_ax.yaxis.get_label(), *_ax.get_yticklabels()):
                    try:
                        if _t.get_text():
                            xs.append(_t.get_window_extent(renderer).x0)
                    except Exception:
                        pass
                return min(xs)

            for _ in range(4):    # geometric convergence; 4 is ample for the 1.5 px tolerance
                # Leftmost pixel the left-column y-axis decoration reaches (title, ticks, numbers).
                content_x0 = min(_left_extent(_ax) for _ax in (ax_bg, ax_s))
                # We want content_x0 == pad. The axes box moves ~1:1 with the left margin, so
                # shift the margin by the signed error (positive: clipped -> grow; negative:
                # excess gutter -> shrink). Converged once we're within ~1 px.
                err = pad - content_x0
                if abs(err) <= 1.5:
                    break
                left = left + err / w_px
                left = min(0.45, max(_MARGIN_PX['left_min'] / w_px, left))
                if not (left < right and bottom < top):
                    break
                fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
                fig.canvas.draw()                   # re-render so the next measure is current
            fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
            canvas.draw_idle()
        except Exception:
            pass
        finally:
            _fit_busy['v'] = False

    # Resize handling: run the margin re-fit SYNCHRONOUSLY on every <Configure> (the committed
    # 'robust window sizing' behaviour). A prior attempt to debounce this to 80 ms left WHITE
    # SPACE when the sash was dragged LEFT (pane widens): a deferred draw never runs mid-drag
    # because Tk isn't idle during a continuous drag, so the axes stayed at the old width until
    # release. _fit_fig_margins ends in a real re-render, so the axes fill the new width live.
    # It's guarded by _fit_busy against re-entrancy and self-caps its iteration, so per-event
    # cost is bounded.
    canvas.get_tk_widget().bind('<Configure>', _fit_fig_margins, add='+')
    # NOTE: we deliberately do NOT re-fit margins on zoom/pan (xlim/ylim changes). An earlier
    # attempt to do so mispositioned the axes when zoomed (subplots_adjust during a zoomed view
    # left a large white gutter, esp. after a subsequent sash drag). The y-tick labels are kept
    # narrow by the ScalarFormatter ×10ⁿ offset (see _draw_forward_row) instead, so the left
    # margin sized on <Configure> stays adequate without a per-zoom refit.

    # ---- Pop-out windows (opened from the 'View' menu) -----------------------
    # The notch list, predicted-lines table and an Info/help panel live in their
    # own Toplevels (created hidden) so they don't crowd or overflow the input
    # column. Closing a window just hides it; the menu re-opens it.
    _popups = {}

    def _ensure_popup(key, title, w, h):
        top = tk.Toplevel(root)
        top.withdraw()
        top.title(title)
        top.geometry(f'{w}x{h}')
        top.protocol('WM_DELETE_WINDOW', top.withdraw)
        _popups[key] = top
        return top

    def _show_popup(key):
        top = _popups.get(key)
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift()

    _notch_top = _ensure_popup('notch', 'Notch list', 400, 500)
    ttk.Label(_notch_top, padding=6, wraplength=380, justify='left',
              text='Click a peak in the plot to add it; click an added peak to REMOVE it. '
                   'Untick a member here to drop it from the notching while keeping its '
                   '(greyed) marker in the plot. Each width is an absolute HALF-width (±reach) '
                   'in n·t µm (default 3).').pack(anchor='w', fill='x')
    # Notch-window Fine toggle: step the per-peak width spinboxes 10× finer (1 → 0.1 µm).
    notch_fine_var = tk.BooleanVar(value=False)
    _notch_hdr = ttk.Frame(_notch_top, padding=(6, 0))
    _notch_hdr.pack(anchor='w', fill='x')
    ttk.Checkbutton(_notch_hdr, text='fine steps (÷10)', variable=notch_fine_var,
                    command=lambda: _refresh_notch_list()).pack(side='left')
    notch_list_frame = ttk.Frame(_notch_top, padding=6)
    notch_list_frame.pack(fill='both', expand=True)

    _lines_top = _ensure_popup('lines', 'Predicted lines', 400, 360)
    ttk.Label(_lines_top, padding=6,
              text='Forward-model lines (selectable / copyable):').pack(anchor='w')
    _lines_frame = ttk.Frame(_lines_top, padding=6)
    _lines_frame.pack(fill='both', expand=True)

    _info_top = _ensure_popup('info', 'Info', 600, 540)
    info_text = tk.Text(_info_top, wrap='word', borderwidth=0,
                        font=('TkDefaultFont', 11), padx=12, pady=12)
    info_text.pack(fill='both', expand=True)

    # Line-colormap chooser (Settings ▸ Line colormap ▸ Choose colorway…). Wide enough for the
    # readonly Combobox, which sizes to its LONGEST value — cmap_names is the whole matplotlib
    # registry (e.g. 'gist_yarg_r'), so `width=14` does not bound it.
    _cmap_top = _ensure_popup('cmap', 'Line colormap', 340, 130)
    ttk.Label(_cmap_top, padding=6, wraplength=320, justify='left',
              text='Colour map for the predicted forward-model line stems.').pack(anchor='w',
                                                                                  fill='x')
    _cmap_row = ttk.Frame(_cmap_top, padding=6)
    _cmap_row.pack(anchor='w', fill='x')
    ttk.Label(_cmap_row, text='Line colormap:').pack(side='left')
    cmap_cb = ttk.Combobox(_cmap_row, textvariable=cmap_var, values=cmap_names,
                           state='readonly', width=14)
    cmap_cb.pack(side='left', fill='x', expand=True, padx=(6, 0))
    # cmap_var has NO trace, so the redraw must be triggered explicitly here (lambda because
    # _update is defined further down, and to swallow the event arg).
    cmap_cb.bind('<<ComboboxSelected>>', lambda e: _update())
    ttk.Checkbutton(_cmap_top, text='skip faint (hard-to-see light colours)', variable=skip_var,
                    command=lambda: _update()).pack(anchor='w', padx=12)

    _fit_hist_top = _ensure_popup('history', 'Fit history', 330, 400)
    ttk.Label(_fit_hist_top, padding=6, wraplength=310, justify='left',
              text='Previous "Compute fits" runs (newest first), labelled by the fitted '
                   'Background/Sample n. Click to restore its inputs + notch settings; '
                   '✕ removes an entry.').pack(anchor='w', fill='x')
    _hist_frame = ttk.Frame(_fit_hist_top, padding=6)
    _hist_frame.pack(fill='both', expand=True)

    # ---- Results-vs-pressure pop-out: live panels vs pressure + CSV export. Always a 2×3 grid:
    #   n_s  n_medium  [n_layer2]    (indices: sample / medium / layer2; n_layer2 only when Layer 2 present)
    #   t_s  t_layer2   L       (the thickness each one goes with; L = d1+t+d2, the whole gap)
    # L is PERSISTENT — with no Layer 2 it is iii/n_medium and must equal t_s + t_layer2, so the
    # panel doubles as a live consistency check on the three picks. The top-right slot is left as
    # bare whitespace (no axes at all, so it doesn't read as a panel that failed to plot) until the
    # Layer 2 box is ticked, at which point it becomes n_layer2. n_layer2/n_medium are fixed inputs rather than
    # solved values, but they are plotted so a series' assumed indices sit beside what they derive.
    _results_top = _ensure_popup('results', 'Results vs pressure', 900, 660)
    _res_hdr = ttk.Frame(_results_top, padding=6)
    _res_hdr.pack(fill='x')
    ttk.Button(_res_hdr, text='Export results CSV',
               command=lambda: _export_results()).pack(side='left')
    ttk.Button(_res_hdr, text='Overlay models…',
               command=lambda: _open_model_menu()).pack(side='left', padx=(8, 0))
    _res_count = ttk.Label(_res_hdr, text='0 points')
    _res_count.pack(side='left', padx=(8, 0))
    res_fig = Figure(figsize=(8.7, 5.6))
    res_ax = {}
    _res_has_n_layer2 = {'v': None}     # whether the n_layer2 slot is currently built (None = not yet built)
    # Hover state: 'pts' maps axis-key → [(x,y), …] for the point that panel currently draws (set
    # each refresh); 'annot' maps axis-key → its lazily-created annotation artist. The annotation
    # lives on the axis, so it must be rebuilt whenever the axes are (Layer 2 toggle) — cleared
    # here and repopulated on demand by the motion handler.
    _res_hover = {'pts': {}, 'annot': {}}
    # EoS-overlay anchor override, per panel that carries an EoS curve. The value is the dataset
    # Per-EoS-curve anchor override. Keyed by (panel, eos_name) → {'dk': str, 'curve': label} or
    # absent = auto (lowest-pressure recorded point). 'dk' is the anchor point's dataset key (survives
    # edits to other points); 'curve' is _RES_RECORDED (the recorded value) or an overlay draw label
    # (that curve's re-solved value at the point). A stale entry (point dropped / curve unchecked)
    # silently falls back to auto.
    _res_anchor_dk = {}
    # EoS panels: the thickness panels that can carry EoS overlays, and each panel's rkey + which
    # material var seeds the first dropdown's default (t_s has no material entry → None default).
    _RES_EOS_PANELS = {'L': 'L_um', 't_layer2': 't_layer2_um', 't_s': 't_s_um'}
    # Source-of-truth EoS SELECTIONS per panel (list of EoS names; the draw loop reads this, so it
    # works whether or not the overlay menu is built). The menu widgets below are just an editor that
    # syncs to it. Persisted in series_continuity.json; reset to material defaults on a series switch.
    _res_eos_sel = {'L': [], 't_layer2': [], 't_s': []}
    # Per-panel EoS-editor widgets (exist only while the overlay menu is built).
    _res_eos_vars = {'L': [], 't_layer2': [], 't_s': []}   # StringVars mirroring _res_eos_sel rows
    _res_eos_rows = {'L': [], 't_layer2': [], 't_s': []}   # parallel packed frames (resize/removal)
    _res_eos_cbs = {'L': [], 't_layer2': [], 't_s': []}    # parallel comboboxes (values dedup)
    # Row-0 label widget per panel. t_layer2's text tracks the SERIES subscript (tₘ/t₂/t_{m/2}), the
    # same source as its plot y-label, so the menu can't say t₂ while the panel is drawn as tₘ.
    _res_eos_lbls = {}
    # Track the material a panel's first-row default was derived from, so the derived default only
    # re-applies when the material changes — not on every redraw (manual picks survive).
    _res_eos_defaulted = {'L': object(), 't_layer2': object(), 't_s': object()}
    # EOS overlay curves for the hover legend: axis-key → LIST of {'line','label','annot'} (a panel
    # can carry several EoS now). The label tags on hover over the dashed curve; rebuilt each refresh.
    _res_eos = {}

    def _res_eos_material(panel):
        """The material-model name whose EoS a panel's first-row default derives from: L from the
        Medium; t_layer2 from the Layer 2 material when present else the Medium (with no Layer 2 the
        d₁/d₂ region is medium); t_s has no material entry."""
        if panel == 'L':
            return medium_model_var.get()
        if panel == 't_layer2':
            return (layer2_model_var.get() if layer2_present.get() else medium_model_var.get())
        return None                                  # t_s: no material → None default

    def _res_eos_default_for(panel):
        """Default EoS name for a panel's first dropdown, mapped from its material via _MATERIAL_EOS
        (unknown / air / manual / t_s → _EOS_NONE)."""
        return _MATERIAL_EOS.get(_res_eos_material(panel), _EOS_NONE)

    def _rederive_eos_defaults():
        """When a panel's driving material has changed since its default was applied, re-seed row 0's
        EoS to the new material default in the source-of-truth _res_eos_sel (and the editor widget if
        the menu is built). Only fires on an actual material change (tracked by _res_eos_defaulted),
        so manual picks survive redraws."""
        for _panel in ('L', 't_layer2', 't_s'):
            _mat = _res_eos_material(_panel)
            if _mat == _res_eos_defaulted.get(_panel):
                continue                              # material unchanged → leave selections alone
            _res_eos_defaulted[_panel] = _mat
            _dflt = _res_eos_default_for(_panel)
            if _res_eos_sel.get(_panel):              # replace row 0's selection
                _res_eos_sel[_panel][0] = _dflt
            else:
                _res_eos_sel[_panel] = [_dflt]
            if _res_eos_vars.get(_panel):             # menu built → mirror into the widget
                _res_eos_busy['v'] = True
                try:
                    _res_eos_vars[_panel][0].set(_dflt)
                    _refresh_eos_values(_panel)
                finally:
                    _res_eos_busy['v'] = False
    # ── Alternative-medium overlay: re-solve every recorded point under each checked RI model and
    # draw its own-colour curve on the panels (n_s, n_layer2, [n_medium], t_s, t_layer2, L). The re-derivation is
    # EXACT because the recorded solve conserves the sample optical path A (see solve_paths), so it
    # reconstructs A/C/iii from the stored solved values and re-runs solve_paths with the model's
    # per-point n. '__recorded__' is a special key (NOT a medium model): the "As recorded" curve,
    # which plots each point with its OWN recorded values, coloured per point by that point's medium
    # (a series may mix media — e.g. Ar then air after a leak). The medium models re-solve EVERY
    # point under one model (a "what if uniformly this medium" comparison).
    _RES_RECORDED = '__recorded__'
    # TWO independent model check-sets over _MEDIUM_N_OF_P: the MEDIUM set (also holds the shared
    # '__recorded__' toggle) drives the n_medium/L panels; the LAYER2 set drives n_layer2/t_layer2.
    # The n_s/t_s panels depend on BOTH, so they show the CROSS-PRODUCT of the two (see the precompute
    # in _refresh_results_plot). An unchecked side means "hold as recorded".
    _res_models = {}          # key ('__recorded__' or model name) → tk.BooleanVar  (MEDIUM set)
    _res_layer2_models = {}   # model name → tk.BooleanVar                          (LAYER2 set)
    _res_model_colors = {}     # draw label (medium/layer2 name or 'm × l' combo) → colour, per redraw
    _RES_RECORDED_COLOR = 'steelblue'   # fallback colour for a manual/unknown-medium recorded point
    # Overlay curve colours come from the LOCAL qualitative table (_QUAL_MAPS), taken in INDEX ORDER
    # (like the forward-model stems). The PRIMARY map is _res_cmap_var (default tab10). When the
    # curves outnumber the primary's colours, the chain auto-extends into further maps, each surfaced
    # as an override dropdown (_res_overflow_vars) so the user can swap which map continues.
    _res_cmap_var = tk.StringVar(value=_QUAL_DEFAULT)
    _res_overflow_vars = []          # StringVars for the auto-filled 'Next colours:' override dropdowns
    _res_overflow_rows = []          # their packed frames (for resize + removal when no longer needed)
    _res_overflow_cbs = []           # their comboboxes (values pruned of maps used above in the chain)
    _res_overflow_anchor = {'w': None}  # overflow rows pack `before` this (the skip-faint row)
    _res_overflow_want = {'chain': [_QUAL_DEFAULT]}  # chain _res_effective_colors resolved this refresh
                                     # (primary + overrides + auto-added maps); menu syncs dropdowns to it
    _res_models[_RES_RECORDED] = tk.BooleanVar(value=True)   # 'As recorded' on by default
    for _mname in _MEDIUM_N_OF_P:
        _res_models[_mname] = tk.BooleanVar(value=False)
        _res_layer2_models[_mname] = tk.BooleanVar(value=False)
    _res_model_top = {'v': None}     # lazily-built checkbox Toplevel
    _res_swatches = {}               # medium model name → its menu swatch Label (recoloured each refresh)
    _res_layer2_swatches = {}        # layer2 model name → its menu swatch Label
    _res_layer2_section = []         # the Layer 2 section's [(widget, pack_opts), …] — packed/forgotten
                                     # together so the section only shows when a Layer 2 exists
    _res_layer2_anchor = {'w': None} # the colormap row; Layer 2 widgets pack `before` it to keep order
    _res_layer2_shown = {'v': None}  # explicit packed-state (winfo_ismapped is unreliable pre-deiconify)
    # Per-refresh cache for the hover handler: axis-key → [ {'line','label','annot','xy'} , … ], one
    # per model curve on that panel (parallels _res_eos but a list, since a panel can carry many).
    _res_model_hover = {}
    # Guard so the per-series default check runs once per series (on the id changing), not on every
    # redraw — otherwise it would keep re-checking the recorded model and fight manual toggles.
    _res_defaulted_for = {'sid': object()}   # sentinel ≠ any real series id → defaults on first view

    def _series_has_layer2():
        """True when ANY recorded point in the active series has a distinct Layer 2 (n_layer2 ≠
        n_medium — the same per-point test the overlay precompute uses). When no point has one, the
        Layer 2 overlay models are inert (the layer2 series is empty and the n_s/t_s cross-product
        collapses to the medium set), so the menu hides that whole section."""
        for _r in active_series.get('points', {}).values():
            _nm = _r.get('n_medium'); _nl2 = _r.get('n_layer2')
            if _nm is not None and _nl2 is not None and abs(_nm - _nl2) > 1e-12:
                return True
        return False

    def _series_layer2_subscript():
        """Subscript for the d₁/d₂-material axis labels (n/t) on the results plot, reflecting the
        recorded SERIES: '2' if every point had a Layer 2, 'm' if none did, 'm/2' if the series mixes.
        A point 'has Layer 2' iff n_layer2 ≠ n_medium. Empty series → 'm'."""
        _has = _hasnt = False
        for _r in active_series.get('points', {}).values():
            _nm = _r.get('n_medium'); _nl2 = _r.get('n_layer2')
            if _nm is None or _nl2 is None:
                continue
            if abs(_nm - _nl2) > 1e-12:
                _has = True
            else:
                _hasnt = True
        if _has and _hasnt:
            return 'm/2'
        return '2' if _has else 'm'

    def _row_medium(row):
        """The medium model THIS recorded point was solved under (the outer material — the one that
        can leak). New points store it on the row; old points (recorded before per-point media) fall
        back to the series-wide seed. Returns a name string (possibly 'Other'/unknown) or None if
        neither is available."""
        mm = row.get('medium_model')
        if mm:
            return mm
        return (active_series.get('materials') or {}).get('medium_model')

    def _res_point_color(row):
        """Draw colour for one recorded point on the 'As recorded' curve: the colour of its own
        medium (so a medium's recorded points match its overlay), or the recorded fallback colour
        for a manual/unknown medium."""
        return _res_model_colors.get(_row_medium(row), _RES_RECORDED_COLOR)

    # Combination label for an n_s/t_s cross-product curve. `m`/`l` are a medium and a layer2 draw
    # label; the special _RES_RECORDED sentinel means "as recorded" on that axis and is shown as a
    # bare material name (e.g. medium 'air' × recorded-layer2 reads just 'air'; both recorded is the
    # 'As recorded' curve and never enters the combo set).
    def _res_combo_label(m, l):
        if m == _RES_RECORDED:
            return str(l)
        if l == _RES_RECORDED:
            return str(m)
        return f'{m} × {l}'

    def _tk_color(c):
        """A Tk-usable colour string for a menu swatch. _palette returns matplotlib colours (RGBA
        tuples), which a tk widget `background=` rejects — convert those to hex. Pass strings (e.g.
        'gray') through unchanged."""
        if isinstance(c, str):
            return c
        try:
            import matplotlib.colors as _mc
            return _mc.to_hex(c)
        except Exception:
            return 'gray'

    def _res_effective_colors(extra_labels=()):
        """Map every draw label → its colour, assigned in INDEX ORDER from the local qualitative
        chain (no sampling). Label order is FIXED: the medium/layer2 model names first (registry
        order), then the n_s/t_s combination labels. Because each label keeps its position, a named
        material's colour never shifts when combos are added/removed — index 0 is always index 0.

        The chain = the primary map (_res_cmap_var) then any chosen overflow maps, and if that still
        can't colour every label it AUTO-EXTENDS into the next unused _QUAL_NAMES maps. The resolved
        chain is stashed in _res_overflow_want so the menu can surface one override dropdown per
        auto/added continuation map. `extra_labels` are the combo labels for the current draw."""
        _skip = skip_var.get()
        base = list(_MEDIUM_N_OF_P)
        extras = [l for l in dict.fromkeys(extra_labels) if l not in base]
        labels = base + extras
        # Chain: primary + user-chosen overflow overrides, de-duplicated in order.
        chain = []
        for _nm in [_res_cmap_var.get()] + [v.get() for v in _res_overflow_vars if v.get()]:
            if _nm in _QUAL_MAPS and _nm not in chain:
                chain.append(_nm)
        if not chain:
            chain = [_QUAL_DEFAULT]
        # Auto-extend into unused maps until every label has a colour (bounded: 13 maps ≫ any count).
        _cols, _short = _qual_colors(chain, len(labels), _skip)
        while _short > 0:
            _nxt = next((m for m in _QUAL_NAMES if m not in chain), None)
            if _nxt is None:
                break                                    # every map used → wrap (rare); accept repeats
            chain.append(_nxt)
            _cols, _short = _qual_colors(chain, len(labels), _skip)
        if _short > 0 and _cols:                          # all maps exhausted → wrap to fill
            _cols = [_cols[i % len(_cols)] for i in range(len(labels))]
        _res_overflow_want['chain'] = chain               # menu reads this to sync override dropdowns
        return {_lab: _cols[_i] for _i, _lab in enumerate(labels) if _i < len(_cols)}

    def _res_default_check():
        """Open a series on its 'As recorded' curve only (all model overlays off) — but ONLY the
        first time a given series is viewed (tracked by _res_defaulted_for), so manual toggles on
        later redraws are preserved. The recorded curve already conveys each point's medium (by
        colour); the user adds model overlays to compare."""
        sid = active_series.get('id')
        if _res_defaulted_for['sid'] == sid:
            return
        _res_defaulted_for['sid'] = sid
        for _mn, _var in _res_models.items():
            _want = (_mn == _RES_RECORDED)
            if bool(_var.get()) != _want:
                _var.set(_want)

    def _sync_layer2_section():
        """Show the 'Layer 2 models' section only when the active series has a distinct Layer 2;
        otherwise hide its widgets (they'd be inert — no layer2 point to re-solve). Called when the
        menu is (re)opened. When hiding, uncheck any Layer 2 model so no stale combo curve lingers on
        the plot after the section disappears. No-op if the menu hasn't been built yet."""
        if not _res_layer2_section or _res_layer2_anchor['w'] is None:
            return
        if not _res_layer2_anchor['w'].winfo_exists():
            return
        _show = _series_has_layer2()
        # Track packed-state explicitly: winfo_ismapped() reads 0 before the Toplevel is deiconified,
        # so it can't be trusted here (this runs pre-deiconify on first build).
        if _show == _res_layer2_shown['v']:
            return                                   # already in the right state; leave size alone
        _res_layer2_shown['v'] = _show
        if _show:
            for _w, _opts in _res_layer2_section:
                _w.pack(before=_res_layer2_anchor['w'], **_opts)
        else:
            for _w, _opts in _res_layer2_section:
                _w.pack_forget()
            for _v in _res_layer2_models.values():   # drop inert checks so no ghost combo curves
                if _v.get():
                    _v.set(False)
        # Section came or went — resize the min box to the new content so it neither clips nor keeps
        # a hole where the hidden section was.
        _top = _res_model_top['v']
        if _top is not None and _top.winfo_exists():
            _top.minsize(1, 1)                       # release the old floor before re-measuring
            _top.update_idletasks()
            _top.minsize(_top.winfo_reqwidth(), _top.winfo_reqheight())
            _top.geometry('')                        # shrink-to-fit the new request

    _res_overflow_busy = {'v': False}   # guard: programmatic .set() must not trigger a refresh loop

    def _sync_overflow_rows():
        """Make the 'Next colours:' override dropdowns match the colour chain that
        _res_effective_colors resolved this refresh (_res_overflow_want['chain']). chain[0] is the
        primary 'Colours:' map; chain[1:] are continuation maps — one override dropdown each, packed
        before the skip-faint row. Adds/removes rows as the needed count changes and resizes the
        window. Each dropdown is an OVERRIDE: it's pre-filled with the auto-chosen map but the user
        can pick a different one (which re-drives the chain on the next refresh)."""
        top = _res_model_top['v']
        if top is None or not top.winfo_exists() or _res_overflow_anchor['w'] is None:
            return
        want = _res_overflow_want['chain'][1:]           # continuation maps beyond the primary
        changed = len(want) != len(_res_overflow_rows)
        # Grow: add dropdown rows until we have one per continuation map.
        while len(_res_overflow_rows) < len(want):
            _fr = ttk.Frame(top)
            ttk.Label(_fr, text='Next colours:').pack(side='left')
            _var = tk.StringVar()
            _cb = ttk.Combobox(_fr, textvariable=_var, state='readonly', width=14)
            _cb.pack(side='left', fill='x', expand=True, padx=(6, 0))
            _cb.bind('<<ComboboxSelected>>',
                     lambda e: (not _res_overflow_busy['v']) and _refresh_results_plot())
            _fr.pack(before=_res_overflow_anchor['w'], anchor='w', fill='x', padx=10, pady=(0, 2))
            _res_overflow_vars.append(_var)
            _res_overflow_rows.append(_fr)
            _res_overflow_cbs.append(_cb)
        # Shrink: drop trailing rows no longer needed.
        while len(_res_overflow_rows) > len(want):
            _res_overflow_rows.pop().destroy()
            _res_overflow_vars.pop()
            _res_overflow_cbs.pop()
        # Fill each override with its chain map (guarded so the .set() doesn't loop a refresh) and
        # restrict its selectable values to maps NOT already used above it in the chain (primary +
        # preceding overrides), keeping its own value so the readonly combobox can display it.
        _res_overflow_busy['v'] = True
        try:
            _used_above = [_res_overflow_want['chain'][0]]   # the primary
            for _i, (_var, _mapname) in enumerate(zip(_res_overflow_vars, want)):
                if _var.get() != _mapname:
                    _var.set(_mapname)
                _avail = [m for m in _QUAL_NAMES
                          if m not in _used_above or m == _mapname]
                _res_overflow_cbs[_i].config(values=_avail)
                _used_above.append(_mapname)
        finally:
            _res_overflow_busy['v'] = False
        if changed:                                      # row count changed → resize to fit
            top.minsize(1, 1)
            top.update_idletasks()
            top.minsize(top.winfo_reqwidth(), top.winfo_reqheight())
            top.geometry('')

    # ── EoS-overlay dropdowns (one dynamic group per thickness panel) ────────────────────────────
    _res_eos_containers = {}    # panel → the ttk.Frame its dropdown rows pack into
    _res_eos_busy = {'v': False}  # guard: programmatic .set() must not trigger a refresh loop

    def _eos_row_values(panel, self_idx):
        """Selectable EoS names for row `self_idx` of `panel`: [None] + all models NOT chosen in the
        panel's OTHER rows (so a panel can't draw the same EoS twice), keeping this row's own value."""
        _others = {v.get() for i, v in enumerate(_res_eos_vars[panel])
                   if i != self_idx and v.get() != _EOS_NONE}
        _own = _res_eos_vars[panel][self_idx].get()
        return [_EOS_NONE] + [m for m in sorted(_EOS_MODELS)
                              if m not in _others or m == _own]

    def _refresh_eos_values(panel):
        """Re-prune every row's values in `panel` (called after any add/remove/selection)."""
        for _i, _cb in enumerate(_res_eos_cbs[panel]):
            if _cb.winfo_exists():
                _cb.config(values=_eos_row_values(panel, _i))

    def _commit_eos_sel(panel):
        """Copy the editor widgets' values → the source-of-truth _res_eos_sel[panel] (what the draw
        loop reads), so a change survives closing the menu and gets persisted with the series."""
        _res_eos_sel[panel] = [v.get() for v in _res_eos_vars[panel]]

    def _reset_eos_state():
        """Clear EoS selections + anchors and arm the material-default re-derivation (used on a
        series switch, and before a continuity load overwrites them). Rebuilds the editor rows if the
        menu is open."""
        for _p in ('L', 't_layer2', 't_s'):
            _res_eos_sel[_p] = []
            _res_eos_defaulted[_p] = object()        # ≠ any material → _rederive re-seeds row 0
        _res_anchor_dk.clear()
        if _res_model_top['v'] is not None and _res_model_top['v'].winfo_exists():
            _build_eos_section_refresh()

    def _build_eos_section_refresh():
        """Rebuild just the EoS editor rows from _res_eos_sel (after a programmatic selection change,
        e.g. a load/reset), if the menu is built. Destroys + re-adds rows in each container."""
        for _p in ('L', 't_layer2', 't_s'):
            _cont = _res_eos_containers.get(_p)
            if _cont is None or not _cont.winfo_exists():
                continue
            for _fr in _res_eos_rows[_p]:
                _fr.destroy()
            _res_eos_rows[_p].clear(); _res_eos_vars[_p].clear(); _res_eos_cbs[_p].clear()
            _seed = _res_eos_sel.get(_p) or [_res_eos_default_for(_p)]
            for _init in _seed:
                _add_eos_row(_p, initial=_init, refresh=False)
            _commit_eos_sel(_p)
        _resize_model_menu()

    def _remove_eos_row(panel, fr):
        """Remove the given added dropdown row `fr` of `panel` (row 0 is never removable)."""
        if fr not in _res_eos_rows[panel] or _res_eos_rows[panel].index(fr) == 0:
            return
        _i = _res_eos_rows[panel].index(fr)
        _res_eos_rows[panel].pop(_i).destroy()
        _res_eos_vars[panel].pop(_i)
        _res_eos_cbs[panel].pop(_i)
        _commit_eos_sel(panel)
        _refresh_eos_values(panel)
        _resize_model_menu()
        _refresh_results_plot()

    _EOS_SUB_CHR = {'m': 'ₘ', '2': '₂', 'm/2': 'ₘ₍₂₎'}

    def _eos_panel_label(panel):
        """Row-0 label for an EoS panel. t_layer2 takes the SERIES subscript (same source as its plot
        y-label): tₘ with no Layer 2 anywhere, t₂ when every point has one, tₘ₍₂₎ for a mixed series —
        so the menu never reads t₂ against a panel drawn as tₘ."""
        if panel == 't_layer2':
            return 't' + _EOS_SUB_CHR.get(_series_layer2_subscript(), 'ₘ')
        return {'L': 'L', 't_s': 'tₛ'}[panel]

    def _refresh_eos_panel_labels():
        """Re-text the row-0 labels (t_layer2's subscript follows the recorded series, which changes
        as points are recorded / loaded / deleted). No-op when the menu isn't built."""
        for _p, _lbl in list(_res_eos_lbls.items()):
            if _lbl is not None and _lbl.winfo_exists():
                _lbl.config(text=f'{_eos_panel_label(_p)}:')

    def _add_eos_row(panel, initial=_EOS_NONE, refresh=True):
        """Append one EoS dropdown row to `panel`. Row 0 leads with the panel label and an '＋' button
        (add another); later rows are indented under it with a '－' (remove this row). Returns its
        StringVar."""
        _cont = _res_eos_containers.get(panel)
        if _cont is None or not _cont.winfo_exists():
            return None
        _is_first = len(_res_eos_rows[panel]) == 0
        _fr = ttk.Frame(_cont); _fr.pack(anchor='w', fill='x', pady=1)
        if _is_first:
            _lbl = ttk.Label(_fr, text=f'{_eos_panel_label(panel)}:', width=4)
            _lbl.pack(side='left')
            _res_eos_lbls[panel] = _lbl           # re-texted by _refresh_eos_panel_labels()
        else:
            ttk.Label(_fr, text='', width=4).pack(side='left')     # indent under row 0's dropdown
        _var = tk.StringVar(value=initial)
        _cb = ttk.Combobox(_fr, textvariable=_var, state='readonly', width=15)
        _cb.pack(side='left', fill='x', expand=True)
        _cb.bind('<<ComboboxSelected>>',
                 lambda e, p=panel: (not _res_eos_busy['v']) and
                 (_commit_eos_sel(p), _refresh_eos_values(p), _refresh_results_plot()))
        if _is_first:
            ttk.Button(_fr, text='＋', width=2,
                       command=lambda p=panel: _add_eos_row(p)).pack(side='left', padx=(4, 0))
        else:
            ttk.Button(_fr, text='－', width=2,
                       command=lambda p=panel, f=_fr: _remove_eos_row(p, f)).pack(
                           side='left', padx=(4, 0))
        _res_eos_rows[panel].append(_fr)
        _res_eos_vars[panel].append(_var)
        _res_eos_cbs[panel].append(_cb)
        _cb.config(values=_eos_row_values(panel, len(_res_eos_vars[panel]) - 1))
        _commit_eos_sel(panel)
        _refresh_eos_values(panel)
        if refresh:
            _resize_model_menu()
            _refresh_results_plot()
        return _var

    def _resize_model_menu():
        """Re-measure the overlay Toplevel to fit its current content (rows added/removed)."""
        _top = _res_model_top['v']
        if _top is not None and _top.winfo_exists():
            _top.minsize(1, 1)
            _top.update_idletasks()
            _top.minsize(_top.winfo_reqwidth(), _top.winfo_reqheight())
            _top.geometry('')

    def _build_eos_section(top):
        """Build the 'EoS overlays' section: one container per thickness panel. Row 0 leads with the
        panel label + dropdown + '＋'; extra rows sit under it with a '－'. Seeds rows from the
        source-of-truth _res_eos_sel (material default if empty). Rebuilt with the menu."""
        ttk.Separator(top, orient='horizontal').pack(fill='x', padx=8, pady=(6, 2))
        ttk.Label(top, text='EoS overlays', font=('TkDefaultFont', 9, 'bold')).pack(
            anchor='w', padx=8, pady=(0, 2))
        for _panel in ('L', 't_layer2', 't_s'):
            _cont = ttk.Frame(top); _cont.pack(anchor='w', fill='x', padx=10)
            _res_eos_containers[_panel] = _cont
            _res_eos_vars[_panel].clear(); _res_eos_rows[_panel].clear(); _res_eos_cbs[_panel].clear()
            _seed = _res_eos_sel.get(_panel) or [_res_eos_default_for(_panel)]
            for _init in _seed:
                _add_eos_row(_panel, initial=_init, refresh=False)
            _commit_eos_sel(_panel)      # normalise _res_eos_sel to the rows just built
            _res_eos_defaulted[_panel] = _res_eos_material(_panel)

    def _open_model_menu():
        """Show the overlay chooser: 'As recorded' plus two independent model check-sets — Medium
        models (drive n_medium/L) and Layer 2 models (drive n_layer2/t_layer2); n_s/t_s show the
        cross-product of the two. Built lazily on first open, then re-shown (never destroyed — the
        BooleanVar traces that drive the redraw must survive closing). Mirrors _ensure_popup's
        withdraw-on-close pattern. A primary colour map + auto-filled overflow dropdowns + a
        skip-faint toggle recolour everything, plus a per-panel EoS-overlay chooser."""
        top = _res_model_top['v']
        if top is None or not top.winfo_exists():
            top = tk.Toplevel(root)
            top.title('Overlay models')
            top.protocol('WM_DELETE_WINDOW', top.withdraw)
            _res_model_top['v'] = top
            ttk.Label(top, text='“As recorded” plots each point with its own recorded values, '
                               'coloured by that point’s medium. Medium and Layer 2 models re-solve '
                               'the points; nₛ/tₛ show every (medium × layer2) combination.',
                      justify='left', wraplength=300).pack(anchor='w', padx=8, pady=(8, 4))
            # 'As recorded' first (no swatch — it is multi-coloured, per point).
            _rr = ttk.Frame(top); _rr.pack(fill='x', padx=10, pady=1)
            tk.Label(_rr, text='  ', background='#dddddd', relief='solid',
                     borderwidth=1).pack(side='left', padx=(0, 6))
            ttk.Checkbutton(_rr, text='As recorded (per-point medium)',
                            variable=_res_models[_RES_RECORDED]).pack(side='left')
            # A labelled section of swatch+checkbox rows over _MEDIUM_N_OF_P bound to `varset`, with
            # its swatches stored in `swatches` for per-refresh recolouring. When `collect` is given,
            # the section's top-level widgets are appended to it (so it can be packed/forgotten as a
            # unit) instead of being shown immediately.
            def _model_section(title, varset, swatches, collect=None):
                _widgets = []
                _sep = ttk.Separator(top, orient='horizontal'); _widgets.append(
                    (_sep, dict(fill='x', padx=8, pady=(6, 2))))
                _hdr = ttk.Label(top, text=title, font=('TkDefaultFont', 9, 'bold'))
                _widgets.append((_hdr, dict(anchor='w', padx=8, pady=(0, 2))))
                for _mn in _MEDIUM_N_OF_P:
                    fr = ttk.Frame(top)
                    sw = tk.Label(fr, text='  ', background=_tk_color(_res_model_colors.get(_mn, 'gray')),
                                  relief='solid', borderwidth=1)
                    sw.pack(side='left', padx=(0, 6))
                    swatches[_mn] = sw
                    ttk.Checkbutton(fr, text=_mn, variable=varset[_mn]).pack(side='left')
                    _widgets.append((fr, dict(fill='x', padx=10, pady=1)))
                if collect is None:
                    for _w, _opts in _widgets:
                        _w.pack(**_opts)
                else:
                    collect.extend(_widgets)   # deferred: _sync_layer2_section packs these
            _model_section('Medium models (outer / etalon)', _res_models, _res_swatches)
            # Layer 2 section built but NOT packed here — _sync_layer2_section shows it only when the
            # series actually has a Layer 2, packing before the colormap row to preserve order.
            _res_layer2_section.clear()
            _res_layer2_shown['v'] = None    # fresh build → force the next sync to (un)pack
            _model_section('Layer 2 models (beside sample)', _res_layer2_models,
                           _res_layer2_swatches, collect=_res_layer2_section)
            ttk.Separator(top, orient='horizontal').pack(fill='x', padx=8, pady=(6, 4))
            _cmrow = ttk.Frame(top); _cmrow.pack(anchor='w', fill='x', padx=10, pady=(0, 2))
            _res_layer2_anchor['w'] = _cmrow   # Layer 2 widgets pack `before` this
            ttk.Label(_cmrow, text='Colours:').pack(side='left')
            _cmcb = ttk.Combobox(_cmrow, textvariable=_res_cmap_var, values=cmap_names,
                                 state='readonly', width=14)
            _cmcb.pack(side='left', fill='x', expand=True, padx=(6, 0))
            _cmcb.bind('<<ComboboxSelected>>', lambda e: _refresh_results_plot())
            # 'skip faint' toggle (shared with the stems chooser) — recolours on change.
            _skiprow = ttk.Frame(top); _skiprow.pack(anchor='w', fill='x', padx=10, pady=(0, 6))
            _res_overflow_anchor['w'] = _skiprow   # auto-fill overflow rows pack `before` this
            ttk.Checkbutton(_skiprow, text='skip faint (hard-to-see light colours)',
                            variable=skip_var,
                            command=lambda: _refresh_results_plot()).pack(side='left')
            _build_eos_section(top)
            _sync_layer2_section()
            # Size to the packed content and forbid shrinking below it, so nothing clips.
            top.update_idletasks()
            top.minsize(top.winfo_reqwidth(), top.winfo_reqheight())
        else:
            _sync_layer2_section()   # presence may have changed since the menu was last shown
        _sync_overflow_rows()        # match override dropdowns to the current colour chain
        top.deiconify(); top.lift()

    def _build_res_axes(with_n_layer2):
        """(Re)create the results axes. The 2×3 grid is fixed; only the top-right (n_layer2) slot
        comes and goes with the Layer 2 flag — when absent no axes are created there, leaving
        whitespace (with no Layer 2, n_layer2 = n_medium, so a separate panel is redundant).
        Called on the first refresh and whenever that flag changes."""
        res_fig.clf()
        gs = res_fig.add_gridspec(2, 3, hspace=0.5, wspace=0.45)
        res_ax.clear()
        # Columns pair an index (top) with its thickness (bottom): n_s/t_s, n_medium/L (L = iii/
        # n_medium, the whole gap), n_layer2/t_layer2. L sits under n_medium; t_layer2 under n_layer2.
        res_ax.update({'n_s': res_fig.add_subplot(gs[0, 0]),
                       'n_medium': res_fig.add_subplot(gs[0, 1]),
                       't_s': res_fig.add_subplot(gs[1, 0]),
                       'L':   res_fig.add_subplot(gs[1, 1]),
                       't_layer2': res_fig.add_subplot(gs[1, 2])})
        if with_n_layer2:
            res_ax['n_layer2'] = res_fig.add_subplot(gs[0, 2])
        _res_has_n_layer2['v'] = bool(with_n_layer2)
        # Annotation artists live on the now-discarded axes; drop them so the hover handler
        # recreates fresh ones on the rebuilt axes.
        _res_hover['annot'].clear()

    res_canvas = FigureCanvasTkAgg(res_fig, master=_results_top)
    res_canvas.get_tk_widget().pack(fill='both', expand=True)

    def _rebuild_results_view():
        """Project the ACTIVE series' recorded points into the flat `results` list (the plot/export
        view), tagged with the series label, sorted by pressure. Only the current series is shown —
        continuity is one-series-at-a-time — so this is the single place `results` is populated."""
        results[:] = []
        for row in active_series['points'].values():
            results.append({**row, 'series_id': active_series['id'],
                            'series': active_series['label']})
        results.sort(key=lambda r: (r.get('pressure_gpa') is None,
                                    r.get('pressure_gpa') or 0.0))

    def _panel_curve_value(rkey, dk, pg, curve, panel_series):
        """y-value the anchor's chosen `curve` has for point `dk` (pressure `pg`). _RES_RECORDED →
        the point's own recorded row[rkey]. An overlay draw label → that curve's re-solved value at
        this pressure, from `panel_series` (the panel's precomputed {label: [(pg,row,dk),…]}). None if
        the curve/point is gone."""
        if curve == _RES_RECORDED:
            return active_series['points'].get(dk, {}).get(rkey)
        _ser = (panel_series or {}).get(curve)
        if not _ser:
            return None
        # Match by DATASET KEY, not by pressure: a series can hold several points at one pressure
        # (samples at ambient, or a compression/decompression pair), and a pressure match returned
        # whichever came first — i.e. a sibling's value for the anchored point.
        for _pg, _rd, _dk in _ser:
            if _dk == dk:
                return _rd.get(rkey)
        return None

    def _resolve_anchor(panel, rkey, p_floor, eos_name, panel_series):
        """Pick the (pressure, value) the EoS overlay `eos_name` on `panel` should pass through.

        Returns (p_anchor, y_anchor, p_lo, p_hi, is_override) or None when no point on the drawable
        branch (pressure ≥ p_floor, value present) exists. p_lo/p_hi bound the branch for the curve's
        x-range (always the recorded pressure span, whatever curve supplies y). `panel_series` is the
        panel's precomputed overlay series (for an overlay-curve anchor's value).

        Anchor: the per-EoS right-click override (_res_anchor_dk[(panel,eos_name)] = {'dk','curve'})
        when its point is still on the branch and the chosen curve still yields a value; else the
        LOWEST-pressure recorded point. A stale override is dropped so it falls back to auto."""
        # Recorded-branch candidates (drive the x-range + the auto anchor's pressure/value).
        cand = []
        for dk, row in active_series['points'].items():
            pg = row.get('pressure_gpa')
            yv = row.get(rkey)
            if pg is None or yv is None or pg < p_floor:
                continue
            cand.append((pg, yv, dk))
        if not cand:
            return None
        p_lo = min(c[0] for c in cand)
        p_hi = max(c[0] for c in cand)
        _key = (panel, eos_name)
        over = _res_anchor_dk.get(_key)
        if over is not None:
            hit = next((c for c in cand if c[2] == over.get('dk')), None)
            if hit is not None:
                yv = _panel_curve_value(rkey, hit[2], hit[0],
                                        over.get('curve', _RES_RECORDED), panel_series)
                if yv is not None:
                    return (hit[0], yv, p_lo, p_hi, True)
            _res_anchor_dk.pop(_key, None)   # stale (point dropped / curve gone) → auto
        pa, ya, _ = min(cand, key=lambda c: c[0])   # lowest-pressure recorded point
        return (pa, ya, p_lo, p_hi, False)

    def _rederive_row(row, n_layer2_new, n_medium_new):
        """Re-solve one recorded point under a different medium/layer2 index.

        Reconstructs the three optical paths from the recorded SOLVED values (the ground truth) —
        A = n_s·t_s, C = A + nl2tl2_um, iii = n_medium·L — then re-runs the shared solve_paths() with
        the new indices. Because the recorded solve conserved A (solve_paths' A-conserving clamps),
        this reconstruction is exact, so re-derivation with the recorded indices (n_layer2_new =
        row['n_layer2'], n_medium_new = row['n_medium']) reproduces the recorded values (except a
        t_s=0 point, where A was unavoidably lost). Returns a dict with the same rkeys the plot
        `spec` uses, or None if a needed field is missing or an index is non-positive.
        """
        try:
            n_s = float(row['n_s']); t_s = float(row['t_s_um'])
            nmtm = float(row['nl2tl2_um'])
            n_medium_rec = float(row['n_medium']); L = float(row['L_um'])
        except (KeyError, TypeError, ValueError):
            return None
        A = n_s * t_s
        C = A + nmtm
        iii = n_medium_rec * L
        sp = solve_paths(A, C, iii, n_layer2_new, n_medium_new)
        if sp is None:
            return None
        return {'n_s': sp['n_s'], 'n_layer2': n_layer2_new, 'n_medium': n_medium_new,
                't_s_um': sp['t_s'], 't_layer2_um': sp['t_layer2'], 'L_um': sp['L']}

    def _refresh_results_plot():
        """Redraw the recorded-series panels vs pressure (GPa) for the active series. Points with
        an unparseable pressure are skipped on the plot (they still export). The n_layer2 panel is
        present only while the Layer 2 box is ticked; n_medium and L are always shown."""
        _rebuild_results_view()
        _rederive_eos_defaults()   # re-seed each panel's row-0 EoS if its material changed
        _want_n_layer2 = bool(layer2_present.get())
        if _res_has_n_layer2['v'] != _want_n_layer2:
            _build_res_axes(_want_n_layer2)
        pts = [r for r in results if r.get('pressure_gpa') is not None]
        xs = [r['pressure_gpa'] for r in pts]
        # L (whole gap d₁+t+d₂) and t_layer2 (layer2 alone, d₁+d₂) differ by t_s — the y-labels spell
        # that out so the two panels can't be read as the same length measured twice.
        # d₁/d₂-material panels (n_layer2, t_layer2) take a subscript per the recorded series: 2 (all
        # points had Layer 2), m (none did), or m/2 (mixed).
        _l2sub = _series_layer2_subscript()
        _l2tex = _l2sub.replace('/', '{/}')            # escape '/' for mathtext
        _refresh_eos_panel_labels()   # keep the overlay menu's t-panel label on the same subscript
        spec = [('n_s', 'n_s', '$n_s$'),
                ('n_medium', 'n_medium', '$n_m$'),
                ('n_layer2', 'n_layer2', f'$n_{{{_l2tex}}}$'),
                ('t_s', 't_s_um', '$t_s$ (µm)'),
                ('t_layer2', 't_layer2_um', f'$t_{{{_l2tex}}} = d_1{{+}}d_2$ (µm)'),
                ('L', 'L_um', '$L = d_1{+}t_s{+}d_2$ (µm)')]
        # Per-panel (x, y) point data, keyed by axis; consumed by the hover handler below so it can
        # report the nearest recorded point's value in that panel's own units.
        _res_pts_xy = {}
        _res_eos.clear()      # EOS curves are re-registered below (ax.clear drops the old lines)
        _res_model_curves = {}   # axis-key → [ {'line','label','annot','xy'} , … ]; stashed after loop
        # Pre-check the series' own recorded model (first view only), then resolve the current draw
        # colours from the chosen colormap and recolour the menu swatches to match.
        _res_default_check()
        _show_recorded = _res_models[_RES_RECORDED].get()
        _wl_mid = 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)
        _checked_medium = [m for m in _MEDIUM_N_OF_P if _res_models[m].get()]
        _checked_layer2 = [m for m in _MEDIUM_N_OF_P if _res_layer2_models[m].get()]

        # Per-point index under a (medium_choice, layer2_choice), each choice a model name or the
        # _RES_RECORDED sentinel ("as recorded" on that axis). Returns (n_layer2_new, n_medium_new)
        # or None to skip the point. Model n is at the point's own pressure. n_medium follows the
        # medium choice; n_layer2 follows the layer2 choice ONLY for a point that HAS a Layer 2
        # (row n_layer2 ≠ n_medium) — a point with no Layer 2 has no independent inner layer, so its
        # n_layer2 tracks the chosen medium (user-confirmed rule).
        def _indices_for(row, med_choice, l2_choice):
            _pg = row.get('pressure_gpa')
            if _pg is None or _pg < 0:
                return None
            _rec_nm = row.get('n_medium'); _rec_nl2 = row.get('n_layer2')
            if _rec_nm is None or _rec_nl2 is None:
                return None
            try:
                nm = (float(_MEDIUM_N_OF_P[med_choice](_pg, _wl_mid))
                      if med_choice != _RES_RECORDED else float(_rec_nm))
            except Exception as e:
                print(f'--FFT-GUI: model {med_choice} n(P) failed @ {_pg}: {e}')
                return None
            _has_layer2 = abs(_rec_nm - _rec_nl2) > 1e-12
            if not _has_layer2:
                nl2 = nm                       # no inner layer → layer2 tracks the medium
            elif l2_choice == _RES_RECORDED:
                nl2 = float(_rec_nl2)          # hold recorded layer2
            else:
                try:
                    nl2 = float(_MEDIUM_N_OF_P[l2_choice](_pg, _wl_mid))
                except Exception as e:
                    print(f'--FFT-GUI: model {l2_choice} n(P) failed @ {_pg}: {e}')
                    return None
            return nl2, nm

        def _series_for(med_choice, l2_choice, has_layer2_only=False):
            """Sorted [(pressure, rederived-row, dataset-key)] for a (medium, layer2) choice.
            has_layer2_only drops points with no Layer 2 (used by the layer2-only panels, where such
            a point's n_layer2 is just its medium and adds nothing).

            The dataset key rides along so an EoS anchor can find its point by IDENTITY rather than
            by pressure — several points can share a pressure, and a pressure match would silently
            return a sibling's value (see _panel_curve_value)."""
            _rows = []
            for _dk, _row in active_series['points'].items():
                if has_layer2_only:
                    _rnm = _row.get('n_medium'); _rnl2 = _row.get('n_layer2')
                    if _rnm is None or _rnl2 is None or abs(_rnm - _rnl2) <= 1e-12:
                        continue
                _idx = _indices_for(_row, med_choice, l2_choice)
                if _idx is None:
                    continue
                _rd = _rederive_row(_row, _idx[0], _idx[1])
                if _rd is not None:
                    _rows.append((_row.get('pressure_gpa'), _rd, _dk))
            # Key includes _dk so points at one pressure keep a stable, reproducible order.
            _rows.sort(key=lambda t: (t[0], t[2]))
            return _rows

        # n_medium/L panels: one series per checked medium model (layer2 held as recorded).
        _medium_series = {m: _series_for(m, _RES_RECORDED) for m in _checked_medium}
        # n_layer2/t_layer2 panels: one series per checked layer2 model (medium held as recorded),
        # over points that HAVE a Layer 2 only.
        _layer2_series = {m: _series_for(_RES_RECORDED, m, has_layer2_only=True)
                          for m in _checked_layer2}
        # n_s/t_s panels: cross-product over (checked media ∪ recorded) × (checked layer2 ∪ recorded),
        # minus the (recorded, recorded) cell (that IS the 'As recorded' curve). Each keyed by its
        # combo label; an unchecked axis means "hold as recorded" there.
        _combo_series = {}
        for _mc in (_checked_medium + [_RES_RECORDED]):
            for _lc in (_checked_layer2 + [_RES_RECORDED]):
                if _mc == _RES_RECORDED and _lc == _RES_RECORDED:
                    continue
                _combo_series[_res_combo_label(_mc, _lc)] = _series_for(_mc, _lc)

        # Resolve draw colours now that the combo labels are known, and recolour both swatch sets.
        _res_model_colors.clear()
        _res_model_colors.update(_res_effective_colors(_combo_series.keys()))
        for _sws in (_res_swatches, _res_layer2_swatches):
            for _mn, _sw in _sws.items():
                if _sw.winfo_exists():
                    _sw.config(background=_tk_color(_res_model_colors.get(_mn, 'gray')))
        for akey, rkey, ylab in spec:
            ax = res_ax.get(akey)
            if ax is None:      # n_layer2 slot absent (Layer 2 unticked) — left as whitespace
                continue
            ax.clear()
            # Recorded points for THIS panel, each tagged with its source row (for per-point medium
            # colour/label). Points recorded before a key existed plot as gaps — None isn't
            # plottable — so drop those.
            _xyr = [(x, r.get(rkey), r) for x, r in zip(xs, pts) if r.get(rkey) is not None]
            _xy = [(x, y) for x, y, _r in _xyr]     # plain (x,y) for EOS anchoring / placeholder
            _drew_any = False
            # Model overlays for THIS panel — which curve set applies depends on the panel:
            #   n_medium, L      → medium series (one per checked medium model)
            #   n_layer2, t_layer2 → layer2 series (one per checked layer2 model)
            #   n_s, t_s         → combination series (medium × layer2 cross-product)
            # Each curve carries its draw LABEL (model name or 'm × l'); registered for hover.
            if akey in ('n_medium', 'L'):
                _panel_series = _medium_series
            elif akey in ('n_layer2', 't_layer2'):
                _panel_series = _layer2_series
            else:                                   # n_s, t_s
                _panel_series = _combo_series
            for _label, _ser in _panel_series.items():
                _mxy = [(pg, rd.get(rkey)) for pg, rd, _ in _ser if rd.get(rkey) is not None]
                if _mxy:
                    _mln, = ax.plot([p[0] for p in _mxy], [p[1] for p in _mxy], 'o-',
                                    color=_res_model_colors.get(_label, 'gray'),
                                    lw=1.1, ms=4, zorder=2, picker=True, pickradius=6)
                    _res_model_curves.setdefault(akey, []).append(
                        {'line': _mln, 'label': _label, 'annot': None, 'xy': _mxy})
                    _drew_any = True
            # 'As recorded' curve: each point's OWN recorded value, coloured by that point's medium
            # (so a series that leaked Ar → air shows both colours). One neutral connecting line +
            # a scatter coloured per point, so a medium change is visible without splitting the line.
            if _xyr and _show_recorded:
                ax.plot([p[0] for p in _xyr], [p[1] for p in _xyr], '-',
                        color='#999999', lw=1.0, zorder=3)
                # Compression and decompression are drawn with DIFFERENT markers (filled circle vs
                # open ×): at one pressure they are physically distinct states, so a hysteresis pair
                # would otherwise be two indistinguishable dots stacked on the same x.
                _comp = [t for t in _xyr if not (t[2] or {}).get('decompression')]
                _deco = [t for t in _xyr if (t[2] or {}).get('decompression')]
                if _comp:
                    ax.scatter([p[0] for p in _comp], [p[1] for p in _comp],
                               c=[_res_point_color(r) for _x, _y, r in _comp],
                               s=28, zorder=4, edgecolors='none')
                if _deco:
                    ax.scatter([p[0] for p in _deco], [p[1] for p in _deco],
                               c=[_res_point_color(r) for _x, _y, r in _deco],
                               s=40, zorder=4, marker='x', linewidths=1.6)
                # Hover data: (x, y, medium-name) so the tag can report the point's medium. The
                # decompression tag rides along so the hover can name the state too.
                _res_pts_xy[akey] = [(x, y, (_row_medium(r) or 'Other')
                                      + (' · decompression' if (r or {}).get('decompression') else ''))
                                     for x, y, r in _xyr]
                _drew_any = True
            # EoS overlays: each panel (L, t_layer2, t_s) draws one dashed curve per EoS
            # selected in its dropdown group, anchored per-curve (its own right-click override, else
            # the lowest-pressure recorded point). Distinct colour per EoS on the panel; the label is
            # shown on hover over the curve (not an always-on legend).
            if _xy and akey in _RES_EOS_PANELS:
                _eos_names = [n for n in _res_eos_sel.get(akey, []) if n in _EOS_MODELS]
                _eos_pal = _qual_map_colors(_res_cmap_var.get(), skip_var.get())
                # Start EoS colours at palette index 3 (tab10 red), down the line from the data-point
                # hues so an EoS line reads distinctly. Wraps through the palette for many EoS.
                _eos_off = 3
                for _ei, _ename in enumerate(_eos_names):
                    _emeta = _EOS_MODELS[_ename]
                    _anc = _resolve_anchor(akey, rkey, _emeta['p_floor'], _ename, _panel_series)
                    if _anc is None:
                        continue
                    pa, ya, _lo, _hi, _over = _anc
                    _px = np.linspace(_lo, _hi, 200)
                    try:
                        # EoS gives V(P)/V(anchor); thickness ∝ cube root (isotropic compression).
                        _py = [ya * _emeta['fn'](p, pa) ** (1.0 / 3.0) for p in _px]
                    except Exception:
                        continue     # EoS inversion failed for the range; skip this curve silently
                    _ecol = _eos_pal[(_eos_off + _ei) % len(_eos_pal)] if _eos_pal else 'firebrick'
                    _ln, = ax.plot(_px, _py, '--', color=_ecol, lw=1.3, zorder=1,
                                   picker=True, pickradius=6)
                    _res_eos.setdefault(akey, []).append(
                        {'line': _ln, 'annot': None, 'color': _ecol,
                         'label': f'{_ename} (anchor {pa:g} GPa{", set" if _over else ""})'})
                    _drew_any = True
            if not _drew_any:
                # Nothing drawn: no points at all, or points exist but 'As recorded' and every model
                # (both sets) are unchecked.
                _msg = ('no series shown' if (_xy and not _show_recorded
                                              and not _checked_medium and not _checked_layer2)
                        else 'no points')
                ax.text(0.5, 0.5, _msg, transform=ax.transAxes,
                        ha='center', va='center', color='gray', fontsize=9)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xlabel('Pressure (GPa)', fontsize=9)
            ax.set_ylabel(ylab, fontsize=10)
            ax.grid(alpha=0.3, which='major')
            ax.grid(alpha=0.15, which='minor')
            ax.tick_params(labelsize=8)
            ax.tick_params(which='minor', length=3)
            # Pressure axis: a labeled major tick every 10 GPa with 3 unlabeled minor ticks between
            # them (AutoMinorLocator(4) = 4 sub-intervals) — BUT 10 GPa only labels a plot that spans
            # at least a couple of decades; a few points over a narrow range (e.g. 0–8 GPa) would show
            # no label at all. So pick a "nice" major step (…,1,2,2.5,5,10,…) sized to the drawn span
            # when 10 GPa would give fewer than 2 in-range labels. Minors stay 4-per-major (3 between).
            # The y axis uses a "round"-value MaxNLocator so each panel packs in more read-off ticks
            # than matplotlib's default, with 3 minor ticks between its majors too.
            if _drew_any:
                _x0, _x1 = ax.get_xlim()
                _span = abs(_x1 - _x0)
                # Count how many multiples of 10 fall inside the current view.
                _n10 = int(np.floor(_x1 / 10.0) - np.ceil(_x0 / 10.0)) + 1
                if _span > 0 and _n10 < 2:
                    # Aim for ~4-6 labels across the span, snapped to a 1/2/2.5/5 × 10^k step.
                    _raw = _span / 5.0
                    _mag = 10.0 ** np.floor(np.log10(_raw)) if _raw > 0 else 1.0
                    _step = next((_m * _mag for _m in (1, 2, 2.5, 5, 10) if _m * _mag >= _raw),
                                 10.0 * _mag)
                    ax.xaxis.set_major_locator(MultipleLocator(_step))
                else:
                    ax.xaxis.set_major_locator(MultipleLocator(10))
                ax.xaxis.set_minor_locator(AutoMinorLocator(4))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_minor_locator(AutoMinorLocator(4))
        # Stash for the hover handler (survives across redraws; replaced each refresh). The
        # ax.clear() above orphaned any existing annotation artists, so drop the stale references —
        # the handler recreates them on demand on the freshly-cleared axes.
        _res_hover['pts'] = _res_pts_xy
        _res_hover['annot'].clear()
        _res_model_hover.clear()
        _res_model_hover.update(_res_model_curves)
        _series_tag = f'{active_series["label"]} · ' if active_series['label'] else ''
        _res_count.config(text=f'{_series_tag}{len(results)} points')
        res_canvas.draw_idle()
        # Match the overflow override dropdowns to the colour chain this refresh resolved (no-op if
        # the overlay menu isn't built). _res_effective_colors set _res_overflow_want above.
        try:
            _sync_overflow_rows()
        except NameError:
            pass
        # Keep the Results-plot button's ✓, the two save-state indicators and the pressure dropdown's
        # JSON-status markers in step with the points just redrawn. All four are defined ~2800 lines
        # below (they need the buttons), so they may not exist yet during the initial build — this
        # function is already reachable from the results-popup construction at that point.
        try:
            _sync_results_button()
            _sync_save_buttons()
            _sync_load_button()
            _relabel_pressure_cb()
        except NameError:
            pass

    # Toggling any overlay checkbox (medium models, layer2 models, or 'As recorded') redraws the
    # results panels. Wired here — after _refresh_results_plot exists — so the callback resolves it.
    for _mv in list(_res_models.values()) + list(_res_layer2_models.values()):
        _mv.trace_add('write', lambda *_a: _refresh_results_plot())

    def _export_results():
        _rebuild_results_view()
        if not results:
            status.config(text='No recorded points to export.', foreground='gray')
            return
        d = _resolve_gui_csv_dir(args)
        try:
            d.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            cols = ['series', 'pressure_gpa', 'label', 'stem', 'sample_um', 'sampledia_um',
                    'mediumdia_um', 'n_layer2', 'n_medium', 'n_s', 't_s_um', 't_layer2_um', 'L_um',
                    'nl2tl2_um', 'layer2_model', 'medium_model', 'layer2', 'series_id']
            fpath = d / f'fft_results_series_{stamp}.csv'
            pd.DataFrame(results, columns=cols).to_csv(str(fpath), index=False)
            status.config(text=f'Exported results → {fpath.name}', foreground='darkgreen')
            print(f'--FFT-GUI: wrote {fpath}')
        except Exception as e:
            status.config(text=f'Export failed: {e}', foreground='red')

    def _record_point():
        """Commit the current pressure point to the ACTIVE series: store its solved n/t row AND its
        current inputs (so later pressure points can seed from it, and so switching back restores
        it). Record is the ONLY thing that writes to the in-memory series; it does not touch disk
        (that's "Save session"). If the inputs changed since this point was last recorded, confirm
        before overwriting."""
        sol = state.get('solved')
        if sol is None:
            status.config(text='Assign the Sample, Sample-diamond and Medium-diamond '
                               'peaks before recording.', foreground='red')
            return
        if sol.get('error'):
            status.config(text=f'Cannot record: {sol["error"]}', foreground='red')
            return
        path = state.get('measured_path')
        if path is None:
            status.config(text='Load a spectrum before recording.', foreground='red')
            return
        # Make sure the active series matches the loaded spectrum's folder (it normally does, since
        # _load_into_state sets it; this covers a Record before any explicit switch).
        # Deliberately NOT guarded by _confirm_leave_series: this is a repair path, and plotting a
        # point must never pop a "save the outgoing series?" dialog.
        sid = _series_id_for(path)
        if active_series['id'] != sid:
            _switch_active_series(path)
            sid = active_series['id']
        dk = _dataset_key(path)
        pr = _parse_pressure(Path(path).name)
        stem = Path(path).stem
        # 'label' is PERSISTED (continuity JSON) and EXPORTED (results CSV), so it must be the plain
        # '12.4 GPa' form — pressure_var carries the dropdown's JSON-status marker (§_PLABEL_MARKS).
        row = {'pressure_gpa': pr, 'label': _plain_pressure_label(pressure_var.get()), 'stem': stem,
               # Measured on the way back DOWN from the peak ('..._12p4D_...'). Persisted on the row
               # so the Results plot can mark it without re-parsing filenames, and so hysteresis
               # between a compression/decompression pair at one pressure stays visible.
               'decompression': _is_decompression(Path(path).name),
               'series_id': sid, 'series': active_series['label'],
               'sample_um': sol['sample'], 'sampledia_um': sol['sampledia'],
               'mediumdia_um': sol['mediumdia'],
               'n_layer2': sol['n_layer2'], 'n_medium': sol['n_medium'], 'n_s': sol['n_s'],
               't_s_um': sol['t_s'], 't_layer2_um': sol['t_layer2'], 'L_um': sol['L'],
               'nl2tl2_um': sol['nl2tl2_um'],
               # Per-point medium identity: which medium/layer2 model THIS point was solved
               # under, and whether Layer 2 was PRESENT ('layer2'). Stored on the row (not
               # per-point inputs) so they round-trip through the session JSON, and so a series may
               # mix media (e.g. Ar → air after a decompression leak). The series-wide
               # materials block remains only the seed for new points. Old rows lack these keys;
               # readers backfill via _row_medium / fall back to the series seed for 'layer2'.
               'layer2_model': layer2_model_var.get(),
               'medium_model': medium_model_var.get(),
               'layer2': bool(layer2_present.get())}
        # Per-point 'inputs' carry ONLY per-point numeric/notch state. The material *seed* (names,
        # layer2 flag, models) lives once in active_series['materials'] and is excluded here so the
        # change-detection below doesn't prompt "Overwrite?" merely because a series-wide material
        # name was edited. NOTE: the point's RECORDED medium is captured separately, on the `row`
        # above ('layer2_model'/'medium_model'), so different pressures in one series CAN record
        # different media (e.g. Ar → air after a leak) — that is intentional, not a conflict.
        new_inputs = {k: v for k, v in _snapshot_inputs().items()
                      if k not in _MATERIAL_KEYS}
        prev = active_series['inputs'].get(dk)
        # Ask via _committed_diff (numeric-aware, model-owned fields excluded) rather than a raw
        # prev != new_inputs: a re-formatted-but-identical value (_fmt's %.4g turning '0.0' into
        # '0') would otherwise pop a spurious "Overwrite?" for a point nothing had changed on.
        _changed = _committed_diff() if prev is not None else []
        if prev is not None and _changed:
            _cl = '\n'.join(f'  • {w}' for w in _changed[:8])
            if len(_changed) > 8:
                _cl += f'\n  • …and {len(_changed) - 8} more'
            if not messagebox.askyesno(
                    'Overwrite recorded point?',
                    f'Inputs changed since {_plain_pressure_label(pressure_var.get())} '
                    f'was last recorded in "{active_series["label"]}":\n\n{_cl}\n\n'
                    f'Overwrite its saved values?'):
                status.config(text='Record cancelled.', foreground='gray')
                return
        active_series['points'][dk] = row
        active_series['inputs'][dk] = new_inputs   # committed here — the only write to series memory
        active_series['dirty'] = True
        _refresh_results_plot()
        _refresh_neighbor_hints()
        status.config(text=f'Recorded {_plain_pressure_label(pressure_var.get())} '
                           f'in "{active_series["label"]}" '
                           f'({len(active_series["points"])} points).', foreground='darkgreen')

    def _confirm_leave_point():
        """Guard for navigating AWAY from the current pressure point. True = proceed with the
        navigation, False = abort it.

        Prompts only when there is something to lose: a spectrum is loaded AND
        _live_inputs_differ_from_committed(). Three-way:
          Yes    → _record_point() (the level-1, in-memory/plot save) and proceed
          No     → proceed WITHOUT recording; the live edits are dropped by the incoming load
          Cancel → abort; the CALLER is responsible for leaving the UI on the current point
                   (the two pressure entry points roll the dropdown back differently — see each)

        askyesnocancel returns True / False / None, and closing the dialog with the window ✕ also
        gives None, which correctly reads as Cancel.

        _record_point can decline to record (unsolvable point, or the user answers No to its own
        'Overwrite recorded point?' confirm — so two SEQUENTIAL modals are possible here, which is
        intentional). Its outcome is deliberately NOT propagated: 'Yes' means "try to plot it", and
        if it couldn't, the navigation still proceeds. Trapping the user in a dialog they cannot get
        past would be worse than the lost row."""
        if state.get('measured_path') is None:
            return True
        _what = _committed_diff()
        if not _what:
            return True
        # Spell out WHAT changed: without it an unexpected prompt (or a stubbornly-missing ✓) is
        # impossible to act on — the user can't tell which field is holding it dirty.
        _lines = '\n'.join(f'  • {w}' for w in _what[:8])
        if len(_what) > 8:
            _lines += f'\n  • …and {len(_what) - 8} more'
        _ans = messagebox.askyesnocancel(
            'Plot this point first?',
            f'{_plain_pressure_label(pressure_var.get())} has changes that are not on the results '
            f'plot of "{active_series["label"]}":\n\n'
            f'{_lines}\n\n'
            f'Plot it before leaving?\n\n'
            f'Yes — plot it, then continue\n'
            f'No — discard the changes and continue\n'
            f'Cancel — stay on this pressure point')
        if _ans is None:
            status.config(text='Stayed on this pressure point.', foreground='gray')
            return False
        if _ans:
            _record_point()
        return True

    # Input defaults (spec values), used by "Reset & drop point".
    _num_dflt = {k: str(dflt) for (k, _lab, dflt, _nk, _inc, _unit) in num_specs}

    def _restore_input_defaults(skip=(), *, materials=True):
        """Set every input field back to its spec default (indices/thicknesses, material names, the
        Layer 2 flag) and clear the current channels' notch config. Does NOT touch series memory.
        `skip` names numeric fields to leave alone (e.g. n_diamond when the caller will set it to the
        pressure-dependent EOS value itself, so it isn't visibly set to the constant default first).

        `materials=False` leaves the material identities (names, medium model, Layer 2 flag)
        untouched. Loading another pressure in the SAME series passes that: the materials are
        series-wide, so resetting them here and re-applying them a moment later would make the
        fields visibly flicker through 'medium' on every pressure step.
        """
        for k, v in _num_dflt.items():
            if k in num_vars and k not in skip:
                num_vars[k].set(v)
        if materials:
            for k, v in name_dflt.items():
                if k in name_vars:
                    name_vars[k].set(v)
            layer2_present.set(False)
            layer2_model_var.set(_MEDIUM_MANUAL)
            medium_model_var.set(_MEDIUM_MANUAL)
            _sync_layer2_lock()
        # n_layer2 was just clobbered with its spec default, so put the model's value back when a
        # medium is selected, otherwise the greyed field shows a stale number. Same for the
        # layer2 when it is present and modelled.
        if 'n_layer2' not in skip:
            _apply_layer2_auto(redraw=False, quiet=True)
        if 'n_medium' not in skip:
            _apply_medium_auto(redraw=False, quiet=True)
        for ch in (state.get('chan') or {}).values():
            ch['user_centers'] = []
            ch['deselected'] = set()
            ch['removed'] = set()
            ch['widths'] = {}

    def _drop_point(dk):
        """Remove one recorded dataset (by key) from the active series' memory. In-memory only —
        persists to JSON on the next Save session."""
        removed = (active_series['points'].pop(dk, None) is not None)
        active_series['inputs'].pop(dk, None)
        if removed:
            active_series['dirty'] = True
        return removed

    # ----- On-disk continuity: parsed-JSON cache + per-point status -------------
    # The pressure dropdown's status markers must refresh on every input change (live, un-plotted
    # edits count as 'differs') and _update() runs on every input change — so re-opening and
    # re-parsing series_continuity.json on each of those is far too much file I/O for a cosmetic
    # marker. Key the parse on (path, st_mtime_ns, st_size): any external rewrite changes at least
    # one of those, and our own writes invalidate the cache explicitly (_save_series_json).
    _json_cache = {'key': None, 'data': None}

    def _invalidate_json_cache():
        """Force the next _series_json_cached() to re-read from disk. Called after we WRITE the file
        (_save_series_json) and on a series switch (the JSON path itself changed)."""
        _json_cache['key'] = None
        _json_cache['data'] = None

    def _series_json_cached():
        """The active series' parsed series_continuity.json as a dict, or None when the file is
        absent or unreadable. Re-parsed only when the file's (path, mtime_ns, size) changes.

        Like the _json_has_point it replaces, ANY read or parse failure answers None rather than
        raising or prompting: this backs a cosmetic status marker, and an error dialog per keystroke
        would be unusable. A parse failure is cached against the same key so a corrupt file isn't
        re-parsed on every refresh."""
        jp = active_series.get('json')
        if not jp:
            return None
        import json
        try:
            st = Path(jp).stat()
        except OSError:
            return None
        key = (str(jp), st.st_mtime_ns, st.st_size)
        if _json_cache['key'] == key:
            return _json_cache['data']
        data = None
        try:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            data = None
        _json_cache['key'] = key
        _json_cache['data'] = data
        return data

    def _json_point_status(dk):
        """Three-state status of pressure point `dk` against the folder's series_continuity.json:

          'absent'  — not in the file (or there is no readable file)
          'saved'   — in the file, and memory matches it exactly
          'differs' — in the file, but memory differs from disk — OR this is the CURRENTLY loaded
                      point and it has live input edits that "Plot point" has not committed yet

        Generalises the old _json_has_point (which re-opened the file on every call and only
        answered presence) onto the mtime-keyed cache above.

        The dict comparisons are plain != on JSON round-tripped values (str/float/bool/None only —
        no tuples, sets or NaN), so equality is well-defined in both directions."""
        data = _series_json_cached()
        if not data:
            return 'absent'
        _jpts = data.get('points') or {}
        _jins = data.get('inputs') or {}
        if dk not in _jpts and dk not in _jins:
            return 'absent'
        # Live, un-plotted edits at the loaded point count as a difference from disk: they'd be lost
        # by a reload, which is exactly what the marker is there to warn about.
        _cur = state.get('measured_path')
        if _cur is not None and _dataset_key(_cur) == dk and _live_inputs_differ_from_committed():
            return 'differs'
        if active_series['points'].get(dk) != _jpts.get(dk):
            return 'differs'
        # Compare through the same projection the writer uses, or the material keys present only in
        # memory would make every point look changed.
        if _inputs_for_json({dk: active_series['inputs'].get(dk)}).get(dk) != _jins.get(dk):
            return 'differs'
        return 'saved'

    def _reset_and_remove_point():
        """Restore all inputs to defaults AND drop the current pressure point from the active
        series' Results plot / memory. Bound to the button beside the Materials header and to the
        Results-plot right-click menu.

        The drop is in-memory; the folder's series_continuity.json still holds the point until
        something writes it (only "Save session" and a series switch do). So when that file exists
        AND actually contains this point, offer to rewrite it now — otherwise a reload of the
        folder silently resurrects the point the user just deleted."""
        _restore_input_defaults()
        path = state.get('measured_path')
        dropped = _drop_point(_dataset_key(path)) if path else False
        _redraw_all()
        _refresh_results_plot()
        _refresh_neighbor_hints()
        if not dropped:
            status.config(text='Reset inputs to defaults (no recorded point at this pressure).',
                          foreground='gray')
            return
        _plab = _plain_pressure_label(pressure_var.get())
        _msg = (f'Reset inputs to defaults and dropped {_plab} from '
                f'"{active_series["label"]}".')
        # 'absent' is the only status that means "the file doesn't hold this point". Slightly wider
        # than the old points-only test (it also counts a point present in 'inputs' alone), which is
        # strictly safer: it can only offer the rewrite more often, never miss a resurrection.
        if _json_point_status(_dataset_key(path)) != 'absent':
            if messagebox.askyesno(
                    'Update saved continuity?',
                    f'{_plab} was dropped from "{active_series["label"]}", but it is still stored '
                    f'in that folder\'s series_continuity.json — reloading the folder would bring '
                    f'it back.\n\nRewrite series_continuity.json now without it?'):
                if _save_series_json():
                    _msg += ' Saved continuity updated.'
            else:
                _msg += ' Saved continuity still has it (use Save session to update).'
        status.config(text=_msg, foreground='darkgreen')

    def _nearest_point_key(px):
        """Dataset key of the recorded point whose pressure is nearest x=px (data coords), or None
        when the series has no pressure-parseable points.

        Several points can sit at ONE pressure (samples at ambient, or a compression/decompression
        pair), so they are all exactly as near and the winner would otherwise be dict order —
        i.e. whichever happened to be recorded first. Ties break on the SHORTEST stem, then
        alphabetically, matching the dropdown's own ordering (see _pressure_key)."""
        best_dk, best_d = None, None
        for dk, row in active_series['points'].items():
            pg = row.get('pressure_gpa')
            if pg is None:
                continue
            d = abs(pg - px)
            if best_d is None or d < best_d - 1e-9:
                best_dk, best_d = dk, d
            elif abs(d - best_d) <= 1e-9 and best_dk is not None:
                _s, _bs = str(dk), str(best_dk)
                if (len(_s), _s) < (len(_bs), _bs):
                    best_dk, best_d = dk, d
        return best_dk

    # Which results panel (axis-key) carries an EOS overlay, and the pretty name for its menu item.
    def _on_results_rclick(event):
        """Right-click a point on the Results plot → a context menu. Every panel offers the
        remove/reset action for the nearest point. An EoS panel (L/t_layer2/t_s) additionally offers,
        per EoS drawn on it, a submenu to anchor that EoS to this point using a chosen curve's value
        (As recorded, or a checked overlay curve), plus 'Clear anchor (auto)'."""
        if event.button != 3 or event.inaxes is None or event.xdata is None:
            return
        dk = _nearest_point_key(event.xdata)
        if dk is None:
            return
        _panel = next((k for k in _RES_EOS_PANELS if res_ax.get(k) is event.inaxes), None)
        cur_dk = _dataset_key(state['measured_path']) if state.get('measured_path') else None
        menu = tk.Menu(root, tearoff=0)
        if dk == cur_dk:
            menu.add_command(label='Restore defaults & remove this point',
                             command=_reset_and_remove_point)
        else:
            # Prefer the point's own recorded label: several points can share a pressure, and
            # naming them all '0 GPa' made three identical "Remove this point" menu entries.
            _row = active_series['points'][dk]
            _pg = _row.get('pressure_gpa')
            _plab = (_plain_pressure_label(_row.get('label'))
                     or (f'{_pg:g} GPa' if _pg is not None else dk))

            def _drop_and_refresh():
                if _drop_point(dk):
                    _refresh_results_plot(); _refresh_neighbor_hints()
                    status.config(text=f'Dropped {_plab} from "{active_series["label"]}".',
                                  foreground='darkgreen')
            menu.add_command(label=f'Remove this point ({_plab})', command=_drop_and_refresh)
        # EoS-anchor items: anchor the panel's EoS to the exact MARKER right-clicked (a recorded dot
        # or an overlay-curve dot), decided by nearest display-pixel distance. No submenu — one flat
        # "Anchor <EoS> here" per EoS, all pointing at the clicked point/value. Nothing offered when
        # the click isn't on a marker.
        if _panel is not None:
            _rkey = _RES_EOS_PANELS[_panel]
            _eos_here = [n for n in _res_eos_sel.get(_panel, []) if n in _EOS_MODELS]

            def _hit_marker():
                """The marker nearest the click within ~10 px: (dk, curve-key, label, pg, value), or
                None. Candidates are every recorded dot + every overlay-curve dot on this panel; each
                mapped to display coords via the axis transform (same idiom as the hover handler)."""
                _cands = []      # (pg, val, dk, curve_key, label)
                for _d, _r in active_series['points'].items():
                    _pg = _r.get('pressure_gpa'); _v = _r.get(_rkey)
                    if _pg is not None and _v is not None:
                        _cands.append((_pg, _v, _d, _RES_RECORDED, 'As recorded'))
                # Overlay dots: their xy pressures equal recorded pressures, so recover dk by pressure.
                _pg_to_dk = {_r.get('pressure_gpa'): _d
                             for _d, _r in active_series['points'].items()
                             if _r.get('pressure_gpa') is not None}
                for _mc in _res_model_hover.get(_panel, []):
                    _lbl = _mc.get('label')
                    for _x, _y in _mc.get('xy', []):
                        _d = _pg_to_dk.get(_x)
                        if _d is not None:
                            _cands.append((_x, _y, _d, _lbl, _lbl))
                _best, _best_d2 = None, None
                for _c in _cands:
                    _dx, _dy = event.inaxes.transData.transform((_c[0], _c[1]))
                    _dd = (_dx - event.x) ** 2 + (_dy - event.y) ** 2
                    if _best_d2 is None or _dd < _best_d2:
                        _best, _best_d2 = _c, _dd
                if _best is not None and _best_d2 <= 10.0 ** 2:
                    _pg, _v, _d, _ck, _lb = _best
                    return _d, _ck, _lb, _pg, _v
                return None

            _hit = _hit_marker()
            if _eos_here and _hit is not None:
                _hdk, _hck, _hlab, _hpg, _hval = _hit
                _hplab = f'{_hpg:g} GPa'
                menu.add_separator()
                for _en in _eos_here:
                    def _set(en=_en, hdk=_hdk, hck=_hck, hlab=_hlab, hplab=_hplab):
                        _res_anchor_dk[(_panel, en)] = {'dk': hdk, 'curve': hck}
                        _refresh_results_plot()
                        status.config(text=f'{en} anchor → {hplab} ({hlab}).',
                                      foreground='darkgreen')
                    menu.add_command(
                        label=f'Anchor {_en} here ({_hplab}, {_hlab} {_hval:.4g})', command=_set)
                    if _res_anchor_dk.get((_panel, _en)) is not None:
                        def _clr(en=_en):
                            _res_anchor_dk.pop((_panel, en), None)
                            _refresh_results_plot()
                            status.config(text=f'{en} anchor back to auto.', foreground='darkgreen')
                        menu.add_command(label=f'Clear {_en} anchor (auto)', command=_clr)
        try:
            menu.tk_popup(int(event.guiEvent.x_root), int(event.guiEvent.y_root))
        finally:
            menu.grab_release()

    res_canvas.mpl_connect('button_press_event', _on_results_rclick)

    def _on_results_hover(event):
        """Hover tags on the results panels. All relevant tags stay shown (recorded 'As recorded'
        point, each model-overlay curve, each EoS line); a model curve's per-point tag also names the
        curve (so its label is readable AT a point, not only on the bare line). When two tags would
        overlap, their offsets are staggered vertically so neither box occludes the other."""
        ax = event.inaxes
        drew = False
        _shown = []   # annotations shown THIS event, in draw order — for the de-overlap pass below

        # Hide the point-value tag on panels the pointer is NOT in (moved between subplots).
        for _ak, _an in _res_hover['annot'].items():
            if res_ax.get(_ak) is not ax and _an.get_visible():
                _an.set_visible(False); drew = True
        # Hide EoS + model labels on panels the pointer is NOT in.
        for _ak, _eds in list(_res_eos.items()) + list(_res_model_hover.items()):
            if res_ax.get(_ak) is ax:
                continue
            for _ed in _eds:
                _an = _ed.get('annot')
                if _an is not None and _an.get_visible():
                    _an.set_visible(False); drew = True

        if ax is not None and event.x is not None:
            akey = next((k for k, a in res_ax.items() if a is ax), None)
            # Recorded 'As recorded' point tag: (pressure, value, medium) for the nearest point ≤18px.
            xy = _res_hover['pts'].get(akey) if akey else None
            if xy:
                best, best_med, best_d2 = None, None, None
                for (px, py, pmed) in xy:
                    _dx, _dy = ax.transData.transform((px, py))
                    _d2 = (_dx - event.x) ** 2 + (_dy - event.y) ** 2
                    if best_d2 is None or _d2 < best_d2:
                        best, best_med, best_d2 = (px, py), pmed, _d2
                _an = _res_hover['annot'].get(akey)
                if best is not None and best_d2 <= 18.0 ** 2:
                    if _an is None:
                        _an = ax.annotate('', xy=(0, 0), xytext=(9, 9), textcoords='offset points',
                                          fontsize=8, zorder=6,
                                          bbox=dict(boxstyle='round,pad=0.3', fc='#ffffcc',
                                                    ec='gray', alpha=0.95),
                                          arrowprops=dict(arrowstyle='-', color='gray', lw=0.6))
                        _res_hover['annot'][akey] = _an
                    _med = f'\n{best_med}' if best_med else ''
                    _an.xy = best; _an.set_text(f'{best[0]:g} GPa\n{best[1]:.4g}{_med}')
                    _an.set_visible(True); drew = True; _shown.append(_an)
                elif _an is not None and _an.get_visible():
                    _an.set_visible(False); drew = True
            # EoS lines: the label shows while the cursor is over the dashed line.
            for _ed in (_res_eos.get(akey) or []) if akey else []:
                try:
                    _on = bool(_ed['line'].contains(event)[0])
                except Exception:
                    _on = False
                _an = _ed.get('annot')
                if _on:
                    if _an is None:
                        _an = ax.annotate('', xy=(0, 0), xytext=(0, 12), textcoords='offset points',
                                          fontsize=7, zorder=6, ha='left',
                                          color=_ed.get('color', 'firebrick'),
                                          bbox=dict(boxstyle='round,pad=0.3', fc='#fff0f0',
                                                    ec=_ed.get('color', 'firebrick'), alpha=0.95))
                        _ed['annot'] = _an
                    _an.xy = (event.xdata, event.ydata); _an.set_text(_ed['label'])
                    _an.set_visible(True); drew = True; _shown.append(_an)
                elif _an is not None and _an.get_visible():
                    _an.set_visible(False); drew = True
            # Model overlay curves: a POINT shows (pressure, value, MODEL NAME) — the name is folded
            # in so the curve's label is readable at a point; the LINE between points shows just the
            # name. Each curve is checked independently.
            for _ed in _res_model_hover.get(akey, []):
                _col = _res_model_colors.get(_ed['label'], 'black')
                best, best_d2 = None, None
                for (px, py) in _ed.get('xy', []):
                    _dx, _dy = ax.transData.transform((px, py))
                    _d2 = (_dx - event.x) ** 2 + (_dy - event.y) ** 2
                    if best_d2 is None or _d2 < best_d2:
                        best, best_d2 = (px, py), _d2
                _on_point = best is not None and best_d2 <= 18.0 ** 2
                _on_line = False
                if not _on_point:
                    try:
                        _on_line = bool(_ed['line'].contains(event)[0])
                    except Exception:
                        _on_line = False
                _an = _ed.get('annot')
                if _on_point or _on_line:
                    if _an is None:
                        _an = ax.annotate('', xy=(0, 0), xytext=(0, 12), textcoords='offset points',
                                          fontsize=7, zorder=7, ha='left', color=_col,
                                          bbox=dict(boxstyle='round,pad=0.3', fc='white', ec=_col,
                                                    alpha=0.95))
                        _ed['annot'] = _an
                    if _on_point:
                        _an.xy = best
                        _an.set_text(f'{best[0]:g} GPa\n{best[1]:.4g}\n{_ed["label"]}')
                    else:
                        _an.xy = (event.xdata, event.ydata); _an.set_text(_ed['label'])
                    _an.set_visible(True); drew = True; _shown.append(_an)
                elif _an is not None and _an.get_visible():
                    _an.set_visible(False); drew = True

            # De-overlap: stagger the offsets of simultaneously-shown boxes so none is occluded. Work
            # in DISPLAY PIXELS (box extents are pixels), then convert the chosen offset to POINTS for
            # set_position (textcoords='offset points'). Anchors don't move — only the label offsets.
            _px_per_pt = res_fig.dpi / 72.0
            _placed = []   # (anchor_disp_x, box_top_px, box_bottom_px)  above-anchor stack
            try:
                _rend = res_canvas.get_renderer()
            except Exception:
                _rend = None
            for _an in ([] if _rend is None else _shown):
                _ax_disp, _ay_disp = ax.transData.transform(_an.xy)
                try:
                    _h = _an.get_window_extent(renderer=_rend).height
                except Exception:
                    _h = 34.0
                _dy_px = 9.0 * _px_per_pt                       # default upward offset, in pixels
                for (_pax, _ptop, _pbot) in _placed:
                    if abs(_pax - _ax_disp) < 90.0 and (_ay_disp + _dy_px) < (_ptop + 4.0):
                        _dy_px = (_ptop + 4.0) - _ay_disp + _h   # sit this box ABOVE the placed one
                _an.set_position((9.0, _dy_px / _px_per_pt))    # px → points for offset placement
                _bot = _ay_disp + _dy_px
                _placed.append((_ax_disp, _bot, _bot + _h))
        if drew:
            res_canvas.draw_idle()

    res_canvas.mpl_connect('motion_notify_event', _on_results_hover)

    def _update_info(p):
        try:
            dwn = 1.0 / FIT_WL_MIN_NM - 1.0 / FIT_WL_MAX_NM
            binum = 1.0 / (2.0 * dwn) / 1000.0
        except Exception:
            binum = float('nan')
        flip = p['n_sample'] >= p['n_layer2']
        flip_line = ('nₛ ≥ nₘ  →  the medium→sample reflection flips sign, so the '
                     'interference terms for interface pairs 12, 13, 24 and 34 invert '
                     '(their phase flips; their n·t positions do not move).'
                     if flip else
                     'nₛ < nₘ  →  no sign flip; every interface pair keeps its nominal phase.')
        msg = (
            "THIN-FILM FORWARD-MODEL FFT DIAGNOSTIC\n"
            "──────────────────────────────────────\n\n"
            "LEFT panels — forward model. Coloured stems (drawn behind) mark the "
            "predicted optical paths n·t of each interface pair, over the measured FFT "
            "curve. Click a peak to add/remove it from the notch list.\n\n"
            "RIGHT panels — the pipeline Row-0 for the loaded spectrum. 'Compute fits' "
            "runs the constant-n reflectivity fit (+ multiscale) and draws its tiers.\n\n"
            "PEAK-ANALYSIS MARKERS\n"
            "  Assigned FFT peaks are starred by role:\n"
            "      ▭ Sample            ◨ Sample diamonds            ◇ Medium diamond\n"
            "  Drag a marker to move it to another peak.\n\n"
            "NOTCH LIST  (View ▸ Notch list)\n"
            "  The default member is the brightest fringe (the fundamental n·t). Click a bare "
            "FFT peak in the plot to ADD it; click an added peak to REMOVE it (no marker, not "
            "notched). Unticking a member in the list keeps its (greyed, hollow) marker in the "
            "plot but drops it from the notching. Each member gets a Gaussian notch; set its "
            "HALF-width (±reach) per peak in n·t µm in the field on its row (default ±3 µm, the "
            "same absolute ±reach at every peak). Shaded vertical bands on the FFT panel mark "
            "the active notches (centre ± half-width), and the right Row-0 shows the "
            "FFT-filtered spectrum (crimson) so width edits update live.\n\n"
            "LOW-PASS\n"
            "  The 'Low-pass' box adds one soft high-cut (in n·t µm) on top of the notches — "
            "a single combined mask applied once. With no notches it cleans everything above "
            "the cutoff by itself.\n\n"
            "EXPORT NOTCHES\n"
            "  'Export notches' writes the active notch set for BOTH channels of the "
            "loaded spectrum to notch_overrides.csv (in the FFT-GUI CSV folder), keyed by "
            "the spectrum's filename (columns: stem, channel, nt_um, is_fundamental). A "
            "normal batch reprocess reads that file and notches exactly those peaks when "
            "building the brightness/baseline curve that feeds the fundamental reflectivity "
            "fit. It is OFF by default: with no file present, batch behaviour is "
            "unchanged. Re-exporting updates only that spectrum's entry (other spectra in "
            "the file are kept); delete the file or a row to clear an override.\n\n"
            "FFT RESOLUTION\n"
            "  The FFT is taken over the 600–800 nm window in wavenumber (1/λ). Its bin "
            "width sets the smallest separation in optical path n·t at which two peaks "
            "can be told apart:\n"
            "      n·t bin ≈ 1 / (2·Δ(1/λ)),   Δ(1/λ) = 1/600 − 1/800 nm⁻¹\n"
            "  Peaks closer together than this bin are not resolvable.\n"
            f"      → current bin ≈ {binum:.1f} µm   (window {FIT_WL_MIN_NM:.0f}–{FIT_WL_MAX_NM:.0f} nm)\n\n"
            "FIT PEAKS  —  'Distinct' vs 'Shared'  (sidebar)\n"
            "  Each button auto-detects all three role peaks (Gaussian fit to the FFT amplitude, "
            "giving a continuous centre off the discrete bin grid), then applies the solved n_s / "
            "t_s / d₂ to the input fields — one click does both. The choice is how the Sample "
            "rectangle (nₛ·t) is fit relative to the Sample-diamond (whole cell):\n"
            "    • Distinct — the two are SEPARATE peaks. Each is fit independently with its own "
            "single Gaussian, anchored at the measured peak nearest its own model stem. Use when a "
            "clear valley separates them.\n"
            "    • Shared — the rectangle is a SHOULDER on the same hump as the Sample-diamond. "
            "The two are fit JOINTLY as one two-Gaussian model. This is the correct method for "
            "OVERLAPPING peaks: each peak's tail adds to the other's measured height, and a joint "
            "fit accounts for that overlap (fitting them separately and subtracting would "
            "double-count the shared region).\n"
            "  How the Shared fit runs (seed-then-refine — a 2-Gaussian least-squares fit is "
            "non-convex and needs good starting guesses, or both Gaussians collapse onto the tall "
            "peak):\n"
            "    1. Fit ONE Gaussian to the dominant peak (the apex) — only to locate it.\n"
            "    2. Subtract it; the largest leftover bump (≥15% of the apex height, >½ bin away) "
            "is the shoulder.\n"
            "    3. Fit BOTH Gaussians together, seeded at the apex + shoulder, as A₁·G₁ + A₂·G₂ + "
            "c. The final centres come from this one joint fit; steps 1–2 only seed it.\n"
            "  The two Gaussians share ONE width σ. This is right here because both fringe peaks "
            "are set by the same FFT window/resolution, so they have the same width — it also "
            "stabilises the fit. (It would not suit a double peak whose two components genuinely "
            "differ in width.) The baseline c is held fixed (5th-percentile FFT floor), not fitted. "
            "Nudge a model stem (edit the inputs, or drag a glyph, then re-fit) to steer which "
            "peak/shoulder each marker lands on. The chosen mode is series-wide and saved with the "
            "session.\n\n"
            "INDEX ORDERING  (nₛ vs nₘ)\n"
            "  The sign of a reflection depends on whether light crosses into a higher "
            "or lower refractive index, which sets the phase of each interference term.\n"
            f"      → {flip_line}\n"
        )
        info_text.config(state='normal')
        info_text.delete('1.0', 'end')
        info_text.insert('1.0', msg)
        info_text.config(state='disabled')

    _yaxis_top = {'v': None}

    def _show_yaxis_dialog():
        """Small dialog for the forward-model FFT panels' shared y-range: Lower/Upper
        entries, each blank → auto for that bound (both blank = full auto). Apply (or
        Enter in either field) redraws via _update; Reset clears both to auto."""
        top = _yaxis_top['v']
        if top is None or not top.winfo_exists():
            top = tk.Toplevel(root)
            top.title('FFT Y-axis range')
            top.resizable(False, False)
            top.protocol('WM_DELETE_WINDOW', top.withdraw)
            _yaxis_top['v'] = top
            ttk.Label(top, text='Fringe-amplitude (V) range for the Background &\n'
                               'Sample FFT panels. Blank field → auto for that bound.',
                      justify='left').grid(row=0, column=0, columnspan=3,
                                           sticky='w', padx=10, pady=(10, 6))
            ttk.Label(top, text='Upper:').grid(row=1, column=0, sticky='e', padx=(10, 4), pady=2)
            _hi_ent = ttk.Entry(top, textvariable=yaxis_hi_var, width=12)
            _hi_ent.grid(row=1, column=1, sticky='w', padx=(0, 10), pady=2)
            ttk.Label(top, text='Lower:').grid(row=2, column=0, sticky='e', padx=(10, 4), pady=2)
            _lo_ent = ttk.Entry(top, textvariable=yaxis_lo_var, width=12)
            _lo_ent.grid(row=2, column=1, sticky='w', padx=(0, 10), pady=2)
            # Enter in either field applies; a Reset clears both back to auto.
            for _w in (_lo_ent, _hi_ent):
                _w.bind('<Return>', lambda _e: _update())

            def _reset():
                yaxis_lo_var.set('')
                yaxis_hi_var.set('')
                _update()

            _btns = ttk.Frame(top)
            _btns.grid(row=3, column=0, columnspan=3, sticky='e', padx=10, pady=(8, 10))
            ttk.Button(_btns, text='Apply', command=_update).pack(side='right', padx=(6, 0))
            ttk.Button(_btns, text='Reset to auto', command=_reset).pack(side='right')
        top.deiconify(); top.lift()

    menubar = tk.Menu(root)
    root.config(menu=menubar)
    _view_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label='View', menu=_view_menu)
    _view_menu.add_command(label='Notch list', command=lambda: _show_popup('notch'))
    _view_menu.add_command(label='Predicted lines', command=lambda: _show_popup('lines'))
    _view_menu.add_command(label='Results vs pressure',
                           command=lambda: (_refresh_results_plot(), _show_popup('results')))
    _view_menu.add_separator()
    _view_menu.add_command(label='Info', command=lambda: _show_popup('info'))
    # Refractive-index models: equations, constants and references, one tab per material.
    _view_menu.add_command(label='Refractive index models',
                           command=lambda: _show_model_info())
    _view_menu.add_separator()
    _view_menu.add_command(label='Y-axis range…', command=lambda: _show_yaxis_dialog())

    # Window ▸ layout actions. The sash is user-draggable (and a drag can leave the control bar
    # unusably narrow or hogging the figure), so offer a way back to _SASH_X, the same startup
    # width _init_sash applies when the window is first mapped.
    def _reset_sidebar_width():
        try:
            paned.sashpos(0, _SASH_X)
        except Exception as e:
            status.config(text=f'Could not reset sidebar width: {e}', foreground='red')

    _window_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label='Window', menu=_window_menu)
    _window_menu.add_command(label='Reset sidebar width',
                             command=_reset_sidebar_width)

    # Settings ▸ display preferences that aren't tied to one spectrum. 'Line colormap' holds the
    # forward-model line palette: the chooser dialog + the 'skip faint' toggle. add_checkbutton
    # with variable=skip_var gives the tick indicator for free, but skip_var has NO trace — the
    # command MUST call _update() or the toggle would change nothing on the plot. (lambda because
    # _update is defined below this point.)
    _settings_menu = tk.Menu(menubar, tearoff=0)
    menubar.add_cascade(label='Settings', menu=_settings_menu)
    _cmap_menu = tk.Menu(_settings_menu, tearoff=0)
    _settings_menu.add_cascade(label='Line colormap', menu=_cmap_menu)
    _cmap_menu.add_command(label='Choose colorway…', command=lambda: _show_popup('cmap'))
    _cmap_menu.add_checkbutton(label='skip faint', variable=skip_var,
                               command=lambda: _update())

    # Two stacked status lines at the bottom of the bar (both gridded later):
    #   `status`       — persistent context: last load / record (color-coded by type).
    #   `solve_status` — the peak-analysis solve message, on its own line so a solve
    #                    error/warning never overwrites a fresh load/record message.
    # These are read-only tk.Text widgets styled to look like wrapping labels, so their text
    # can be highlighted (drag-select) and copied (Ctrl+C) — a ttk.Label can't be selected.
    # _MessageLine exposes .config(text=/foreground=) and .grid() so it's a drop-in for the
    # Labels these used to be (the many status.config(text=…) call sites are unchanged).
    class _MessageLine(tk.Text):
        def __init__(self, master, foreground):
            try:
                _bg = ttk.Style().lookup('TFrame', 'background') or master.cget('background')
            except Exception:
                _bg = None
            tk.Text.__init__(self, master, height=1, width=1, wrap='word', relief='flat',
                             borderwidth=0, highlightthickness=0, cursor='arrow',
                             padx=0, pady=0, background=_bg, font=('TkDefaultFont', 9))
            tk.Text.configure(self, foreground=foreground)
            # Read-only but SELECTABLE: keep state='normal' (a disabled Text can't be
            # mouse-selected on some Tk builds) and block edits via key bindings, allowing
            # copy / select-all / navigation — same idiom as the predicted-lines readout.
            self.bind('<Key>', self._readonly_key)
            # On <Configure> the widget was JUST laid out (that's why the event fired), so skip
            # the update_idletasks() flush — forcing it here re-enters layout and thrashes the
            # launch/resize storm. The text-change path (config) keeps the flush; there the
            # widget may not be laid out yet.
            self.bind('<Configure>', lambda _e: self._autoheight(flush=False))

        @staticmethod
        def _readonly_key(e):
            if (e.state & 0x4) and e.keysym.lower() in ('c', 'a', 'insert'):
                return None                      # Ctrl+C / Ctrl+A / Ctrl+Insert: allow
            if e.keysym in ('Left', 'Right', 'Up', 'Down', 'Home', 'End', 'Prior', 'Next',
                            'Shift_L', 'Shift_R', 'Control_L', 'Control_R'):
                return None                      # navigation / modifiers: allow
            return 'break'                       # everything else: block (read-only)

        def _autoheight(self, flush=True):
            # Size height to the number of wrapped display lines so nothing is clipped.
            # displaylines is only accurate once the widget has been laid out at its current
            # width; the text-change path flushes pending geometry first (flush=True), but the
            # <Configure> path passes flush=False (already laid out — flushing there thrashes).
            # count() can return None before the widget is mapped -> fall back to 1 line.
            try:
                if flush:
                    self.update_idletasks()
                c = self.count('1.0', 'end', 'displaylines')
                n = int(c[0]) if c else 1
                n = max(1, n)
            except Exception:
                n = 1
            if int(self['height']) != n:
                tk.Text.configure(self, height=n)

        def config(self, cnf=None, **kw):
            """Label-compatible shim: accept text= and foreground= (plus anything else, which
            passes through to the underlying Text)."""
            if 'text' in kw:
                txt = kw.pop('text')
                self.delete('1.0', 'end')
                self.insert('1.0', txt)
                self._autoheight()
            if 'foreground' in kw:
                tk.Text.configure(self, foreground=kw.pop('foreground'))
            if kw:
                tk.Text.configure(self, **kw)
        configure = config   # both spellings, label-compatible

    status = _MessageLine(left, foreground='navy')
    solve_status = _MessageLine(left, foreground='#b00000')

    def _set_solve_status(text, color):
        """Set the solve-status line (blank when the solve is OK). color: red error /
        orange warn."""
        solve_status.config(text=text)
        if text:
            solve_status.config(foreground=color)

    pressure_var = tk.StringVar()
    # pressure_cb (the dropdown) is created later, as a child of its ◀ ▶ row frame (_prow), so the
    # arrows and the menu share one frame cleanly. It is only referenced from callbacks that run
    # after layout, so a forward reference here is fine.
    pressure_cb = None

    # Selectable, read-only readout of the predicted lines (in the 'Predicted lines'
    # pop-out). matplotlib draws the plot text as graphics, so this mirrors it as text.
    readout = tk.Text(_lines_frame, height=10, width=34, wrap='none',
                      borderwidth=1, relief='solid')

    def _readonly_key(e):
        # allow copy / select-all / navigation; block everything else so it stays read-only
        if (e.state & 0x4) and e.keysym.lower() in ('c', 'a', 'insert'):
            return None
        if e.keysym in ('Left', 'Right', 'Up', 'Down', 'Home', 'End', 'Prior', 'Next',
                        'Shift_L', 'Shift_R', 'Control_L', 'Control_R'):
            return None
        return 'break'
    readout.bind('<Key>', _readonly_key)
    readout.pack(fill='both', expand=True)

    def _fill_readout(s_lines, b_lines):
        readout.delete('1.0', 'end')
        for which, lines in (('SAMPLE', s_lines), ('BACKGROUND', b_lines)):
            readout.insert('end', which + '\n')
            for ln in lines:
                ids = '+'.join(sorted(ln['ids']))
                readout.insert('end', f"  {ids}: {ln['plain']} = {ln['nt']:.2f} µm\n")

    def _parse():
        # A blank field parses as 0 (a cleared spinbox is coerced to 0 on focus-out; this also
        # covers the transient-blank case if _update fires mid-edit). Genuinely non-numeric text
        # still raises ValueError, preserving the "Invalid number" guard for typos.
        p = {k: float(num_vars[k].get().strip() or 0) for k in num_vars}
        p.update(_names())
        if not layer2_present.get():       # no Layer 2 → the d₁/d₂ region IS the medium
            p['n_layer2'] = p['n_medium']          # index: d₁/d₂ takes the medium's n
            p['layer2_name'] = p['medium_name']    # label ONLY (transient in p; the layer2_name VAR
                                                   # is untouched) so forward-model lines read 'medium'
        return p

    # Colour is keyed to the INTERFACE PAIR (fixed order below), not to the line's
    # position in the list — so a pair keeps its colour when thicknesses/indices change
    # (which would otherwise reorder/merge the lines and reshuffle the palette).
    _PAIR_ORDER = ['12', '23', '34', '13', '24', '14']

    def _pair_index(ids):
        idxs = [_PAIR_ORDER.index(i) for i in ids if i in _PAIR_ORDER]
        return min(idxs) if idxs else 0

    def _palette(cname, n, skip_bad):
        """`n` colours from the LOCAL qualitative map `cname`, in index order (skip-faint filtered by
        the map's own pastel level). WRAPS when `n` exceeds the palette — a repeated colour is
        acceptable for stems (only 6 pairs). See _qual_colors for the index-order core."""
        cols, short = _qual_colors([cname], n, skip_bad)
        if short and cols:                       # ran out → wrap the (filtered) palette to fill n
            cols = [cols[i % len(cols)] for i in range(n)]
        return cols

    def _on_d_edit(changed_key):
        """A thickness spinbox was edited. Unlocked: just redraw (Total display
        refreshes in _update). Locked: hold the total by redistributing per the
        rules — d2/t trade off (clamp partner at 0, total may grow); d1 splits
        -delta evenly across d2 and t (spill the remainder to the other, total may
        grow once both hit 0)."""
        if _busy['v']:
            return
        try:
            new = float(num_vars[changed_key].get())
        except ValueError:
            status.config(text='Invalid number in a field.', foreground='red')
            return
        if lock_total.get() and prev[changed_key] is not None:
            delta = new - prev[changed_key]
            _busy['v'] = True
            try:
                _set_thick(changed_key, new)        # honour the user's edit verbatim
                if changed_key in ('t_um', 'd2_um'):
                    # Trade off with the other of {t, d2}: partner absorbs -delta,
                    # clamped at 0 (then the total is allowed to grow).
                    other = 'd2_um' if changed_key == 't_um' else 't_um'
                    _set_thick(other, prev[other] - delta)
                else:   # d1_um: split -delta across d2 and t in proportion to their
                    # CURRENT sizes (preserves the d2:t ratio, so decreasing d1
                    # exactly reverses an earlier increase while both stay > 0).
                    pool = prev['d2_um'] + prev['t_um']
                    if pool > 0:
                        d2_new = prev['d2_um'] - delta * (prev['d2_um'] / pool)
                        t_new  = prev['t_um']  - delta * (prev['t_um']  / pool)
                    elif delta < 0:         # both empty, d1 shrinking -> even-split the gain
                        d2_new = -delta / 2.0
                        t_new  = -delta / 2.0
                    else:                   # both empty, d1 growing -> nothing to take (total grows)
                        d2_new = 0.0
                        t_new  = 0.0
                    if d2_new < 0:          # d2 can't absorb its share -> spill to t
                        t_new += d2_new; d2_new = 0.0
                    if t_new < 0:           # t can't absorb -> spill back to d2
                        d2_new += t_new; t_new = 0.0
                    if d2_new < 0:          # both exhausted -> floor (total grows)
                        d2_new = 0.0
                    _set_thick('d2_um', d2_new)
                    _set_thick('t_um',  t_new)
            finally:
                _busy['v'] = False
        _snapshot()
        _update()

    def _on_total_edit():
        """The Total spinbox was edited (only reachable while locked). Increase ->
        all to d2; decrease -> drain d1, then d2, then t (each floored at 0)."""
        if _busy['v']:
            return
        try:
            new_total = float(total_var.get())
        except ValueError:
            status.config(text='Invalid number in a field.', foreground='red')
            return
        cur = (prev['d1_um'] or 0.0) + (prev['t_um'] or 0.0) + (prev['d2_um'] or 0.0)
        delta = new_total - cur
        _busy['v'] = True
        try:
            if delta >= 0:                      # grow: add it all to d2
                _set_thick('d2_um', (prev['d2_um'] or 0.0) + delta)
            else:                               # shrink: drain d1 -> d2 -> t
                rem = -delta
                for k in ('d1_um', 'd2_um', 't_um'):
                    have = prev[k] or 0.0
                    take = min(have, rem)
                    _set_thick(k, have - take)
                    rem -= take
                    if rem <= 0:
                        break
        finally:
            _busy['v'] = False
        _snapshot()
        _update()

    def _fine_residual_ffts(label):
        """Post-defringe residual FFTs of the FINE-region fit, built on the gray measured
        curve's EXACT grid — the same fft_initial_guess() call on the narrow 600-800 slice —
        so crimson/blue are point-for-point aligned with gray (identical bins, resolution,
        polynomial detrend). The fringe model uses the FINE-tier fit (n_mean_fine, nt_um_fine,
        phi0_fine; V_band_fine for the integral); the fine window is ~690-800 nm, so over
        600-690 nm the fit is *extrapolated* and a larger residual there reflects how well the
        fine fit generalizes to the wider window (not a bug). resid = norm_u − V_wl·cos(4π·
        nt_fine/λ + φ0_fine), FFT'd in the measured-FFT V-vs-n·t convention (2·|X|/Σw,
        x = freqs/2000 µm). [] if no fine tier (before Compute fits) or no narrow fringe."""
        ch = (state.get('chan') or {}).get(label)
        if not ch or not ch.get('fit'):
            return []
        fit = ch['fit']; cnt = fit.get('constant_n_cw') or {}
        ba = (fit.get('fft_info') or {}).get('band_amp') or {}
        if cnt.get('n_mean_fine') is None or cnt.get('nt_um_fine') is None:
            return []
        wl_ch = np.asarray(ch.get('wl'), float); raw_ch = np.asarray(ch.get('raw'), float)
        sub = (wl_ch >= FIT_WL_MIN_NM) & (wl_ch <= FIT_WL_MAX_NM)   # NARROW window (600-800)
        if int(sub.sum()) < 16:
            return []
        # Build the FFT on GRAY'S exact grid: same fft_initial_guess call the measured curve
        # uses on the 600-800 slice → identical point count / bin positions / polynomial
        # detrend, so crimson/blue align point-for-point with gray.
        try:
            _, gfi = fft_initial_guess(wl_ch[sub], raw_ch[sub])
        except Exception:
            gfi = None
        if not gfi or gfi.get('norm_u_detrend') is None or gfi.get('freqs') is None:
            return []
        wnf = np.asarray(gfi['wn_u'], float); nuf = np.asarray(gfi['norm_u_detrend'], float)
        wlf = 1.0 / wnf
        w = np.hanning(len(nuf)); _wsum = max(float(np.sum(w)), 1e-9)
        freqs = np.asarray(gfi['freqs'], float)
        nt_um = freqs / 2000.0
        nt_nm = float(cnt['nt_um_fine']) * 1000.0     # FINE fit's n·t; phase shared
        phi0 = float(cnt.get('phi0_fine', 0.0) or 0.0)
        _win = f'{FIT_WL_MIN_NM:.0f}–{FIT_WL_MAX_NM:.0f} nm'
        out = []

        def _resid(n_val, color, name):
            phi = 4.0 * np.pi * nt_nm / wlf + phi0
            resid = nuf - fresnel_V(n_val, wlf) * np.cos(phi)
            X = np.fft.rfft(resid * w)
            out.append((nt_um, 2.0 * np.abs(X) / _wsum, color, name))

        _resid(float(cnt['n_mean_fine']), 'crimson', f'direct resid (fine fit, {_win})')
        _vbf = float(ba.get('V_band_fine') or ba.get('V_band') or 0.0)
        if _vbf > 0:
            _nb = float(fresnel_n_from_V(min(_vbf, 0.9999),
                                         1.0 / (0.5 * (FINE_WN_LO + FINE_WN_HI))))
            _resid(_nb, 'royalblue', f'integral resid (fine fit, {_win})')
        return out

    # ===== Peak analysis: associate the Sample / Sample-diamond / Medium-diamond model
    # solve n_s, n_layer2, t_s, t_layer2 (closure: anchor n_layer2 from the entered `n medium`). =========
    # User-facing names + on-plot marker shapes. Colour runs through the WHOLE shape: yellow =
    # auto-snap, bright orange = manual (dragged); black outline. Every shape/overlay is a custom
    # Path sharing ONE bounding box (±_MW × ±_MH), so `ms` normalises them identically and the
    # dots/bar stay registered with no drift:
    #   sample     n_s·t      → tall rectangle (area-matched to the diamond) + a centred dot
    #   sampledia  n_eff·D    → diamond + a horizontal bar at mid-height (flush to the diamond's
    #                           mid-width) + a dot centred in the LOWER triangle
    #   mediumdia      n_m·D      → plain diamond (no bar, no dot)
    from matplotlib.markers import MarkerStyle as _MarkerStyle
    from matplotlib.path import Path as _MPath
    import numpy as _np
    _MW, _MH = 0.72, 1.0                               # diamond half-width / half-height
    _DIA_V = [(0, -_MH), (_MW, 0), (0, _MH), (-_MW, 0)]   # diamond corners (shared bbox extent)

    def _boxed(sub_verts, sub_codes):
        """Custom marker Path whose bbox is the diamond's (±_MW×±_MH) via invisible corner
        MOVETOs, then the given visible sub-path. Sharing the bbox makes `ms` scale every
        marker the same, so overlays land where their coordinates say (no drift)."""
        verts = list(_DIA_V) + list(sub_verts)
        codes = [_MPath.MOVETO] * 4 + list(sub_codes)
        return _MPath(verts, codes)

    def _circle(cx, cy, r=0.17, n=48):
        # endpoint=False + even n keeps the polygon exactly symmetric about both axes (a plain
        # linspace(0,2π,n) duplicates the start point and skews the x-extent, shifting the dot
        # slightly right — the visible offset).
        t = _np.linspace(0, 2 * _np.pi, n, endpoint=False)
        v = list(zip(cx + r * _np.cos(t), cy + r * _np.sin(t)))
        return v + [v[0]], [_MPath.MOVETO] + [_MPath.LINETO] * (n - 1) + [_MPath.CLOSEPOLY]

    _DIA_PATH = _MPath(_DIA_V + [(0, -_MH)], closed=True)
    # Sample diamond: the outline AND the mid-height bar baked into ONE Path, so they stroke in
    # a single pass and the bar is pixel-exactly centred (a separate bar marker rasterises ~1.5px
    # off — proven). The bar is the diamond's full mid-width chord at y=0.
    _DIA_BAR_PATH = _MPath(
        _DIA_V + [(0, -_MH), (-_MW, 0), (_MW, 0)],
        [_MPath.MOVETO, _MPath.LINETO, _MPath.LINETO, _MPath.LINETO, _MPath.CLOSEPOLY,
         _MPath.MOVETO, _MPath.LINETO])
    # Rectangle: taller-than-wide, area = diamond area (2·MW·MH). In the shared box, 4·rw·rh =
    # 2·MW·MH with rh = 1.6·rw → rw = sqrt(MW·MH/(2·1.6)).
    _RECT_RATIO = 1.6
    _rw = float(_np.sqrt(_MW * _MH / (2.0 * _RECT_RATIO))); _rh = _RECT_RATIO * _rw
    _RECT_PATH = _boxed(
        [(-_rw, -_rh), (_rw, -_rh), (_rw, _rh), (-_rw, _rh), (-_rw, -_rh)],
        [_MPath.MOVETO, _MPath.LINETO, _MPath.LINETO, _MPath.LINETO, _MPath.CLOSEPOLY])
    # Dots (bbox-shared circle paths): centre of the rectangle, and centroid of the diamond's
    # lower triangle (y = −MH/3). Drawn as their own black-filled markers (they need a fill colour
    # distinct from the shape); residual half-pixel rasterisation is negligible.
    _DOT_RECT = _boxed(*_circle(0.0, 0.0))
    _DOT_DIA  = _boxed(*_circle(0.0, -_MH / 3.0))
    _MARK_YELLOW, _MARK_ORANGE = 'yellow', '#ffae3d'   # auto / manual (light saturated orange)
    _ROLE_DISP = {'sample': 'Sample', 'sampledia': 'Sample diamonds',
                  'mediumdia': 'Medium diamond'}

    # ---- Role marker shapes: ONE definition used by both the plot and the legend ----------
    # Each role is a list of layers (path, fill, edge, linewidth, size_scale). Two layers are
    # needed wherever a black dot sits inside a coloured shape: matplotlib fills a marker Path
    # with a SINGLE mfc, so merging the dot into the shape's Path renders it either the shape's
    # colour or (with reversed winding) a see-through hole — verified, neither is a black dot.
    # `scale` shrinks every legend swatch by a quarter so tall markers stop colliding with the
    # neighbouring entry; it applies to the legend only — the plot always draws at full _MS.
    # `face=None` means "use the role's live colour" (yellow auto / orange manual).
    _ROLE_SHAPES = {
        'sample':    [(_RECT_PATH,    None,    'black', 1.3, 0.75),   # rectangle
                      (_DOT_RECT,     'black', 'black', 0.0, 0.75)],  # + centred dot
        'sampledia': [(_DIA_BAR_PATH, None,    'black', 1.3, 0.75),   # diamond + mid bar
                      (_DOT_DIA,      'black', 'black', 0.0, 0.75)],  # + lower-triangle dot
        'mediumdia':     [(_DIA_PATH,     None,    'black', 1.3, 0.75)],  # plain diamond (no dot)
    }

    from matplotlib.legend_handler import HandlerTuple as _HandlerTuple
    from matplotlib.lines import Line2D as _Line2D

    class _HandlerOverlay(_HandlerTuple):
        """Stack every artist of a tuple handle at the SAME spot. Matplotlib's stock
        HandlerTuple lays them out side by side, which would park a role's dot next to its
        shape instead of inside it."""

        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            arts = []
            for _h in orig_handle:
                _hdl = legend.get_legend_handler(legend.get_legend_handler_map(), _h)
                arts += _hdl.create_artists(legend, _h, xdescent, ydescent,
                                            width, height, fontsize, trans)
            return arts

    def _role_legend_handle(role, face, base_ms):
        """Proxy tuple mirroring the on-plot marker for `role`, built from the SAME
        _ROLE_SHAPES layers so the swatch can never drift from the plot."""
        return tuple(
            _Line2D([], [], marker=_MarkerStyle(path), ms=base_ms * scale,
                    mfc=(face if fc is None else fc), mec=ec, mew=lw, ls='none')
            for path, fc, ec, lw, scale in _ROLE_SHAPES[role])

    # ---- Role marker → tk button icon --------------------------------------------------------
    # Render one or more role markers to a tk.PhotoImage from the SAME _ROLE_SHAPES paths the plot
    # uses, so the re-detect icon buttons can never drift from the on-plot markers. Built with an
    # Agg figure (no on-screen axes); PNG bytes → tk.PhotoImage. Icons are stashed in
    # `_role_icons` because tk drops any PhotoImage that isn't referenced from Python.
    _role_icons = {}

    def _role_icon(roles, px=18):
        """A tk.PhotoImage showing the marker(s) for `roles` (a role key or a list of them),
        drawn in the auto-yellow fill (re-detect returns markers to auto, so the glyph matches
        their post-click colour). Multiple roles are laid out left-to-right in one image (used by
        the 'all three' button)."""
        from matplotlib.figure import Figure as _Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg as _AggCanvas
        import io as _io
        keys = [roles] if isinstance(roles, str) else list(roles)
        n = len(keys)
        # One inch-square axes per marker at 1:1 data aspect so the shapes aren't distorted.
        fig = _Figure(figsize=(0.28 * n, 0.28), dpi=px / 0.28)
        fig.patch.set_alpha(0.0)                       # transparent background
        for _i, role in enumerate(keys):
            ax = fig.add_axes([_i / n, 0.0, 1.0 / n, 1.0])
            ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.25, 1.25)
            ax.set_aspect('equal'); ax.axis('off')
            for path, fc, ec, lw, _scale in _ROLE_SHAPES[role]:
                ax.plot([0], [0], marker=_MarkerStyle(path), ms=13,
                        mfc=(_MARK_YELLOW if fc is None else fc), mec=ec, mew=lw, ls='none',
                        clip_on=False)
        buf = _io.BytesIO()
        _AggCanvas(fig).print_png(buf)
        img = tk.PhotoImage(data=buf.getvalue())
        _role_icons[tuple(keys)] = img                 # keep a reference alive
        return img

    def _fit_mode_icon(shared, px=18):
        """A tk.PhotoImage of the three role glyphs (medium-diamond, sample-diamond, rectangle) for
        the Fit-peaks buttons. `shared=False` (Distinct): all three evenly spaced. `shared=True`
        (Shared): the medium-diamond stands apart, and the sample-diamond + rectangle ABUT (no gap)
        to read as one joined fit. Drawn on ONE shared axis (unlike _role_icon's per-glyph axes) so
        the x-positions — and thus the spacing — are controllable."""
        from matplotlib.figure import Figure as _Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg as _AggCanvas
        import io as _io
        # x-centres (data units): even ~2.4 gap for Distinct; for Shared the last pair sits ~1.45
        # apart (≈ their combined half-widths → touching) while the medium keeps the full gap.
        centres = ([('mediumdia', 0.0), ('sampledia', 2.6), ('sample', 4.05)] if shared
                   else [('mediumdia', 0.0), ('sampledia', 2.4), ('sample', 4.8)])
        lo = min(c for _, c in centres) - 1.2
        hi = max(c for _, c in centres) + 1.2
        span = hi - lo
        fig = _Figure(figsize=(0.28 * span / 2.2, 0.28), dpi=px / 0.28)
        fig.patch.set_alpha(0.0)                        # transparent background
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_xlim(lo, hi); ax.set_ylim(-1.25, 1.25)
        ax.set_aspect('equal'); ax.axis('off')
        for role, cx in centres:
            for path, fc, ec, lw, _scale in _ROLE_SHAPES[role]:
                ax.plot([cx], [0], marker=_MarkerStyle(path), ms=13,
                        mfc=(_MARK_YELLOW if fc is None else fc), mec=ec, mew=lw, ls='none',
                        clip_on=False)
        buf = _io.BytesIO()
        _AggCanvas(fig).print_png(buf)
        img = tk.PhotoImage(data=buf.getvalue())
        _role_icons[('_fitmode', bool(shared))] = img   # keep a reference alive
        return img

    def _nearest_peak_um(label, target_um):
        """Nearest measured FFT peak (µm) to target_um on `label`, WITHOUT a distance gate, so
        a role always finds a peak. Returns None if no channel/peaks."""
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            return None
        fi = ch['fft_info']
        ps = fi.get('peaks_sorted')
        if ps is None or len(ps) == 0:
            return None
        cand = np.asarray(fi['freqs'])[ps] / 2000.0
        j = int(np.argmin(np.abs(cand - target_um)))
        return float(cand[j])

    def _tallest_peak_um(label):
        """The single HIGHEST-AMPLITUDE FFT peak (µm) on `label`. peaks_sorted is amplitude-
        descending, so ps[0] is the tallest. Returns None if no channel/peaks."""
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            return None
        fi = ch['fft_info']
        ps = fi.get('peaks_sorted')
        if ps is None or len(ps) == 0:
            return None
        return float(np.asarray(fi['freqs'])[ps[0]] / 2000.0)

    def _fft_xy_um(label):
        """(x_um, y_V) of a channel's FFT amplitude spectrum on the SAME physical fringe-contrast
        V axis the panels plot (via _fft_amp_as_V), x in µm (= freqs/2000). Fitting/drawing in V
        units means the Gaussian overlay lands on the plotted measured curve, not the much larger
        raw-|FFT| scale. None if the channel has no fft_info."""
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            return None
        fi = ch['fft_info']
        x = np.asarray(fi.get('freqs'), float) / 2000.0
        y = np.asarray(_fft_amp_as_V(fi), float)       # V scale, matching the drawn measured curve
        if x.size == 0 or y.size != x.size:
            return None
        return x, y

    def _refine_peak_gaussian(label, role, target_um, win_um=None):
        """Refine a single peak near `target_um` (µm) on `label` by a Gaussian fit to the FFT
        amplitude (V scale, via _fft_xy_um) in a ±win_um window around it, with the baseline held
        fixed (not fitted — see below). Returns the continuous fitted centre (µm), or the nearest
        discrete peak as a fallback if the fit fails / is unavailable. Stores the fitted Gaussian
        params under state['gaussians'][role] for the curve overlay (None on fallback)."""
        state['gaussians'][role] = None                # cleared unless a real fit lands below
        near = _nearest_peak_um(label, target_um)      # discrete fallback + window anchor
        xy = _fft_xy_um(label)
        if xy is None:
            return near
        x, y = xy
        anchor = near if near is not None else float(target_um)
        # Baseline c is FIXED at a low percentile of the FFT amplitude (the spectral floor), not
        # fitted. In tightly-packed fringe data there is no clean flat floor inside a local window —
        # the between-peak level is the neighbours' overlapping tails — so a fitted (or local-min) c
        # just absorbs neighbour structure and drifts. A global-spectrum low percentile is a stable,
        # physical floor (≈0 here); the 5th percentile (vs the strict min) is robust to a single
        # anomalous low bin and unbiased for the floor's typical level. We fit only the Gaussian.
        c = float(np.percentile(y, 5.0))
        # Window half-width in ABSOLUTE µm (not FFT bins): the FFT is coarse (~1 µm/bin over
        # 600–800 nm), so a bin-count window would balloon and pull in neighbouring peaks. A ±3 µm
        # reach (the notch list's default) keeps the fit on the peak.
        dx = float(np.median(np.diff(x))) if x.size > 1 else 0.05
        half = float(win_um) if win_um is not None else 3.0
        m = (x >= anchor - half) & (x <= anchor + half)
        if int(m.sum()) < 3:
            return near
        xs, ys = x[m], y[m]
        A0 = max(float(np.max(ys) - c), 1e-9)
        # σ bounds [sig_lo, sig_hi]; guard sig_lo < sig_hi for coarse dx (else curve_fit raises),
        # and clamp the seed inside them (an out-of-bounds p0 also raises).
        sig_lo = min(dx, 0.5 * half)
        sig0 = float(np.clip(max(2.0 * dx, half / 3.0), sig_lo, half))
        try:
            from scipy.optimize import curve_fit
            def _g(xx, A, mu, sig):                       # c held fixed (closure), not a fit param
                return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + c
            popt, _ = curve_fit(
                _g, xs, ys, p0=[A0, anchor, sig0],
                bounds=([0.0, xs[0], sig_lo], [np.inf, xs[-1], half]),
                maxfev=4000)
            mu = float(popt[1])
            if not (xs[0] <= mu <= xs[-1]):
                return near
            state['gaussians'][role] = {'panel': label, 'A': float(popt[0]), 'mu': mu,
                                        'sig': float(popt[2]), 'c': c,
                                        'x0': float(xs[0]), 'x1': float(xs[-1])}
            return mu
        except Exception:
            return near

    def _refine_sample_pair_gaussian(t_sample_um, t_sampledia_um):
        """Fit the two Sample roles (rectangle + sample-diamond) to the Sample-panel FFT amplitude
        (V scale) and return {'sample': µ_sample, 'sampledia': µ_sampledia} as continuous µm centres.
        The `rect_fit_mode_var` setting picks the regime (was an automatic 2.5σ split):
          • 'peak' (Independent peak) — each role is fit INDEPENDENTLY at its own model stem (own
            window, own σ); no combined envelope.
          • 'shoulder' — a JOINT two-Gaussian fit with ONE shared σ and the 2nd centre m1 + δ
            (δ ≥ 0, no label swap, δ = 0 allowed). An apex fit + residual shoulder search seeds the
            2nd Gaussian onto a shoulder so an asymmetric hump is deblended.
        The baseline is held fixed (not fitted). Stores each role's OWN component under
        state['gaussians'][role]; the shoulder regime also stores the combined envelope ONCE under
        state['gaussians']['_sample_pair']. Falls back per-role to the nearest discrete peak."""
        state['gaussians']['sample'] = None            # cleared unless the joint fit lands below
        state['gaussians']['sampledia'] = None
        state['gaussians']['_sample_pair'] = None
        fb = {'sample': _nearest_peak_um('Sample', t_sample_um),
              'sampledia': _nearest_peak_um('Sample', t_sampledia_um)}
        if t_sample_um is None or t_sampledia_um is None:
            return fb
        xy = _fft_xy_um('Sample')
        if xy is None:
            return fb
        x, y = xy
        # `swapped` tracks the model-target order so fitted centres map back to the right roles.
        a_lo, a_hi = float(t_sample_um), float(t_sampledia_um)
        swapped = a_lo > a_hi
        dx = float(np.median(np.diff(x))) if x.size > 1 else 0.05

        # ── INDEPENDENT-PEAK vs SHOULDER regime — chosen by the user via rect_fit_mode_var ───────
        # 'peak': the rectangle and sample-diamond are DISTINCT peaks — fit each INDEPENDENTLY at its
        # own stem (own window, own free σ). 'shoulder': the rectangle is a shoulder on the sample-
        # diamond's hump — one joint apex+shoulder fit (below). (Was an automatic 2.5σ stem-gap
        # split; now the explicit mode decides.)
        if rect_fit_mode_var.get() != 'shoulder':
            # No joint envelope: two distinct peaks, each drawn as its own single component.
            mu_s = _refine_peak_gaussian('Sample', 'sample', t_sample_um)
            mu_d = _refine_peak_gaussian('Sample', 'sampledia', t_sampledia_um)
            return {'sample': mu_s, 'sampledia': mu_d}

        # ── SHOULDER: the rectangle is a shoulder on the diamond's hump → apex+shoulder JOINT fit ─
        # Anchor the WINDOW on the nearest actual FFT peaks (fb), not the raw model targets: the
        # model n·t can sit ~1 bin off the measured peak, and a window centred on the target then
        # clips the peak's far flank (the "right half not fitted" bug). The discrete peaks track the
        # data. Fall back to the model targets only if a nearest peak is unavailable. (The fit
        # CENTRES still seed from the model targets below; this only fixes where we look.)
        w_lo = fb['sample']    if fb['sample']    is not None else a_lo
        w_hi = fb['sampledia'] if fb['sampledia'] is not None else a_hi
        lo, hi = (w_lo, w_hi) if w_lo <= w_hi else (w_hi, w_lo)   # ordered anchors for the window
        # Window is sized in ABSOLUTE µm, NOT in FFT bins: the Sample FFT is coarse (~1.2 µm/bin over
        # 600–800 nm), so a bin-count margin (e.g. 15·dx ≈ 18 µm) would balloon the window to the
        # whole panel and swallow neighbouring fringe peaks. Each anchor gets a ±4 µm reach (a bit
        # beyond the notch list's ±3, so an asymmetric peak's shoulder is inside the window) and the
        # window spans both.
        _REACH_UM = 4.0                                          # per-anchor half-width (µm)
        m = (x >= lo - _REACH_UM) & (x <= hi + _REACH_UM)
        if int(m.sum()) < 5:                                     # 5 free params (A1,m1,A2,δ,σ)
            return fb
        xs, ys = x[m], y[m]
        # Baseline c FIXED at a low percentile of the WHOLE FFT amplitude (the spectral floor), not
        # fitted — see _refine_peak_gaussian for why (packed fringes have no clean local floor, so a
        # fitted c drifts). Fitting only the two Gaussians on top also drops a free parameter, which
        # helps the (already tight) two-nearby-peaks fit stay well-posed.
        c = float(np.percentile(y, 5.0))
        wwin = float(xs[-1] - xs[0])
        def _amp_at(a):     # measured height above the fixed floor at µm `a`
            return max(float(y[int(np.argmin(np.abs(x - a)))] - c), 1e-9)
        # σ bounds [sig_lo, sig_hi] — SAME width scale as the single fit (_refine_peak_gaussian):
        # a fringe peak is no wider than the ±reach, so cap σ at _REACH_UM (NOT the full window
        # width, which would let a Gaussian balloon wider than the single fit allows). Guard
        # sig_lo < sig_hi for coarse dx and clamp the seeds inside the bounds.
        sig_hi = _REACH_UM
        sig_lo = min(dx, 0.5 * sig_hi)
        sig0 = float(np.clip(max(2.0 * dx, (hi - lo) / 3.0), sig_lo, sig_hi))
        try:
            from scipy.optimize import curve_fit
            from scipy.optimize import OptimizeWarning

            # --- Step 1: fit ONE Gaussian to the dominant peak (apex) --------------------------
            # This locates the main peak so its residual can reveal a shoulder. Anchored at the
            # tallest in-window sample.
            _apex0 = float(xs[int(np.argmax(ys))])
            def _g1(xx, A, mu, sig):
                return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + c
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', OptimizeWarning)
                p1, _ = curve_fit(_g1, xs, ys, p0=[max(ys.max() - c, 1e-9), _apex0, sig0],
                                  bounds=([0.0, xs[0], sig_lo], [np.inf, xs[-1], sig_hi]),
                                  maxfev=4000)
            A_ap, mu_ap, s_ap = (float(v) for v in p1)

            # --- Step 2: find a SHOULDER in the residual (data − fitted apex) ------------------
            # The largest positive leftover is a candidate second peak. It counts as a real
            # shoulder only if it is a meaningful fraction of the apex (not noise) AND separated
            # from the apex by more than half a bin. Otherwise the 2nd Gaussian seeds ON the apex
            # (→ it collapses there, A2≈0: the clean single-peak case).
            resid = ys - _g1(xs, A_ap, mu_ap, s_ap)
            _j = int(np.argmax(resid))
            _sh_mu, _sh_amp = float(xs[_j]), float(resid[_j])
            has_shoulder = (_sh_amp > 0.15 * A_ap) and (abs(_sh_mu - mu_ap) > 0.5 * dx)
            seed2 = _sh_mu if has_shoulder else mu_ap

            # --- Re-centre the window on BOTH peaks --------------------------------------------
            # The initial window was centred on the apex to find the shoulder; now that both peak
            # locations are known, rebuild it to bracket the apex AND shoulder with a ±reach margin
            # on each side (so a shoulder near the old edge gets its own margin instead of being
            # clipped, and no window is wasted on the empty side). Recompute the window-dependent
            # arrays. Falls back to the apex-centred window if the rebuilt one is too sparse.
            _plo, _phi = (mu_ap, seed2) if mu_ap <= seed2 else (seed2, mu_ap)
            _m2 = (x >= _plo - _REACH_UM) & (x <= _phi + _REACH_UM)
            if int(_m2.sum()) >= 5:
                xs, ys = x[_m2], y[_m2]
                wwin = float(xs[-1] - xs[0])

            # --- Step 3: joint 2-Gaussian refine, seeding G2 at the shoulder ------------------
            # 5-parameter model: A1, m1, A2, δ, and ONE SHARED σ (both fringe peaks are set by the
            # same spectral window/resolution, so their widths match). Ordered centres (m2 = m1+δ,
            # δ ≥ 0) fix role order (no swap); δ = 0 lets them coincide when there is no shoulder.
            _lo2, _hi2 = (mu_ap, seed2) if mu_ap <= seed2 else (seed2, mu_ap)
            def _g2(xx, A1, m1, A2, dlt, s):
                return (A1 * np.exp(-0.5 * ((xx - m1) / s) ** 2)
                        + A2 * np.exp(-0.5 * ((xx - (m1 + dlt)) / s) ** 2) + c)
            p0 = [_amp_at(_lo2), _lo2, _amp_at(_hi2), float(np.clip(_hi2 - _lo2, 0.0, wwin)), s_ap]
            lob = [0.0,    xs[0],  0.0,    0.0,  sig_lo]
            hib = [np.inf, xs[-1], np.inf, wwin, sig_hi]      # δ ≤ window; σ ≤ reach (matches single)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', OptimizeWarning)
                popt, _ = curve_fit(_g2, xs, ys, p0=p0, bounds=(lob, hib), maxfev=8000)
            A1, mu_lo, A2, dlt, s = (float(v) for v in popt)
            mu_hi = mu_lo + dlt                              # δ ≥ 0 → mu_hi ≥ mu_lo (no swap)
            if not (xs[0] <= mu_lo <= mu_hi <= xs[-1]):
                return fb
            _x0, _x1 = float(xs[0]), float(xs[-1])
            # Each role stores only its OWN single component (drawn as A·G + c under its marker).
            g_lo = {'panel': 'Sample', 'A': A1, 'mu': mu_lo, 'sig': s, 'c': c, 'x0': _x0, 'x1': _x1}
            g_hi = {'panel': 'Sample', 'A': A2, 'mu': mu_hi, 'sig': s, 'c': c, 'x0': _x0, 'x1': _x1}
            # The combined envelope (A1·G1 + A2·G2 + c) is stored ONCE, panel-level, and drawn once.
            state['gaussians']['_sample_pair'] = {
                'A1': A1, 'mu1': mu_lo, 'A2': A2, 'mu2': mu_hi, 'sig': s, 'c': c,
                'x0': _x0, 'x1': _x1}
            if swapped:
                state['gaussians']['sample'], state['gaussians']['sampledia'] = g_hi, g_lo
                return {'sample': mu_hi, 'sampledia': mu_lo}
            state['gaussians']['sample'], state['gaussians']['sampledia'] = g_lo, g_hi
            return {'sample': mu_lo, 'sampledia': mu_hi}
        except Exception:
            return fb

    def _autosnap_roles(s_lines, b_lines):
        """Auto-place each role marker from its model n·t by a GAUSSIAN fit to the FFT amplitude
        (V scale, continuous centre off the discrete FFT grid):
          • Sample panel — the rectangle (A, id '23') and sample-diamond (C, id '14') are fit
            JOINTLY as two Gaussians with a shared width (well-posed even on a coincident/blended
            hump). If only one is auto (the other was dragged), that one gets a single-Gaussian fit.
            Only roles currently on auto are (re)fit.
          • Background — the etalon (iii) is a single-Gaussian refine.
        Each fit helper falls back to the nearest discrete peak on its own internal failure.
        Manual overrides are never touched; a role whose panel has no FFT data is cleared."""
        def _model_nt(lines, want_id):
            for ln in lines:
                if want_id in ln.get('ids', []):
                    return float(ln['nt'])
            return None
        t_sample    = _model_nt(s_lines, '23')
        t_sampledia = _model_nt(s_lines, '14')
        t_medium        = float(b_lines[0]['nt']) if b_lines else None

        def _is_auto(role):
            cur = state['roles'].get(role)
            return cur is None or cur.get('auto', False)

        def _place(role, v):
            if v is not None:
                state['roles'][role] = {'nt_um': float(v), 'ckey': round(float(v), 2),
                                        'auto': True}
            else:
                state['roles'][role] = None

        # Sample pair. When BOTH roles are auto, fit them JOINTLY as two Gaussians with a SHARED σ
        # (well-posed even on a coincident/blended hump — the shared width keeps both centres on the
        # peak instead of the 2nd wandering; see _refine_sample_pair_gaussian). When exactly one is
        # auto (its partner was dragged), fit that one as a SINGLE Gaussian (free σ, same helper as
        # Background) — a manual peak must not enter the joint fit or get a curve of its own.
        s_auto, d_auto = _is_auto('sample'), _is_auto('sampledia')
        if s_auto and d_auto:
            pair = _refine_sample_pair_gaussian(t_sample, t_sampledia)
            _place('sample',    pair.get('sample')    if t_sample    is not None else None)
            _place('sampledia', pair.get('sampledia') if t_sampledia is not None else None)
        elif s_auto:
            _place('sample', _refine_peak_gaussian('Sample', 'sample', t_sample)
                   if t_sample is not None else None)
        elif d_auto:
            _place('sampledia', _refine_peak_gaussian('Sample', 'sampledia', t_sampledia)
                   if t_sampledia is not None else None)

        # Physical order: the sample path A (rectangle) can never exceed the whole-cell path C
        # (sample-diamond), since C = A + medium ≥ A (t_layer2 ≥ 0). If an AUTO sample marker landed
        # right of the sample-diamond, snap it ONTO the diamond (A = C, i.e. t_layer2 = 0). Only applied
        # to an auto sample marker — a marker the user dragged there is left put (that case warns in
        # the drag handler instead).
        _rs, _rd = state['roles'].get('sample'), state['roles'].get('sampledia')
        if (_rs and _rd and _rs.get('auto', False)
                and float(_rs['nt_um']) > float(_rd['nt_um'])):
            _place('sample', float(_rd['nt_um']))

        # Background etalon: single-Gaussian refine.
        if _is_auto('mediumdia'):
            _place('mediumdia', _refine_peak_gaussian('Background', 'mediumdia', t_medium)
                   if t_medium is not None else None)

    def _redetect_peaks(roles=None):
        """Clear the manual (dragged) overrides for `roles` (default: all three) and hand them
        back to auto-detection: the subsequent _update() re-runs _autosnap_roles against the
        current inputs, so each cleared marker is re-fit (Gaussian) at its model line's present
        n·t. `roles` is an iterable of role keys ('sample','sampledia','mediumdia')."""
        targets = ('sample', 'sampledia', 'mediumdia') if roles is None else tuple(roles)
        for role in targets:
            state['roles'][role] = None
            state['gaussians'][role] = None      # re-fit on the next _update() → _autosnap_roles
        _redraw_all()
        if len(targets) == 3:
            status.config(text='Re-detected peaks (all roles back to auto).', foreground='navy')
        else:
            _names_disp = ', '.join(_ROLE_DISP[r] for r in targets)
            status.config(text=f'Re-detected: {_names_disp} (back to auto).', foreground='navy')

    def _apply_solved():
        """Write the currently-solved geometry into the input spinboxes:
        n_s → n sample, t_s → t sample, and the medium into d₁/d₂. The solve gives the medium
        TOTAL t_layer2 = d₁+d₂ (not d₂ alone); d₁ is user-controlled and NOT solved for, so keep
        it and put the remainder in d₂: d₂ = max(t_layer2 − d₁, 0). The Total (d₁+t+d₂) then equals
        the solved L for any d₁ (floored only if d₁ exceeds the solved medium total). _update()
        refreshes Total, the model lines, and the solved readout in one pass."""
        sol = _solve()
        if sol is None:
            status.config(text='Nothing to apply — assign all three peaks first.',
                          foreground='gray')
            return False
        if sol.get('error'):
            status.config(text=f'Cannot apply — {sol["error"]}', foreground='#b00000')
            return False
        _d1 = float(num_vars['d1_um'].get().strip() or 0)      # keep the user's d₁
        _d2 = max(float(sol['t_layer2']) - _d1, 0.0)           # remainder of the medium total
        num_vars['n_sample'].set(_fmt(sol['n_s']))
        num_vars['d2_um'].set(_fmt(_d2))
        num_vars['t_um'].set(_fmt(sol['t_s']))
        _update()
        status.config(text=f"Applied solved values: n sample = {sol['n_s']:.4g}, "
                           f"t sample = {sol['t_s']:.3f} µm, d₂ = {_d2:.3f} µm.",
                      foreground='navy')
        return True

    def _redetect_and_apply():
        """The single peak-workflow action: re-detect ALL peaks (back to auto → re-fit), THEN write
        the freshly-solved geometry into the inputs. Re-fit first so _apply_solved sees a current
        solve. Folds the old two-button (Re-detect + Apply solved) flow into one click."""
        _redetect_peaks()      # clears roles/gaussians → _redraw_all → _update → _autosnap_roles
        _apply_solved()        # reads a fresh _solve() and writes n_s/t_s/t_layer2 to the inputs

    def _align_glyphs_to_tallest_and_lock():
        """Cold-start seed (used ONLY on a no-carry-forward load): place every role glyph on the
        single TALLEST FFT peak of its panel — both Sample roles on the Sample-panel tallest (they
        start coincident; drag one apart to separate), the medium-diamond on the Background-panel
        tallest — then write the solved geometry to the inputs so the model STEMS lock to those
        positions. Writes are done WITHOUT any redraw (guarded); the caller's single _redraw_all
        draws everything once (so no flash of the default t=20, and BOTH left + right panels draw).
        Never raises.

        The no-seed load path SKIPS the t_um/n_sample/d2_um defaults so the sample fields never pass
        through their default before the peak solve. This helper OWNS those fields: it writes them
        from the tallest-peak solve, or (no peak / unsolvable) restores their spec defaults."""
        s_top = _tallest_peak_um('Sample')
        m_top = _tallest_peak_um('Background')
        if s_top is not None:
            for _r in ('sample', 'sampledia'):     # both Sample glyphs → the one tallest peak
                state['roles'][_r] = {'nt_um': float(s_top), 'ckey': round(float(s_top), 2),
                                      'auto': True}
                state['gaussians'][_r] = None
            state['gaussians']['_sample_pair'] = None
        if m_top is not None:
            state['roles']['mediumdia'] = {'nt_um': float(m_top), 'ckey': round(float(m_top), 2),
                                           'auto': True}
            state['gaussians']['mediumdia'] = None
        # Solve from the aligned markers and write the geometry into the inputs — GUARDED so the
        # spinbox traces don't each fire _update (the caller's _redraw_all is the single draw).
        sol = _solve()
        _loading_busy['v'] = True
        try:
            if sol is not None and not sol.get('error'):
                _d1 = float(num_vars['d1_um'].get().strip() or 0)
                num_vars['n_sample'].set(_fmt(sol['n_s']))
                num_vars['d2_um'].set(_fmt(max(float(sol['t_layer2']) - _d1, 0.0)))
                num_vars['t_um'].set(_fmt(sol['t_s']))
            else:
                # No peak / unsolvable → restore the skipped sample defaults as the fallback.
                for _k in ('t_um', 'n_sample', 'd2_um'):
                    if _k in num_vars and _k in _num_dflt:
                        num_vars[_k].set(_num_dflt[_k])
        finally:
            _loading_busy['v'] = False

    def _solve():
        """Solve (n_s, t_s, t_layer2, L) from the three picked optical paths — the Sample peak
        (nₛ·t), the Sample-diamond peak (n_eff·D) and the Medium-diamond peak (n_medium·L), in µm —
        and the entered n_layer2 / n_medium. Returns None if any role is unset, or {'error': msg}
        if an INPUT index (n_layer2/n_medium) is invalid. Unphysical SOLVED results are clamped
        to their physical bounds (n_s ≥ 1, t_s ≥ 0, t_layer2 ≥ 0) rather than rejected, with a 'warn'
        note; the clamped values still flow to the readout / Record / Apply.

        The three measured paths are
            A   = nₛ·t                        (sample)
            C   = nₘ·(d₁+d₂) + nₛ·t           (loaded sample-diamond)
            iii = n_medium·L,  L = d₁+t+d₂         (medium etalon)
        The closed form + its A-conserving clamp cascade live in the module-level solve_paths();
        this wrapper only reads the three picked paths (from roles) and nₘ/n_medium (from inputs),
        delegates, and adds the coincident-peak note. When Layer 2 is absent
        n_medium = nₘ and this reduces to the medium-only case exactly. d₁/d₂ stay degenerate (only their
        sum t_layer2 is constrained). Because solve_paths conserves A = nₛ·tₛ (except a t_s=0 point), the
        returned tuple is a lossless encoding of (A,C,iii) at these nₘ/n_medium — see solve_paths."""
        r = state['roles']
        if not (r.get('sample') and r.get('sampledia') and r.get('mediumdia')):
            return None
        # A = sample path (nₛ·t), C = loaded sample-diamond (n_eff·D), iii = the whole-gap etalon
        # (n_medium·L), measured in the sample-free Background channel — its material is the medium.
        A = float(r['sample']['nt_um']); C = float(r['sampledia']['nt_um'])
        iii = float(r['mediumdia']['nt_um'])
        try:
            # Medium (outer material) is always present. Layer2 (beside the sample) mirrors the
            # medium unless Layer 2 is present (the 'Layer 2' box is ticked).
            n_medium = float(num_vars['n_medium'].get())
            n_layer2 = (float(num_vars['n_layer2'].get()) if layer2_present.get() else n_medium)
        except (ValueError, KeyError):
            return None
        if n_layer2 <= 0:
            return {'error': 'n layer2 must be > 0'}
        if n_medium <= 0:
            return {'error': 'n medium must be > 0'}
        sp = solve_paths(A, C, iii, n_layer2, n_medium)      # shared pure core (A-conserving clamps)
        _warns = list(sp['warns'])
        # Coincident-peak note: identical Sample and Sample-diamond paths give d₁+d₂ = 0 (t_layer2 = 0).
        if abs(A - C) < 1e-6 and not _warns:
            _warns.append('Sample and Sample-diamond are at the same peak — separate them manually')
        warn = '; '.join(_warns) if _warns else None
        return dict(sample=A, sampledia=C, mediumdia=iii, n_layer2=n_layer2, n_medium=n_medium,
                    n_s=sp['n_s'], t_layer2=sp['t_layer2'], t_s=sp['t_s'], L=sp['L'],
                    nl2tl2_um=(C - A), warn=warn)

    def _set_solved_readout(sol):
        """Fill the row-aligned Solved labels + the bottom solve-status line from _solve()'s
        result. With always-snap, a blank solve means a panel had no peaks. The solve message
        goes to its own `solve_status` line (created near `status`), separate from the
        load/record `status` line so neither overwrites the other."""
        if sol is None:
            for v in solved_vars.values():
                v.set('—')
            r = state['roles']
            have = sum(1 for k in ('sample', 'sampledia', 'mediumdia') if r.get(k))
            _set_solve_status('' if have == 3 else 'No FFT peaks to assign — load a spectrum.',
                              '#b00000')
            return
        if sol.get('error'):
            for v in solved_vars.values():
                v.set('—')
            _set_solve_status(sol['error'], '#b00000')
            return
        solved_vars['n_s'].set(f"{sol['n_s']:.4g}")
        solved_vars['n_layer2'].set(f"{sol['n_layer2']:.4g}")
        solved_vars['t_s'].set(f"{sol['t_s']:.3f}")
        solved_vars['t_layer2'].set(f"{sol['t_layer2']:.3f}")
        solved_vars['L'].set(f"{sol['L']:.3f}")
        if sol.get('warn'):
            _set_solve_status(sol['warn'], '#c07000')      # orange warning
        else:
            _set_solve_status('', '#b00000')

    def _mark_assigned(ax, label):
        """Draw the assigned peak markers on the FFT panel — colour runs through the whole shape
        (yellow auto / orange manual), black outline:
          Sample              = tall rectangle + a centred black dot;
          Sample diamonds     = diamond + a horizontal bar at mid-height + a dot in the LOWER
                                triangle;
          Medium diamond  = plain diamond.
        Every layer is a bbox-shared custom Path drawn at the SAME ms and anchor, so the bar/dot
        sit exactly where their coordinates say (no drift) and scale with the shape. A role's
        artists are recorded in _star_artists[role] so a drag moves them together."""
        _MS = 12
        _Y = 0.90
        roles = ['sample', 'sampledia'] if label == 'Sample' else ['mediumdia']
        xtr = ax.get_xaxis_transform()

        def _role_x(role):
            """Current drawn x (µm) of `role` — the live drag position if it's being dragged,
            else its stored n·t. None if the role is unset."""
            if _drag.get('role') == role and _drag.get('x') is not None:
                return float(_drag['x'])
            rv = state['roles'].get(role)
            return float(rv['nt_um']) if rv else None

        # Marker half-width in DATA µm: the shared bbox is ±_MW×±_MH (normalised); `ms` sizes the
        # marker to its full bbox HEIGHT (2·_MH → _MS points), so its half-WIDTH is
        # _MS/2·(_MW/_MH) points. Convert points → pixels (·dpi/72) → µm via the x-axis transform,
        # so the overlap test tracks zoom/resize instead of a hard-coded µm guess.
        def _marker_halfwidth_um():
            pts = (_MS / 2.0) * (_MW / _MH)
            try:
                px = pts * ax.figure.dpi / 72.0
                x0 = ax.transData.inverted().transform((0.0, 0.0))[0]
                x1 = ax.transData.inverted().transform((px, 0.0))[0]
                return abs(x1 - x0)
            except Exception:
                return 0.0

        def _marker_halfheight_frac():
            """Marker half-height in AXES-FRACTION units: `ms` sizes the marker to its full bbox
            height (2·_MH → _MS points), so the half-height is _MS/2 points. Convert points →
            pixels → axes-fraction via the axes-fraction y transform (0→1 spans the panel height),
            so the stagger offset tracks panel size instead of a hard-coded fraction."""
            try:
                px = (_MS / 2.0) * ax.figure.dpi / 72.0
                inv = ax.transAxes.inverted()
                y0 = inv.transform((0.0, 0.0))[1]
                y1 = inv.transform((0.0, px))[1]
                return abs(y1 - y0)
            except Exception:
                return 0.12

        # On the Sample panel the rectangle (sample) and diamond (sampledia) share one panel and
        # collide when their n·t nearly coincide. Detect that from the marker geometry — they
        # "start to overlap" once |Δx| < the sum of their half-widths — and, when they do, drop the
        # RECTANGLE just far enough to sit below the diamond with a visible gap. `_role_y` holds
        # each role's drawn axes-frac y so _role_at_event can resolve an overlapped grab by y.
        _overlap = False
        if label == 'Sample':
            _xs, _xd = _role_x('sample'), _role_x('sampledia')
            if _xs is not None and _xd is not None:
                _overlap = abs(_xs - _xd) < 2.0 * _marker_halfwidth_um()
        # Rectangle centre when staggered. Diamond bottom = _Y − h; the rectangle (half-height
        # 0.75·h in the shared bbox) clears it by a small gap so the two read as distinctly
        # separated. Base drop _Y − 2.75·h (rect top a full h below the diamond bottom), then
        # raised by 0.8·(rect height) = 0.8·1.5·h = 1.2·h per request → net _Y − 1.55·h. Floor the
        # drop so the gap stays visible when the panel is tall (h tiny); clamp so it stays grabbable.
        _h_frac = _marker_halfheight_frac()
        _Y_LOW = max(0.42, _Y - max(1.55 * _h_frac, 0.08))

        def _dotted(gx, gy, zbg, zfg):
            # Two-tone dotted overlay: black underlay + yellow dotted on top (legible on white).
            ax.plot(gx, gy, color='#333333',    ls='-', lw=1.6, zorder=zbg, clip_on=True)
            ax.plot(gx, gy, color=_MARK_YELLOW, ls=':', lw=1.3, zorder=zfg, clip_on=True,
                    dash_capstyle='round')

        for role in roles:
            rv = state['roles'].get(role)
            if not rv:
                _star_artists.pop(role, None)
                _role_legend.pop(role, None)
                _role_y.pop(role, None)
                continue
            dragging = (_drag.get('role') == role and _drag.get('x') is not None)
            x = float(_drag['x']) if dragging else float(rv['nt_um'])
            # When the Sample pair overlaps, fan them apart in y: diamond stays high, the
            # RECTANGLE drops to _Y_LOW. Everything else keeps the default high row.
            _y_role = _Y_LOW if (_overlap and role == 'sample') else _Y
            _role_y[role] = _y_role
            is_auto = rv.get('auto', False) and not dragging
            face = _MARK_YELLOW if is_auto else _MARK_ORANGE
            # This role's single fitted-Gaussian COMPONENT (two-tone dotted, in data coords so it
            # lies on the FFT amplitude spectrum): A·G + c, c = the fixed spectral floor (≈0), so
            # its tails sit at ≈0. A pure AUTO-detection artifact — shown only while the role is auto
            # (a manual drag clears the stored Gaussian). The joint Sample envelope is drawn once
            # after the loop (see _sample_pair below); never orange.
            g = state.get('gaussians', {}).get(role)
            if is_auto and not dragging and g is not None and g.get('panel') == label \
                    and g.get('sig'):
                gx = np.linspace(g['x0'], g['x1'], 240)
                comp = g['A'] * np.exp(-0.5 * ((gx - g['mu']) / g['sig']) ** 2) + g['c']
                _dotted(gx, comp, 8, 9)
            # Two-colour dashed vertical guide tracking the marker's x: a SOLID dark underlay with
            # the state colour (yellow auto / orange manual) dashed on top. Where the coloured
            # dashes leave gaps the dark line shows through, so the alternating dash reads clearly
            # even when the top colour is pale yellow on a light background. Both lines are opaque.
            # Drawn under the glyph (zorder 10/11); kept in _star_artists so a drag moves them with
            # the glyph. lw of the dark underlay is a touch narrower so the colour reads as the line
            # and the dark only fills the gaps.
            vl_bg = ax.axvline(x, color='#333333', ls='-',  lw=1.4, zorder=10, clip_on=True)
            vl_fg = ax.axvline(x, color=face,      ls='--', lw=1.2, zorder=11, clip_on=True,
                               dash_capstyle='butt')
            _vlines = [vl_bg, vl_fg]
            # Layers come from _ROLE_SHAPES — the same table the legend swatch is built from.
            # The plot draws every layer at full _MS (the per-layer `scale` only shrinks legend
            # swatches); dots stack above their shape via an incrementing zorder.
            arts = [ax.plot([x], [_y_role], marker=_MarkerStyle(path), ms=_MS,
                            mfc=(face if fc is None else fc), mec=ec, mew=lw, ls='none',
                            transform=xtr, clip_on=False, zorder=12 + _i)[0]
                    for _i, (path, fc, ec, lw, _scale) in enumerate(_ROLE_SHAPES[role])]
            _star_artists[role] = {'ax': ax, 'stars': arts, 'vlines': _vlines}
            # Legend entry: a proxy tuple of the SAME layers — the plotted artists stay
            # unlabelled so the swatch can stack them via _HandlerOverlay.
            _role_legend[role] = {'ax': ax, 'handle': _role_legend_handle(role, face, _MS),
                                  'label': f'= {x:.2f} µm'}

        # Combined joint envelope (Sample panel only) — A1·G1 + A2·G2 + c, the curve that overlays
        # the measured data. Stored ONCE by the joint fit and drawn ONCE here, after the role loop,
        # so there is no per-role "draw twice" to guard against. Shown only while BOTH Sample roles
        # are auto and un-dragged (dragging either clears the pair store on the next fit).
        gp = state.get('gaussians', {}).get('_sample_pair')
        _both_auto = all((state['roles'].get(r) or {}).get('auto', False)
                         for r in ('sample', 'sampledia'))
        _dragging_pair = _drag.get('role') in ('sample', 'sampledia') and _drag.get('x') is not None
        if label == 'Sample' and gp is not None and _both_auto and not _dragging_pair:
            gx = np.linspace(gp['x0'], gp['x1'], 240)
            env = (gp['A1'] * np.exp(-0.5 * ((gx - gp['mu1']) / gp['sig']) ** 2)
                   + gp['A2'] * np.exp(-0.5 * ((gx - gp['mu2']) / gp['sig']) ** 2)
                   + gp['c'])
            _dotted(gx, env, 6, 7)          # under the components (8/9) so both stay visible

    def _neighbor_rows():
        """(below, above) recorded rows straddling the current pressure, or (None, None). Scans the
        ACTIVE series' recorded points only, so hints never mix other folders."""
        path = state.get('measured_path')
        pr_now = _parse_pressure(Path(path).name) if path else None
        if pr_now is None:
            return None, None
        below = above = None
        for row in active_series['points'].values():
            pg = row.get('pressure_gpa')
            if pg is None or abs(pg - pr_now) < 1e-6:
                continue
            if pg < pr_now and (below is None or pg > below['pressure_gpa']):
                below = row
            elif pg > pr_now and (above is None or pg < above['pressure_gpa']):
                above = row
        return below, above

    def _refresh_neighbor_hints():
        """Set each solved value's grey '[below – above]' hint from recorded neighbours."""
        below, above = _neighbor_rows()
        col = {'n_s': 'n_s', 'n_layer2': 'n_layer2', 't_s': 't_s_um', 't_layer2': 't_layer2_um'}
        for sk, rk in col.items():
            if below is None and above is None:
                solved_hint_vars[sk].set('')
                continue
            lo = below.get(rk) if below else None
            hi = above.get(rk) if above else None
            def _f(v):
                return f'{v:.3g}' if isinstance(v, (int, float)) else '—'
            solved_hint_vars[sk].set(f'[{_f(lo)} – {_f(hi)}]')

    def _update():
        try:
            p = _parse()
        except ValueError:
            status.config(text='Invalid number in a field.', foreground='red')
            return
        # Unlocked: Total just mirrors the live sum. Locked: the edit handlers own
        # the Total value, so leave it alone here.
        if not lock_total.get():
            total_var.set(_fmt(p['d1_um'] + p['t_um'] + p['d2_um']))
        s_lines = _merge_lines(_thinfilm_sample_lines(p))
        b_lines = _merge_lines(_thinfilm_medium_lines(p))
        _autosnap_roles(s_lines, b_lines)     # snap the 3 role markers to nearby measured peaks
        palette = _palette(cmap_var.get(), len(_PAIR_ORDER), skip_var.get())
        for ln in s_lines:
            ln['color'] = palette[_pair_index(ln['ids'])]
        for ln in b_lines:
            ln['color'] = palette[_pair_index(ln['ids'])]
        meas = state['measured']
        mb = meas['Background'] if meas else None
        ms = meas['Sample'] if meas else None
        ax_bg.clear()
        ax_s.clear()
        # The found/assigned fundamental (µm) per channel → guarantees the axis includes it (§ range).
        def _fund_nt_um(_lbl):
            _ch = (state.get('chan') or {}).get(_lbl)
            _k = _fund_key(_ch) if _ch else None
            return float(_k) if _k else None      # _fund_key / _ckey are already in µm
        # Both panels share ONE x-limit (the wider of the two) so a peak at a given n·t
        # lands at the same screen x in Background and Sample — they're read against each
        # other when assigning iii / A / C, and independent axes made that comparison lie.
        _fund_bg, _fund_s = _fund_nt_um('Background'), _fund_nt_um('Sample')
        _x_upper = max(_forward_row_xupper(b_lines, measured=mb, fund_nt_um=_fund_bg),
                       _forward_row_xupper(s_lines, measured=ms, fund_nt_um=_fund_s))
        # Shared manual y-range (View ▸ Y-axis range…). Off → y_lim=None (auto per panel).
        # On → a (lo, hi) pair, each None where the field is blank so that bound stays auto.
        _y_lim = _forward_y_lim()
        _draw_forward_row(ax_bg, b_lines, 'Background',
                          _cell_schematic(p, 'background'), measured=mb,
                          fund_nt_um=_fund_bg, x_upper=_x_upper, y_lim=_y_lim)
        _draw_forward_row(ax_s, s_lines, 'Sample',
                          _cell_schematic(p, 'sample'), measured=ms,
                          fund_nt_um=_fund_s, x_upper=_x_upper, y_lim=_y_lim)
        # Both left panels keep their own x-axis title AND tick numbers in every view (fonts shrunk
        # in _draw_forward_row so the top panel's label fits the inter-panel gap).
        _mark_fft_peaks(ax_bg, 'Background')
        _mark_fft_peaks(ax_s, 'Sample')
        _mark_assigned(ax_bg, 'Background')   # ★ markers for the assigned iii / A / C peaks
        _mark_assigned(ax_s, 'Sample')
        # Post-defringe residual FFTs (fine fit, over the narrow 600-800 window = gray's
        # resolution): crimson=direct cosine, blue=integral. Shown only in the tiered view (they
        # pair with the right-panel offset tiers); the flat default hides them.
        if show_tiers_var.get():
            for _ax2, _lab2 in ((ax_bg, 'Background'), (ax_s, 'Sample')):
                for _rx, _ry, _rc, _rn in _fine_residual_ffts(_lab2):
                    _ax2.plot(_rx, _ry, color=_rc, lw=0.8, alpha=0.85,
                              marker='.', ms=3, zorder=3, label=_rn)
        # Legend naming the source wl window of each curve (measured vs fine residuals) AND the
        # snapped optical path (µm) of each assigned role marker — the values that actually feed
        # _solve(), so a marker sitting off its model stem is readable instead of eyeballed.
        # Role entries are proxy handles (see _mark_assigned/_role_legend) drawn by
        # _HandlerOverlay; labelspacing gives the tall marker swatches room to breathe.
        for _ax2 in (ax_bg, ax_s):
            _h2, _l2 = _ax2.get_legend_handles_labels()
            for _rv2 in _role_legend.values():
                if _rv2['ax'] is _ax2:
                    _h2.append(_rv2['handle']); _l2.append(_rv2['label'])
            if _l2:
                _lg2 = _ax2.legend(_h2, _l2, fontsize=6, loc='upper right', framealpha=0.85,
                                   labelspacing=0.7, handler_map={tuple: _HandlerOverlay()})
                # Legend must be the TOP layer: the formula labels (zorder 7), the role
                # markers (10-11) and their stacked dots (12+) all sit above matplotlib's
                # default legend zorder of 5 and would otherwise show through it.
                _lg2.set_zorder(100)
        _update_info(p)
        # Peak-analysis solve + row-aligned readout + neighbour-pressure hints.
        sol = _solve()
        state['solved'] = sol
        _set_solved_readout(sol)
        _refresh_neighbor_hints()
        canvas.draw_idle()
        _fill_readout(s_lines, b_lines)
        # Live input edits change BOTH save-state answers (this point's un-plotted work, and hence
        # whether a save would write anything), so the grey/black captions and the dropdown's ✓/•
        # markers have to follow typing. _update is the only hook that fires on every input change.
        # Guarded: _update is reachable from the input traces and the initial _snapshot(), both of
        # which run before these three are defined.
        try:
            _sync_save_buttons(); _sync_load_button(); _relabel_pressure_cb()
        except NameError:
            pass

    def _load_into_state(path):
        """Load `path` as the current spectrum: rebuild the sibling/pressure dropdown, switch the
        active series, seed/restore this dataset's inputs, then redraw everything.

        Wrapped in _load_busy so the pressure dropdown's JSON-status markers are rendered ONCE, at
        the end, from settled state — see _load_busy and _relabel_pressure_cb."""
        path = Path(path)
        try:
            state['measured'] = _load_measured_fft(path)
        except Exception as e:
            messagebox.showerror('Load failed', str(e))
            return
        _load_busy['v'] = True
        try:
            _load_into_state_body(path)
        finally:
            # Always release: a wedged flag would silently freeze the dropdown markers for the rest
            # of the session.
            _load_busy['v'] = False
        # Decorate the dropdown NOW, with the flag cleared and the load settled: the series switch has
        # run (so active_series['json'] names the folder we actually loaded) and the model-owned
        # indices have been recomputed for this point's pressure.
        _relabel_pressure_cb()
        _pressure_last['v'] = pressure_var.get()   # re-capture: the relabel just decorated the text

    def _load_into_state_body(path):
        state['measured_path'] = path
        # The dropdown is routed by POSITION, so the ordered path list is the authoritative
        # structure: state['sibling_paths'][i] is the spectrum shown by pressure_cb['values'][i],
        # and state['sibling_idx'] says which one is loaded. Labels are display only.
        paths = sorted(path.parent.glob('*_absorbance.csv'), key=_pressure_key)
        labels = _sibling_labels(paths)
        state['sibling_paths'] = paths
        # Kept for the ✓/• marker lookups only (see §_PLABEL_MARKS). _sibling_labels guarantees
        # unique labels, so this dict is lossless — the old build keyed by a bare '0 GPa' and
        # silently dropped every spectrum but the last when a pressure repeated.
        state['siblings'] = dict(zip(labels, paths))
        # Find the loaded file by PATH IDENTITY, never by re-deriving its label: a label now depends
        # on the whole folder (disambiguation is group-relative), so re-deriving it here would
        # duplicate that logic and drift from it.
        try:
            state['sibling_idx'] = next(i for i, s in enumerate(paths)
                                        if s.resolve() == path.resolve())
        except StopIteration:
            state['sibling_idx'] = -1     # loaded from outside its own folder listing
        # PLAIN labels here, deliberately. The series switch below hasn't run yet, so active_series
        # still names the OUTGOING folder — any JSON-status marker computed at this point would be
        # read from the wrong continuity file. The _relabel_pressure_cb() in the CALLER
        # (_load_into_state, after _load_busy clears) does the one and only decoration.
        # state['siblings'] stays keyed by these plain labels (see §_PLABEL_MARKS).
        _pcb_marks['v'] = None            # new value list → the next relabel must render
        pressure_cb['values'] = labels
        cur = _parse_pressure(path.name)
        _i = state['sibling_idx']
        pressure_var.set(labels[_i] if _i >= 0 else
                         (f'{cur:g} GPa' if cur is not None else path.stem))
        # Rollback target for a cancelled pressure switch. Set unconditionally, on every load path
        # (pressure step, series switch, file dialog, auto-load), so it always names the point we are
        # actually on. Holds the PLAIN label; every comparison against it normalises anyway.
        _pressure_last['v'] = pressure_var.get()
        # Pre-fill the P→n box from the filename pressure, and remember it so clearing the field
        # can restore it (_dp_blank_restore).
        state['file_pressure'] = cur
        diamond_p_var.set(f'{cur:g}' if cur is not None else '')
        # Build the per-channel pipeline state (Row-0 + notch list); a new file or
        # pressure point re-seeds the default notch centres and clears selections.
        try:
            state['chan'] = _load_channels(path)
        except Exception as e:
            state['chan'] = {}
            print(f'--FFT-GUI: channel load failed: {e}')
        # New spectrum: drop role assignments so auto-snap (in _update) re-seeds them.
        state['roles'] = {'sample': None, 'sampledia': None, 'mediumdia': None}
        state['gaussians'] = {'sample': None, 'sampledia': None, 'mediumdia': None,
                              '_sample_pair': None}
        # Continuity: make this file's folder the active series (offers to save the outgoing series
        # and to auto-load this folder's saved continuity), then seed/restore this dataset's inputs
        # from Record-committed memory — its own committed inputs if it was recorded, else the
        # preceding recorded dataset in the series (within-series only). Nothing is auto-persisted;
        # only "Record point" writes to series memory.
        _switch_active_series(path)
        dk = _dataset_key(path)
        _seed = active_series['inputs'].get(dk) or _seed_from_preceding(path)
        # Suppress material write-through for the whole restore below: the defaults/seed branches
        # write the name vars, and capturing those would clobber the series' remembered materials
        # with this point's stale values. Re-enabled before _apply_remembered_materials.
        # n (anvils) is a pure function of THIS point's pressure, so it is recomputed for every
        # load rather than inherited. Computed up-front (before any branch writes the field) so
        # both paths can set it exactly once — no flicker through a stale or constant value.
        _pr_now = _parse_pressure(path.name)
        _nd_eos = None
        if _pr_now is not None and _pr_now >= 0:
            try:
                _nd_eos = float(_n_diamond_oscillator(
                    0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM), _pr_now))
            except Exception as _e:
                print(f'--FFT-GUI: n_diamond EOS default failed: {_e}')
        _loading_busy['v'] = True
        try:
            if _seed is not None:
                # Skip the pressure-derived indices: the seed carries the PRECEDING point's
                # values, which belong to a different pressure. Both are recomputed below from
                # this point's own P, so restoring them first would only flicker.
                _skip = ((('n_diamond',) if _nd_eos is not None else ())
                         + (('n_layer2',) if layer2_model_var.get() in _MEDIUM_N_OF_P else ())
                         + (('n_medium',) if (layer2_present.get()
                                                  and medium_model_var.get() in _MEDIUM_N_OF_P)
                            else ()))
                _recall_snapshot(_seed, materials=False, skip_nums=_skip)
            else:
                # No committed inputs for this dataset and nothing to seed from → start clean: reset
                # every input to its default rather than carrying the previous spectrum's values over.
                # The default for n (anvils) is the pressure-dependent EOS value at this point's
                # pressure (falls back to the constant model when the pressure is unknown).
                # Skip n_diamond here and set it once below, so it isn't visibly set to the
                # constant default first and then replaced.
                # materials=False: the series' material identities are applied just below, so
                # resetting them here first would flicker the fields through their defaults.
                # ALSO skip t_um/n_sample/d2_um: the cold-start align (end of load) sets these from
                # the tallest-peak solve, so the sample thickness/index never passes through its
                # default (e.g. t=20). If alignment finds no peak, the align helper restores these
                # defaults as the fallback.
                _restore_input_defaults(
                    skip=((('n_diamond',) if _nd_eos is not None else ())
                          + (('n_layer2',) if layer2_model_var.get() in _MEDIUM_N_OF_P else ())
                          + (('n_medium',) if (layer2_present.get()
                                                   and medium_model_var.get() in _MEDIUM_N_OF_P)
                             else ())
                          + ('t_um', 'n_sample', 'd2_um')),
                    materials=False)
            # Single write of n (anvils), on BOTH paths: from this point's own pressure.
            if _nd_eos is not None:
                num_vars['n_diamond'].set(f'{_nd_eos:.4f}')
        finally:
            # Always release the guard: a wedged flag would silently stop recording materials.
            _loading_busy['v'] = False
        # Re-apply the series' material SEED (names, medium model, Layer 2 flag) to the live
        # fields — the restore above deliberately skipped them. This is the default carried into a
        # freshly-loaded pressure; the numeric fields keep their per-point values. If nothing is
        # remembered yet (first load), capture whatever the defaults branch produced so the series
        # has a definite seed from the start.
        if not _apply_remembered_materials():
            _remember_materials()
        # A RECORDED point → restore its OWN stored medium/layer2 (models + Layer 2 present
        # flag), so navigating to (e.g.) an air-recorded point shows 'air' and re-recording keeps
        # its medium. This overrides the series seed applied just above. A FRESH (unrecorded)
        # pressure gets NO special handling: it simply keeps the current dropdown — i.e. the medium
        # of the LAST point examined (the series seed tracks that) — the suggestion is deliberately
        # independent of pressure. Guarded so the var writes don't clobber the seed via the
        # _remember_materials write-through; layer2_present's set is inside the guard for the same
        # reason, but its _sync_layer2 trace still runs to show/hide the n_medium field.
        _rec_row = active_series['points'].get(dk)
        if _rec_row:
            _rmm, _rbm, _rbg = (_rec_row.get('layer2_model'), _rec_row.get('medium_model'),
                                _rec_row.get('layer2'))
            _loading_busy['v'] = True
            try:
                if _rmm:
                    layer2_model_var.set(_rmm)
                    if _rmm in _MEDIUM_N_OF_P:
                        name_vars['layer2_name'].set(_rmm)   # dropdown names the material too
                if _rbg is not None:                         # older rows lack 'layer2' → leave seed
                    layer2_present.set(bool(_rbg))
                if _rbm:
                    medium_model_var.set(_rbm)
            finally:
                _loading_busy['v'] = False
        # Medium model: recompute n medium from THIS point's pressure. Runs last so it overrides a
        # recalled/seeded n_layer2 from a different pressure — while a medium is selected the model
        # is the source of truth. Quiet so it doesn't clobber the "Loaded …" status below;
        # redraw=False since _update() follows from the caller.
        _sync_layer2_lock()
        _apply_layer2_auto(redraw=False, quiet=True)
        # Same for a present, modelled Layer 2 material. The row's show/hide + field locking
        # is already handled: _apply_remembered_materials writes layer2_present, whose trace runs
        # _sync_layer2. Only the pressure-derived index is left to refresh here.
        _apply_medium_auto(redraw=False, quiet=True)
        status.config(text=f'Loaded {path.name}', foreground='navy')
        # Keep the ◀ ▶ series browser pointed at this spectrum's neighbourhood. Skip when this load
        # came FROM the browser (_go_to_series already set the matching folder + index) so we don't
        # rescan/relabel mid-arrow; sync on every other path (auto-load, single-file, dropdown).
        _cur = series_nav['folders'][series_nav['idx']] if 0 <= series_nav['idx'] < len(
            series_nav['folders']) else None
        if _cur != Path(path).parent:
            _sync_series_nav_from(path)
        _update_pressure_nav_ui()      # values were just repopulated; refresh the ◀ ▶ ends
        # Cold start (nothing to carry forward): seed the glyphs on the tallest peak per panel and
        # write the solved geometry to the inputs — WITHOUT its own redraw (guarded) — so the single
        # _redraw_all below draws the peak-aligned stems on the FIRST frame (no flash of the default
        # t=20) and draws BOTH the left forward-model panels and the right Row-0 panels. Carry-
        # forward loads keep the existing stem-anchored seed.
        if _seed is None:
            _align_glyphs_to_tallest_and_lock()
        _redraw_all()
        _refresh_results_plot()
        _refresh_neighbor_hints()
        # NOTE: the dropdown's marker decoration is deliberately NOT done here. It runs in
        # _load_into_state (this function's caller) once _load_busy has been cleared, so the markers
        # are rendered exactly once from fully-settled state instead of flashing '•' then '✓'.

    def _load():
        fp = filedialog.askopenfilename(
            title='Select a *_absorbance.csv',
            initialdir=str(dataset_dir or getattr(args, 'base', '') or Path.cwd()),
            filetypes=[('Absorbance CSV', '*_absorbance.csv'),
                       ('CSV', '*.csv'), ('All files', '*.*')])
        if not fp:
            return
        # ONE guard, chosen by what the pick actually changes. A different FOLDER is a series switch:
        # it discards the in-memory series wholesale, so only the JSON question matters and asking to
        # plot-to-memory first would offer a save the switch immediately throws away. Same folder =
        # just a pressure step, where the plot-to-memory question is the right one.
        if active_series['id'] is not None and _series_id_for(fp) != active_series['id']:
            if not _confirm_leave_series(fp):
                return
        elif not _confirm_leave_point():
            return
        _nav_busy['v'] = True
        try:
            _load_into_state(fp)
        finally:
            _nav_busy['v'] = False

    def _on_pressure(_e=None):
        # The combobox has ALREADY moved its selection by the time this fires, so a Cancel must put
        # the displayed text back to the point we are in fact still on (_pressure_last). Note that
        # pressure_var.set() does NOT re-raise <<ComboboxSelected>> — Tk raises that only on a user
        # pick — so the restore cannot recurse back into here.
        #
        # Route by INDEX, like _on_series_cb. current() is trustworthy here specifically because
        # this fires straight off a user pick, before anything reassigns pressure_cb['values']
        # (elsewhere use _pressure_index, which reads state — see its docstring). The old code
        # compared LABEL TEXT against _pressure_last and returned early when they matched, so
        # picking the 2nd or 3rd row of a duplicate-label group did nothing at all.
        _i = pressure_cb.current()
        paths = state.get('sibling_paths') or []
        if _i < 0 or _i >= len(paths):
            return
        if _i == state.get('sibling_idx', -1):
            return                   # re-picked the point we're already on: no load, no prompt
        if not _nav_busy['v'] and not _confirm_leave_point():
            pressure_var.set(_pressure_last['v'])       # Cancel → put the dropdown back
            return
        _nav_busy['v'] = True
        try:
            _load_into_state(paths[_i])
        finally:
            _nav_busy['v'] = False
        _update_pressure_nav_ui()

    # ----- Pressure-point ◀ ▶: step through the current series' spectra ---------------
    # The arrows are created later (next to the combobox); stash them so the UI updater can
    # enable/disable them at the ends of the pressure list.
    _pressure_nav_btns = {'prev': None, 'next': None}

    # Re-entrancy guard for the navigation leave-prompts, plus the Cancel rollback target.
    # _go_to_pressure writes pressure_var to move the dropdown and _on_pressure fires from
    # <<ComboboxSelected>>; a Cancel restores the previous text. Restoring does not re-fire that
    # virtual event, so no recursion is possible through it — but _pressure_prev/_pressure_next reach
    # _go_to_pressure, and _go_to_series reaches _load_into_state, on paths that have ALREADY
    # prompted. _nav_busy makes the inner guard a no-op there.
    # Deliberately SEPARATE from _loading_busy: that flag only suppresses the _remember_materials
    # write-through traces and is set/cleared several times WITHIN one _load_into_state call, so
    # reusing it would leave windows in which a prompt could fire mid-load.
    _nav_busy = {'v': False}
    # Last SUCCESSFULLY navigated pressure label (plain). Written once, unconditionally, inside
    # _load_into_state — so it tracks series switches and the command-line auto-load too, and the
    # first Cancel after a series switch can't restore a label from the previous folder.
    _pressure_last = {'v': ''}
    # Set for the whole body of _load_into_state. Suppresses the dropdown's marker refresh while a
    # load is in flight: _load_into_state calls _redraw_all() → _update(), whose tail refreshes the
    # markers, but at that moment the load has not settled (the model-owned indices are recomputed a
    # few lines later, and the solve/notch state is still mid-restore), so points transiently read
    # 'differs' and render '•'. The single _relabel_pressure_cb() at the tail of the load then
    # corrects them to '✓' — two renders, i.e. a visible dot-then-tick FLASH on every load. Gating
    # the intermediate refresh leaves exactly one render, at the end, with settled state.
    # Only the MARKERS are gated: the button styles are cheap, idempotent and don't flicker.
    _load_busy = {'v': False}

    def _pressure_index():
        """Index of the loaded spectrum within state['sibling_paths'] (== pressure_cb['values']),
        or -1.

        Read from state, deliberately NOT from the widget:
          - a TEXT lookup (the old `values.index(pressure_var.get())`) returns the FIRST label
            match, which breaks the moment two spectra share a label. Three '0 GPa' rows made this
            always answer 0, so ◀ was permanently disabled and ▶ always targeted index 1;
          - pressure_cb.current() is reset by every assignment to pressure_cb['values'], which
            _relabel_pressure_cb does whenever a status marker changes (see its docstring). It is
            only trustworthy inside the <<ComboboxSelected>> handler, straight off a user pick."""
        i = state.get('sibling_idx', -1)
        n = len(state.get('sibling_paths') or [])
        return i if 0 <= i < n else -1

    def _update_pressure_nav_ui():
        """Enable/disable the pressure ◀ ▶ arrows at the ends of the current series' value list."""
        if pressure_cb is None:      # not laid out yet (defensive; layout precedes any load)
            return
        n = len(state.get('sibling_paths') or [])   # same source as _pressure_index
        i = _pressure_index()
        _bp, _bn = _pressure_nav_btns['prev'], _pressure_nav_btns['next']
        if _bp is not None:
            _bp.state(['disabled'] if i <= 0 else ['!disabled'])
        if _bn is not None:
            _bn.state(['disabled'] if i < 0 or i >= n - 1 else ['!disabled'])

    # Marker tuple last rendered into the dropdown; None = never rendered / force a rewrite.
    _pcb_marks = {'v': None}

    def _relabel_pressure_cb():
        """Re-decorate the pressure dropdown's entries with their JSON-status markers and re-assert
        the current selection's decorated text.

        Called from _update (live edits move a point between 'saved' and 'differs'),
        _refresh_results_plot (plot/drop) and the save paths. To avoid touching the widget on every
        one of those, the computed marker set is compared against the last rendered one and the
        values list is only rewritten when a marker ACTUALLY changed: assigning
        pressure_cb['values'] resets the widget's internal current() index and repaints the entry,
        which flickers while typing and can drop the highlighted row if the list is posted.

        Suppressed entirely while a load is in flight (_load_busy): mid-load the state is not settled
        and points read 'differs', which would render a '•' that the tail relabel immediately
        replaces with '✓' — a visible flash on every load."""
        if pressure_cb is None:            # a bound name holding None until layout — not a NameError
            return
        if _load_busy['v']:
            return
        _sibs = state.get('siblings') or {}
        _plain = [_plain_pressure_label(v) for v in pressure_cb['values']]
        _marks = tuple(_json_point_status(_dataset_key(_sibs[p])) for p in _plain if p in _sibs)
        if len(_marks) != len(_plain):
            _marks = None                  # values/siblings out of step → force a rewrite
        if _marks is not None and _marks == _pcb_marks['v']:
            return
        _pcb_marks['v'] = _marks
        _i = _pressure_index()
        pressure_cb['values'] = [_decorated_pressure_label(p) for p in _plain]
        # Re-assert the selection text: the rewrite above leaves the textvariable holding the OLD
        # decoration, which no longer matches any entry, and the dropdown would show no highlighted
        # row. Writing pressure_var does not raise <<ComboboxSelected>>, so this cannot re-enter
        # _on_pressure.
        # Taken from the INDEX, not from the current text: re-deriving the selection by label would
        # reintroduce the first-match ambiguity this routing exists to avoid, on a path that runs on
        # every keystroke. Fall back to the text only when the index is unknown (nothing loaded).
        if 0 <= _i < len(_plain):
            pressure_var.set(_decorated_pressure_label(_plain[_i]))
        else:
            pressure_var.set(_decorated_pressure_label(_plain_pressure_label(pressure_var.get())))

    def _go_to_pressure(i):
        """Load the i-th pressure point of the current series (see _pressure_key for the order)."""
        vals = list(pressure_cb['values'])
        paths = state.get('sibling_paths') or []
        if not paths or i < 0 or i >= len(paths):
            return
        # Take the path BY INDEX. The old code looked the label back up in state['siblings'], which
        # threw the index away and resolved every row of a duplicate-label group to the same file.
        s = paths[i]
        if s:
            # Prompt BEFORE pressure_var moves, so a Cancel leaves the displayed value untouched.
            # (_on_pressure has the opposite problem: its combobox has already moved.)
            if not _nav_busy['v'] and not _confirm_leave_point():
                return
            _nav_busy['v'] = True
            try:
                pressure_var.set(vals[i])
                _load_into_state(s)  # rebuilds the siblings/values; keeps the same series
            finally:
                _nav_busy['v'] = False
        _update_pressure_nav_ui()

    def _pressure_prev():
        _i = _pressure_index()
        if _i >= 0:
            _go_to_pressure(_i - 1)

    def _pressure_next():
        _i = _pressure_index()
        if _i >= 0:
            _go_to_pressure(_i + 1)

    # ----- Parent-directory browsing: ◀ ▶ across sibling series folders -------------
    # The arrow buttons are created later (in the Session group); stash them here so
    # _update_series_nav_ui can enable/disable them once they exist.
    _series_nav_btns = {'prev': None, 'next': None}

    def _series_cb_labels():
        """The dropdown entries for the loaded series folders: 'i/N: fullname' (index prefix keeps
        them unique + ordered, so the selected index maps back cleanly even if two folders share a
        name)."""
        folders = series_nav['folders']
        n = len(folders)
        return [f'{k + 1}/{n}: {folders[k].name}' for k in range(n)]

    def _update_series_nav_ui():
        """Refresh the parent-browse dropdown (values + current selection) and enable/disable the
        ◀ ▶ arrows at the ends of the folder list."""
        folders = series_nav['folders']
        i = series_nav['idx']
        if series_cb is not None:
            if series_nav['parent'] is None or not folders:
                series_cb['values'] = []
                _series_nav_var.set('— (no parent loaded)')
            else:
                series_cb['values'] = _series_cb_labels()
                _series_nav_var.set(f'{i + 1}/{len(folders)}: {folders[i].name}'
                                    if 0 <= i < len(folders) else '')
        _bp, _bn = _series_nav_btns['prev'], _series_nav_btns['next']
        if _bp is not None:
            _bp.state(['disabled'] if i <= 0 else ['!disabled'])
        if _bn is not None:
            _bn.state(['disabled'] if i < 0 or i >= len(folders) - 1 else ['!disabled'])

    def _on_series_cb(_e=None):
        """Dropdown pick → jump to that series folder. The selection index IS the folder index
        (values are built in folder order by _series_cb_labels)."""
        if series_cb is None:
            return
        try:
            i = series_cb.current()          # index of the chosen entry, or -1 if none
        except Exception:
            i = -1
        if i is not None and i >= 0 and i != series_nav['idx']:
            _go_to_series(i)
        else:
            _update_series_nav_ui()          # re-assert the shown value if it was a no-op reselect

    def _scan_series_folders(parent):
        """Ordered list of immediate subfolders of `parent` that hold ≥1 *_absorbance.csv."""
        return sorted((p for p in Path(parent).iterdir()
                       if p.is_dir() and any(p.glob('*_absorbance.csv'))),
                      key=lambda p: p.name.lower())

    def _go_to_series(i):
        """Load the i-th sibling series folder (its lowest-pressure spectrum). Shared by the
        arrows and _load_parent. Out-of-range indices are ignored."""
        folders = series_nav['folders']
        if not folders or i < 0 or i >= len(folders):
            return
        folder = folders[i]
        spectra = sorted(folder.glob('*_absorbance.csv'), key=_pressure_key)
        if not spectra:      # folder emptied out since it was scanned
            messagebox.showinfo('No spectra',
                                f'No *_absorbance.csv files remain in "{folder.name}".')
            return
        # ONLY the series guard here — deliberately NOT _confirm_leave_point as well. A series switch
        # discards the whole in-memory series anyway, so asking "plot this point first?" would offer
        # a level-1 (memory) save that the switch is about to throw away moments later: two dialogs
        # for one decision, and the first one's "Yes" is nearly pointless. The series prompt's own
        # "Yes" (write the continuity JSON) is the answer that actually preserves the work, and
        # _series_differs_from_json already folds in the current point's un-plotted edits, so the
        # prompt still fires when only those are outstanding.
        # It runs BEFORE series_nav['idx'] moves: a Cancel that had already written the index would
        # leave the browser pointing at a folder that was never loaded, and _update_series_nav_ui
        # would then display the wrong series.
        if not _confirm_leave_series(spectra[0]):
            # We may have arrived from the dropdown's <<ComboboxSelected>>, in which case its shown
            # value has already moved — re-assert it from the (unchanged) index.
            _update_series_nav_ui()
            return
        series_nav['idx'] = i
        _nav_busy['v'] = True
        try:
            _load_into_state(spectra[0])   # handles siblings dropdown, series switch, redraw
        finally:
            _nav_busy['v'] = False
        _update_series_nav_ui()

    def _sync_series_nav_from(path):
        """Default the ◀ ▶ browser to the loaded spectrum's neighbourhood: scan the loaded
        folder's PARENT for sibling series folders and point the index at the current one. Lets
        the arrows work immediately after a command-line auto-load or a single-file load, without
        the user having to click 'Load parent folder…' first. If the loaded folder has no sibling
        series (parent holds only it), fall back to just that one folder so the label still shows."""
        folder = Path(path).parent
        parent = folder.parent
        try:
            folders = _scan_series_folders(parent)
        except Exception:
            folders = []
        if folder not in folders:            # parent unreadable, or folder not a direct child
            folders = [folder]
            parent = folder
        try:
            idx = folders.index(folder)
        except ValueError:
            idx = 0
        series_nav.update({'parent': parent, 'folders': folders, 'idx': idx})
        _update_series_nav_ui()

    def _load_parent():
        d = filedialog.askdirectory(
            title='Select the parent folder of the data series',
            initialdir=str(dataset_dir or getattr(args, 'base', '') or Path.cwd()))
        if not d:
            return
        folders = _scan_series_folders(d)
        if not folders:
            messagebox.showinfo(
                'No data series found',
                f'No immediate subfolder of "{Path(d).name}" contains any *_absorbance.csv files.')
            return
        series_nav.update({'parent': Path(d), 'folders': folders, 'idx': -1})
        _go_to_series(0)

    def _series_prev():
        _go_to_series(series_nav['idx'] - 1)

    def _series_next():
        _go_to_series(series_nav['idx'] + 1)

    # ----- Row-0 (right column) + interactive notch list ----------------------
    _CLICK_TOL_UM = 0.8       # snap radius (µm) for click-to-toggle on the FFT panel
    _STAR_GRAB_UM = 2.0       # x radius (µm) to grab a role marker for dragging
    _LP_GRAB_PX   = 6         # pixel radius to grab the low-pass cutoff line for dragging
    _notch_vars = []          # keep the member-checkbutton BooleanVars alive
    # Drag-to-move state for the role markers. `_drag`: role being dragged + live cursor x;
    # `moved` guards the trailing button_release click so it doesn't also toggle a notch.
    _drag = {'role': None, 'x': None, 'ax': None, 'label': None, 'moved': False}
    _star_artists = {}        # role -> {'ax','stars','vlines'} of the drawn marker (for live drag)
    _role_y = {}              # role -> its drawn axes-frac y (staggered when the Sample pair overlaps)
    _role_legend = {}         # role -> {'ax','handle','label'} proxy legend entry (see _mark_assigned)
    # Drag-to-move state for the teal low-pass cutoff line (one per panel). `label` is the panel
    # being dragged; `moved` guards the trailing click so it doesn't also toggle a notch; `after`
    # holds a pending root.after id that debounces the (expensive) right-column FFT recompute so
    # rapid motion events coalesce into one deferred redraw instead of queueing dozens.
    _lp_drag  = {'label': None, 'moved': False, 'after': None}
    _LP_LIVE_MS = 110         # debounce for the live right-column recompute during a cutoff drag
    _lp_lines = {}            # label -> teal cutoff Line2D          (live-dragged dashed line)
    _lp_shades = {}           # label -> teal axvspan Polygon        (removed-region shade; live)
    _lp_curves = {}           # label -> removed-fraction twin Line2D (live y-update during drag)
    # These three are re-set every _mark_fft_peaks redraw; None when the piece isn't drawn.

    def _ckey(c):
        return round(float(c) / 1000.0, 2)   # notch-centre identity key (µm, 0.01)

    def _fund_key(ch):
        """The active fundamental key (µm) for a channel. Three override states in user_fundamental:
        None → auto (the brightest peak, default_centers[0]); the sentinel 'none' → explicitly cleared
        (no fundamental); a float → pinned to that peak. Returns None when no fringe / explicitly none."""
        if not ch or not ch.get('default_centers'):
            return None
        uf = ch.get('user_fundamental')
        if uf == 'none':          # user explicitly cleared the fundamental
            return None
        if uf is not None:        # pinned to a specific peak (µm key)
            return uf
        return _ckey(ch['default_centers'][0])   # auto = brightest

    def _active_centers(ch):
        seen = {}
        for c in list(ch.get('default_centers', [])) + list(ch.get('user_centers', [])):
            seen[_ckey(c)] = float(c)
        _drop = ch.get('deselected', set()) | ch.get('removed', set())
        return [v for k, v in seen.items() if k not in _drop]

    def _active_centers_widths(ch):
        """Active notch centres (nm) and their per-centre half-widths (±n·t µm), in parallel."""
        seen = {}
        for c in list(ch.get('default_centers', [])) + list(ch.get('user_centers', [])):
            seen[_ckey(c)] = float(c)
        widths = ch.get('widths', {})
        _drop = ch.get('deselected', set()) | ch.get('removed', set())
        cents, hw = [], []
        for k, v in seen.items():
            if k not in _drop:
                cents.append(v)
                hw.append(widths.get(k, NOTCH_HALFWIDTH_UM))
        return cents, hw

    def _removed_fraction(ch, x_um, lp_cut_override=None):
        """The combined REMOVED fraction of the defringe filter over an n·t µm grid `x_um`,
        i.e. 1 − (∏ notch_keep) · lowpass_keep — exactly the mask applied to the spectrum in
        defringe_fft_notch, expressed in the same µm units the panel plots. 0 = kept, 1 = fully
        removed. Because the x-axis is freq/2000 and each notch's σ_f = 2000·hw, the µm-space σ
        of a notch is exactly its ±reach `hw`; likewise the low-pass roll-off r is in µm here.
        `lp_cut_override` (µm) evaluates the low-pass at a cutoff other than the stored GUI var —
        used during a live cutoff drag so the curve tracks the cursor before the var is written."""
        x = np.asarray(x_um, dtype=float)
        keep = np.ones_like(x)
        for _c, _hw in zip(*_active_centers_widths(ch)):
            _cu = _c / 1000.0
            _sig = max(float(_hw), 1e-6)
            keep = keep * (1.0 - np.exp(-0.5 * ((x - _cu) / _sig) ** 2))
        # This channel's low-pass (find its label by identity so we read the right per-channel var).
        _lbl = next((k for k, v in (state.get('chan') or {}).items() if v is ch), None)
        try:
            if _lbl is not None and lowpass_var[_lbl].get():
                _cut = (float(lp_cut_override) if lp_cut_override is not None
                        else float(lp_cutoff_var[_lbl].get()))
                _roll = max(LP_ROLLOFF_UM, 1e-6)
                keep = keep * 0.5 * (1.0 - np.tanh((x - _cut) / _roll))
        except (ValueError, tk.TclError):
            pass
        return 1.0 - keep

    def _load_channels(path):
        df = pd.read_csv(path)
        wl = df[_find_col(df, 'Wavelength')].values.astype(float)
        try:
            dark = df[_find_col(df, 'Dark')].values.astype(float)
        except Exception:
            dark = None
        chan = {}
        for label, col in (('Background', 'BG'), ('Sample', 'Sample')):
            try:
                raw = df[_find_col(df, label)].values.astype(float)
            except Exception:
                continue
            rmd = (raw - dark) if dark is not None else None
            fit, _nc, nt, defaults = compute_channel_fit(
                wl, raw, label, col, year_month=None, run_fits=False, raw_minus_dark=rmd)
            if dark is not None:
                fit['dark'] = dark
                fit['noise_floor'] = local_noise_floor(dark)
            chan[label] = dict(wl=wl, raw=raw, dark=dark, fit=fit,
                               fft_info=fit.get('fft_info'), nt=nt,
                               default_centers=list(defaults), user_centers=[],
                               deselected=set(), widths={}, removed=set(),
                               # _ckey of the peak the user pinned as the fundamental via right-click
                               # / notch-list radio; None → auto (the brightest peak, default_centers[0]).
                               user_fundamental=None,
                               # This fit was just computed with the default (fundamental-only)
                               # notch and no low-pass — identical to what the FIRST _redraw_row0
                               # would recompute. Flag it so that draw reuses it instead of
                               # recomputing (any later edit goes through _redraw_row0, which
                               # recomputes and does not re-set this flag).
                               fit_fresh=True)
        return chan

    def _redraw_row0(label, run_fits=False, reuse_fit=False):
        ax = ax_r0b if label == 'Background' else ax_r0s
        ax.clear()
        ch = (state.get('chan') or {}).get(label)
        if not ch:
            ax.text(0.5, 0.5, 'no measured data', transform=ax.transAxes,
                    ha='center', va='center', color='gray')
            ax.set_title(label, fontsize=9)
            ax.tick_params(axis='y', labelleft=False)
            return
        centers, hws = _active_centers_widths(ch)
        rmd = ch['fit'].get('raw_minus_dark') if ch.get('fit') else None
        # Low-pass (augments the notches): read this CHANNEL's GUI vars, tolerate a partial spinbox.
        _lp_on = bool(lowpass_var[label].get())
        try:
            _lp_cut = float(lp_cutoff_var[label].get())
        except (ValueError, tk.TclError):
            _lp_cut = None
        # Reuse the fit _load_channels just computed instead of recomputing an IDENTICAL one on
        # the first draw after load: valid only while nothing has diverged from that default
        # state — no fits requested, low-pass off, and no manual notch edits (default centres
        # only, nothing deselected/removed, no custom widths). Any edit clears fit_fresh below.
        _pristine = (ch.pop('fit_fresh', False) and not run_fits and not _lp_on
                     and not ch['user_centers'] and not ch['deselected']
                     and not ch['removed'] and not ch['widths'])
        # A pure VIEW toggle (flat↔tiered) changes no inputs, so keep the cached fit as-is — this
        # preserves any dispersion-model tiers from a prior 'Compute fits' (recomputing with
        # run_fits=False would strip them, so tiered wouldn't show the fit info after a toggle).
        if reuse_fit and ch.get('fit'):
            fit = ch['fit']
        elif _pristine and ch.get('fit'):
            fit = ch['fit']
        else:
            fit, _nc, _nt, _def = compute_channel_fit(
                ch['wl'], ch['raw'], label, ('BG' if label == 'Background' else 'Sample'),
                year_month=None, run_fits=run_fits, notch_centers_nm=centers,
                notch_halfwidths_um=hws, raw_minus_dark=rmd,
                lowpass=_lp_on, lp_cutoff_um=_lp_cut)
            if ch.get('dark') is not None:
                fit['dark'] = ch['dark']
                fit['noise_floor'] = local_noise_floor(ch['dark'])
        ch['fit'] = fit
        ch['fft_info'] = fit.get('fft_info')
        try:
            st = _build_channel_state(ch['wl'], {label: fit}, label)
            # The FFT-filtered curve is only meaningful when SOMETHING is filtered — at least one
            # active notch (centers is the active set) or the low-pass on. With neither it equals
            # raw, so don't draw it (also honours the user's Hide-clean toggle).
            _show_clean = (not hide_clean_var.get()) and (bool(centers) or _lp_on)
            _draw_row0(ax, st, method_tag='lsq', legend=True, show_sweep=False,
                       tiers=show_tiers_var.get(), show_clean=_show_clean)
        except Exception as e:
            ax.text(0.5, 0.5, f'row-0 draw failed:\n{e}', transform=ax.transAxes,
                    ha='center', va='center', color='red', fontsize=8)
        # (The chosen notch result is the cascade's 1× curve in Row-0, recomputed live.)
        # Right column: the Row-0 y-axis is an offset stack, but SHOW the intensity tick numbers so
        # Background and Sample can be compared numerically (same unit). We roll our OWN ×10ⁿ header
        # instead of matplotlib's ScalarFormatter offset: that offset text is re-pinned above the
        # frame every draw (set_position ignored — verified), so it straddles the secondary
        # wavelength axis and can't be moved. Here: pick a fixed exponent from the data range, label
        # ticks as mantissas (value/10ⁿ), and draw '×10ⁿ' as a normal Text we place freely — just
        # inside the top-left, above the y-tick labels, clear of the wavelength axis.
        ax.tick_params(axis='y', labelsize=7)   # match the lower x-axis tick label size
        _ylo, _yhi = ax.get_ylim()
        _ymax = max(abs(_ylo), abs(_yhi))
        _exp = int(np.floor(np.log10(_ymax))) if _ymax > 0 else 0
        _sc = 10.0 ** _exp
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p, _s=_sc: f'{v / _s:g}'))
        if _exp:
            ax.text(0.005, 0.97, rf'$\times 10^{{{_exp}}}$', transform=ax.transAxes,
                    ha='left', va='top', fontsize=7, color='black', clip_on=False)
        # Both right panels keep their own bottom-x ('Wavenumber') and top-x ('Wavelength') titles
        # in every view.
        # y-view: force a re-fit to the CURRENT data. ax.clear()+plot leaves autoscale on but does
        # NOT shrink stale limits (only expands), so toggling tiered→flat (tall stack → small
        # true-intensity) kept the big limits. relim+autoscale_view rebuilds dataLim and re-fits.
        # On a preserve_view redraw _redraw_plots restores the user's saved limits AFTER this, so
        # manual zoom still wins; only non-preserve redraws (load, view toggles, Compute fits) re-fit.
        ax.relim()
        ax.autoscale_view(scalex=False, scaley=True)

    def _draw_mask_profile(ax, ch):
        """Draw the combined removed-fraction curve on ax's right-side 0→1 twin axis (the native
        way to add a second y-scale). Reuses a stashed twin (a fresh twinx per redraw would leak
        axes). ch=None just clears it. The 'removed fraction' title is placed by hand just
        outside the right spine (fixed axes-fraction x, font-metric independent) rather than via
        set_ylabel+labelpad, which drifted with the tick-label width toward the Row-0 panel."""
        _twin = getattr(ax, '_mask_twin', None)
        if _twin is None:
            _twin = ax.twinx()
            ax._mask_twin = _twin
        _twin.clear()
        if ch is None:
            _twin.set_yticks([]); return
        _xlo, _xhi = ax.get_xlim()
        _twin.set_ylim(0.0, 1.0)
        _twin.set_xlim(_xlo, _xhi)
        xg = np.linspace(_xlo, _xhi, 800)
        (_curve,) = _twin.plot(xg, _removed_fraction(ch, xg), color='0.35', lw=1.1, ls=':',
                               alpha=0.9, zorder=6)
        # Cache this curve (with its x-grid) under the panel label so a cutoff drag can recompute
        # its y-values live via _removed_fraction without a full redraw.
        _lbl = _panel_label(ax)
        if _lbl is not None:
            _curve._lp_xgrid = xg          # stash the grid the y-update will re-evaluate on
            _lp_curves[_lbl] = _curve
        # .clear() resets the y-axis to the left; force the 0/1 ticks back to the RIGHT.
        _twin.yaxis.set_ticks_position('right')
        _twin.set_yticks([0.0, 1.0])          # drop the 0.5 tick to declutter
        _twin.tick_params(axis='y', labelsize=7, colors='0.35')
        # Title placed by hand at a fixed axes-fraction x just OUTSIDE the right spine (x>1),
        # rotated. Axes-fraction is layout/font-metric independent, so it lands in the gutter
        # next to the 0/1 ticks on any display — unlike set_ylabel+labelpad, which shifts with
        # the tick-label width and drifts into the neighbouring panel.
        _twin.text(1.02, 0.5, 'removed fraction', transform=_twin.transAxes, rotation=90,
                   ha='left', va='center', fontsize=8, color='0.35', clip_on=False)
        # The twin paints its own (minor-less) x-ticks over the primary's, hiding the primary's
        # minor ticks. Mirror the primary's dynamic major/minor locators + formatter + sizing so
        # they show and the labels stay compact (matches _draw_forward_row exactly).
        _twin.xaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
        _twin.xaxis.set_minor_locator(AutoMinorLocator(4))
        _twin.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f'{v:g}'))
        _twin.tick_params(axis='x', which='major', length=6, color='black')
        _twin.tick_params(axis='x', which='minor', length=3, color='black')

    def _mark_fft_peaks(ax, label):
        # Drop any stale low-pass artist handles first; each is re-set below only if that piece is
        # drawn this redraw, so a drag can never grab/move an artist that isn't on screen (no-peaks
        # path, LP off, or cutoff out of range all leave them None). Line + shade live on THIS ax;
        # the removed-fraction curve lives on the twin and is cached by _draw_mask_profile.
        _lp_lines[label] = None
        _lp_shades[label] = None
        _lp_curves[label] = None
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            _draw_mask_profile(ax, None); return
        fi = ch['fft_info']
        ps = fi.get('peaks_sorted')
        if ps is None or len(ps) == 0:
            # No detected peaks, but the low-pass (if on) still shapes the spectrum — show it.
            _draw_mask_profile(ax, ch); return
        xtr = ax.get_xaxis_transform()
        _xlo, _xhi = ax.get_xlim()
        # Shaded vertical bands marking each active notch: centre ± half-width in n·t. The
        # half-width is an ABSOLUTE µm ±reach, so every band is exactly the notch it draws.
        for _c, _hw in zip(*_active_centers_widths(ch)):
            _cu = _c / 1000.0
            _half = max(_hw, 0.05)              # ±hw µm
            ax.axvspan(_cu - _half, _cu + _half, color='0.55', alpha=0.16, zorder=0)
        # Low-pass visual: teal cutoff line + light shade of the removed (high-n·t) region.
        # Both artists are cached (line + shade Polygon) so a cutoff drag can move them live.
        try:
            if lowpass_var[label].get():
                _cut = float(lp_cutoff_var[label].get())
                if _xlo <= _cut <= _xhi:
                    _lp_lines[label] = ax.axvline(_cut, ls='--', color='teal', lw=1.0,
                                                  alpha=0.8, zorder=1)   # cached for live drag
                if _cut < _xhi:
                    _lp_shades[label] = ax.axvspan(max(_cut, _xlo), _xhi, color='teal',
                                                   alpha=0.06, zorder=0)   # cached for live drag
        except (ValueError, tk.TclError):
            pass
        active_keys  = set(_ckey(c) for c in _active_centers(ch))
        default_keys = set(_ckey(c) for c in ch['default_centers'])
        fund_key = _fund_key(ch)
        # A peak that is in the list but UNTICKED (deselected, not removed) gets a GREYED
        # marker — visible-but-inactive. Active peaks get their coloured role marker. Removed
        # peaks (dropped via ✕ or a plot click) get no marker at all. Gate on the visible
        # x-range so a peak just past the edge never draws outside the axes.
        _desel_keys = ch.get('deselected', set()) - ch.get('removed', set())
        for pidx in ps:
            x = float(fi['freqs'][pidx]) / 2000.0
            if not (_xlo <= x <= _xhi):
                continue
            k = round(x, 2)
            is_active = k in active_keys
            is_desel  = (not is_active) and (k in _desel_keys)
            if not (is_active or is_desel):
                continue
            if fund_key is not None and k == fund_key:
                mk, mc = '^', 'green'
            elif k in default_keys:
                mk, mc = 'o', 'royalblue'
            else:
                mk, mc = 'D', 'magenta'
            if is_active:
                ax.plot([x], [0.97], marker=mk, transform=xtr, color=mc,
                        ms=8, mfc=mc, mec=mc, clip_on=True, zorder=11)
            else:                               # deselected → grey, hollow face
                ax.plot([x], [0.97], marker=mk, transform=xtr, color='0.55',
                        ms=8, mfc='none', mec='0.55', clip_on=True, zorder=10)

        # Combined filter profile (removed fraction, 0→1) on the right-side twin — shows the
        # actual softness/reach the flat shaded bands can't (bands = ±1σ core only).
        _draw_mask_profile(ax, ch)

    def _panel_label(ax):
        # A click may land on the 'removed fraction' twin (stacked on top of the primary panel)
        # rather than the primary itself — matplotlib reports the TOPMOST axes as event.inaxes.
        # Map a known twin back to its owning primary so click-to-notch still works.
        if ax is getattr(ax_bg, '_mask_twin', None):
            ax = ax_bg
        elif ax is getattr(ax_s, '_mask_twin', None):
            ax = ax_s
        return ('Background' if ax is ax_bg else 'Sample' if ax is ax_s else None)

    def _role_at_event(event):
        """If the press is on (near) a role marker, return (role, label); else (None, None).
        Roles live on fixed panels (A/C on Sample, iii on Background) drawn near the top of the
        axes, so require the press in the upper band and within _STAR_GRAB_UM in x. When the two
        Sample markers overlap they are staggered in y (see _mark_assigned), so among the in-x
        candidates the one whose drawn row is nearest the press y wins — clicking the upper row
        grabs the sample-diamond, the lower row grabs the rectangle."""
        label = _panel_label(event.inaxes)
        if label is None or event.xdata is None or event.ydata is None:
            return None, None
        try:                                 # y is a data-coord; markers sit at axes-frac ~0.42–0.90
            ylo, ytop = event.inaxes.get_ylim()
            if event.ydata < 0.38 * ytop:    # ignore presses low in the panel
                return None, None
            # Press y as an axes fraction, to compare against each role's drawn _role_y.
            y_frac = (float(event.ydata) - ylo) / (ytop - ylo) if ytop != ylo else 1.0
        except Exception:
            y_frac = None
        roles = ['sample', 'sampledia'] if label == 'Sample' else ['mediumdia']
        # Candidates within the x grab radius, then break ties by nearest drawn row (y), falling
        # back to nearest x when the y of a row is unknown. Sorting is stable, so with no stagger
        # (equal y) the nearest-x candidate still wins.
        cands = []
        for role in roles:
            rv = state['roles'].get(role)
            if not rv:
                continue
            dx = abs(float(rv['nt_um']) - float(event.xdata))
            if dx <= _STAR_GRAB_UM:
                dy = (abs(_role_y.get(role, 0.90) - y_frac)
                      if y_frac is not None else 0.0)
                cands.append((dy, dx, role))
        if not cands:
            return None, None
        cands.sort(key=lambda c: (round(c[0], 3), c[1]))   # nearest row first, then nearest x
        return cands[0][2], label

    def _toggle_notch_at(label, xdata):
        """Click-to-add / click-to-remove at the peak nearest xdata on `label`. A peak that is
        IN the list (active or unticked) is REMOVED (like the notch list's ✕); a bare peak
        (absent or previously removed) is ADDED. No-op with a status note if no peak is within
        _CLICK_TOL_UM. (Unticking — keep the marker but drop it from notching — is the notch
        list's checkbox, not a plot click.)"""
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            return
        fi = ch['fft_info']
        ps = fi.get('peaks_sorted')
        if ps is None or len(ps) == 0:
            return
        cand_um = np.asarray(fi['freqs'])[ps] / 2000.0
        j = int(np.argmin(np.abs(cand_um - xdata)))
        if abs(float(cand_um[j]) - xdata) > _CLICK_TOL_UM:
            status.config(text='No FFT peak near the click.', foreground='gray')
            return
        center_nm = float(fi['freqs'][ps[j]]) / 2.0
        kk = _ckey(center_nm)
        default_keys = set(_ckey(c) for c in ch['default_centers'])
        user_keys    = set(_ckey(c) for c in ch['user_centers'])
        in_list = (kk in default_keys or kk in user_keys) and kk not in ch.get('removed', set())
        if in_list:
            # Remove it from the list entirely (no marker, not notched) — same as the list ✕.
            ch.setdefault('removed', set()).add(kk)
            ch['user_centers'] = [x for x in ch.get('user_centers', []) if _ckey(x) != kk]
            status.config(text=f'Removed notch at {center_nm/1000.0:.2f} µm.', foreground='navy')
        else:
            # Add (or re-add) it as an active member.
            ch.setdefault('removed', set()).discard(kk)
            ch['deselected'].discard(kk)
            if kk not in default_keys and kk not in user_keys:
                ch['user_centers'].append(center_nm)
            status.config(text=f'Added notch at {center_nm/1000.0:.2f} µm.', foreground='navy')
        _redraw_all(label, preserve_view=True)

    def _assign_fundamental(label, kk):
        """Pin peak key `kk` (µm) as `label`'s fundamental. Ensures the peak is a live notch member
        (un-remove + re-select, adding it as a user centre if absent — mirroring _toggle_notch_at's
        ADD path) so the fundamental always exists, then redraws (which relabels the notch row +
        re-ranges the axis via _fund_key)."""
        ch = (state.get('chan') or {}).get(label)
        if not ch:
            return
        ch.setdefault('removed', set()).discard(kk)
        ch['deselected'].discard(kk)
        keys = set(_ckey(c) for c in ch['default_centers']) | \
            set(_ckey(c) for c in ch['user_centers'])
        if kk not in keys:
            ch['user_centers'].append(kk * 1000.0)   # kk is µm (0.01-rounded); store an nm centre
        ch['user_fundamental'] = kk
        status.config(text=f'{label}: fundamental set to {kk:.2f} µm.', foreground='navy')
        _redraw_all(label, preserve_view=True)

    def _clear_fundamental(label):
        """Revert `label` to the auto-detected fundamental (brightest peak)."""
        ch = (state.get('chan') or {}).get(label)
        if not ch:
            return
        ch['user_fundamental'] = None
        status.config(text=f'{label}: fundamental reset to auto.', foreground='navy')
        _redraw_all(label, preserve_view=True)

    def _set_fundamental_none(label):
        """Explicitly clear `label`'s fundamental so NO peak is the fundamental (distinct from auto).
        Used when the user toggles the currently-selected 'Fundamental' radio off."""
        ch = (state.get('chan') or {}).get(label)
        if not ch:
            return
        ch['user_fundamental'] = 'none'
        status.config(text=f'{label}: fundamental cleared (none).', foreground='navy')
        _redraw_all(label, preserve_view=True)

    def _lp_line_at_event(event):
        """If the press is on (near) a panel's teal low-pass cutoff line, return its label; else
        None. Uses a PIXEL radius (robust to zoom, unlike a µm test) — convert the line's data-x to
        display coords via the panel transform and compare to event.x. The line is grabbable at any
        y (unlike the ★). Falls back to a µm test if the pixel transform is unavailable."""
        label = _panel_label(event.inaxes)
        if label is None or event.xdata is None:
            return None
        line = _lp_lines.get(label)
        if line is None or not lowpass_var[label].get():   # no line on screen → nothing to grab
            return None
        try:
            _cut = float(lp_cutoff_var[label].get())
        except (ValueError, tk.TclError):
            return None
        try:                                 # display-pixel distance from the cursor to the line
            _lx = event.inaxes.transData.transform((_cut, 0.0))[0]
            if abs(_lx - event.x) <= _LP_GRAB_PX:
                return label
        except Exception:                    # transform unavailable → coarse µm fallback
            if abs(_cut - float(event.xdata)) <= _STAR_GRAB_UM:
                return label
        return None

    def _lp_move_left_visuals(label, x):
        """Live-move the left-panel low-pass artists to cutoff `x` (µm): the dashed line, the teal
        removed-region shade (its left edge → x), and the removed-fraction twin curve (y recomputed
        from _removed_fraction). All are cheap in-place artist updates — no full redraw, no FFT."""
        line = _lp_lines.get(label)
        if line is not None:
            line.set_xdata([x])
        shade = _lp_shades.get(label)
        if shade is not None:                # teal removed-region: axvspan is a Rectangle whose
            try:                             # y/height are axes-fraction (blended transform); just
                _xlo, _xhi = shade.axes.get_xlim()     # slide its left edge to the cutoff, right→x-hi.
                _xl = min(max(x, _xlo), _xhi)
                shade.set_x(_xl)
                shade.set_width(max(_xhi - _xl, 0.0))
            except Exception:
                pass
        curve = _lp_curves.get(label)        # removed-fraction dotted curve on the twin
        ch = (state.get('chan') or {}).get(label)
        if curve is not None and ch is not None:
            xg = getattr(curve, '_lp_xgrid', None)
            if xg is not None:
                # Recompute the mask on the cached grid using the LIVE cutoff x (not the stored
                # GUI var, which we haven't written yet) so the curve tracks the drag exactly.
                curve.set_ydata(_removed_fraction(ch, xg, lp_cut_override=x))

    def _lp_apply_live(label, x):
        """Throttled right-column recompute during a cutoff drag: write the live value into the GUI
        var + _lp_last (so the spinbox and the release commit agree), then debounce a _redraw_row0
        via root.after so rapid motion coalesces into one FFT recompute per ~_LP_LIVE_MS."""
        lp_cutoff_var[label].set(f'{x:g}')
        _lp_last[label] = lp_cutoff_var[label].get()
        if _lp_drag['after'] is not None:
            try:
                root.after_cancel(_lp_drag['after'])
            except Exception:
                pass
        def _fire():
            _lp_drag['after'] = None
            if _lp_drag['label'] == label:   # still dragging THIS panel → refresh its filtered plot
                _redraw_row0(label)
                canvas.draw_idle()
        _lp_drag['after'] = root.after(_LP_LIVE_MS, _fire)

    # --- Star drag: press near a ★ ARMS a drag; motion moves it; release either snaps the
    # ★ to the nearest peak (a real drag) or, if it never moved, falls through to a notch
    # toggle (a plain click). This keeps click=notch and drag=move-star on the same peak. The
    # teal low-pass cutoff line rides the same trio in parallel (see `_lp_drag`). ---
    def _on_press(event):
        if event.button != 1:                # left button only (right → _on_fft_rclick menu)
            return
        tb = getattr(canvas, 'toolbar', None)
        if tb is not None and getattr(tb, 'mode', ''):
            return                           # don't arm while panning/zooming
        role, label = _role_at_event(event)
        if role is not None:
            _drag.update(role=role, x=float(event.xdata), ax=event.inaxes,
                         label=label, moved=False)
            return
        # No ★ grabbed — try the low-pass cutoff line (grabbable anywhere along its height).
        lp_label = _lp_line_at_event(event)
        if lp_label is not None:
            _lp_drag.update(label=lp_label, moved=False)

    def _on_motion(event):
        # Low-pass cutoff line drag takes precedence when armed (mutually exclusive with a ★ drag).
        if _lp_drag['label'] is not None:
            label = _lp_drag['label']
            if _panel_label(event.inaxes) != label or event.xdata is None:
                return
            if _lp_lines.get(label) is None:  # a redraw dropped the line mid-drag → nothing to move
                return
            # Clamp to the spinbox range (1–200 µm, matching the Spinbox) and the visible x-range.
            _xlo, _xhi = event.inaxes.get_xlim()
            x = min(max(float(event.xdata), 1.0, _xlo), 200.0, _xhi)
            if not _lp_drag['moved']:
                _lp_drag['moved'] = True
                status.config(text=f'Dragging {label} low-pass cutoff…', foreground='navy')
            _lp_move_left_visuals(label, x)   # line + teal shade + removed-fraction curve (cheap)
            canvas.draw_idle()
            _lp_apply_live(label, x)          # throttled: refresh the right-column filtered plot
            return
        if _drag['role'] is None or event.inaxes is not _drag['ax'] or event.xdata is None:
            return
        _drag['x'] = float(event.xdata)
        if not _drag['moved']:
            _drag['moved'] = True
            status.config(text=f'Dragging {_ROLE_DISP[_drag["role"]]}…', foreground='navy')
        art = _star_artists.get(_drag['role'])
        if art is not None:                  # move all layers of the marker (cheap, no redraw)
            for _a in art.get('stars', ()):
                _a.set_xdata([_drag['x']])
            for _vl in art.get('vlines', ()):  # both guide lines span y in axes coords → x=[x,x]
                _vl.set_xdata([_drag['x'], _drag['x']])
            canvas.draw_idle()

    def _on_release(event):
        # Resolve a low-pass line drag first (mutually exclusive with a ★ drag).
        if _lp_drag['label'] is not None:
            label, moved = _lp_drag['label'], _lp_drag['moved']
            # Cancel any pending debounced live recompute; the final redraw below supersedes it.
            if _lp_drag['after'] is not None:
                try:
                    root.after_cancel(_lp_drag['after'])
                except Exception:
                    pass
            _lp_drag.update(label=None, moved=False, after=None)
            if not moved:
                # A plain click on the line (no movement) is not a cutoff change; let the notch
                # click handler resolve it, mirroring the ★'s click fall-through.
                return
            line = _lp_lines.get(label)
            if line is not None:
                x = float(np.ravel(line.get_xdata())[0])   # already clamped during the drag
                lp_cutoff_var[label].set(f'{x:g}')         # (also kept live by _lp_apply_live)
                _lp_last[label] = lp_cutoff_var[label].get()
                status.config(text=f'{label} low-pass cutoff ← {x:.2f} µm.', foreground='navy')
                _redraw_all(preserve_view=True)            # full-quality redraw at the final cutoff
            return
        role = _drag['role']
        if role is None:
            return
        label, moved = _drag['label'], _drag['moved']
        x = _drag['x'] if event.xdata is None else float(event.xdata)
        _drag.update(role=None, x=None, ax=None, label=None, moved=False)
        if not moved:
            _toggle_notch_at(label, x)       # a plain click on the ★'s peak → notch toggle
            return
        # A real drag: place the marker at the EXACT drop position — no snap to the nearest
        # measured peak. The user positions it deliberately, so the stored n·t is wherever they
        # released it (clamped to a positive µm value).
        x = max(float(x), 0.0)
        state['roles'][role] = {'nt_um': x, 'ckey': round(x, 2), 'auto': False}
        state['gaussians'][role] = None          # manual placement → drop the fitted curve
        if role in ('sample', 'sampledia'):      # a dragged Sample role invalidates the joint pair
            state['gaussians']['_sample_pair'] = None
        # Auto-solve the geometry from the dragged marker positions and write it back to the inputs,
        # so the model STEMS move to match the dragged glyphs (stem-anchored fitting then lands where
        # you dragged). The dragged marker stays manual (exact drop) — _apply_solved only rewrites
        # the inputs, not the roles. _apply_solved calls _update() (which redraws), so it supersedes
        # the usual trailing _redraw_all; if it can't solve (roles unset / bad index) it returns
        # False, no-ops with its own status, and we fall back to a plain redraw.
        _applied = _apply_solved()
        # Physical-order warning takes precedence over the apply status: the sample path (rectangle)
        # cannot exceed the sample-diamond path (t_layer2 = (C−A)/n_layer2 ≥ 0). The drag is left where
        # the user put it (values clamp in the solve), but flag the unphysical placement.
        _rs, _rd = state['roles'].get('sample'), state['roles'].get('sampledia')
        if (role in ('sample', 'sampledia') and _rs and _rd
                and float(_rs['nt_um']) > float(_rd['nt_um'])):
            status.config(text=f'{_ROLE_DISP[role]} ← {x:.2f} µm — sample is RIGHT of sample-'
                               'diamond (t_layer2 < 0, unphysical: rectangle ≤ diamond).',
                          foreground='#c07000')
        elif not _applied:
            # Solve unavailable: _apply_solved already set an informative status (e.g. bad index);
            # keep it. It didn't call _update(), so redraw the marker at its dropped position.
            _redraw_all(label, preserve_view=True)

    def _on_fft_click(event):
        if event.button != 1:                # left-click toggles notches; right → context menu
            return
        # A press that armed a ★ drag OR a low-pass line drag is resolved in _on_release
        # (drag→move, click→notch); skip it here so it isn't double-handled.
        if _drag['role'] is not None or _lp_drag['label'] is not None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        tb = getattr(canvas, 'toolbar', None)
        if tb is not None and getattr(tb, 'mode', ''):
            return                     # ignore clicks while panning/zooming
        label = _panel_label(event.inaxes)
        if label is None:
            return
        _toggle_notch_at(label, float(event.xdata))

    def _on_fft_rclick(event):
        """Right-click a peak on an FFT panel → context menu to (re)assign it as the fundamental
        (or reset to auto). Snaps to the nearest peak with the same _CLICK_TOL_UM gate as the
        left-click notch toggle."""
        if event.button != 3:
            return
        if event.inaxes is None or event.xdata is None:
            return
        tb = getattr(canvas, 'toolbar', None)
        if tb is not None and getattr(tb, 'mode', ''):
            return                           # ignore while panning/zooming
        label = _panel_label(event.inaxes)
        if label is None:
            return
        ch = (state.get('chan') or {}).get(label)
        if not ch or ch.get('fft_info') is None:
            return
        fi = ch['fft_info']
        ps = fi.get('peaks_sorted')
        if ps is None or len(ps) == 0:
            return
        cand_um = np.asarray(fi['freqs'])[ps] / 2000.0
        j = int(np.argmin(np.abs(cand_um - event.xdata)))
        if abs(float(cand_um[j]) - event.xdata) > _CLICK_TOL_UM:
            status.config(text='No FFT peak near the click.', foreground='gray')
            return
        kk = _ckey(float(fi['freqs'][ps[j]]) / 2.0)
        menu = tk.Menu(root, tearoff=0)
        _is_fund = (_fund_key(ch) == kk)
        menu.add_command(
            label=(f'✓ {kk:.2f} µm is the Fundamental' if _is_fund
                   else f'Assign {kk:.2f} µm as Fundamental ({label})'),
            state=('disabled' if _is_fund else 'normal'),
            command=lambda: _assign_fundamental(label, kk))
        if ch.get('user_fundamental') is not None:
            menu.add_command(label='Reset fundamental to auto',
                             command=lambda: _clear_fundamental(label))
        ge = getattr(event, 'guiEvent', None)
        try:
            if ge is not None:
                menu.tk_popup(ge.x_root, ge.y_root)
            else:                            # fallback: pointer position
                menu.tk_popup(root.winfo_pointerx(), root.winfo_pointery())
        finally:
            menu.grab_release()

    def _refresh_notch_list():
        for w in notch_list_frame.winfo_children():
            w.destroy()
        _notch_vars.clear()
        chan = state.get('chan') or {}
        rr = 0
        for label in ('Background', 'Sample'):
            ch = chan.get(label)
            if not ch:
                continue
            ttk.Label(notch_list_frame, text=label, font=_bold).grid(
                row=rr, column=0, sticky='w', pady=(4, 0))
            # Per-channel 'Clear' next to the header (duplicate of the FFT-removal group's clears):
            # removes all this channel's live notches, batching the per-row ✕ buttons below.
            ttk.Button(notch_list_frame, text='Clear',
                       command=lambda _l=label: _clear_notches_for(_l)).grid(
                row=rr, column=1, columnspan=2, sticky='e', pady=(4, 0))
            # Column title over the per-row fundamental radios (col 3); the rows themselves show only
            # the peak's µm value, so which peak is the fundamental is read from this radio column.
            ttk.Label(notch_list_frame, text='Fundamental', foreground='#555555',
                      font=('TkDefaultFont', 8)).grid(
                row=rr, column=3, sticky='w', padx=(6, 0), pady=(4, 0)); rr += 1
            if not ch['default_centers']:
                ttk.Label(notch_list_frame, text='  (no fringe)').grid(
                    row=rr, column=0, sticky='w'); rr += 1
                continue
            fund_key = _fund_key(ch)
            # One radio group per channel: the StringVar holds the selected fundamental key so the
            # per-row radios are mutually exclusive. Seeded from the active fundamental ('' = none
            # selected → no radio filled).
            _fund_sv = tk.StringVar(value=('' if fund_key is None else f'{fund_key:.2f}'))
            _notch_vars.append(_fund_sv)
            members = {}
            for c in list(ch['default_centers']) + list(ch['user_centers']):
                members[_ckey(c)] = float(c)
            for kk in sorted(members):
                if kk in ch.get('removed', set()):
                    continue                       # removed via ✕ (re-add by clicking the peak)
                c = members[kk]
                var = tk.BooleanVar(value=(kk not in ch['deselected']))
                _notch_vars.append(var)

                def _cb(_lbl=label, _kk=kk, _v=var):
                    chh = state['chan'][_lbl]
                    if _v.get():
                        chh['deselected'].discard(_kk)
                    else:
                        chh['deselected'].add(_kk)
                    # Ticking only changes active state — the list rows are unchanged, so redraw
                    # the plots (grey/colour the marker + recompute Row-0) WITHOUT rebuilding the
                    # notch list under the click (that's what _redraw_all would do).
                    _redraw_plots(_lbl, preserve_view=True)
                ttk.Checkbutton(notch_list_frame,
                                text=f'{c/1000.0:6.2f} µm',
                                variable=var, command=_cb).grid(
                    row=rr, column=0, sticky='w')
                # per-member notch HALF-width (±reach) in n·t µm (absolute). The spinbox steps
                # by 1 µm, or 0.1 µm when the notch-window Fine toggle is on.
                hw0 = ch.get('widths', {}).get(kk, NOTCH_HALFWIDTH_UM)
                _nfine = notch_fine_var.get()
                wvar = tk.StringVar(value=(f'{hw0:.1f}' if _nfine else f'{hw0:g}'))
                _notch_vars.append(wvar)

                # _last holds the width most recently applied, so _setw (called on arrows,
                # Return, and <FocusOut>) only redraws when the value actually CHANGED — a plain
                # focus loss (e.g. tabbing out of the app) is then a no-op, not a recompute.
                def _setw(_lbl=label, _kk=kk, _v=wvar, _last=[hw0]):
                    chh = state['chan'][_lbl]
                    try:
                        new = max(0.5, min(20.0, float(_v.get())))
                    except Exception:
                        return
                    if new == _last[0]:
                        return                               # unchanged → skip the recompute
                    _last[0] = new
                    chh.setdefault('widths', {})[_kk] = new
                    _redraw_plots(_lbl, preserve_view=True)  # keep zoom; don't rebuild list
                # '± [box] µm' grouped in one cell so the ± sits on the LEFT of the spinbox.
                _wcell = ttk.Frame(notch_list_frame)
                _wcell.grid(row=rr, column=1, sticky='e', padx=(8, 0))
                ttk.Label(_wcell, text='±').pack(side='left')
                _wsb = ttk.Spinbox(_wcell, textvariable=wvar, from_=0.5, to=20,
                                   increment=(0.1 if _nfine else 1), width=5, command=_setw)
                _wsb.pack(side='left')
                _wsb.bind('<Return>',   lambda e, f=_setw: f())
                _wsb.bind('<FocusOut>', lambda e, f=_setw: f())
                ttk.Label(_wcell, text='µm').pack(side='left', padx=(2, 0))

                def _rm(_lbl=label, _kk=kk):
                    chh = state['chan'][_lbl]
                    chh.setdefault('removed', set()).add(_kk)
                    chh['user_centers'] = [x for x in chh.get('user_centers', [])
                                           if _ckey(x) != _kk]
                    _redraw_all(_lbl, preserve_view=True)
                ttk.Button(notch_list_frame, text='✕', width=2, command=_rm).grid(
                    row=rr, column=2, sticky='w', padx=(6, 0))
                # Fundamental radio (under the 'Fundamental' column header): pick which peak is THIS
                # channel's fundamental — mutually exclusive within the channel via the shared
                # _fund_sv. Clicking the ALREADY-selected one toggles it OFF (→ none), so the user can
                # have no fundamental. Both paths end in _redraw_all, which re-seeds _fund_sv.
                def _on_fund_radio(_l=label, _k=kk):
                    _cur = _fund_key(state['chan'][_l])
                    if _cur is not None and abs(_cur - _k) < 0.005:
                        _set_fundamental_none(_l)     # re-click current fundamental → clear to none
                    else:
                        _assign_fundamental(_l, _k)
                ttk.Radiobutton(notch_list_frame, value=f'{kk:.2f}', variable=_fund_sv,
                                command=_on_fund_radio).grid(
                    row=rr, column=3, sticky='w', padx=(6, 0))
                rr += 1

    def _redraw_plots(changed_label=None, preserve_view=False, reuse_fit=False):
        # Notch edits shouldn't reset the user's pan/zoom: snapshot the axes view and
        # restore it after the (clearing) redraw. Off for model changes / new spectra.
        _saved = ([(a, a.get_xlim(), a.get_ylim()) for a in (ax_bg, ax_s, ax_r0b, ax_r0s)]
                  if preserve_view else None)
        _update()        # left panels (forward model + measured + notch markers/bands)
        for lab in ((changed_label,) if changed_label else ('Background', 'Sample')):
            _redraw_row0(lab, run_fits=False, reuse_fit=reuse_fit)
        if _saved:
            for a, xl, yl in _saved:
                a.set_xlim(xl); a.set_ylim(yl)
                # The removed-fraction twin (set to the full range during _update) shares x
                # with its primary — restore its xlim too, or the grey curve misaligns.
                _tw = getattr(a, '_mask_twin', None)
                if _tw is not None:
                    _tw.set_xlim(xl)
        canvas.draw_idle()

    def _redraw_all(changed_label=None, preserve_view=False, reuse_fit=False):
        _redraw_plots(changed_label, preserve_view, reuse_fit)   # ends in canvas.draw_idle()
        _refresh_notch_list()                          # Tk widgets only — no canvas draw needed

    # --- Fit history: snapshots of the input fields at each 'Compute fits' -------
    _fit_history = []

    def _fitted_n(label):
        ch = (state.get('chan') or {}).get(label)
        fit = ch.get('fit') if ch else None
        cnt = fit.get('constant_n_cw') if isinstance(fit, dict) else None
        if isinstance(cnt, dict):
            for k in ('n_mean_fine', 'n_mean_wide', 'n_mean_full'):
                v = cnt.get(k)
                if v is not None:
                    return float(v)
        return None

    def _snapshot_notch():
        out = {}
        for label, ch in (state.get('chan') or {}).items():
            out[label] = {
                'user':   sorted(round(float(c), 1) for c in ch.get('user_centers', [])),
                'desel':  sorted(ch.get('deselected', set())),
                'removed': sorted(ch.get('removed', set())),
                'widths': {str(k): round(float(v), 4) for k, v in ch.get('widths', {}).items()},
                'fund':   ch.get('user_fundamental'),   # µm key of the pinned fundamental, or None
            }
        return out

    def _snapshot_inputs():
        return {'nums': {k: num_vars[k].get() for k in num_vars},
                'names': {k: name_vars[k].get() for k in name_vars},
                'layer2': bool(layer2_present.get()),
                'layer2_model': layer2_model_var.get(),
                'medium_model': medium_model_var.get(),
                'notch': _snapshot_notch(),
                'fitn': {'Background': _fitted_n('Background'),
                         'Sample': _fitted_n('Sample')}}

    def _model_owned_nums():
        """The numeric fields the CURRENT model selection owns and recomputes on every load, rather
        than the user editing them: n layer2 while Layer 2 is present with a chosen model, and
        n medium while a medium model is chosen. Mirrors the conditions _apply_layer2_auto /
        _apply_medium_auto act on (and the fields _sync_layer2_lock greys out)."""
        out = set()
        if layer2_present.get() and layer2_model_var.get() in _MEDIUM_N_OF_P:
            out.add('n_layer2')
        if medium_model_var.get() in _MEDIUM_N_OF_P:
            out.add('n_medium')
        return out

    def _live_inputs_differ_from_committed():
        """True when the CURRENTLY loaded pressure point has work that "Plot point" has not
        committed to series memory: either it was never plotted, or the live input fields no longer
        match the snapshot stored in active_series['inputs'][dk].

        Compares the SAME projection _record_point commits: the series-wide material seed keys are
        excluded (_MATERIAL_KEYS), because editing one material name must not report an uncommitted
        change at every pressure point in the series.

        MODEL-OWNED indices are excluded too (_model_owned_nums). Those fields are re-derived from
        this point's pressure on every single load, and an n(P) model that has since been revised
        (or a file saved under a different one) then yields a value a few digits off what was stored
        — e.g. a saved n_medium of 1.2280 recomputing to 1.2208 under the current 'air' model. Left
        in, that drift would mark EVERY point in such a series as changed and pop the leave-prompt on
        every navigation, with the user having edited nothing. The user cannot type into these fields
        while a model owns them (they are greyed), so they are not user state to protect.

        False when nothing is loaded — no point means nothing to lose, and that is what keeps the
        very first load from prompting."""
        return bool(_committed_diff())

    # Numeric fields are stored as the spinbox TEXT, and several code paths rewrite that text through
    # _fmt ('%.4g') without changing the value: locking the Total and nudging d1 redistributes d2/t
    # via _set_thick, which re-formats all three, so a committed '0.0' comes back as '0' after an
    # edit-then-undo. A raw string compare then reports a change the user cannot see or reverse, and
    # the ✓ never returns. So compare the 'nums' section NUMERICALLY, and only fall back to a string
    # compare when a value won't parse as a float (blank field mid-typing, etc.).
    _NUM_EPS = 1e-9

    def _nums_differ(a, b):
        """(changed_keys, ...) for two 'nums' payloads, compared numerically where possible."""
        out = []
        for k in sorted(set(a) | set(b)):
            va, vb = a.get(k), b.get(k)
            if va == vb:
                continue
            try:
                if abs(float(va) - float(vb)) <= _NUM_EPS:
                    continue                     # same number, different text (e.g. '0.0' vs '0')
            except (TypeError, ValueError):
                pass                             # unparseable → the string difference stands
            out.append((k, va, vb))
        return out

    def _committed_diff():
        """What the CURRENTLY loaded point has that "Plot point" hasn't committed, as a list of
        human-readable strings ([] when nothing differs). Backs both the boolean predicate and the
        "what changed?" line in the leave-prompt / tooltips, so the explanation can never disagree
        with the decision to prompt."""
        path = state.get('measured_path')
        if path is None:
            return []
        prev = active_series['inputs'].get(_dataset_key(path))
        if prev is None:
            return ['this point has never been plotted']
        cur = {k: v for k, v in _snapshot_inputs().items() if k not in _MATERIAL_KEYS}
        _skip = _model_owned_nums()
        _lab = {k: _l for (k, _l, _d, _n, _i, _u) in num_specs}
        out = []
        for k, va, vb in _nums_differ((prev.get('nums') or {}), (cur.get('nums') or {})):
            if k in _skip:
                continue
            out.append(f'{_lab.get(k, k)}: {va} → {vb}')
        # Everything else (notch config, the fitted-n pair) compares as-is; report it by section
        # rather than field — the payloads are nested and a per-peak diff would be unreadable.
        for sec, name in (('notch', 'notch/peak selection'), ('fitn', 'fitted n')):
            if (prev.get(sec) or {}) != (cur.get(sec) or {}):
                out.append(f'{name} changed')
        return out

    def _series_differs_from_json():
        """True when the active series has work that is not on disk in
        <folder>/series_continuity.json — the level-2 (JSON) counterpart of
        _live_inputs_differ_from_committed.

        Deliberately broader than active_series['dirty']: that flag only tracks whether MEMORY was
        written since the last save, so it reads False for a series whose JSON was never written at
        all, and it cannot see uncommitted live edits. This asks the question the UI actually needs —
        would a "Save session" change anything?"""
        return bool(_series_diff())

    def _label_of_key(dk):
        """'12.4 GPa' for a dataset key — from the recorded row's own label when we have it, else
        reconstructed from the key's pressure. Used to name points in the save prompts."""
        _row = active_series['points'].get(dk) or {}
        _lab = _row.get('label')
        if _lab:
            return _plain_pressure_label(_lab)
        _p = _pressure_of_key(dk)
        return f'{_p:g} GPa' if _p is not None else str(dk)

    def _series_diff():
        """WHY a "Save session" would change this series' continuity JSON, as a list of
        human-readable strings ([] when the disk copy is already current).

        Same relationship to _series_differs_from_json as _committed_diff has to
        _live_inputs_differ_from_committed: one function decides AND explains, so the reasons listed
        in the prompt can never disagree with the decision to raise it. Points are named by pressure
        so an unexpected prompt can be traced to the point holding it."""
        if active_series['id'] is None:
            return []
        out = []
        # (1) Live, un-plotted edits at the current point — reuse the per-field diff verbatim.
        _cd = _committed_diff()
        if _cd:
            _here = _plain_pressure_label(pressure_var.get())
            out.append(f'{_here}: not plotted yet — ' + '; '.join(_cd[:4])
                       + (f' (+{len(_cd) - 4} more)' if len(_cd) > 4 else ''))
        if not (active_series['points'] or active_series['inputs']):
            return out
        data = _series_json_cached()
        if data is None:
            # No readable file, but points exist in memory: everything would be new on disk.
            out.append(f'no series_continuity.json on disk yet '
                       f'({len(active_series["points"])} plotted point(s) to write)')
            return out
        # (2)/(3) Per-point comparison against the file. Report by pressure, and distinguish a point
        # that is missing from the file from one whose stored values changed — they mean different
        # things to the user ("added" vs "re-plotted").
        _jp, _ji = dict(data.get('points') or {}), dict(data.get('inputs') or {})
        # Collect KEYS, not labels: the label is resolved for display only. A disambiguated label
        # ('0 GPa (AirKClfoil)') has no parseable pressure, so sorting the strings would bucket
        # every such point as "unparseable" — the key still carries the pressure.
        _added, _changed, _dropped = [], [], []
        for dk in active_series['points']:
            if dk not in _jp:
                _added.append(dk)
            elif active_series['points'][dk] != _jp.get(dk):
                _changed.append(dk)
        _mine = _inputs_for_json(active_series['inputs'])
        for dk in _mine:
            if dk not in active_series['points'] and _mine[dk] != _ji.get(dk):
                _changed.append(dk)
        # Points on disk but no longer in memory = dropped since the last save (a "Reset & drop
        # point" that hasn't been persisted). Saving REMOVES them from the file.
        for dk in _jp:
            if dk not in active_series['points']:
                _dropped.append(dk)

        def _some(_ks, _verb):
            _uk = sorted(set(_ks), key=lambda k: (_pressure_of_key(k) is None,
                                                  _pressure_of_key(k) or 0.0, str(k)))
            _u = [_label_of_key(k) for k in _uk]
            if not _u:
                return
            _shown = ', '.join(_u[:6]) + (f' (+{len(_u) - 6} more)' if len(_u) > 6 else '')
            out.append(f'{_verb}: {_shown}')
        _some(_added,   'plotted but not in the file')
        _some(_changed, 're-plotted since the last save')
        _some(_dropped, 'dropped from the plot but still in the file')
        # Belt-and-braces: the dirty flag was set by a plot/drop that the per-point scan above didn't
        # attribute (e.g. an EoS-overlay or materials-only change). Never leave a prompt unexplained.
        if not out and active_series['dirty']:
            out.append('recorded points or settings changed since the last save')
        return out

    def _hist_label(snap):
        fn = snap.get('fitn', {})
        def _f(v):
            return f'{v:.3f}' if isinstance(v, (int, float)) else '—'
        return f'B n={_f(fn.get("Background"))}   S n={_f(fn.get("Sample"))}'

    def _refresh_history():
        for w in _hist_frame.winfo_children():
            w.destroy()
        if not _fit_history:
            ttk.Label(_hist_frame, text='(no fits computed yet)').pack(anchor='w')
            return
        for snap in list(_fit_history):
            row = ttk.Frame(_hist_frame); row.pack(fill='x', pady=1)
            ttk.Button(row, text=_hist_label(snap),
                       command=lambda s=snap: _recall_snapshot(s)).pack(
                side='left', fill='x', expand=True)
            ttk.Button(row, text='✕', width=2,
                       command=lambda s=snap: _del_history(s)).pack(side='left', padx=(4, 0))

    def _del_history(snap):
        _fit_history[:] = [s for s in _fit_history if s is not snap]
        _refresh_history()

    def _record_fit_history():
        snap = _snapshot_inputs()
        _fit_history[:] = [s for s in _fit_history if s != snap]   # dedup
        _fit_history.insert(0, snap)                               # newest first
        _refresh_history()

    def _recall_snapshot(snap, *, materials=True, skip_nums=()):
        """Apply a snapshot payload to the inputs.

        `materials=False` restores only the per-point state (numbers + notches) and leaves the
        material identities alone. Point-to-point loads within a series use that: the material SEED
        comes from active_series['materials'], and a recorded point's OWN medium/layer2 is
        restored separately from its row (see _load_into_state) — so media may differ per pressure.
        Whole-state restores (Load session, fit-history recall) pass True.

        `skip_nums` names numeric fields NOT to restore — used for n_diamond, which is a function
        of the point's own pressure and so must never be inherited from a seed belonging to a
        different pressure.
        """
        if materials:
            for k, v in snap.get('names', {}).items():
                if k in name_vars:
                    name_vars[k].set(v)
            # Medium n(P) selection. Defaults keep pre-existing JSON (which has neither key)
            # loading as plain manual entry. Only accept a medium we still have a model for.
            _mm = snap.get('layer2_model', _MEDIUM_MANUAL)
            layer2_model_var.set(_mm if _mm in _MEDIUM_N_OF_P else _MEDIUM_MANUAL)
            # medium_model before layer2_present — see _apply_remembered_materials for why the order
            # matters (the layer2_present write fires _sync_layer2, which locks fields per the model).
            _bm = snap.get('medium_model', _MEDIUM_MANUAL)
            medium_model_var.set(_bm if _bm in _MEDIUM_N_OF_P else _MEDIUM_MANUAL)
            layer2_present.set(snap.get('layer2', False))
            # A full restore defines the series' materials too, so sync the series memory to it.
            _remember_materials()
        for k, v in snap.get('nums', {}).items():
            if k in num_vars and k not in skip_nums:
                num_vars[k].set(v)
        _sync_layer2_lock()
        # Restore the per-channel notch configuration (best effort; keys are n·t in µm).
        for label, ncfg in snap.get('notch', {}).items():
            ch = (state.get('chan') or {}).get(label)
            if not ch:
                continue
            ch['user_centers'] = [float(c) for c in ncfg.get('user', [])]
            ch['deselected'] = set(ncfg.get('desel', []))
            ch['removed'] = set(ncfg.get('removed', []))
            wd = {}
            for ks, wv in ncfg.get('widths', {}).items():
                try:
                    wd[float(ks)] = float(wv)
                except Exception:
                    pass
            ch['widths'] = wd
            _uf = ncfg.get('fund')
            if _uf == 'none':                      # explicitly-cleared sentinel (no fundamental)
                ch['user_fundamental'] = 'none'
            else:
                try:                               # pinned peak (µm float) or None (auto)
                    ch['user_fundamental'] = float(_uf) if _uf is not None else None
                except (TypeError, ValueError):
                    ch['user_fundamental'] = None
        _redraw_all()

    # ----- Per-series continuity JSON + series switch --------------------------
    # v2 adds a top-level 'materials' block: the series-wide default SEED (names/medium model/
    # Layer 2 flag) for fresh pressures. Each recorded point additionally stores the medium it
    # was solved under on its own row, so points in one series may use different media.
    # The reader accepts v1 files, reconstructing the materials seed from a point's 'inputs' snapshot.
    # The version is informational: loads are best-effort and never gated on it.
    _SERIES_SCHEMA = 'fft_gui_series/v2'

    def _load_series_json():
        """Populate active_series['points']/['inputs'] from <folder>/series_continuity.json when it
        exists. Best-effort: unknown/missing keys tolerated; any error logs and leaves the series
        empty (never blocks the spectrum load). Notch float-keys are coerced by _recall_snapshot on
        consumption, so payloads are stored verbatim.

        Also adopts the saved MATERIALS block as this series' seed (names/layer2/model defaults applied
        to the live fields), overwriting the defaults the series switch just applied. This seed is
        series-wide — the starting point for a fresh pressure in the series. It is NOT the recorded
        medium of existing points: each recorded point carries its own 'layer2_model'/'medium_model' on
        its row (loaded verbatim with 'points'), so a series may mix media across pressures.
        """
        import json
        jp = active_series['json']
        if not jp or not Path(jp).is_file():
            return
        try:
            with open(jp, 'r', encoding='utf-8') as f:
                data = json.load(f)
            active_series['points'] = dict(data.get('points') or {})
            active_series['inputs'] = dict(data.get('inputs') or {})
            active_series['dirty'] = False
        except Exception as e:
            print(f'--FFT-GUI: series JSON load failed ({jp}): {e}')
            return
        # Seed the series materials, then apply them to the live fields so the choice shows
        # immediately, before any point is loaded.
        _mats = data.get('materials')
        if not _mats:
            # v1 file (no top-level 'materials'): reconstruct the series SEED from a point snapshot,
            # where the material keys used to be duplicated. v1 predates per-point media, so those
            # duplicates are identical across points by construction — take the lowest-pressure entry
            # for determinism. (This only seeds the series default; recorded points carry their own
            # per-point medium on the row once re-saved under v2.)
            _snaps = active_series['inputs']
            if _snaps:
                _key = min(_snaps,
                           key=lambda k: (_pressure_of_key(k) is None, _pressure_of_key(k), k))
                _snap = _snaps[_key] or {}
                _mats = {'names': dict(_snap.get('names') or {}),
                         'layer2_model': _snap.get('layer2_model', _MEDIUM_MANUAL),
                         'layer2': bool(_snap.get('layer2', False)),
                         'medium_model': _snap.get('medium_model', _MEDIUM_MANUAL)}
        if _mats:
            active_series['materials'] = {
                'names': dict(_mats.get('names') or {}),
                'layer2_model': _mats.get('layer2_model', _MEDIUM_MANUAL),
                'layer2': bool(_mats.get('layer2', False)),
                'medium_model': _mats.get('medium_model', _MEDIUM_MANUAL),
            }
            _apply_remembered_materials()
        # Restore saved EoS overlay state AFTER the materials seed, so _res_eos_material() reads the
        # loaded medium/layer2 when stamping _res_eos_defaulted (saved selections win — no re-derive).
        # Missing/older files leave the material-derived defaults in place.
        _eos = data.get('eos') or {}
        _sel = _eos.get('selections')
        if isinstance(_sel, dict):
            for _p in ('L', 't_layer2', 't_s'):
                _lst = _sel.get(_p)
                if isinstance(_lst, list):
                    _res_eos_sel[_p] = [str(n) for n in _lst]
                    _res_eos_defaulted[_p] = _res_eos_material(_p)   # saved wins → don't re-derive
        _res_anchor_dk.clear()
        for _a in (_eos.get('anchors') or []):
            _p, _e, _dk, _c = (_a.get('panel'), _a.get('eos'), _a.get('dk'), _a.get('curve'))
            if _p in _RES_EOS_PANELS and _e and _dk:
                _res_anchor_dk[(_p, _e)] = {'dk': _dk, 'curve': _c or _RES_RECORDED}
        if _res_model_top['v'] is not None and _res_model_top['v'].winfo_exists():
            _build_eos_section_refresh()   # mirror restored selections into the open editor

    def _save_series_json():
        """Write the active series' points+inputs to <folder>/series_continuity.json. Returns True
        on success. Mirrors _save_session error handling with a status line on failure."""
        import json
        jp = active_series['json']
        if not jp:
            return False
        # Materials memory (names, layer2 flag, medium/layer2 model) is a series-wide DEFAULT/seed, stored
        # once at the top level and stripped from the per-point 'inputs' entries — two copies of the
        # seed could disagree. NOTE: the per-point RECORDED medium is a separate thing and DOES live
        # on each point's row ('layer2_model'/'medium_model' in active_series['points']), because a
        # series can legitimately mix media (e.g. Ar → air after a decompression leak). Those row
        # keys are NOT stripped here — 'points' is written verbatim below — so they round-trip.
        # v1 files that still carry the old duplicated material keys in 'inputs' are read by
        # _load_series_json and normalised to this shape on the next save.
        # The stripping projection lives in _inputs_for_json (defined with _MATERIAL_KEYS near
        # _series_json_path) because the "differs from JSON" comparisons must use the IDENTICAL
        # shape — a local copy here that drifted would make every point compare unequal.
        _inputs_no_mat = _inputs_for_json(active_series['inputs'])
        # EoS overlay state (per-panel selections + per-EoS anchors). Anchors are keyed by a
        # (panel, eos) tuple in memory — flatten to a list for JSON.
        _eos_anchors = [{'panel': p, 'eos': e, 'dk': v.get('dk'), 'curve': v.get('curve')}
                        for (p, e), v in _res_anchor_dk.items()]
        payload = {'schema': _SERIES_SCHEMA, 'series_label': active_series['label'],
                   'materials': active_series.get('materials'),
                   'eos': {'selections': _res_eos_sel, 'anchors': _eos_anchors},
                   'points': active_series['points'], 'inputs': _inputs_no_mat}
        try:
            with open(jp, 'w', encoding='utf-8') as f:
                json.dump(payload, f, indent=2)
            active_series['dirty'] = False
            # Invalidate the parsed-JSON cache EXPLICITLY rather than relying on its (mtime_ns, size)
            # key to notice: a rewrite that lands in the same filesystem tick and happens to produce
            # the same byte count would otherwise keep serving the pre-save parse, leaving the
            # dropdown markers and the 'Load session ✓' stale until the next edit.
            _invalidate_json_cache()
            print(f'--FFT-GUI: wrote {jp}')
            # The save just changed what's on disk → refresh the status markers and button captions.
            # Guarded: these are defined with the buttons, ~700 lines below.
            try:
                _sync_save_buttons(); _sync_load_button(); _relabel_pressure_cb()
            except NameError:
                pass
            return True
        except Exception as e:
            status.config(text=f'Save series continuity failed: {e}', foreground='red')
            return False

    def _confirm_leave_series(path):
        """Guard for switching the ACTIVE SERIES to `path`'s folder. True = proceed, False = abort
        the whole switch.

        Hoisted OUT of _switch_active_series so that a Cancel is actually actionable: that function
        runs from inside _load_into_state, by which point the incoming spectrum has already replaced
        state['measured'], ['siblings'], ['chan'] and the pressure dropdown — nothing is left to
        cancel. Asked HERE, before any load, a Cancel is a clean no-op. The check needs nothing from
        the new spectrum (it only asks whether the OUTGOING series has unpersisted work), so it is
        free to run first.

        Three-way:
          Yes    → write the outgoing series' continuity JSON, then proceed
          No     → proceed, leaving the JSON stale
          Cancel → abort; the caller stays on the current series AND the current pressure point

        Silently returns True when the folder is unchanged, nothing is loaded yet, or
        _series_differs_from_json() says the disk copy is already up to date."""
        if active_series['id'] is None or active_series['id'] == _series_id_for(path):
            return True
        _why = _series_diff()
        if not _why:
            return True
        # Itemise WHY, naming the pressure points involved: this prompt is the last thing standing
        # between the user and losing that work, and "something is unsaved" gives them nothing to
        # check against.
        _lines = '\n'.join(f'  • {w}' for w in _why[:8])
        if len(_why) > 8:
            _lines += f'\n  • …and {len(_why) - 8} more'
        _ans = messagebox.askyesnocancel(
            'Save continuity?',
            f'"{active_series["label"]}" has work that is not in its series_continuity.json:\n\n'
            f'{_lines}\n\n'
            f'Save it before switching series?\n\n'
            f'Yes — save the continuity JSON, then switch\n'
            f'No — switch without saving\n'
            f'Cancel — stay on this series')
        if _ans is None:
            status.config(text=f'Stayed on series "{active_series["label"]}".', foreground='gray')
            return False
        if _ans:
            _save_series_json()
        return True

    def _switch_active_series(path):
        """Reset active_series to `path`'s folder and, if that folder has a continuity JSON, ask
        whether to load it (fresh-start escape hatch).

        The OUTGOING series' "save its JSON first?" prompt used to live at the top of this function.
        It moved to _confirm_leave_series, which the series-changing entry points call BEFORE any
        load, because a Cancel answered here is unactionable: this runs from inside _load_into_state,
        by which point state['measured'], ['measured_path'], ['siblings'], ['chan'], ['roles'],
        ['gaussians'] and the pressure dropdown have ALL been replaced with the incoming spectrum's —
        there is nothing left to cancel. This function is now purely the state transition plus the
        INCOMING series' question below."""
        sid = _series_id_for(path)
        if active_series['id'] == sid:
            return
        folder = Path(path).parent
        # A new series is a new sample/medium stack: reset EVERY input field to its default —
        # numbers, material names, Layer 2, and the medium dropdown — so nothing leaks across
        # the switch. Without the widget reset the incoming load would find nothing remembered and
        # re-capture whatever the outgoing series left on screen. A continuity JSON loaded below
        # then overwrites these defaults; failing that, the spectrum load fills the numbers in.
        # SKIP t_um/n_sample/d2_um: the incoming spectrum's cold-start align sets these from the
        # tallest-peak solve, so they never flash their default (t=20) in the spinbox first. (If the
        # align can't solve, its fallback restores these defaults.)
        _loading_busy['v'] = True
        try:
            _restore_input_defaults(skip=('t_um', 'n_sample', 'd2_um'))
        finally:
            _loading_busy['v'] = False
        active_series.update({'id': sid, 'label': folder.name, 'folder': folder,
                              'json': _series_json_path(folder),
                              'points': {}, 'inputs': {}, 'dirty': False,
                              'materials': None})
        # The active JSON PATH just changed, so the parsed-file cache now belongs to the outgoing
        # folder. Drop it before anything asks for a point status against the new series.
        _invalidate_json_cache()
        _reset_eos_state()   # EoS selections/anchors reset on a series switch (re-derive from mats)
        if active_series['label']:
            _series_lbl_var.set(f'Series: {active_series["label"]}')
        # Auto-detect this folder's continuity JSON and ask before applying it.
        if active_series['json'] and Path(active_series['json']).is_file():
            if messagebox.askyesno(
                    'Load saved continuity?',
                    f'Found saved continuity for "{active_series["label"]}". Load its recorded '
                    f'points and remembered inputs?'):
                _load_series_json()

    def _save_session():
        """Persist the working session. Writes (1) the ACTIVE series' continuity JSON
        (<folder>/series_continuity.json: recorded points + remembered inputs) and (2) a combined
        legacy session_*.json (inputs/names/layer2/notch/fitn + loaded spectrum path) for back-compat.
        Reuses _snapshot_inputs(); JSON round-trips the notch dict (float keys → strings)."""
        import json
        _series_note = ''
        # The continuity write can fail on its own (it reports via its own red status line and
        # returns False). Track that so the success popup below never claims a series JSON that
        # wasn't actually written.
        _series_failed = False
        if active_series['id'] is not None and (active_series['points'] or active_series['inputs']):
            if _save_series_json():
                _series_note = f' + {active_series["label"]}/series_continuity.json'
            else:
                _series_failed = True
        snap = _snapshot_inputs()
        snap['measured_path'] = str(state.get('measured_path') or '')
        d = _resolve_gui_csv_dir(args)
        try:
            d.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            fpath = d / f'session_{stamp}.json'
            with open(fpath, 'w', encoding='utf-8') as f:
                json.dump(snap, f, indent=2)
            status.config(text=f'Saved session → {fpath.name}{_series_note}',
                          foreground='darkgreen')
            print(f'--FFT-GUI: wrote {fpath}')
            # Confirm in a popup as well as the status line: a save is the one action whose outcome
            # must be unmissable, and the status line is easy to overlook at the bottom of the panel.
            if _series_failed:
                # Half-written: the legacy session JSON landed, the series continuity did NOT. Say so
                # plainly rather than showing a plain "saved" the user would read as everything.
                messagebox.showwarning(
                    'Partly saved',
                    f'Session saved →\n{fpath.name}\n\n'
                    f'BUT the series continuity for "{active_series["label"]}" could NOT be '
                    f'written — its recorded points are still only in memory. See the status line '
                    f'for the reason.')
            else:
                messagebox.showinfo('Session saved',
                                    f'Session saved →\n{fpath.name}{_series_note}')
        except Exception as e:
            status.config(text=f'Save session failed: {e}', foreground='red')
            messagebox.showerror('Save failed', f'Save session failed:\n{e}')
        # Reflect the new on-disk state in the save/load button captions and the dropdown markers.
        # (_save_series_json refreshes them too, but it is skipped when the series has no points, and
        # this must also run after the legacy session_*.json write.)
        try:
            _sync_save_buttons(); _sync_load_button(); _relabel_pressure_cb()
        except NameError:
            pass

    def _load_session():
        """Restore a saved session JSON: reload its spectrum (if named + present), then apply the
        snapshot via _recall_snapshot. Inputs/names still restore even if the spectrum is gone."""
        import json
        # Unlike the other entry points, this one cannot know WHICH guard applies until the session
        # file has been read (its saved spectrum may be in this folder or another), so the choice is
        # made below, once _mp is known. Reading the file first costs nothing and asking nothing yet
        # means a Cancel never comes after a needless dialog.
        fp = filedialog.askopenfilename(
            title='Load session', initialdir=str(_resolve_gui_csv_dir(args)),
            filetypes=[('Session JSON', '*.json'), ('All files', '*.*')])
        if not fp:
            return
        try:
            with open(fp, 'r', encoding='utf-8') as f:
                snap = json.load(f)
        except Exception as e:
            status.config(text=f'Load session failed: {e}', foreground='red')
            return
        # Re-load the saved spectrum first (so the channels exist for the notch restore) when it's
        # different from the current one and still on disk. Missing spectrum → inputs still apply.
        _mp = snap.get('measured_path') or ''
        _note = ''
        # ONE guard, picked by what this session load actually replaces: a spectrum in another folder
        # is a series switch (only the JSON question matters — the in-memory series is discarded
        # either way), anything else just overwrites the inputs of the point we're on.
        _switches = bool(_mp) and Path(_mp).is_file() and active_series['id'] is not None \
            and _series_id_for(_mp) != active_series['id']
        if _switches:
            if not _confirm_leave_series(_mp):
                return
        elif not _confirm_leave_point():
            return
        if _mp and Path(_mp) != (state.get('measured_path') or Path('')) :
            if Path(_mp).is_file():
                _nav_busy['v'] = True
                try:
                    _load_into_state(_mp)
                finally:
                    _nav_busy['v'] = False
            else:
                _note = ' (saved spectrum not found — inputs only)'
        _recall_snapshot(snap)
        status.config(text=f'Loaded session {Path(fp).name}{_note}', foreground='darkgreen')

    def _export_cleaned_spectrum():
        """Write the current notch/low-pass-cleaned spectrum (I_notch_1x, the crimson
        'FFT filtered' Row-0 curve) per channel to a CSV — the GUI equivalent of the batch
        Background_notch / Sample_notch / Absorbance_notch columns."""
        chan = state.get('chan') or {}
        path = state.get('measured_path')
        if not chan or path is None:
            status.config(text='Load a spectrum before exporting the cleaned spectrum.',
                          foreground='red')
            return
        cols = {}
        wl_ref = None
        for label in ('Background', 'Sample'):
            ch = chan.get(label)
            fi = ch.get('fft_info') if ch else None
            _ic = fi.get('I_notch_1x') if fi else None
            if ch is not None and _ic is not None:
                wl_ref = ch['wl'] if wl_ref is None else wl_ref
                cols[f'{label}_notch'] = np.asarray(_ic)
        if wl_ref is None or not cols:
            status.config(text='No cleaned spectrum yet — check that a fringe was detected.',
                          foreground='gray')
            return
        d = _resolve_gui_csv_dir(args)
        try:
            d.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            dfc = pd.DataFrame({'Wavenumber_cm': 1e7 / np.asarray(wl_ref)})
            for k, v in cols.items():
                dfc[k] = pd.Series(v)
            if 'Background_notch' in dfc and 'Sample_notch' in dfc:
                with np.errstate(divide='ignore', invalid='ignore'):
                    _absn = np.log10(dfc['Background_notch'] / dfc['Sample_notch'])
                dfc['Absorbance_notch'] = _absn.replace([np.inf, -np.inf], np.nan)
            fpath = d / f'cleaned_spectrum_{Path(path).stem}_{stamp}.csv'
            dfc.to_csv(str(fpath), index=False)
            status.config(text=f'Exported cleaned spectrum → {fpath.name}', foreground='darkgreen')
            print(f'--FFT-GUI: wrote {fpath}')
        except Exception as e:
            status.config(text=f'Export cleaned spectrum failed: {e}', foreground='red')

    def _recompute_fits():
        status.config(text='Computing fits…', foreground='navy')
        root.update_idletasks()
        show_tiers_var.set(True)     # computing fits shows the tiered view; set BEFORE the redraws
        _sync_tiers_button()
        for lab in ('Background', 'Sample'):
            if (state.get('chan') or {}).get(lab):
                _redraw_row0(lab, run_fits=True)
        _update()   # repaint the left FFT panels so the residual FFTs (need the fit) appear
        _refresh_notch_list()
        _record_fit_history()
        canvas.draw_idle()
        status.config(text='Fits computed.', foreground='darkgreen')

    def _export_notches():
        chan = state.get('chan') or {}
        path = state.get('measured_path')
        if not chan or path is None:
            status.config(text='Load a spectrum before exporting notches.', foreground='red')
            return
        stem = Path(path).stem
        d = _resolve_gui_csv_dir(args)
        try:
            d.mkdir(parents=True, exist_ok=True)
            fpath = d / 'notch_overrides.csv'
            if fpath.exists():
                old = pd.read_csv(fpath)
                old = old[old['stem'].astype(str) != stem]
            else:
                old = pd.DataFrame(columns=['stem', 'channel', 'nt_um', 'is_fundamental'])
            rows = []
            for label, ch in chan.items():
                if not ch['default_centers']:
                    continue
                fund_key = _fund_key(ch)
                _w = ch.get('widths', {})
                for c in sorted(_active_centers(ch)):
                    rows.append({'stem': stem, 'channel': label,
                                 'nt_um': round(c / 1000.0, 4),
                                 'is_fundamental': int(_ckey(c) == fund_key),
                                 'halfwidth_um': round(_w.get(_ckey(c), NOTCH_HALFWIDTH_UM), 2)})
            out_df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
            out_df.to_csv(fpath, index=False)
            status.config(text=f'Exported notches → {fpath.name}', foreground='darkgreen')
            print(f'--FFT-GUI: wrote {fpath}')
        except Exception as e:
            status.config(text=f'Export failed: {e}', foreground='red')

    def _clear_notches_for(label):
        # Clear one channel's notches, KEEPING the fundamental: remove every harmonic/manual notch
        # (mark 'removed', drop the manual centers) but leave the fundamental in the list — just
        # DESELECT it (untick), so it's still there to re-enable. Does NOT touch the saved
        # notch_overrides.csv (that's 'Delete notches file').
        ch = (state.get('chan') or {}).get(label)
        if not ch:
            status.config(text=f'No {label} data loaded.', foreground='red')
            return
        _defaults = list(ch.get('default_centers', []))
        _fund = _ckey(_defaults[0]) if _defaults else None
        _keys = {_ckey(c) for c in _defaults + list(ch.get('user_centers', []))}
        _keys.discard(_fund)                                   # keep the fundamental
        ch.setdefault('removed', set()).update(_keys)
        ch['user_centers'] = [c for c in ch.get('user_centers', []) if _ckey(c) == _fund]
        if _fund is not None:
            ch.setdefault('deselected', set()).add(_fund)     # untick the fundamental
        _redraw_all(preserve_view=True)
        status.config(text=f'Cleared {label} live notches.', foreground='darkgreen')

    def _clear_notches():
        # Delete the saved override (row) for the current spectrum from notch_overrides.csv;
        # if that empties the file, remove it. Does not change the live notch selections.
        path = state.get('measured_path')
        if path is None:
            status.config(text='Load a spectrum first.', foreground='red')
            return
        stem = Path(path).stem
        fpath = _resolve_gui_csv_dir(args) / 'notch_overrides.csv'
        if not fpath.is_file():
            status.config(text='No notch_overrides.csv to clear.', foreground='gray')
            return
        try:
            df = pd.read_csv(fpath)
            kept = df[df['stem'].astype(str) != stem]
            if len(kept) == len(df):
                status.config(text=f'No saved override for {stem}.', foreground='gray')
                return
            if len(kept) == 0:
                fpath.unlink()
                status.config(text=f'Cleared override; removed {fpath.name}.', foreground='darkgreen')
            else:
                kept.to_csv(fpath, index=False)
                status.config(text=f'Cleared saved override for {stem}.', foreground='darkgreen')
            print(f'--FFT-GUI: cleared notch override for {stem}')
        except Exception as e:
            status.config(text=f'Clear failed: {e}', foreground='red')

    # Star-drag comes first (sets _drag on press); the notch click handler bails when the
    # press is on a ★ or when a drag just moved one.
    canvas.mpl_connect('button_press_event', _on_press)
    canvas.mpl_connect('motion_notify_event', _on_motion)
    canvas.mpl_connect('button_release_event', _on_release)
    canvas.mpl_connect('button_press_event', _on_fft_click)
    canvas.mpl_connect('button_press_event', _on_fft_rclick)   # right-click → assign fundamental

    def _attach_tooltip(widget, text):
        """Minimal hover tooltip: a borderless Toplevel on <Enter>, hidden on <Leave>. `text` may be
        a plain string (static) OR a zero-arg callable resolved at hover time (dynamic) — the callable
        form lets a tooltip reflect live state (e.g. neighbour-pressure hints). A resolved text that is
        empty/None suppresses the popup, so a dynamic tooltip simply doesn't appear when there's nothing
        to show."""
        _tip = {'win': None}
        def _show(_e=None):
            if _tip['win'] is not None:
                return
            try:
                _txt = text() if callable(text) else text
                if not _txt:
                    return                       # nothing to show (e.g. no neighbour hint yet)
                _x = widget.winfo_rootx() + 18
                _y = widget.winfo_rooty() + widget.winfo_height() + 3
                _tw = tk.Toplevel(widget)
                _tw.wm_overrideredirect(True)
                _tw.wm_geometry(f'+{_x}+{_y}')
                tk.Label(_tw, text=_txt, justify='left', background='#ffffe0',
                         relief='solid', borderwidth=1, wraplength=330,
                         font=('TkDefaultFont', 8)).pack(ipadx=3, ipady=2)
                _tip['win'] = _tw
            except Exception:
                _tip['win'] = None
        def _hide(_e=None):
            if _tip['win'] is not None:
                _tip['win'].destroy(); _tip['win'] = None
        widget.bind('<Enter>', _show)
        widget.bind('<Leave>', _hide)

    def _show_model_info(select=None):
        """Index-model window: one tab per material with equations, constants and references.

        Content comes from _MODEL_DOCS (the same source as the hover tooltips), so what is
        shown always matches the constants the models use. `select` optionally names the tab
        to raise first; the default shows the first tab.
        """
        win = tk.Toplevel(root)
        win.title('Refractive index models')
        win.geometry('720x560')
        nb = ttk.Notebook(win)
        nb.pack(fill='both', expand=True, padx=6, pady=6)
        _tabs = [
            ('diamond', 'Diamond (anvils)', _format_model_doc('diamond', full=True)),
            ('Ar',      'Argon (medium)',   _format_model_doc('Ar', full=True)),
            ('ArChen',  'Ar — ArChen',      _format_model_doc('ArChen', full=True)),
            ('ArChenD', 'Ar — ArChenD',     _format_model_doc('ArChenD', full=True)),
        ]
        for key, label, body in _tabs:
            frame = ttk.Frame(nb)
            nb.add(frame, text=label)
            txt = tk.Text(frame, wrap='none', font=('TkFixedFont', 9),
                          borderwidth=0, highlightthickness=0)
            ysb = ttk.Scrollbar(frame, orient='vertical', command=txt.yview)
            xsb = ttk.Scrollbar(frame, orient='horizontal', command=txt.xview)
            txt.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
            ysb.pack(side='right', fill='y'); xsb.pack(side='bottom', fill='x')
            txt.pack(side='left', fill='both', expand=True)
            txt.insert('1.0', body)
            txt.config(state='disabled')       # read-only, still selectable/copyable
            if key == select:
                nb.select(frame)
        ttk.Button(win, text='Close', command=win.destroy).pack(pady=(0, 6))

    # Attach the pressure→n tooltips now that _attach_tooltip exists (the P→n row was built
    # earlier, above the n_diamond field).
    _attach_tooltip(_dp_btn, _dp_tip)
    _attach_tooltip(_dp_def, _dp_def_tip)
    _attach_tooltip(_layer2_cb, _layer2_tip)

    # Neighbour-pressure "[below – above]" range as a DYNAMIC hover tooltip on the matching input
    # spinbox (replaces the old grey inline label beside the solved values). Each tooltip reads its
    # solved_hint_vars StringVar live (kept current by _refresh_neighbor_hints), so it reflects the
    # recorded neighbours at hover time. Empty hint → no popup (handled by _attach_tooltip).
    for _sk, _fk in _solved_layout:
        if _sk not in solved_hint_vars:
            continue
        _sb_hint = num_spins.get(_fk)
        if _sb_hint is None:
            continue
        def _hint_txt(_k=_sk):
            _v = solved_hint_vars[_k].get()
            return (f'Recorded neighbours ({_solved_disp[_k]}): {_v}\n'
                    '[nearest lower-pressure point – nearest higher-pressure point]') if _v else ''
        _attach_tooltip(_sb_hint, _hint_txt)

    # tₘ shares the d₂ row but is NOT d₂ — spell that out on the solved cell itself. (Attached to
    # the column-2 cell, not to the d₂ spinbox, which already carries the neighbour hint above.)
    # The cell frame is fully covered by its child labels, which swallow <Enter>/<Leave>, so bind
    # the children too — otherwise the tooltip never fires over the visible text.
    _tm_cell = _solved_cells.get('t_layer2')
    if _tm_cell is not None:
        _tm_tip = ('Total medium thickness, d₁ + d₂ (both layers combined) — NOT d₂ alone, '
                   'despite sharing this row.\n'
                   'The three assigned peaks constrain only the sum: both medium optical paths '
                   '(whole-cell and medium etalon) cross the entire stack, so the lower/upper '
                   'split is degenerate and neither d₁ nor d₂ can be recovered from the peak solve.')
        for _w in (_tm_cell, *_tm_cell.winfo_children()):
            _attach_tooltip(_w, _tm_tip)
    # Descriptions for the other solved-value cells (same bind-children idiom as t_layer2 above).
    _solved_tips = {
        'n_s': ('Sample refractive index, solved as n_s = A / t_s from the Sample peak A = n_s·t_s '
                'and the solved sample thickness t_s. Clamped to ≥ 1 (conserving A) if the solve '
                'would drive it below.'),
        't_s': ('Sample thickness t_s = L − (d₁+d₂): the whole gap minus the total medium layer. '
                'Clamped to ≥ 0 if the medium layer would exceed the gap.'),
        'L':   ('Whole-gap thickness L = d₁ + t_s + d₂, solved from the medium etalon peak '
                'iii = n_medium·L. Shown on the d₁ row and present whether or not a Layer 2 exists; '
                'with none it must equal t_s + (d₁+d₂), a self-consistency check on the picks.'),
    }
    for _sk, _tip in _solved_tips.items():
        _c = _solved_cells.get(_sk)
        if _c is not None:
            for _w in (_c, *_c.winfo_children()):
                _attach_tooltip(_w, _tip)

    def _toggle_band_floor():
        global BAND_RES_FLOOR
        BAND_RES_FLOOR = bool(band_floor_var.get())
        _recompute_fits()   # refresh the band-integral overlay/label/multiscale with the new band

    def _refine_n_diamond():
        """Calc n: set every pressure-dependent index from the entered pressure.

        Always sets n (anvils) from the diamond single-oscillator EOS (independent of the batch
        DIAMOND_PRESSURE_GPA global). Additionally sets n (medium) from that medium's model when
        one is chosen in the Materials dropdown; on 'Other' the medium field is the user's and is
        left untouched. Both are evaluated at the fringe-window centre wavelength.
        """
        try:
            P = float(diamond_p_var.get())
        except (ValueError, tk.TclError):
            status.config(text='Enter a pressure (GPa).', foreground='red')
            return
        if P < 0:
            status.config(text='Pressure must be ≥ 0 GPa.', foreground='red')
            return
        wl_rep = 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)   # fringe-window centre
        n_rep = float(_n_diamond_oscillator(wl_rep, P))
        num_vars['n_diamond'].set(f'{n_rep:.4f}')
        # Layer 2 too when it is present and model-driven. quiet=True so this function owns
        # the status line and can report both indices in one message; redraw=False so _update() runs
        # once below.
        _med_name = layer2_model_var.get()
        _med_done = _apply_layer2_auto(redraw=False, quiet=True)
        # Medium too when it is model-driven. It rides along silently — the status line below reports
        # anvils/layer2, and the medium field shows its own value.
        _apply_medium_auto(redraw=False, quiet=True)
        if _med_done:
            _n_med = num_vars['n_layer2'].get()
            _sub = ' (sub-solid ramp)' if _med_name == 'Ar' and P < _AR_P_MIN else ''
            status.config(
                text=f'n anvils ← {n_rep:.4f}, n {_med_name} ← {_n_med} '
                     f'@ {P:g} GPa, {wl_rep:.0f} nm{_sub}', foreground='darkgreen')
        else:
            status.config(text=f'n anvils ← {n_rep:.4f} @ {P:g} GPa, {wl_rep:.0f} nm',
                          foreground='darkgreen')
        _update()

    def _layer2_n_at(P_gpa):
        """n for the selected layer2 material at pressure P, or None when no model applies."""
        func = _MEDIUM_N_OF_P.get(layer2_model_var.get())
        if func is None or P_gpa is None or P_gpa < 0:
            return None
        try:
            return float(func(P_gpa, 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)))
        except Exception as e:
            print(f'--FFT-GUI: layer2 n(P) model failed: {e}')
            return None

    def _apply_layer2_auto(*, redraw=True, quiet=False):
        """Recompute `n layer2` from the current pressure for the selected layer2 model.

        No-op unless Layer 2 is present AND a model is chosen (the dropdown is not
        'Other'). Returns True if the field was written. Reads the pressure from diamond_p_var,
        which _load_into_state pre-fills from the filename.
        """
        if not layer2_present.get() or layer2_model_var.get() not in _MEDIUM_N_OF_P:
            return False
        try:
            P = float(diamond_p_var.get())
        except (ValueError, tk.TclError):
            if not quiet:
                status.config(text='Layer 2 auto: no pressure for this spectrum.',
                              foreground='red')
            return False
        n_l2 = _layer2_n_at(P)
        if n_l2 is None:
            if not quiet:
                status.config(text=f'Layer 2 auto: no n(P) for {layer2_model_var.get()} '
                                   f'at {P:g} GPa.', foreground='red')
            return False
        num_vars['n_layer2'].set(f'{n_l2:.4f}')
        if not quiet:
            _thr = _MEDIUM_SUBSOLID_P.get(layer2_model_var.get())
            _sub = ' (sub-solid ramp)' if _thr is not None and P < _thr else ''
            status.config(text=f'n {layer2_model_var.get()} (layer2) ← {n_l2:.4f} @ {P:g} GPa{_sub}',
                          foreground='darkgreen')
        if redraw:
            _update()
        return True

    def _sync_layer2_lock():
        """Grey/ungrey the Layer 2 name entry and the n layer2 spinbox.

        A modelled layer2 material owns both (the dropdown supplies the name, the model the
        index), so both are read-only; 'Other' hands them back to the user. But when Layer 2 is not
        PRESENT at all, both stay disabled regardless of the model — otherwise an 'Other' model would
        re-enable (un-grey) the fields of an absent layer2 (they'd load black despite the unticked
        box, since this runs after _sync_layer2 during the initial load)."""
        modelled = layer2_model_var.get() in _MEDIUM_N_OF_P
        st = 'disabled' if (modelled or not layer2_present.get()) else 'normal'
        sb = num_spins.get('n_layer2')
        if sb is not None:
            sb.config(state=st)
        _layer2_entry.config(state=st)

    def _on_layer2_model_change():
        """Dropdown changed: sync the name, relock the fields, apply the model (or release)."""
        sel = layer2_model_var.get()
        if sel in _MEDIUM_N_OF_P:
            # The dropdown names the material too, so plot labels/readouts follow the choice.
            name_vars['layer2_name'].set(sel)
        elif name_vars['layer2_name'].get() in _MEDIUM_N_OF_P:
            # Leaving a modelled medium for 'Other': the name field is now the user's, so clear it
            # rather than leave it asserting a material whose model no longer drives n. Blank (not
            # 'medium') so it reads as "unset" and _remember_materials stores exactly that.
            name_vars['layer2_name'].set('')
        _sync_layer2_lock()
        _remember_materials()
        if not _apply_layer2_auto():
            _update()

    # ---- Medium equivalents of the three layer2 helpers above -----------------------------
    # The Medium (outer material) is specified exactly like Layer 2: same n(P) registry, same
    # 'Other' manual override, same field locking. Only the target var/field differ. The Medium is
    # always present, so (unlike Layer 2) its auto-apply is not gated on a checkbox.
    def _apply_medium_auto(*, redraw=True, quiet=False):
        """Recompute `n medium` from the current pressure for the selected medium model.
        No-op unless a modelled material is chosen (the dropdown is not 'Other')."""
        if medium_model_var.get() not in _MEDIUM_N_OF_P:
            return False
        try:
            P = float(diamond_p_var.get())
        except (ValueError, tk.TclError):
            if not quiet:
                status.config(text='Medium auto: no pressure for this spectrum.',
                              foreground='red')
            return False
        func = _MEDIUM_N_OF_P.get(medium_model_var.get())
        try:
            n_medium = float(func(P, 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)))
        except Exception as e:
            print(f'--FFT-GUI: medium n(P) model failed: {e}')
            if not quiet:
                status.config(text=f'Medium auto: no n(P) for {medium_model_var.get()} '
                                   f'at {P:g} GPa.', foreground='red')
            return False
        num_vars['n_medium'].set(f'{n_medium:.4f}')
        if not quiet:
            status.config(text=f'n {medium_model_var.get()} (medium) ← {n_medium:.4f} @ {P:g} GPa',
                          foreground='darkgreen')
        if redraw:
            _update()
        return True

    def _sync_medium_lock():
        """A modelled medium owns its name and index, so both are read-only; 'Other' hands
        them back. The Medium row is always shown, so this is not gated on the Layer 2 checkbox."""
        modelled = medium_model_var.get() in _MEDIUM_N_OF_P
        st = 'disabled' if modelled else 'normal'
        sb = num_spins.get('n_medium')
        if sb is not None:
            sb.config(state=st)
        medium_entry.config(state=st)

    def _on_medium_model_change():
        """Medium dropdown changed: sync the name, relock, apply the model (or release)."""
        sel = medium_model_var.get()
        if sel in _MEDIUM_N_OF_P:
            name_vars['medium_name'].set(sel)
        elif name_vars['medium_name'].get() in _MEDIUM_N_OF_P:
            name_vars['medium_name'].set('')
        _sync_medium_lock()
        _remember_materials()
        if not _apply_medium_auto():
            _update()

    # ---- Series-scoped material memory (the SEED/default) ------------------------------
    # Material identities (names, the medium model, the Layer 2 flag) are remembered as a
    # series-wide DEFAULT — the starting point applied on every load, no "Record point" needed.
    # It is only the seed: a recorded point's OWN medium/layer2 is stored on its row and can
    # differ per pressure (e.g. Ar → air after a leak); the seed does not override that.
    # Session-scoped: held in active_series['materials'], cleared on series switch, written to the
    # continuity JSON as the top-level 'materials' block (per-point rows carry the recorded media).
    # Re-entrancy guard for programmatic writes during a load/restore. The material name
    # StringVars are write-traced to _remember_materials, so a defaults/seed restore would
    # otherwise capture those transient per-point values and clobber the series' remembered
    # materials — the set it is meant to override. The series' materials are re-applied
    # deliberately once the load settles.
    _loading_busy = {'v': False}

    def _remember_materials(*_):
        """Capture the current material identities as this series' defaults."""
        if _loading_busy['v']:
            return
        active_series['materials'] = {
            'names': {k: v.get() for k, v in name_vars.items()},
            'layer2_model': layer2_model_var.get(),
            'layer2': bool(layer2_present.get()),
            'medium_model': medium_model_var.get(),
            'rect_fit_mode': rect_fit_mode_var.get(),
        }

    def _apply_remembered_materials():
        """Re-apply this series' remembered materials. Returns True if anything was applied."""
        mem = active_series.get('materials')
        if not mem:
            return False
        _loading_busy['v'] = True
        try:
            for k, v in (mem.get('names') or {}).items():
                if k in name_vars:
                    name_vars[k].set(v)
            _mm = mem.get('layer2_model', _MEDIUM_MANUAL)
            layer2_model_var.set(_mm if _mm in _MEDIUM_N_OF_P else _MEDIUM_MANUAL)
            # medium_model BEFORE layer2_present: writing layer2_present fires the _sync_layer2 trace, which
            # locks the layer2 fields according to the model. Setting the model second would
            # lock them against the previous series' choice.
            _bm = mem.get('medium_model', _MEDIUM_MANUAL)
            medium_model_var.set(_bm if _bm in _MEDIUM_N_OF_P else _MEDIUM_MANUAL)
            layer2_present.set(bool(mem.get('layer2', False)))
            _rfm = mem.get('rect_fit_mode', 'peak')
            rect_fit_mode_var.set(_rfm if _rfm in ('peak', 'shoulder') else 'peak')
        finally:
            _loading_busy['v'] = False
        return True

    # Editing any material name updates the series memory immediately (write-through), so the
    # choice survives every later pressure step without an explicit commit.
    for _mk, _mv in name_vars.items():
        _mv.trace_add('write', _remember_materials)
    layer2_present.trace_add('write', _remember_materials)
    medium_model_var.trace_add('write', _remember_materials)
    # Rectangle fit-mode: write through to the series seed AND re-fit live (it changes the Sample
    # fit strategy). Guarded by _loading_busy inside _remember_materials; _update re-runs the fit.
    rect_fit_mode_var.trace_add('write', _remember_materials)
    rect_fit_mode_var.trace_add('write', lambda *_a: (None if _loading_busy['v'] else _update()))
    # Symmetric with medium_model_var: a programmatic layer2_model_var.set() outside _loading_busy
    # writes through to the series seed too. Redundant with the ComboboxSelected → _remember path
    # for user edits (both idempotent, guarded), but keeps medium and layer2 parallel.
    layer2_model_var.trace_add('write', _remember_materials)


    r = _row

    def _button_group(title, ncols=2, pady=(2, 2)):
        """A full-width LabelFrame whose `ncols` columns are exactly equal.

        uniform= (not bare weight=) is what equalizes them: weight alone shares only the SURPLUS
        width, so a wide label or one-sided padding skews the split. Buttons gridded into these
        columns take a plain symmetric padx=2 — a one-sided padx=(4, 0) is deducted from that
        button's own cell and leaves it narrower than its partner. _SASH_X is picked so the inner
        width divides evenly by both 2 and 3, so equal columns give pixel-equal buttons.
        """
        nonlocal r
        grp = ttk.LabelFrame(left, text=title, padding=4)
        grp.grid(row=r, column=0, columnspan=3, sticky='ew', pady=pady); r += 1
        for _c in range(ncols):
            grp.columnconfigure(_c, weight=1, uniform=f'g{id(grp)}')
        return grp

    # ---- Session: load spectra + save/restore the whole working state (inputs, names, notches) ----
    _sess_grp = _button_group('Session', pady=(8, 2))
    # Parent-directory browse: load a folder of data-series subfolders, then step ◀ ▶ between them.
    # Shares row 0 with 'Load raw spectra…' (parent left, raw right), one grid column each.
    _b_loadparent = ttk.Button(_sess_grp, text='Load parent folder…', command=_load_parent)
    _b_loadparent.grid(row=0, column=0, sticky='ew', padx=2, pady=1)
    _b_loadraw = ttk.Button(_sess_grp, text='Load raw spectra…', command=_load)
    _b_loadraw.grid(row=0, column=1, sticky='ew', padx=2, pady=1)
    # ◀ [series dropdown] ▶ : arrows step between series folders; the dropdown jumps directly to any
    # one. Pack arrows first (◀ left, ▶ right) so they keep their fixed width and the read-only
    # combobox fills the middle (mirrors the Pressure-point row). Created here (not re-parented via
    # in_=) so it's a genuine child of _navrow.
    _navrow = ttk.Frame(_sess_grp)
    _navrow.grid(row=1, column=0, columnspan=2, sticky='ew', pady=(0, 2))
    _b_sprev = ttk.Button(_navrow, text='◀', width=3, command=_series_prev)
    _b_sprev.pack(side='left')
    _b_snext = ttk.Button(_navrow, text='▶', width=3, command=_series_next)
    _b_snext.pack(side='right')
    series_cb = ttk.Combobox(_navrow, textvariable=_series_nav_var, state='readonly', width=14)
    series_cb.pack(side='left', fill='x', expand=True, padx=4)
    series_cb.bind('<<ComboboxSelected>>', _on_series_cb)
    _series_nav_btns['prev'] = _b_sprev
    _series_nav_btns['next'] = _b_snext
    _update_series_nav_ui()   # populate the dropdown + disabled arrows (empty until a parent loads)
    # Active data series (= source folder of the loaded spectrum). Set on folder switch.
    ttk.Label(_sess_grp, textvariable=_series_lbl_var, foreground='navy').grid(
        row=2, column=0, columnspan=2, sticky='w', pady=(1, 2))
    # Explicit widths sized to the LONGEST caption these two ever show ('Load session ✓' = 14 chars).
    # Without them the ✓ grows _b_sload's REQUESTED width, and because _sess_grp's two columns are
    # uniform= (forced equal), that request widens BOTH columns and reflows the whole Session group
    # the moment the series becomes fully saved. Same fix as _b_res's width=12 below.
    _b_ssave = ttk.Button(_sess_grp, text='Save session', width=14, command=_save_session)
    _b_ssave.grid(row=3, column=0, sticky='ew', padx=2, pady=1)
    _b_sload = ttk.Button(_sess_grp, text='Load session', width=14, command=_load_session)
    _b_sload.grid(row=3, column=1, sticky='ew', padx=2, pady=1)
    _attach_tooltip(_b_loadraw, 'Load a *_absorbance.csv spectrum (and populate the pressure-point '
                                'dropdown with its sibling spectra). The folder becomes the active '
                                'data series; if it has a saved series_continuity.json you are asked '
                                'whether to load its recorded points + remembered inputs.')
    _attach_tooltip(_b_loadparent,
        'Load a folder that CONTAINS several data-series subfolders. Use the dropdown to jump to any '
        'one, or ◀ ▶ to step between them; each loads its lowest-pressure spectrum. (Switching a '
        'series still prompts to save/load that folder’s continuity.)')
    _attach_tooltip(_b_sprev, 'Previous data-series subfolder under the loaded parent.')
    _attach_tooltip(_b_snext, 'Next data-series subfolder under the loaded parent.')
    _attach_tooltip(series_cb, 'The data-series subfolders under the loaded parent — pick one to jump '
                               'directly to it (each loads its lowest-pressure spectrum).')
    # Dynamic (callable) tooltip: lists what a save would actually change, so the pending-work can be
    # inspected on hover WITHOUT having to trigger the switch-series prompt to find out.
    def _ssave_tip():
        _base = ('Save all inputs, material names, and notch settings (+ the loaded spectrum path) '
                 'to a session JSON, AND write the active series’ continuity (recorded points + '
                 'remembered inputs) to <folder>/series_continuity.json.\n')
        _why = _series_diff()
        if not _why:
            return _base + ('\nGREY caption: a save would write nothing new — this series’ '
                            'continuity JSON already matches memory. (The timestamped session JSON '
                            'is still written if you click.)')
        _ls = '\n'.join(f'  • {w}' for w in _why[:8])
        if len(_why) > 8:
            _ls += f'\n  • …and {len(_why) - 8} more'
        return _base + f'\nNot yet in series_continuity.json:\n{_ls}'
    _attach_tooltip(_b_ssave, _ssave_tip)
    _attach_tooltip(_b_sload,
        'Restore a saved session: reloads its spectrum (if found) and applies its inputs + notch '
        'settings.\n'
        'When this button reads a green "Load session ✓", this SERIES is fully persisted — its '
        'series_continuity.json holds exactly what is in memory, so nothing would be lost by '
        'reloading. Plain black (no ✓) means something is not on disk: a plotted point, a dropped '
        'point, or un-plotted edits at the current pressure. Unlike "Results plot ✓" (which tracks '
        'the loaded point only) this mark is series-wide.')
    _attach_tooltip(_reset_btn, 'Restore all inputs to their defaults AND remove the current '
                                'pressure point from this series’ Results plot. (Also available '
                                'by right-clicking a point on the Results plot.)')
    ttk.Label(left, text='Pressure point:').grid(row=r, column=0, columnspan=3, sticky='w'); r += 1
    # ◀ combobox ▶ : arrows step through the current series' pressure points. Pack arrows first
    # (◀ left, ▶ right) so the combobox fills the middle and the arrows keep their fixed width.
    _prow = ttk.Frame(left)
    _prow.grid(row=r, column=0, columnspan=3, sticky='ew', pady=1); r += 1
    _b_pprev = ttk.Button(_prow, text='◀', width=3, command=_pressure_prev)
    _b_pprev.pack(side='left')
    _b_pnext = ttk.Button(_prow, text='▶', width=3, command=_pressure_next)
    _b_pnext.pack(side='right')
    # Create the dropdown as a child of _prow (not re-parented via in_=, which is unreliable for a
    # sibling frame) so ◀ [menu] ▶ share one row and the menu stays visible + selectable.
    pressure_cb = ttk.Combobox(_prow, textvariable=pressure_var, state='readonly', width=14)
    pressure_cb.pack(side='left', fill='x', expand=True, padx=4)
    pressure_cb.bind('<<ComboboxSelected>>', _on_pressure)
    _pressure_nav_btns['prev'] = _b_pprev
    _pressure_nav_btns['next'] = _b_pnext
    _attach_tooltip(_b_pprev, 'Previous pressure point in this series (lower pressure).')
    _attach_tooltip(_b_pnext, 'Next pressure point in this series (higher pressure).')
    _attach_tooltip(pressure_cb,
        'The pressure points (spectra) in this data series. Each entry carries its state in this '
        'folder’s series_continuity.json:\n'
        '  • "12.4 GPa ✓" — saved to the JSON, and it still matches what is in memory.\n'
        '  • "12.4 GPa •" — in the JSON, but it has changed since: either the plotted point differs '
        'from the saved copy, or (for the pressure loaded right now) there are edits that "Plot '
        'point" has not committed yet.\n'
        '  • "12.4 GPa" (no mark) — not in the JSON at all; "Save session" would add it.\n'
        'Leaving a point with un-plotted changes asks whether to plot it first, and lists exactly '
        'which fields changed — so a "•" you did not expect can be traced to the field holding it.')
    _update_pressure_nav_ui()   # initial arrow-enable state (disabled until spectra load)

    # ---- Peak-solve actions: (re-)find + assign the fringe peaks, solve n/t from their optical
    # paths (pure peak-position geometry — no intensity fit) and record the solved series. These
    # act on the Refractive Indices & Thicknesses section, so they sit directly under its Total
    # row (at _nt_btn_row, reserved there) rather than in a titled group of their own.
    # Own frame with its own uniform 3-column grid: `left`'s columns are NOT equal (col 0 is the
    # unweighted label column), so gridding the buttons straight into them would size them
    # unequally.
    _nt_btns = ttk.Frame(left)
    _nt_btns.grid(row=_nt_btn_row, column=0, columnspan=3, sticky='ew', pady=(4, 2))
    for _c in range(3):
        _nt_btns.columnconfigure(_c, weight=1, uniform='ntb')

    # Fit-peaks row: two glyph-labelled buttons that BOTH choose the Sample fit strategy AND run
    # detect+apply in one click. 'Distinct' (mode='peak') fits the rectangle and sample-diamond as
    # separate peaks; 'Shared' (mode='shoulder') fits the rectangle as a shoulder on the sample-
    # diamond's hump. Each button's icon shows the three role glyphs; on 'Shared' the sample-diamond
    # and rectangle abut (no gap) to signal they share one fit. Replaces the old radiobuttons + the
    # separate 'Detect & apply' button (that action is now folded into these two).
    def _fit_peaks(mode):
        rect_fit_mode_var.set(mode)     # trace re-fits live, but _redetect_and_apply is explicit
        _redetect_and_apply()

    # ONE compact row: the two icon-only Fit-peaks buttons on the left, a thin vertical separator,
    # then the Plot-point + Results-plot action buttons. Icon-only keeps the fit buttons narrow; the
    # separator groups them apart from the plotting actions. All packed (not gridded) so each stays
    # as narrow as its content.
    _fit_row = ttk.Frame(_nt_btns)
    _fit_row.grid(row=0, column=0, columnspan=3, sticky='w', padx=2, pady=(0, 2))
    # The full explanation lives on the 'Fit peaks:' LABEL tooltip; each button gets a short,
    # mode-specific tip so the two buttons no longer share identical hover text.
    _fit_lbl = ttk.Label(_fit_row, text='Fit peaks:')
    _fit_lbl.pack(side='left', padx=(0, 3))
    _ico_distinct = _fit_mode_icon(shared=False)
    _b_distinct = ttk.Button(_fit_row, image=_ico_distinct, width=1,
                             command=lambda: _fit_peaks('peak'))
    _b_distinct.image = _ico_distinct
    _b_distinct.pack(side='left', padx=1)
    _ico_shared = _fit_mode_icon(shared=True)
    _b_shared = ttk.Button(_fit_row, image=_ico_shared, width=1,
                           command=lambda: _fit_peaks('shoulder'))
    _b_shared.image = _ico_shared
    _b_shared.pack(side='left', padx=1)
    _fit_tip = ('Each button detects all peaks and applies the solved n_s / t_s / d₂ to the inputs\n'
                'in one click — the two just differ in how the sample rectangle is fit (see each\n'
                'button\'s own tooltip, and View ▸ Info for the full method).\n'
                'Which peak/shoulder a marker lands on is steered by its model stem: nudge a stem\n'
                '(edit the inputs, or drag a glyph, then re-fit) to move it. The chosen mode is\n'
                'series-wide and saved with the session.')
    _attach_tooltip(_fit_lbl, _fit_tip)
    _attach_tooltip(_b_distinct, 'Distinct: fit the sample rectangle and sample-diamond as SEPARATE '
                                 'peaks (each at its own stem), then detect all + apply.')
    _attach_tooltip(_b_shared, 'Shared: fit the sample rectangle as a SHOULDER on the sample-'
                               'diamond\'s peak (one joint hump), then detect all + apply.')
    # Thin vertical bar separating the fit buttons from the plot actions.
    ttk.Separator(_fit_row, orient='vertical').pack(side='left', fill='y', padx=6, pady=1)
    # Recorded state is shown on the Plot-point/Results button caption: it gains a ✓ and turns
    # green. ttk's Button.label is a Tk-drawn text element on every theme here (vista included), so
    # a Style foreground genuinely applies — no separate indicator widget needed.
    _res_style = ttk.Style()
    _res_style.configure('Recorded.TButton', foreground='#0a7d0a')
    # map() as well as configure(): several themes re-assert the default foreground per widget
    # state, which would override the plain configure() on hover/active.
    _res_style.map('Recorded.TButton', foreground=[('!disabled', '#0a7d0a')])
    # Nothing-to-save state: the caption text greys out but the button stays fully ENABLED —
    # deliberately NOT state(['disabled']), which would also kill the button's tooltip and hover
    # feedback. Clicking a greyed button is a harmless no-op (or just re-writes an identical file).
    # Same configure()+map() pair as Recorded.TButton, for the same reason: several ttk themes
    # re-assert the default foreground per widget state and would repaint the caption black on
    # hover/press if only configure() were set.
    _res_style.configure('Nochange.TButton', foreground='#888888')
    _res_style.map('Nochange.TButton', foreground=[('!disabled', '#888888')])
    # Widths are set tight to the captions (measured): 'Plot point' (~52px text) fits in 8 chars;
    # 'Results plot ✓' (~76px text) fits in 12. Smaller than the earlier 10/15, which left the
    # visible side-slack, and 12 still fits the recorded '✓' caption.
    _b_rec = ttk.Button(_fit_row, text='Plot point', width=8, command=_record_point)
    _b_rec.pack(side='left', padx=1)
    _b_res = ttk.Button(_fit_row, text='Results plot', width=12,
                        command=lambda: (_refresh_results_plot(), _show_popup('results')))
    _b_res.pack(side='left', padx=1)

    def _sync_results_button():
        """Green '✓' caption when THIS pressure point is already on the results plot.

        Called from _refresh_results_plot, which every record / drop / load path already goes
        through, so the mark can't drift out of step with the plotted points.
        """
        _p = state.get('measured_path')
        _has = bool(_p) and _dataset_key(_p) in active_series['points']
        _b_res.config(text='Results plot ✓' if _has else 'Results plot',
                      style='Recorded.TButton' if _has else 'TButton')

    def _sync_save_buttons():
        """Grey the 'Plot point' / 'Save session' CAPTIONS when clicking them would change nothing.

        Text-only greying (Nochange.TButton), not state(['disabled']) — see the style definition
        above. Only the style is touched here; neither caption ever changes.

          Plot point   — grey when there is nothing solvable to plot (no spectrum loaded, or
                         state['solved'] is missing/carries an 'error' — the same two guards
                         _record_point opens with) or when this point is already plotted with
                         IDENTICAL inputs (_live_inputs_differ_from_committed is False).
          Save session — grey when a save would write nothing new (_series_differs_from_json).

        Called from _update (every input change), _refresh_results_plot (every record/drop/load) and
        the two save paths, so it cannot drift out of step."""
        _sol = state.get('solved')
        _can_plot = (state.get('measured_path') is not None
                     and isinstance(_sol, dict) and not _sol.get('error')
                     and _live_inputs_differ_from_committed())
        _b_rec.config(style='TButton' if _can_plot else 'Nochange.TButton')
        _b_ssave.config(style='TButton' if _series_differs_from_json() else 'Nochange.TButton')

    def _sync_load_button():
        """Green 'Load session ✓' when the ACTIVE SERIES is fully persisted: its
        series_continuity.json exists AND holds exactly what is in memory.

        Series-level scope, unlike _sync_results_button's per-point mark — the continuity JSON is
        written per series, so "this one point is saved" would be a misleading thing to show on a
        button that reloads a whole series. The test is the negation of _series_differs_from_json(),
        which already folds in the missing-file case, the dirty flag, an on-disk mismatch, and
        uncommitted live edits at the current point."""
        _ok = (active_series['id'] is not None
               and bool(active_series.get('json')) and Path(active_series['json']).is_file()
               and not _series_differs_from_json())
        _b_sload.config(text='Load session ✓' if _ok else 'Load session',
                        style='Recorded.TButton' if _ok else 'TButton')

    _sync_results_button()
    # Initial paint of the new indicators. No NameError guard needed here: this runs after all three
    # buttons and pressure_cb exist.
    _sync_save_buttons()
    _sync_load_button()
    _relabel_pressure_cb()
    # (Line colormap moved to the Settings ▸ Line colormap menu + its 'Choose colorway…' dialog.)
    # (The Fit-peaks 'Distinct'/'Shared' buttons carry their tooltips inline where created; the old
    # per-role glyph buttons, the radiobutton toggle, and the separate Apply-solved / Detect&apply
    # buttons were removed in the fit-workflow redesign.)
    _attach_tooltip(_b_rec, 'Plot the n/t solved from the three assigned peaks at this pressure '
                            'onto the results series.\n'
                            'A GREY caption means there is nothing to add: either the peaks do not '
                            'solve yet, or this point is already plotted with these exact inputs.')
    _attach_tooltip(_b_res,
        'Open the recorded n/t-vs-pressure panels + CSV export.\n'
        'When this button reads a green "Results plot ✓", the pressure point currently loaded has '
        'already been plotted into the active series, so it appears on those panels. Plain black '
        '(no ✓) means this point is not on the plot yet — "Plot point" adds it. The mark tracks '
        'THIS point only, not whether the series has any points at all.')

    # ---- FFT removal: the notch + low-pass cleaning mask and its outputs ----
    _rm_grp = _button_group('FFT removal')
    # Per-channel sub-sections: one titled 'Background', one 'Sample', each holding that channel's
    # low-pass (checkbox + cutoff spinbox) and its Clear-notches button — so the channel name is
    # written once and the two align. The controls LIVE-update the plot; <FocusOut> fires on ANY
    # focus loss, so guard the redraw to fire only when that channel's cutoff CHANGED.
    _lp_last = {'Background': lp_cutoff_var['Background'].get(),
                'Sample':     lp_cutoff_var['Sample'].get()}

    def _make_lp_apply(_lbl):
        def _apply(force=False):
            cur = lp_cutoff_var[_lbl].get()
            if force or cur != _lp_last[_lbl]:
                _lp_last[_lbl] = cur
                _redraw_all(preserve_view=True)
        return _apply

    def _build_channel_subsection(_lbl, _row):
        _sub = ttk.LabelFrame(_rm_grp, text=_lbl, padding=3)
        _sub.grid(row=_row, column=0, columnspan=2, sticky='ew', pady=1)
        _sub.columnconfigure(0, weight=1)
        _ap = _make_lp_apply(_lbl)
        _lprow = ttk.Frame(_sub)
        _lprow.grid(row=0, column=0, sticky='ew', pady=1)   # span full width so Clear can stretch right
        ttk.Checkbutton(_lprow, text='Low-pass cutoff', variable=lowpass_var[_lbl],
                        command=lambda: _ap(force=True)).pack(side='left')
        _sb = ttk.Spinbox(_lprow, textvariable=lp_cutoff_var[_lbl], from_=1, to=200,
                          increment=(0.1 if fine_var.get() else 1), width=5,
                          command=lambda: _ap(force=True))
        _sb.pack(side='left', padx=(4, 0))
        _sb.bind('<Return>',   lambda e: _ap(force=True))
        _sb.bind('<FocusOut>', lambda e: _ap())
        ttk.Label(_lprow, text='µm').pack(side='left', padx=(3, 0))
        _lp_spins.append(_sb)            # so _apply_fine can rescale its step
        # Clear-notches sits to the RIGHT of the low-pass switch on the same row, filling the
        # leftover width so it stretches to the sub-section's right edge.
        _clrb = ttk.Button(_lprow, text='Clear notches',
                           command=lambda: _clear_notches_for(_lbl))
        _clrb.pack(side='left', fill='x', expand=True, padx=(8, 0))
        return _sub, _clrb
    # Sub-sections stacked (full width each) so their 'Low-pass … cutoff µm' rows don't clip.
    _sub_bg, _b_clr_bg = _build_channel_subsection('Background', 0)
    _sub_s,  _b_clr_s  = _build_channel_subsection('Sample', 1)
    # Shared actions below the two sub-sections, two per line.
    _b_clean = ttk.Button(_rm_grp, text='Export cleaned spectrum',
                          command=_export_cleaned_spectrum)
    _b_clean.grid(row=2, column=0, sticky='ew', padx=2, pady=1)
    _b_notch = ttk.Button(_rm_grp, text='Notch list',
                          command=lambda: _show_popup('notch'))
    _b_notch.grid(row=2, column=1, sticky='ew', padx=2, pady=1)
    _b_exp = ttk.Button(_rm_grp, text='Write notches file for batch', command=_export_notches)
    _b_exp.grid(row=3, column=0, sticky='ew', padx=2, pady=1)
    _b_clr = ttk.Button(_rm_grp, text='Delete notches file', command=_clear_notches)
    _b_clr.grid(row=3, column=1, sticky='ew', padx=2, pady=1)
    _lp_tip = ('Soft low-pass (tanh edge) that removes all fringe content ABOVE the cutoff in n·t '
               'µm, on top of this channel\'s per-peak notches (one combined mask, applied once). '
               'Teal dashed line + light shade on the FFT panels show the cutoff / removed region.')
    _attach_tooltip(_sub_bg, _lp_tip)
    _attach_tooltip(_sub_s, _lp_tip)
    _attach_tooltip(_b_exp,
        'Save this spectrum\'s notch centers + widths into notch_overrides.csv (in the dataset '
        'folder), keyed by filename + channel. The file ACCUMULATES one entry per spectrum across '
        'the pressure series, so you can hand-tune notches for each point in the GUI and then '
        'have the non-GUI BATCH run defringe the whole series with your choices (load_notch_overrides '
        '→ process_file). One file per dataset folder. (To restore notches into the GUI instead, '
        'use Save/Load session.)')
    _attach_tooltip(_b_notch, 'Open the notch list: the FFT peaks currently notched, each with an '
                              'editable ±half-width. (Click peaks on the FFT panels to add/remove.)')
    _clr_tip = ('Remove every notch currently on this channel\'s plot, as if you clicked every ✕ in '
                'its notch list. Re-add any by clicking its peak. Does not touch the saved '
                'notch_overrides.csv (that\'s "Delete notches file").')
    _attach_tooltip(_b_clr_bg, _clr_tip)
    _attach_tooltip(_b_clr_s, _clr_tip)
    _attach_tooltip(_b_clr, 'Delete this spectrum\'s saved row from notch_overrides.csv (the batch '
                            'hand-off file written by "Write notches file for batch"). Does not '
                            'change the live notches on the plot.')
    _attach_tooltip(_b_clean,
        'Write the current notch/low-pass-cleaned spectrum (I_notch, the crimson "FFT filtered" '
        'Row-0 curve) per channel to CSV: Wavenumber_cm + Background_notch/Sample_notch + '
        'Absorbance_notch.')

    # ---- Refractive Index from Intensity: fit n from the fringe reflectivity/amplitude ----
    _int_grp = _button_group('Refractive Index from Intensity')
    _b_fit = ttk.Button(_int_grp, text='Compute fits', command=_recompute_fits)
    _b_fit.grid(row=0, column=0, sticky='ew', padx=2, pady=1)
    _b_hist = ttk.Button(_int_grp, text='History ▾',
                         command=lambda: (_refresh_history(), _show_popup('history')))
    _b_hist.grid(row=0, column=1, sticky='ew', padx=2, pady=1)
    # Two Show/Hide view toggles on their own row: the offset tier waterfall (+ forward-model
    # residual-FFT overlays), and the red FFT-filtered clean curve. Each label names the action.
    def _sync_tiers_button():
        _b_tiers.config(text='Hide tiered' if show_tiers_var.get() else 'Show tiered')

    def _toggle_tiers():
        show_tiers_var.set(not show_tiers_var.get())
        _sync_tiers_button()
        # NOT preserve_view: flat (true-intensity) and tiered (tall offset stack) have very
        # different y-extents, so the right panels must RE-FIT rather than keep the old limits.
        # reuse_fit: keep the cached fit so tiered still shows any computed dispersion tiers.
        _redraw_all(preserve_view=False, reuse_fit=True)
    _b_tiers = ttk.Button(_int_grp, text='Show tiered', command=_toggle_tiers)
    _b_tiers.grid(row=1, column=0, sticky='ew', padx=2, pady=1)

    def _sync_hideclean_button():
        _b_hideclean.config(text='Show clean spectrum' if hide_clean_var.get()
                            else 'Hide clean spectrum')

    def _toggle_hideclean():
        hide_clean_var.set(not hide_clean_var.get())
        _sync_hideclean_button()
        _redraw_all(preserve_view=True, reuse_fit=True)   # keep zoom + cached fit
    _b_hideclean = ttk.Button(_int_grp, text='Hide clean spectrum', command=_toggle_hideclean)
    _b_hideclean.grid(row=1, column=1, sticky='ew', padx=2, pady=1)
    _bf_cb = ttk.Checkbutton(_int_grp, text='Band Δ resolution floor',
                             variable=band_floor_var, command=_toggle_band_floor)
    _bf_cb.grid(row=2, column=0, columnspan=2, sticky='w', pady=1)
    _attach_tooltip(_b_fit, 'Run the full fitters (all methods) on the current notch settings.')
    _attach_tooltip(_b_hist, 'Reopen a previous "Compute fits" run (inputs + notch settings).')
    _attach_tooltip(_b_tiers,
        'Flat view (default): the right panels show only raw + the FFT-filtered spectrum at true '
        'intensity. Tiered view: the offset FFT/fit-residual tier waterfall, plus the crimson/blue '
        'residual-FFT overlays on the forward-model panels. Computing fits switches to Tiered.')
    _attach_tooltip(_b_hideclean,
        'Hide (or show) the red "FFT filtered" clean-spectrum curve on the right panels, leaving '
        'just raw (and the tiers, in tiered view).')
    _attach_tooltip(_bf_cb,
        'Applies SILENTLY and ONLY to the band integral (V_band): when computing V_band it '
        'never lets the integration band be narrower than the FFT main lobe (~2 bins = '
        '2/(N·dw)). It does NOT change the notch width setting, the notch/cleaning, or the '
        'shaded notch window — only the blue band-integral curves move, and only where a '
        'window is short enough to clip. So it mostly affects the short multiscale tiers; '
        'the longer fine window usually already spans the lobe, so its blue curve barely '
        'changes. On (default): de-clip V_band on short windows. Off: raw µm band.')
    ttk.Label(left, text='Panels:  View ▸ Notch list / Predicted lines / Results / Info').grid(
        row=r, column=0, columnspan=3, sticky='w', pady=(8, 1)); r += 1
    # 'ew' gives the read-only Text a defined width to word-wrap within (it wraps at its
    # widget width, not a pixel wraplength like the old Labels did).
    status.grid(row=r, column=0, columnspan=3, sticky='ew', pady=(4, 0)); r += 1
    solve_status.grid(row=r, column=0, columnspan=3, sticky='ew', pady=(0, 2)); r += 1
    # CSV path as a read-only Entry so it can be selected and copied.
    csv_path_var = tk.StringVar(value=str(csv_dir))
    ttk.Label(left, text='CSV folder:').grid(row=r, column=0, columnspan=3, sticky='w', pady=(6, 0)); r += 1
    ttk.Entry(left, textvariable=csv_path_var, state='readonly').grid(
        row=r, column=0, columnspan=3, sticky='ew'); r += 1

    # Renaming a material relabels its fields and redraws. The Layer 2 off-state (row/solved-cell
    # hidden, dropdown+entry disabled, model manual) is the widgets' CREATION default, so no build-
    # time _sync_layer2() is needed — it runs via the trace only when a load flips layer2_present
    # (e.g. a recorded point that HAD a Layer 2), which is exactly when the present-branch must show
    # the row. _refresh_labels still runs so the d₁/d₂ names are correct for the initial off-state.
    _refresh_labels()
    for _nv in name_vars.values():
        _nv.trace_add('write', _on_name_change)
    layer2_present.trace_add('write', _sync_layer2)
    # Total thickness: seed the prev-snapshot and display, then track the lock box.
    _snapshot()
    lock_total.trace_add('write', _sync_lock)
    _sync_lock()

    # Auto-load the command-line dataset (lowest pressure) so the overlay + pressure
    # dropdown are ready immediately; the user can still pick another file/pressure.
    # No leave-guards here, deliberately: nothing is loaded yet (active_series['id'] and
    # state['measured_path'] are both None), so _confirm_leave_point and _confirm_leave_series are
    # unconditional no-ops. Left explicit so nobody later adds a prompt that fires on launch.
    _autoloaded = False
    if dataset_dir is not None:
        _spectra = sorted(dataset_dir.glob('*_absorbance.csv'), key=_pressure_key)
        if _spectra:
            _load_into_state(_spectra[0])      # this already ends in _redraw_all()
            _autoloaded = True
            status.config(
                text=f'Auto-loaded {dataset_dir.name} ({len(_spectra)} spectra). '
                     f'Use the Pressure dropdown to switch, or "Load raw spectra…".',
                foreground='navy')

    if not _autoloaded:                        # avoid a second full recompute after auto-load
        _redraw_all()
    # The notch list is NOT auto-shown on launch (deliberate: it opened in front of the main
    # window and cluttered startup); open it on demand from View ▸ Notch list.

    # A ttk.PanedWindow with weight=0 on the left pane collapses it to width 0 when its
    # content is inside a Canvas (the Canvas's requested width doesn't drive the pane's
    # initial allocation), which hides the whole input column. Force the sash to the fixed
    # left width. Re-assert it on the pane's first <Configure> events (the initial size
    # isn't settled until the window is mapped), then stop, so the user can still drag it.
    _sash_done = {'v': False}

    def _init_sash(_e=None):
        if _sash_done['v']:
            return
        try:
            if paned.winfo_width() > _LEFT_W + 50:     # pane realized at a real size
                paned.sashpos(0, _SASH_X)
                _sash_done['v'] = True
        except Exception:
            pass

    paned.bind('<Configure>', _init_sash)
    root.after(60, _init_sash)
    root.after(200, _init_sash)

    # Fit the figure margins once more after the window is realized (renderer exists, final
    # size known) so the left y-axis labels are measured against the real layout.
    root.after(120, _fit_fig_margins)

    root.mainloop()



# -- Per-file processing (multi-method) ----------------------------------------

METHODS = ['lsq']#, 'logcurv', 'autocorr', 'phasematch']
landscape = False #True False
multiscale = True #True False
FIT_PHI0 = True  # fit phi0 as free parameter (True) or fix to 0 (False)

def _defringe_from_params_impl(params, wl, raw, dispersion):
    """Given fitted params, defringe and return (n_wl, V_wl, fringe, I_clean, I_laun).

    The fundamental is removed parametrically from the fitted visibility V=2R:
    I_clean = raw / (1 + V*cos(phi)). raw stays UNTOUCHED — no pre-notching — so I_clean is
    an exact mirror of the analysis that produces n: notches reach the model only through
    the fit (the notch-baseline norm_u), and I_clean follows through those fitted params.
    A notched non-fundamental peak therefore remains visible in I_clean (the fundamental-only
    model never claimed it).
    """
    n_wl, t, phi0 = _dispersion_n(params, wl, dispersion)
    V_wl   = fresnel_V(n_wl, wl)
    phi    = 4.0 * np.pi * n_wl * t / wl + phi0
    denom  = np.clip(1.0 + V_wl * np.cos(phi), 0.02, None)   # fundamental only
    I_laun = raw / denom
    fringe = raw - I_laun        # the removed fundamental fringe
    I_clean = I_laun
    return n_wl, V_wl, fringe, I_clean, I_laun


def _run_all_fitters(method, fft_info, norm_u_full, wn_u_full, sig_u_full, wl, raw, nt, label, vis, out_dir=None, base_stem="", pressure_medium=None, fig_dir=None, plotdata_dir=None, year_month=None):
    """Run all 3 dispersion models (Cauchy/LinearN/ConstantN) with the method's objective.

    Three fitting stages:
      - Full   (entire spectrum)   → Row 0 overlay
      - Wide   (WIDE_LO-WIDE_HI)  → Row 1 overlays, primary defringing
      - Narrow (700-900 nm)        → Row 2 overlays

    Returns (result_dict, I_clean_cauchy, I_clean_linear_n).
    """
    def _defringe_from_params(params, wl, raw, dispersion):
        return _defringe_from_params_impl(params, wl, raw, dispersion)

    method_fitters = {
        'logcurv':    fit_signal_logcurvature,
        'autocorr':   fit_signal_autocorr,
        'phasematch': fit_signal_phase_projection,
    }
    use_lsq = method in ('lsq', 'detrend', 'envelope')
    fitter  = None if use_lsq else method_fitters[method]

    # ---- Wide window (11000-18000 cm⁻¹) ----
    # WIDE_LO = 11000.0e-7   # 11000 cm⁻¹ in nm⁻¹
    # WIDE_HI = 18000.0e-7   # 18000 cm⁻¹ in nm⁻¹
    wide_mask = (wn_u_full >= WIDE_LO) & (wn_u_full <= WIDE_HI)
    print(f"    {label:20s}  Wide window:   {WIDE_LO*1e7:7.0f}-{WIDE_HI*1e7:7.0f} cm^-1  ({wide_mask.sum()} pts)")
    # PRESERVED: adaptive refit window (currently using fixed 11000-18000 cm⁻¹)
    # cw_lo, cw_hi = find_fit_window(wn_u_full, norm_u_full, phase, V_u=None)

    # ---- Narrow window (≈600-800 nm, primary FFT band) ----
    # Stage-2 dispersion narrow fits are gated by lamp era: for pre-Nov-2025
    # data the narrow band overlaps the fine band, so the fits are redundant
    # with fine. The stage-1 narrow FFT (upstream) runs regardless.
    wn_lo_narrow = 1.0 / FIT_WL_MAX_NM
    wn_hi_narrow = 1.0 / FIT_WL_MIN_NM
    narrow_mask = (wn_u_full >= wn_lo_narrow) & (wn_u_full <= wn_hi_narrow)
    n_pts_narrow = int(narrow_mask.sum())
    is_new_lamp = (year_month is not None
                   and year_month >= FINE_CUTOVER_YEAR_MONTH)
    narrow_ok = is_new_lamp and n_pts_narrow >= 20
    print(f"    {label:20s}  Narrow window: "
          f"{wn_lo_narrow*1e7:7.0f}-{wn_hi_narrow*1e7:7.0f} cm^-1  "
          f"({n_pts_narrow} pts){'' if narrow_ok else '  [skipped]'}")
    if narrow_ok:
        wn_u_narrow  = wn_u_full[narrow_mask]
        norm_u_narrow = norm_u_full[narrow_mask]
        wl_on_narrow = 1.0 / wn_u_narrow
    else:
        wn_u_narrow = norm_u_narrow = wl_on_narrow = None

    # ---- Fine window (date-dependent, 2000 cm⁻¹ wide) ----
    fine_mask    = (wn_u_full >= FINE_WN_LO) & (wn_u_full <= FINE_WN_HI)
    n_pts_fine   = int(fine_mask.sum())
    fine_ok      = n_pts_fine >= 20
    print(f"    {label:20s}  Fine window:   "
          f"{FINE_WN_LO*1e7:7.0f}-{FINE_WN_HI*1e7:7.0f} cm^-1  "
          f"({n_pts_fine} pts){'' if fine_ok else '  [skipped]'}")
    if fine_ok:
        wn_u_fine    = wn_u_full[fine_mask]
        norm_u_fine  = norm_u_full[fine_mask]
        wl_on_fine   = 1.0 / wn_u_fine
    else:
        wn_u_fine = norm_u_fine = wl_on_fine = None

    # Build fft_info dicts for each window. Full/wide always run; narrow/fine
    # only when their _ok flag is set (None otherwise — downstream gates on
    # `fi_X is not None` as the single source of truth).
    fi_full = {**fft_info, 'wn_u': wn_u_full, 'norm_u': norm_u_full}
    fi_wide = {**fft_info, 'wn_u': wn_u_full[wide_mask], 'norm_u': norm_u_full[wide_mask]}
    fi_narrow = ({**fft_info, 'wn_u': wn_u_narrow, 'norm_u': norm_u_narrow,
                  'wn_u_full': wn_u_narrow, 'norm_u_full': norm_u_narrow}
                 if narrow_ok else None)
    fi_fine = ({**fft_info, 'wn_u': wn_u_fine, 'norm_u': norm_u_fine,
                'wn_u_full': wn_u_fine, 'norm_u_full': norm_u_fine}
               if fine_ok else None)
    if not use_lsq:
        fi_full.update(sig_u_full=sig_u_full, wn_u_full=wn_u_full)
        fi_wide.update(sig_u_full=sig_u_full, wn_u_full=wn_u_full)
        if narrow_ok:
            fi_narrow['sig_u_full'] = sig_u_full[narrow_mask]
        if fine_ok:
            fi_fine['sig_u_full']   = sig_u_full[fine_mask]
    print(f"    {label:20s}  Full window:   {wn_u_full[0]*1e7:7.0f}-{wn_u_full[-1]*1e7:7.0f} cm^-1  ({len(wn_u_full)} pts)")

    # ---- Cauchy ----
    wl_on_wn = 1.0 / wn_u_full   # wavelength grid matching wn_u_full
    if 'cauchy' not in MSV_MODELS_TO_RUN:
        params_c_full = params_c_wide = params_c_narrow = params_c_fine = None
        rd_c_f = rd_c_w = rd_c_n = rd_c_fine = None
        I_clean_c_full = I_clean_c_wide = I_clean_c_narrow = I_clean_c_fine = None
        fwin_c_f = fwin_c_w = fwin_c_n = fwin_c_fine = None
        wn_u_c_f = wn_u_c_w = wn_u_c_n = wn_u_c_fine = None
        sigma_c_fine = None
        I_laun_c = fringe_c = n_wl_c = V_wl_c = None
    elif use_lsq:
        A_c, B_c, t_c, phi0_c, fwin_c_f, wn_u_c_f, _, _ = fit_signal_cauchy(fi_full, label + ' full')
        params_c_full = [A_c, B_c, t_c, phi0_c]
        A_c, B_c, t_c, phi0_c, fwin_c_w, wn_u_c_w, _, _ = fit_signal_cauchy(fi_wide, label + ' wide')
        params_c_wide = [A_c, B_c, t_c, phi0_c]
        if fi_narrow is not None:
            A_c, B_c, t_c, phi0_c, fwin_c_n, wn_u_c_n, _, _ = fit_signal_cauchy(fi_narrow, label + ' narrow')
            params_c_narrow = [A_c, B_c, t_c, phi0_c]
        else:
            params_c_narrow = fwin_c_n = wn_u_c_n = None
        if fi_fine is not None:
            A_c, B_c, t_c, phi0_c, fwin_c_fine, wn_u_c_fine, _, _ = fit_signal_cauchy(fi_fine, label + ' fine')
            params_c_fine = [A_c, B_c, t_c, phi0_c]
        else:
            params_c_fine = fwin_c_fine = wn_u_c_fine = None
        # Diagnostic landscape for detrend
        if landscape == True:
            if method == 'lsq':
                _lbl_clean = label.replace(' ', '_').replace('/', '_')
                _lpath = Path(f'landscape_lsq_{_lbl_clean}_cauchy.png')
                _plot_detrend_landscape(fi_wide, _lpath,
                                        fitted_params=params_c_wide, label=label)
    else:
        params_c_full, _ = fitter(fi_full, label + ' full', dispersion='cauchy')
        params_c_wide, _ = fitter(fi_wide, label + ' wide', dispersion='cauchy')
        if fi_narrow is not None:
            params_c_narrow, _ = fitter(fi_narrow, label + ' narrow', dispersion='cauchy')
        else:
            params_c_narrow = None
        if fi_fine is not None:
            params_c_fine, _ = fitter(fi_fine, label + ' fine', dispersion='cauchy')
        else:
            params_c_fine = None
        if landscape == True:
            # Diagnostic landscape
            if method == 'phasematch':
                _lbl_clean = label.replace(' ', '_').replace('/', '_')
                _lpath = Path(f'landscape_{_lbl_clean}_cauchy.png')
                _plot_phase_proj_landscape(fi_wide, 'cauchy', _lpath,
                                        fitted_params=params_c_wide, label=label)
            if method == 'logcurv':
                _lbl_clean = label.replace(' ', '_').replace('/', '_')
                _lpath = Path(f'landscape_logcurv_{_lbl_clean}_cauchy.png')
                _plot_logcurv_landscape(fi_wide, 'cauchy', _lpath,
                                        fitted_params=params_c_wide, label=label)
        # Build fringe overlays
        n_cf, t_cf, phi0_cf = _dispersion_n(params_c_full, wl_on_wn, 'cauchy')
        fwin_c_f = fresnel_V(n_cf, wl_on_wn) * np.cos(4.0 * np.pi * n_cf * t_cf / wl_on_wn + phi0_cf)
        wn_u_c_f = wn_u_full
        n_cw, t_cw, phi0_cw = _dispersion_n(params_c_wide, wl_on_wn, 'cauchy')
        fwin_c_w = fresnel_V(n_cw, wl_on_wn) * np.cos(4.0 * np.pi * n_cw * t_cw / wl_on_wn + phi0_cw)
        wn_u_c_w = wn_u_full
        if params_c_narrow is not None:
            n_cn, t_cn, phi0_cn = _dispersion_n(params_c_narrow, wl_on_narrow, 'cauchy')
            fwin_c_n = fresnel_V(n_cn, wl_on_narrow) * np.cos(4.0 * np.pi * n_cn * t_cn / wl_on_narrow + phi0_cn)
            wn_u_c_n = wn_u_narrow
        else:
            fwin_c_n = wn_u_c_n = None
        if params_c_fine is not None:
            n_cfi, t_cfi, phi0_cfi = _dispersion_n(params_c_fine, wl_on_fine, 'cauchy')
            fwin_c_fine = fresnel_V(n_cfi, wl_on_fine) * np.cos(4.0 * np.pi * n_cfi * t_cfi / wl_on_fine + phi0_cfi)
            wn_u_c_fine = wn_u_fine
        else:
            fwin_c_fine = None
            wn_u_c_fine = None

    if params_c_full is not None:
        _, _, _, I_clean_c_full, _ = _defringe_from_params(params_c_full, wl, raw, 'cauchy')
        n_wl_c, V_wl_c, fringe_c, I_clean_c_wide, I_laun_c = _defringe_from_params(params_c_wide, wl, raw, 'cauchy')
        rd_c_f = _dispersion_result_dict(params_c_full, wl, 'cauchy')
        rd_c_w = _dispersion_result_dict(params_c_wide, wl, 'cauchy')
        if params_c_narrow is not None:
            _, _, _, I_clean_c_narrow, _ = _defringe_from_params(params_c_narrow, wl, raw, 'cauchy')
            rd_c_n = _dispersion_result_dict(params_c_narrow, wl, 'cauchy')
        else:
            I_clean_c_narrow = None
            rd_c_n = None
        if params_c_fine is not None:
            _, _, _, I_clean_c_fine, _ = _defringe_from_params(params_c_fine, wl, raw, 'cauchy')
            rd_c_fine = _dispersion_result_dict(params_c_fine, wl, 'cauchy')
            sigma_c_fine = _fine_fit_sigma('cauchy', params_c_fine, wn_u_fine, norm_u_fine)
        else:
            I_clean_c_fine = None
            rd_c_fine = None
            sigma_c_fine = None

    # Cauchy adaptive window (disabled)
    # n_cw_phase, t_cw_phase, phi0_cw_phase = _dispersion_n(params_c_wide, wl_on_wn, 'cauchy')
    # phase_c_wide = 4.0 * np.pi * n_cw_phase * t_cw_phase / wl_on_wn + phi0_cw_phase
    # V_c_wide = fresnel_V(n_cw_phase, wl_on_wn)
    # adap_c_lo, adap_c_hi = find_fit_window(wn_u_full, norm_u_full, phase_c_wide, V_u=V_c_wide)
    # adap_c_mask = (wn_u_full >= adap_c_lo) & (wn_u_full <= adap_c_hi)
    # print(f"    {label:20s}  Cauchy adaptive: {adap_c_lo*1e7:7.0f}-{adap_c_hi*1e7:7.0f} cm^-1  ({adap_c_mask.sum()} pts)")
    # fi_adap_c = {**fft_info, 'wn_u': wn_u_full[adap_c_mask], 'norm_u': norm_u_full[adap_c_mask]}
    # if not use_lsq:
    #     fi_adap_c.update(sig_u_full=sig_u_full, wn_u_full=wn_u_full)
    # if use_lsq:
    #     A_c, B_c, t_c, phi0_c, _, _, _, _ = fit_signal_cauchy(fi_adap_c, label + ' cauchy-adap')
    #     params_c_adap = [A_c, B_c, t_c, phi0_c]
    # else:
    #     params_c_adap, _ = fitter(fi_adap_c, label + ' cauchy-adap', dispersion='cauchy')
    # _, _, _, I_clean_c_adap, _ = _defringe_from_params(params_c_adap, wl, raw, 'cauchy')
    # rd_c_a = _dispersion_result_dict(params_c_adap, wl, 'cauchy')
    I_clean_c_adap = None; rd_c_a = None; adap_c_lo = adap_c_hi = None

    # ---- LinearN ----
    if 'linear_n' not in MSV_MODELS_TO_RUN:
        params_l_full = params_l_wide = params_l_narrow = params_l_fine = None
        rd_l_f = rd_l_w = rd_l_n = rd_l_fine = None
        I_clean_l_full = I_clean_l_wide = I_clean_l_narrow = I_clean_l_fine = None
        fwin_l_f = fwin_l_w = fwin_l_n = fwin_l_fine = None
        wn_u_l_f = wn_u_l_w = wn_u_l_n = wn_u_l_fine = None
        sigma_l_fine = None
        I_laun_l = fringe_l = None
    elif use_lsq:
        t_l, phi0_l, n0_l, n1_l, fwin_l_f, wn_u_l_f, _, _ = fit_signal_linear_n(fi_full, label + ' full')
        params_l_full = [n0_l, n1_l, t_l, phi0_l]
        t_l, phi0_l, n0_l, n1_l, fwin_l_w, wn_u_l_w, _, _ = fit_signal_linear_n(fi_wide, label + ' wide')
        params_l_wide = [n0_l, n1_l, t_l, phi0_l]
        if fi_narrow is not None:
            t_l, phi0_l, n0_l, n1_l, fwin_l_n, wn_u_l_n, _, _ = fit_signal_linear_n(fi_narrow, label + ' narrow')
            params_l_narrow = [n0_l, n1_l, t_l, phi0_l]
        else:
            params_l_narrow = fwin_l_n = wn_u_l_n = None
        if fi_fine is not None:
            t_l, phi0_l, n0_l, n1_l, fwin_l_fine, wn_u_l_fine, _, _ = fit_signal_linear_n(fi_fine, label + ' fine')
            params_l_fine = [n0_l, n1_l, t_l, phi0_l]
        else:
            params_l_fine = fwin_l_fine = wn_u_l_fine = None
    else:
        params_l_full, _ = fitter(fi_full, label + ' full', dispersion='linear_n')
        params_l_wide, _ = fitter(fi_wide, label + ' wide', dispersion='linear_n')
        if fi_narrow is not None:
            params_l_narrow, _ = fitter(fi_narrow, label + ' narrow', dispersion='linear_n')
        else:
            params_l_narrow = None
        if fi_fine is not None:
            params_l_fine, _ = fitter(fi_fine, label + ' fine', dispersion='linear_n')
        else:
            params_l_fine = None
        n_lf, t_lf, phi0_lf = _dispersion_n(params_l_full, wl_on_wn, 'linear_n')
        fwin_l_f = fresnel_V(n_lf, wl_on_wn) * np.cos(4.0 * np.pi * n_lf * t_lf / wl_on_wn + phi0_lf)
        wn_u_l_f = wn_u_full
        n_lw, t_lw, phi0_lw = _dispersion_n(params_l_wide, wl_on_wn, 'linear_n')
        fwin_l_w = fresnel_V(n_lw, wl_on_wn) * np.cos(4.0 * np.pi * n_lw * t_lw / wl_on_wn + phi0_lw)
        wn_u_l_w = wn_u_full
        if params_l_narrow is not None:
            n_ln, t_ln, phi0_ln = _dispersion_n(params_l_narrow, wl_on_narrow, 'linear_n')
            fwin_l_n = fresnel_V(n_ln, wl_on_narrow) * np.cos(4.0 * np.pi * n_ln * t_ln / wl_on_narrow + phi0_ln)
            wn_u_l_n = wn_u_narrow
        else:
            fwin_l_n = wn_u_l_n = None
        if params_l_fine is not None:
            n_lfi, t_lfi, phi0_lfi = _dispersion_n(params_l_fine, wl_on_fine, 'linear_n')
            fwin_l_fine = fresnel_V(n_lfi, wl_on_fine) * np.cos(4.0 * np.pi * n_lfi * t_lfi / wl_on_fine + phi0_lfi)
            wn_u_l_fine = wn_u_fine
        else:
            fwin_l_fine = None
            wn_u_l_fine = None

    if params_l_full is not None:
        _, _, _, I_clean_l_full, _ = _defringe_from_params(params_l_full, wl, raw, 'linear_n')
        _, _, fringe_l, I_clean_l_wide, I_laun_l = _defringe_from_params(params_l_wide, wl, raw, 'linear_n')
        rd_l_f = _dispersion_result_dict(params_l_full, wl, 'linear_n')
        rd_l_w = _dispersion_result_dict(params_l_wide, wl, 'linear_n')
        if params_l_narrow is not None:
            _, _, _, I_clean_l_narrow, _ = _defringe_from_params(params_l_narrow, wl, raw, 'linear_n')
            rd_l_n = _dispersion_result_dict(params_l_narrow, wl, 'linear_n')
        else:
            I_clean_l_narrow = None
            rd_l_n = None
        if params_l_fine is not None:
            _, _, _, I_clean_l_fine, _ = _defringe_from_params(params_l_fine, wl, raw, 'linear_n')
            rd_l_fine = _dispersion_result_dict(params_l_fine, wl, 'linear_n')
            sigma_l_fine = _fine_fit_sigma('linear_n', params_l_fine, wn_u_fine, norm_u_fine)
        else:
            I_clean_l_fine = None
            rd_l_fine = None
            sigma_l_fine = None

    # LinearN adaptive window (disabled)
    # n_lw_phase, t_lw_phase, phi0_lw_phase = _dispersion_n(params_l_wide, wl_on_wn, 'linear_n')
    # phase_l_wide = 4.0 * np.pi * n_lw_phase * t_lw_phase / wl_on_wn + phi0_lw_phase
    # V_l_wide = fresnel_V(n_lw_phase, wl_on_wn)
    # adap_l_lo, adap_l_hi = find_fit_window(wn_u_full, norm_u_full, phase_l_wide, V_u=V_l_wide)
    # adap_l_mask = (wn_u_full >= adap_l_lo) & (wn_u_full <= adap_l_hi)
    # print(f"    {label:20s}  LinearN adaptive: {adap_l_lo*1e7:7.0f}-{adap_l_hi*1e7:7.0f} cm^-1  ({adap_l_mask.sum()} pts)")
    # fi_adap_l = {**fft_info, 'wn_u': wn_u_full[adap_l_mask], 'norm_u': norm_u_full[adap_l_mask]}
    # if not use_lsq:
    #     fi_adap_l.update(sig_u_full=sig_u_full, wn_u_full=wn_u_full)
    # if use_lsq:
    #     t_l, phi0_l, n0_l, n1_l, _, _, _, _ = fit_signal_linear_n(fi_adap_l, label + ' linear-adap')
    #     params_l_adap = [n0_l, n1_l, t_l, phi0_l]
    # else:
    #     params_l_adap, _ = fitter(fi_adap_l, label + ' linear-adap', dispersion='linear_n')
    # _, _, _, I_clean_l_adap, _ = _defringe_from_params(params_l_adap, wl, raw, 'linear_n')
    # rd_l_a = _dispersion_result_dict(params_l_adap, wl, 'linear_n')
    I_clean_l_adap = None; rd_l_a = None; adap_l_lo = adap_l_hi = None

    # ---- ConstantN ----
    if 'constant_n' not in MSV_MODELS_TO_RUN:
        cnt_result = None
        params_cw_full = params_cw_wide = params_cw_narrow = params_cw_fine = None
        I_clean_cw_full = I_clean_cw_wide = I_clean_cw_narrow = I_clean_cw_fine = None
        fwin_cw_f = fwin_cw_w = fwin_cw_n = fwin_cw_fine = None
        nt_cw_w = phi0_cw_w = None
    elif use_lsq:
        nt_cw_f, V_cw_f, phi0_cw_f, fwin_cw_f = fit_signal_constant_n(fi_full, label + ' full')
        nt_cw_w, V_cw_w, phi0_cw_w, fwin_cw_w = fit_signal_constant_n(fi_wide, label + ' wide')
        if fi_narrow is not None:
            nt_cw_n, V_cw_n, phi0_cw_n, fwin_cw_n = fit_signal_constant_n(fi_narrow, label + ' narrow')
        else:
            nt_cw_n = V_cw_n = phi0_cw_n = fwin_cw_n = None
        if fi_fine is not None:
            nt_cw_fine, V_cw_fine, phi0_cw_fine, fwin_cw_fine = fit_signal_constant_n(fi_fine, label + ' fine')
        else:
            nt_cw_fine = V_cw_fine = phi0_cw_fine = fwin_cw_fine = None
        wl_ref_cnt = float(np.mean(1.0 / wn_u_full))
        # t_cnt_* / nt_cw_* stay in nm here so they can feed _defringe_from_params
        # and _fine_fit_sigma directly (those operate on params with t in nm
        # paired with wn in 1/nm). Conversion to µm happens once at the
        # cnt_result dict population a few lines below.
        n_cnt_f = fresnel_n_from_V(V_cw_f, wl_ref_cnt)
        t_cnt_f = nt_cw_f / max(n_cnt_f, 1e-6)
        n_cnt_w = fresnel_n_from_V(V_cw_w, wl_ref_cnt)
        t_cnt_w = nt_cw_w / max(n_cnt_w, 1e-6)
        if fi_narrow is not None:
            n_cnt_n = fresnel_n_from_V(V_cw_n, wl_ref_cnt)
            t_cnt_n = nt_cw_n / max(n_cnt_n, 1e-6)
        else:
            n_cnt_n = t_cnt_n = None
        if fi_fine is not None:
            wl_ref_fine = float(np.mean(1.0 / wn_u_fine))
            n_cnt_fine = fresnel_n_from_V(V_cw_fine, wl_ref_fine)
            t_cnt_fine = nt_cw_fine / max(n_cnt_fine, 1e-6)
        else:
            n_cnt_fine = t_cnt_fine = None
        params_cw_full   = [n_cnt_f, t_cnt_f, phi0_cw_f]
        params_cw_wide   = [n_cnt_w, t_cnt_w, phi0_cw_w]
        params_cw_narrow = [n_cnt_n, t_cnt_n, phi0_cw_n] if fi_narrow is not None else None
        params_cw_fine   = [n_cnt_fine, t_cnt_fine, phi0_cw_fine] if fi_fine is not None else None
        _, _, fringe_cw_f, I_clean_cw_full, _ = _defringe_from_params(params_cw_full, wl, raw, 'constant_n')
        _, _, fringe_cw_w, I_clean_cw_wide, _ = _defringe_from_params(params_cw_wide, wl, raw, 'constant_n')
        if params_cw_narrow is not None:
            _, _, fringe_cw_n, I_clean_cw_narrow, _ = _defringe_from_params(params_cw_narrow, wl, raw, 'constant_n')
        else:
            fringe_cw_n = I_clean_cw_narrow = None
        if params_cw_fine is not None:
            _, _, _, I_clean_cw_fine, _ = _defringe_from_params(params_cw_fine, wl, raw, 'constant_n')
            sigma_cw_fine = _fine_fit_sigma('constant_n', params_cw_fine, wn_u_fine, norm_u_fine)
        else:
            I_clean_cw_fine = None
            sigma_cw_fine = None
        _cnt_narrow_kw = (dict(
            nt_um_narrow=float(nt_cw_n) * _NM_TO_UM,
            V_narrow=float(V_cw_n),
            phi0_narrow=float(phi0_cw_n),
            n_mean_narrow=float(n_cnt_n),
            t_um_narrow=float(t_cnt_n) * _NM_TO_UM,
            I_clean_narrow=I_clean_cw_narrow,
            fringe_win_narrow=fwin_cw_n,
            fringe_win_wn_narrow=wn_u_narrow,
        ) if params_cw_narrow is not None else {})
        cnt_result = dict(
            nt_um_full=nt_cw_f * _NM_TO_UM, V_full=V_cw_f, phi0_full=phi0_cw_f,
            n_mean_full=float(n_cnt_f), t_um_full=float(t_cnt_f) * _NM_TO_UM,
            nt_um_wide=nt_cw_w * _NM_TO_UM, V_wide=V_cw_w, phi0_wide=phi0_cw_w,
            n_mean_wide=float(n_cnt_w), t_um_wide=float(t_cnt_w) * _NM_TO_UM,
            nt_um_fine=(float(nt_cw_fine) * _NM_TO_UM if params_cw_fine is not None else None),
            V_fine=(float(V_cw_fine) if params_cw_fine is not None else None),
            phi0_fine=(float(phi0_cw_fine) if params_cw_fine is not None else None),
            n_mean_fine=(float(n_cnt_fine) if params_cw_fine is not None else None),
            t_um_fine=(float(t_cnt_fine) * _NM_TO_UM if params_cw_fine is not None else None),
            sigma_fine=sigma_cw_fine,
            fringe=fringe_cw_w,
            I_clean_full=I_clean_cw_full, I_clean_wide=I_clean_cw_wide,
            I_clean_fine=I_clean_cw_fine,
            fringe_win_full=fwin_cw_f, fringe_win_wide=fwin_cw_w,
            fringe_win_fine=fwin_cw_fine,
            fringe_win_wn_full=wn_u_full, fringe_win_wn_wide=wn_u_full[wide_mask],
            fringe_win_wn_fine=(wn_u_fine if params_cw_fine is not None else None),
            wn_fit_lo=FINE_WN_LO, wn_fit_hi=FINE_WN_HI,
            **_cnt_narrow_kw,
        )
    elif method == 'autocorr':
        # AutoCorr with constant_n is unconstrained (n/t degenerate) — skip
        cnt_result = None
    else:
        params_w_full, _ = fitter(fi_full, label + ' full', dispersion='constant_n')
        params_w_wide, _ = fitter(fi_wide, label + ' wide', dispersion='constant_n')
        if fi_narrow is not None:
            params_w_narrow, _ = fitter(fi_narrow, label + ' narrow', dispersion='constant_n')
        else:
            params_w_narrow = None
        if fi_fine is not None:
            params_w_fine, _ = fitter(fi_fine, label + ' fine', dispersion='constant_n')
        else:
            params_w_fine = None
        _, _, fringe_cw_f, I_clean_cw_full, _ = _defringe_from_params(params_w_full, wl, raw, 'constant_n')
        _, V_wl_w_wide, fringe_cw_w, I_clean_cw_wide, _ = _defringe_from_params(params_w_wide, wl, raw, 'constant_n')
        V_wl_w = V_wl_w_wide  # canonical V from the wide fit
        if params_w_narrow is not None:
            _, _, _, I_clean_cw_narrow, _ = _defringe_from_params(params_w_narrow, wl, raw, 'constant_n')
        else:
            I_clean_cw_narrow = None
        if params_w_fine is not None:
            _, _, _, I_clean_cw_fine, _ = _defringe_from_params(params_w_fine, wl, raw, 'constant_n')
            sigma_cw_fine = _fine_fit_sigma('constant_n', params_w_fine, wn_u_fine, norm_u_fine)
        else:
            I_clean_cw_fine = None
            sigma_cw_fine = None
        rd_w_f = _dispersion_result_dict(params_w_full, wl, 'constant_n')
        rd_w_w = _dispersion_result_dict(params_w_wide, wl, 'constant_n')
        rd_w_n = _dispersion_result_dict(params_w_narrow, wl, 'constant_n') if params_w_narrow is not None else None
        rd_w_fine = _dispersion_result_dict(params_w_fine, wl, 'constant_n') if params_w_fine is not None else None
        # Build fringe overlays
        n_wf, t_wf, phi0_wf = _dispersion_n(params_w_full, wl_on_wn, 'constant_n')
        fwin_cw_f = fresnel_V(n_wf, wl_on_wn) * np.cos(4.0 * np.pi * n_wf * t_wf / wl_on_wn + phi0_wf)
        n_ww, t_ww, phi0_ww = _dispersion_n(params_w_wide, wl_on_wn, 'constant_n')
        fwin_cw_w = fresnel_V(n_ww, wl_on_wn) * np.cos(4.0 * np.pi * n_ww * t_ww / wl_on_wn + phi0_ww)
        if params_w_narrow is not None:
            n_wn, t_wn, phi0_wn = _dispersion_n(params_w_narrow, wl_on_narrow, 'constant_n')
            fwin_cw_n = fresnel_V(n_wn, wl_on_narrow) * np.cos(4.0 * np.pi * n_wn * t_wn / wl_on_narrow + phi0_wn)
        else:
            fwin_cw_n = None
        if params_w_fine is not None:
            n_wfi, t_wfi, phi0_wfi = _dispersion_n(params_w_fine, wl_on_fine, 'constant_n')
            fwin_cw_fine = fresnel_V(n_wfi, wl_on_fine) * np.cos(4.0 * np.pi * n_wfi * t_wfi / wl_on_fine + phi0_wfi)
        else:
            fwin_cw_fine = None
        _cnt_w_narrow_kw = (dict(
            nt_um_narrow=rd_w_n['nt_um'],
            V_narrow=float(np.mean(V_wl_w)),
            phi0_narrow=rd_w_n['phi0'],
            n_mean_narrow=rd_w_n['n_mean'],
            t_um_narrow=rd_w_n['t_um'],
            I_clean_narrow=I_clean_cw_narrow,
            fringe_win_narrow=fwin_cw_n,
            fringe_win_wn_narrow=wn_u_narrow,
        ) if rd_w_n is not None else {})
        cnt_result = dict(
            nt_um_full=rd_w_f['nt_um'], V_full=float(np.mean(V_wl_w)), phi0_full=rd_w_f['phi0'],
            n_mean_full=rd_w_f['n_mean'], t_um_full=rd_w_f['t_um'],
            nt_um_wide=rd_w_w['nt_um'], V_wide=float(np.mean(V_wl_w)), phi0_wide=rd_w_w['phi0'],
            n_mean_wide=rd_w_w['n_mean'], t_um_wide=rd_w_w['t_um'],
            nt_um_fine=(rd_w_fine['nt_um'] if rd_w_fine is not None else None),
            V_fine=(float(np.mean(V_wl_w)) if rd_w_fine is not None else None),
            phi0_fine=(rd_w_fine['phi0'] if rd_w_fine is not None else None),
            n_mean_fine=(rd_w_fine['n_mean'] if rd_w_fine is not None else None),
            t_um_fine=(rd_w_fine['t_um'] if rd_w_fine is not None else None),
            sigma_fine=sigma_cw_fine,
            fringe=fringe_cw_w,
            I_clean_full=I_clean_cw_full, I_clean_wide=I_clean_cw_wide,
            I_clean_fine=I_clean_cw_fine,
            fringe_win_full=fwin_cw_f, fringe_win_wide=fwin_cw_w,
            fringe_win_fine=fwin_cw_fine,
            fringe_win_wn_full=wn_u_full, fringe_win_wn_wide=wn_u_full,
            fringe_win_wn_fine=(wn_u_fine if params_w_fine is not None else None),
            wn_fit_lo=FINE_WN_LO, wn_fit_hi=FINE_WN_HI,
            **_cnt_w_narrow_kw,
        )

    # ---- Sellmeier (disabled) ----
    # if use_lsq:
    #     B1_s, C1_s, B2_s, C2_s, t_s, phi0_s, fwin_s_f, wn_u_s_f, _, _ = fit_signal_sellmeier(fi_full, label + ' full')
    #     params_s_full = [B1_s, C1_s, B2_s, C2_s, t_s, phi0_s]
    #     B1_s, C1_s, B2_s, C2_s, t_s, phi0_s, fwin_s_w, wn_u_s_w, _, _ = fit_signal_sellmeier(fi_wide, label + ' wide')
    #     params_s_wide = [B1_s, C1_s, B2_s, C2_s, t_s, phi0_s]
    #     B1_s, C1_s, B2_s, C2_s, t_s, phi0_s, fwin_s_n, wn_u_s_n, _, _ = fit_signal_sellmeier(fi_narrow, label + ' narrow')
    #     params_s_narrow = [B1_s, C1_s, B2_s, C2_s, t_s, phi0_s]
    # else:
    #     params_s_full, _ = fitter(fi_full, label + ' full', dispersion='sellmeier')
    #     params_s_wide, _ = fitter(fi_wide, label + ' wide', dispersion='sellmeier')
    #     params_s_narrow, _ = fitter(fi_narrow, label + ' narrow', dispersion='sellmeier')
    #     n_sf, t_sf, phi0_sf = _dispersion_n(params_s_full, wl_on_wn, 'sellmeier')
    #     fwin_s_f = fresnel_V(n_sf, wl_on_wn) * np.cos(4.0 * np.pi * n_sf * t_sf / wl_on_wn + phi0_sf)
    #     wn_u_s_f = wn_u_full
    #     n_sw, t_sw, phi0_sw = _dispersion_n(params_s_wide, wl_on_wn, 'sellmeier')
    #     fwin_s_w = fresnel_V(n_sw, wl_on_wn) * np.cos(4.0 * np.pi * n_sw * t_sw / wl_on_wn + phi0_sw)
    #     wn_u_s_w = wn_u_full
    #     n_sn, t_sn, phi0_sn = _dispersion_n(params_s_narrow, wl_on_narrow, 'sellmeier')
    #     fwin_s_n = fresnel_V(n_sn, wl_on_narrow) * np.cos(4.0 * np.pi * n_sn * t_sn / wl_on_narrow + phi0_sn)
    #     wn_u_s_n = wn_u_narrow
    # _, _, _, I_clean_s_full, _ = _defringe_from_params(params_s_full, wl, raw, 'sellmeier')
    # _, _, fringe_s, I_clean_s_wide, I_laun_s = _defringe_from_params(params_s_wide, wl, raw, 'sellmeier')
    # _, _, _, I_clean_s_narrow, _ = _defringe_from_params(params_s_narrow, wl, raw, 'sellmeier')
    # rd_s_f = _dispersion_result_dict(params_s_full, wl, 'sellmeier')
    # rd_s_w = _dispersion_result_dict(params_s_wide, wl, 'sellmeier')
    # rd_s_n = _dispersion_result_dict(params_s_narrow, wl, 'sellmeier')
    I_clean_s_wide = raw.copy()  # passthrough for return value

    # ---- ConstantN adaptive window (disabled) ----
    # adap_w_lo = adap_w_hi = None
    # if method == 'autocorr':
    #     I_clean_w_adap = None
    #     rd_w_a = None
    # elif cnt_result is not None:
    #     if use_lsq:
    #         phase_w_wide = 4.0 * np.pi * nt_cw_w / wl_on_wn + phi0_cw_w
    #         V_w_wide = np.full_like(wl_on_wn, V_cw_w)
    #     else:
    #         n_ww_ph, t_ww_ph, phi0_ww_ph = _dispersion_n(params_w_wide, wl_on_wn, 'constant_n')
    #         phase_w_wide = 4.0 * np.pi * n_ww_ph * t_ww_ph / wl_on_wn + phi0_ww_ph
    #         V_w_wide = fresnel_V(n_ww_ph, wl_on_wn)
    #     adap_w_lo, adap_w_hi = find_fit_window(wn_u_full, norm_u_full, phase_w_wide, V_u=V_w_wide)
    #     adap_w_mask = (wn_u_full >= adap_w_lo) & (wn_u_full <= adap_w_hi)
    #     print(f"    {label:20s}  ConstantN adaptive: {adap_w_lo*1e7:7.0f}-{adap_w_hi*1e7:7.0f} cm^-1  ({adap_w_mask.sum()} pts)")
    #     fi_adap_w = {**fft_info, 'wn_u': wn_u_full[adap_w_mask], 'norm_u': norm_u_full[adap_w_mask]}
    #     if not use_lsq:
    #         fi_adap_w.update(sig_u_full=sig_u_full, wn_u_full=wn_u_full)
    #     if use_lsq:
    #         nt_cw_a, V_cw_a, phi0_cw_a, fwin_cw_a = fit_signal_constant_n(fi_adap_w, label + ' const-adap')
    #         trend_u = fft_info.get('trend_u_full')
    #         if trend_u is not None:
    #             trend_on_wl_a = np.interp(1.0 / wl, wn_u_full, trend_u)
    #         else:
    #             trend_on_wl_a = np.full(len(wl), float(np.mean(raw)))
    #         fringe_cw_a = V_cw_a * trend_on_wl_a * np.cos(4.0 * np.pi * nt_cw_a / wl + phi0_cw_a)
    #         I_clean_w_adap = raw - fringe_cw_a
    #         wl_ref_cnt = float(np.mean(1.0 / wn_u_full))
    #         n_cnt_a = fresnel_n_from_V(V_cw_a, wl_ref_cnt)
    #         t_cnt_a = nt_cw_a / max(n_cnt_a, 1e-6)
    #         rd_w_a = dict(nt_um=nt_cw_a, n_mean=float(n_cnt_a), t_um=float(t_cnt_a))
    #     else:
    #         params_w_adap, _ = fitter(fi_adap_w, label + ' const-adap', dispersion='constant_n')
    #         _, _, _, I_clean_w_adap, _ = _defringe_from_params(params_w_adap, wl, raw, 'constant_n')
    #         rd_w_a = _dispersion_result_dict(params_w_adap, wl, 'constant_n')
    # else:
    #     I_clean_w_adap = None
    #     rd_w_a = None
    I_clean_w_adap = None; rd_w_a = None; adap_w_lo = adap_w_hi = None

    # ---- Standalone Hilbert demod variants + dispersion-phase DemodV ----
    # Hoisted into _compute_demod_preprocessing + _compute_demod_dict so the
    # replot rebuild path can produce the same dict without re-running fits.
    _const_phase = ((nt_cw_w, phi0_cw_w)
                    if (use_lsq and cnt_result is not None and nt_cw_w is not None)
                    else None)
    demod_dict = _compute_demod_dict(
        wn_u_full, sig_u_full, wl, raw, nt,
        norm_u_full=norm_u_full,
        cauchy_params=params_c_wide,
        linear_n_params=params_l_wide,
        constant_n_phase_params=_const_phase,
    )
    # Override nt_cauchy/linear/constant with the wl-grid values from the
    # singlewindow fits to preserve byte-equivalence with prior compute output.
    if rd_c_w is not None:
        demod_dict['nt_cauchy'] = rd_c_w['nt_um']
    if rd_l_w is not None:
        demod_dict['nt_linear'] = rd_l_w['nt_um']
    if cnt_result is not None:
        demod_dict['nt_constant'] = cnt_result['nt_um_wide']
    print(f"    {label:20s}  Hilbert standalone n*t (µm): "
          f"det={demod_dict['nt_det']:.2f}  env={demod_dict['nt_env']:.2f}  "
          f"de={demod_dict['nt_de']:.2f}  sg={demod_dict['nt_sg']:.2f}  "
          f"us={demod_dict['nt_us']:.2f}  als={demod_dict['nt_als']:.2f}  "
          f"rb={demod_dict['nt_rb']:.2f}  notch={demod_dict['nt_notch']:.2f}")

    # ---- Multi-scale variance analysis ----
    msv_results = None
    if multiscale:
        # Apply same wavenumber bounds as the main full-spectrum plot
        _msv_mask = np.ones(len(wn_u_full), dtype=bool)
        if FULL_WN_LO is not None:
            _msv_mask &= (wn_u_full >= FULL_WN_LO)
        if FULL_WN_CAP is not None:
            _msv_mask &= (wn_u_full <= FULL_WN_CAP)
        _msv_wn = wn_u_full[_msv_mask]
        _msv_norm = norm_u_full[_msv_mask]
        msv_results = {}
        _msv_models = list(MSV_MODELS_TO_RUN)
        if 'band_integral' not in _msv_models:
            _msv_models.append('band_integral')   # integration-V second tier (cheap, no fit)
        for msv_model in _msv_models:
            msv_results[msv_model] = multiscale_variance_analysis(
                _msv_wn, _msv_norm,
                fft_info, msv_model, label=label)
        # Attach full/wide/narrow reference values to msv_results
        # Include model params + wn range so per-window plot can evaluate dispersion curves
        _narrow_lo_cm = 1e7 / FIT_WL_MAX_NM   # cm⁻¹
        _narrow_hi_cm = 1e7 / FIT_WL_MIN_NM
        _wide_lo_cm = WIDE_LO * 1e7 if WIDE_LO is not None else None
        _wide_hi_cm = WIDE_HI * 1e7 if WIDE_HI is not None else None
        _full_lo_cm = FULL_WN_LO * 1e7 if FULL_WN_LO is not None else wn_u_full[0] * 1e7
        _full_hi_cm = FULL_WN_CAP * 1e7 if FULL_WN_CAP is not None else wn_u_full[-1] * 1e7

        def _fwn_entry(rd, model, wn_lo_cm, wn_hi_cm):
            d = dict(n_mean=rd['n_mean'], t=rd['t_um'], nt=rd['nt_um'],
                     _model=model, phi0=rd.get('phi0', 0.0),
                     wn_lo_cm=wn_lo_cm, wn_hi_cm=wn_hi_cm)
            if model == 'cauchy':
                d['A'] = rd['A']; d['B'] = rd['B']
            elif model == 'linear_n':
                d['n0'] = rd['n0']; d['n1'] = rd['n1']
            return d

        def _fwn_cnt_entry(cnt, suffix, wn_lo_cm, wn_hi_cm):
            if not cnt or cnt.get(f'n_mean_{suffix}') is None:
                return {}
            return dict(n_mean=cnt[f'n_mean_{suffix}'], t=cnt[f't_um_{suffix}'],
                        nt=cnt[f'nt_um_{suffix}'], _model='constant_n',
                        phi0=float(cnt.get(f'phi0_{suffix}', 0.0) or 0.0),
                        wn_lo_cm=wn_lo_cm, wn_hi_cm=wn_hi_cm)

        _fwn_refs = {}
        if rd_c_f is not None:
            _fwn_refs['cauchy'] = {
                'full':   _fwn_entry(rd_c_f, 'cauchy', _full_lo_cm, _full_hi_cm),
                'wide':   _fwn_entry(rd_c_w, 'cauchy', _wide_lo_cm, _wide_hi_cm),
                **({'narrow': _fwn_entry(rd_c_n, 'cauchy', _narrow_lo_cm, _narrow_hi_cm)}
                   if rd_c_n is not None else {}),
            }
        if rd_l_f is not None:
            _fwn_refs['linear_n'] = {
                'full':   _fwn_entry(rd_l_f, 'linear_n', _full_lo_cm, _full_hi_cm),
                'wide':   _fwn_entry(rd_l_w, 'linear_n', _wide_lo_cm, _wide_hi_cm),
                **({'narrow': _fwn_entry(rd_l_n, 'linear_n', _narrow_lo_cm, _narrow_hi_cm)}
                   if rd_l_n is not None else {}),
            }
        _cnt_narrow_entry = _fwn_cnt_entry(cnt_result, 'narrow',
                                            _narrow_lo_cm, _narrow_hi_cm)
        _fwn_refs['constant_n'] = {
            'full':   _fwn_cnt_entry(cnt_result, 'full', _full_lo_cm, _full_hi_cm),
            'wide':   _fwn_cnt_entry(cnt_result, 'wide', _wide_lo_cm, _wide_hi_cm),
            **({'narrow': _cnt_narrow_entry} if _cnt_narrow_entry else {}),
        }
        for msv_model, msv_data in msv_results.items():
            if msv_data is not None:
                msv_data['fwn_refs'] = _fwn_refs.get(msv_model, {})
        # Plot — save in fig_dir (falls back to out_dir)
        if SAVE_FIGS and PLOT_MULTISCALE:
            _lbl_clean = label.replace(' ', '_').replace('/', '_')
            _msv_dir = Path(fig_dir) if fig_dir is not None else (Path(out_dir) if out_dir is not None else Path('.'))
            _msv_ch_dir = _msv_dir / f'{base_stem}_{method}' / _lbl_clean
            _msv_pw_root = _msv_ch_dir / 'multiscale'
            _msv_pw_root.mkdir(parents=True, exist_ok=True)
            _msv_path = _msv_pw_root / 'variance.png'
            try:
                _msv_df = _msv_results_to_df(msv_results, channel=label)
                plot_multiscale_variance(_msv_df, _msv_path,
                                         label=f'{base_stem} {label}',
                                         channel=label)
            except Exception as e:
                print(f"    {label:20s}  multiscale variance plot FAILED: {e}")
            _msv_pw_path = _msv_ch_dir / 'multiscale.png'
            _msv_pw_pm = pressure_medium if label == 'Background' else None
            _sw_df = _msv_fwn_refs_to_df(msv_results, channel=label)
            try:
                plot_multiscale_perwindow(_msv_df, _msv_pw_path,
                                         label=f'{base_stem} {label}',
                                         pressure_medium=_msv_pw_pm,
                                         fits_singlewindow_df=_sw_df,
                                         channel=label,
                                         inner_name='perwindow')
            except Exception as e:
                print(f"    {label:20s}  multiscale per-window plot FAILED: {e}")
            # _msv_pw_sw_path = _msv_dir / f'{base_stem}_multiscale_perwindow_{_lbl_clean}_smallest.png'
            # try:
            #     plot_multiscale_perwindow(_msv_df, _msv_pw_sw_path,
            #                              label=f'{base_stem} {label}',
            #                              pressure_medium=_msv_pw_pm,
            #                              fits_singlewindow_df=_sw_df,
            #                              channel=label,
            #                              width_indices=0)
            # except Exception as e:
            #     print(f"    {label:20s}  multiscale per-window smallest plot FAILED: {e}")

    # ---- Assemble result dict ----
    # Primary model: prefer constant_n, then cauchy, then linear_n
    if cnt_result is not None:
        _pri_n = cnt_result['n_mean_wide']
        _pri_t = cnt_result['t_um_wide']
        _pri_nt = cnt_result['nt_um_wide']
        _pri_V = cnt_result.get('V_wide', 0.0)
        _pri_clean = I_clean_cw_wide
        _pri_laun = None
        _pri_fringe = cnt_result.get('fringe')
    elif rd_c_w is not None:
        _pri_n = rd_c_w['n_mean']
        _pri_t = rd_c_w['t_um']
        _pri_nt = rd_c_w['nt_um']
        _pri_V = float(np.mean(V_wl_c)) if V_wl_c is not None else 0.0
        _pri_clean = I_clean_c_wide
        _pri_laun = I_laun_c
        _pri_fringe = fringe_c
    elif rd_l_w is not None:
        _pri_n = rd_l_w['n_mean']
        _pri_t = rd_l_w['t_um']
        _pri_nt = rd_l_w['nt_um']
        _pri_V = 0.0
        _pri_clean = I_clean_l_wide
        _pri_laun = I_laun_l
        _pri_fringe = fringe_l
    else:
        _pri_n = _pri_t = _pri_nt = _pri_V = 0.0
        _pri_clean = raw.copy()
        _pri_laun = None
        _pri_fringe = None

    result = dict(
        raw=raw, fft_info=fft_info, no_fringe=False,
        A=rd_c_w.get('A', _pri_n) if rd_c_w else _pri_n,
        B=rd_c_w.get('B', 0) if rd_c_w else 0,
        t_um=_pri_t, V=_pri_V,
        I_laun=_pri_laun, fringe=_pri_fringe, I_clean=_pri_clean,
        constant_n_cw=cnt_result,
        sellmeier=None,
        multiscale=msv_results,
        **({'norm_u_narrow': norm_u_narrow, 'wn_u_narrow': wn_u_narrow}
           if wn_u_narrow is not None else {}),
    )

    # Conditional model sub-dicts
    if rd_c_w is not None:
        _cauchy_narrow_kw = (dict(
            t_um_narrow=rd_c_n['t_um'],
            n_mean_narrow=rd_c_n['n_mean'],
            nt_um_narrow=rd_c_n['nt_um'],
            phi0_narrow=rd_c_n.get('phi0', 0),
            A_narrow=rd_c_n.get('A', rd_c_n['n_mean']),
            B_narrow=rd_c_n.get('B', 0),
            I_clean_narrow=I_clean_c_narrow,
            fringe_win_narrow=fwin_c_n, fringe_win_wn_narrow=wn_u_c_n,
        ) if rd_c_n is not None else {})
        result['cauchy'] = dict(
            t_um_full=rd_c_f['t_um'], n_mean_full=rd_c_f['n_mean'], nt_um_full=rd_c_f['nt_um'],
            phi0_full=rd_c_f.get('phi0', 0),
            A_full=rd_c_f.get('A', rd_c_f['n_mean']), B_full=rd_c_f.get('B', 0),
            t_um_wide=rd_c_w['t_um'], n_mean_wide=rd_c_w['n_mean'], nt_um_wide=rd_c_w['nt_um'],
            phi0_wide=rd_c_w.get('phi0', 0),
            A_wide=rd_c_w.get('A', rd_c_w['n_mean']), B_wide=rd_c_w.get('B', 0),
            t_um_fine=(rd_c_fine['t_um'] if rd_c_fine is not None else None),
            n_mean_fine=(rd_c_fine['n_mean'] if rd_c_fine is not None else None),
            nt_um_fine=(rd_c_fine['nt_um'] if rd_c_fine is not None else None),
            phi0_fine=(rd_c_fine.get('phi0', 0) if rd_c_fine is not None else None),
            A_fine=(rd_c_fine.get('A', rd_c_fine['n_mean']) if rd_c_fine is not None else None),
            B_fine=(rd_c_fine.get('B', 0) if rd_c_fine is not None else None),
            sigma_fine=sigma_c_fine,
            I_laun=I_laun_c, fringe=fringe_c,
            I_clean_full=I_clean_c_full, I_clean_wide=I_clean_c_wide,
            I_clean_fine=I_clean_c_fine,
            fringe_win_full=fwin_c_f, fringe_win_wn_full=wn_u_c_f,
            fringe_win_wide=fwin_c_w, fringe_win_wn_wide=wn_u_c_w,
            fringe_win_fine=fwin_c_fine, fringe_win_wn_fine=wn_u_c_fine,
            wn_fit_lo=FINE_WN_LO, wn_fit_hi=FINE_WN_HI,
            **_cauchy_narrow_kw)
    if rd_l_w is not None:
        _linear_narrow_kw = (dict(
            t_um_narrow=rd_l_n['t_um'],
            n_mean_narrow=rd_l_n['n_mean'],
            nt_um_narrow=rd_l_n['nt_um'],
            n0_narrow=rd_l_n.get('n0', rd_l_n['n_mean']),
            n1_narrow=rd_l_n.get('n1', 0),
            phi0_narrow=rd_l_n.get('phi0', 0),
            I_clean_narrow=I_clean_l_narrow,
            fringe_win_narrow=fwin_l_n, fringe_win_wn_narrow=wn_u_l_n,
        ) if rd_l_n is not None else {})
        result['linear_n'] = dict(
            t_um_full=rd_l_f['t_um'], n_mean_full=rd_l_f['n_mean'], nt_um_full=rd_l_f['nt_um'],
            n0_full=rd_l_f.get('n0', rd_l_f['n_mean']), n1_full=rd_l_f.get('n1', 0),
            phi0_full=rd_l_f.get('phi0', 0),
            t_um_wide=rd_l_w['t_um'], n_mean_wide=rd_l_w['n_mean'], nt_um_wide=rd_l_w['nt_um'],
            n0_wide=rd_l_w.get('n0', rd_l_w['n_mean']), n1_wide=rd_l_w.get('n1', 0),
            phi0_wide=rd_l_w.get('phi0', 0),
            t_um_fine=(rd_l_fine['t_um'] if rd_l_fine is not None else None),
            n_mean_fine=(rd_l_fine['n_mean'] if rd_l_fine is not None else None),
            nt_um_fine=(rd_l_fine['nt_um'] if rd_l_fine is not None else None),
            n0_fine=(rd_l_fine.get('n0', rd_l_fine['n_mean']) if rd_l_fine is not None else None),
            n1_fine=(rd_l_fine.get('n1', 0) if rd_l_fine is not None else None),
            phi0_fine=(rd_l_fine.get('phi0', 0) if rd_l_fine is not None else None),
            sigma_fine=sigma_l_fine,
            I_laun=I_laun_l, fringe=fringe_l,
            I_clean_full=I_clean_l_full, I_clean_wide=I_clean_l_wide,
            I_clean_fine=I_clean_l_fine,
            fringe_win_full=fwin_l_f, fringe_win_wn_full=wn_u_l_f,
            fringe_win_wide=fwin_l_w, fringe_win_wn_wide=wn_u_l_w,
            fringe_win_fine=fwin_l_fine, fringe_win_wn_fine=wn_u_l_fine,
            wn_fit_lo=FINE_WN_LO, wn_fit_hi=FINE_WN_HI,
            **_linear_narrow_kw)

    result['demod'] = demod_dict

    # Primary defringed: constant_n > cauchy > linear_n > raw
    _primary_clean = (I_clean_cw_wide if I_clean_cw_wide is not None
                      else I_clean_c_wide if I_clean_c_wide is not None
                      else I_clean_l_wide if I_clean_l_wide is not None
                      else raw.copy())
    return result, _primary_clean, I_clean_l_wide, I_clean_s_wide


def _find_col(df, *candidates):
    """Return the first column name in df that starts with any candidate (case-insensitive)."""
    for cand in candidates:
        for c in df.columns:
            if c.strip().lower().startswith(cand.lower()):
                return c
    raise KeyError(f"No column matching any of {candidates} in {list(df.columns)}")


# -- Per-spectrum CSV layer (fit results → CSVs, CSVs → DataFrames) ----------

_SINGLEWINDOW_RANGES = ['fine', 'narrow', 'wide', 'full']
_SINGLEWINDOW_MODEL_KEYS = [
    ('cauchy',         'cauchy'),
    ('linear_n',       'linear_n'),
    ('constant_n_cw',  'constant_n'),
    ('sellmeier',      'sellmeier'),
]

# Per-model parameter columns. constant_n's "n" is a fitted parameter, not a
# mean — it gets its own n_constant / n_constant_sig columns at the CSV layer
# (in-memory dicts still use n_mean/n_mean_err for cross-model uniformity).
_MODEL_PARAM_COLS = {
    'cauchy':     ['A', 'B'],
    'linear_n':   ['n0', 'n1'],
    'sellmeier':  ['B1', 'C1', 'B2', 'C2'],
    'constant_n': ['n_constant', 'n_constant_sig'],
}

_AVERAGING_MODELS = {'cauchy', 'linear_n', 'sellmeier'}


def _excluded_param_cols(models_to_keep):
    """Param columns to drop from CSVs for dispersion models not in this run."""
    drop = []
    for model, cols in _MODEL_PARAM_COLS.items():
        if model not in models_to_keep:
            drop.extend(cols)
    # n_mean/n_mean_err only meaningful for averaging models
    if not (_AVERAGING_MODELS & set(models_to_keep)):
        drop.extend(['n_mean', 'n_mean_err'])
    return drop


def _constant_n_to_csv_columns(df):
    """Move constant_n rows' n_mean/n_mean_err values into n_constant/n_constant_sig.

    For constant_n the value is the fitted parameter, not a mean — at the CSV
    layer we use semantically-correct names. In-memory representations keep
    n_mean for cross-model uniformity.
    """
    if df is None or len(df) == 0 or 'model' not in df.columns:
        return df
    is_const = df['model'] == 'constant_n'
    if 'n_constant' not in df.columns:
        df['n_constant'] = np.nan
    if 'n_constant_sig' not in df.columns:
        df['n_constant_sig'] = np.nan
    if is_const.any():
        if 'n_mean' in df.columns:
            df.loc[is_const, 'n_constant'] = df.loc[is_const, 'n_mean']
            df.loc[is_const, 'n_mean'] = np.nan
        if 'n_mean_err' in df.columns:
            df.loc[is_const, 'n_constant_sig'] = df.loc[is_const, 'n_mean_err']
            df.loc[is_const, 'n_mean_err'] = np.nan
    return df


def _constant_n_from_csv_columns(df):
    """Inverse of `_constant_n_to_csv_columns`: backfill in-memory n_mean from
    n_constant on constant_n rows so downstream plot code (which keys off
    n_mean uniformly) keeps working."""
    if df is None or len(df) == 0 or 'model' not in df.columns:
        return df
    is_const = df['model'] == 'constant_n'
    if not is_const.any():
        return df
    if 'n_constant' in df.columns:
        if 'n_mean' not in df.columns:
            df['n_mean'] = np.nan
        df.loc[is_const, 'n_mean'] = df.loc[is_const, 'n_constant']
    if 'n_constant_sig' in df.columns:
        if 'n_mean_err' not in df.columns:
            df['n_mean_err'] = np.nan
        df.loc[is_const, 'n_mean_err'] = df.loc[is_const, 'n_constant_sig']
    return df


def _singlewindow_records(fits):
    """One dict per (channel, model, range) single-window fit. Skips fringe-less channels."""
    for channel, fit in fits.items():
        if not isinstance(fit, dict) or fit.get('no_fringe', False):
            continue
        for fit_key, model_name in _SINGLEWINDOW_MODEL_KEYS:
            md = fit.get(fit_key)
            if not md:
                continue
            for rng in _SINGLEWINDOW_RANGES:
                n_mean = md.get(f'n_mean_{rng}')
                if n_mean is None:
                    continue
                # Range bounds in cm⁻¹ (matching fits_multiscale's wn_lo_cm/wn_hi_cm
                # convention from multiscale_variance_analysis line ~1502).
                if rng == 'fine':
                    _wlo = md.get('wn_fit_lo')
                    _whi = md.get('wn_fit_hi')
                    _wlo_cm = _wlo * 1e7 if _wlo is not None else np.nan
                    _whi_cm = _whi * 1e7 if _whi is not None else np.nan
                elif rng == 'narrow':
                    _wlo_cm = 1e7 / FIT_WL_MAX_NM
                    _whi_cm = 1e7 / FIT_WL_MIN_NM
                elif rng == 'wide':
                    _wlo_cm = WIDE_LO * 1e7 if WIDE_LO is not None else np.nan
                    _whi_cm = WIDE_HI * 1e7 if WIDE_HI is not None else np.nan
                else:  # 'full'
                    _wlo_cm = FULL_WN_LO * 1e7 if FULL_WN_LO is not None else np.nan
                    _whi_cm = FULL_WN_CAP * 1e7 if FULL_WN_CAP is not None else np.nan
                rec = {
                    'channel': channel,
                    'model': model_name,
                    'range': rng,
                    'wn_lo_cm': _wlo_cm,
                    'wn_hi_cm': _whi_cm,
                    'n_mean': n_mean,
                    't': md.get(f't_um_{rng}'),
                    'nt': md.get(f'nt_um_{rng}'),
                    'phi0': md.get(f'phi0_{rng}'),
                    'n_mean_err': np.nan, 't_err': np.nan,
                    'nt_err': np.nan, 'phi0_err': np.nan,
                    'A': np.nan, 'B': np.nan,
                    'n0': np.nan, 'n1': np.nan,
                    'B1': np.nan, 'C1': np.nan, 'B2': np.nan, 'C2': np.nan,
                }
                if rng == 'fine':
                    sig = md.get('sigma_fine') or {}
                    rec['n_mean_err'] = sig.get('n_mean', np.nan)
                    rec['t_err'] = sig.get('t_um', np.nan)
                    rec['nt_err'] = sig.get('nt_um', np.nan)
                    rec['phi0_err'] = sig.get('phi0', np.nan)
                if model_name == 'cauchy':
                    rec['A'] = md.get(f'A_{rng}', np.nan)
                    rec['B'] = md.get(f'B_{rng}', np.nan)
                elif model_name == 'linear_n':
                    rec['n0'] = md.get(f'n0_{rng}', np.nan)
                    rec['n1'] = md.get(f'n1_{rng}', np.nan)
                yield rec


def _msv_window_record(channel, model_name, wr, include_width=False, width_cm=None):
    """Build one per-window record dict (for fits_multiscale rows)."""
    rec = {
        'channel': channel,
        'model': model_name,
        'wn_center_cm': wr.get('wn_center_cm'),
        'wn_lo_cm': wr.get('wn_lo_cm'),
        'wn_hi_cm': wr.get('wn_hi_cm'),
        'n_mean': wr.get('n_mean'),
        't': wr.get('t'),
        'nt': wr.get('nt'),
        'phi0': wr.get('phi0'),
        'n_mean_err': wr.get('n_mean_err', np.nan),
        't_err': wr.get('t_err', np.nan),
        'nt_err': wr.get('nt_err', np.nan),
        'phi0_err': wr.get('phi0_err', np.nan),
        'A': wr.get('A', np.nan),
        'B': wr.get('B', np.nan),
        'n0': wr.get('n0', np.nan),
        'n1': wr.get('n1', np.nan),
        'B1': wr.get('B1', np.nan),
        'C1': wr.get('C1', np.nan),
        'B2': wr.get('B2', np.nan),
        'C2': wr.get('C2', np.nan),
    }
    if include_width:
        rec['width_cm'] = width_cm
    return rec


def _multiscale_records_by_width(fits):
    """Group all per-window multiscale fits by width. Returns {width_cm: [records]}."""
    by_width = {}
    for channel, fit in fits.items():
        if not isinstance(fit, dict) or fit.get('no_fringe', False):
            continue
        msv_dict = fit.get('multiscale')
        if not msv_dict:
            continue
        for model_name, msv in msv_dict.items():
            if msv is None:
                continue
            for width, pw_list in (msv.get('per_window') or {}).items():
                width_f = float(width)
                for wr in pw_list:
                    by_width.setdefault(width_f, []).append(
                        _msv_window_record(channel, model_name, wr))
    return by_width


def _msv_results_to_df(msv_results, channel):
    """Convert one channel's msv_results dict → fits_multiscale-shaped DataFrame.

    Rows include a `width_cm` column (matches the read-back schema from
    `read_per_spectrum_csvs`). Used at compute time so the new
    `plot_multiscale_variance` (which reads a DataFrame) can be called from
    `_run_all_fitters` without a disk round-trip.
    """
    records = []
    for model_name, msv in (msv_results or {}).items():
        if msv is None:
            continue
        for width, pw_list in (msv.get('per_window') or {}).items():
            width_f = float(width)
            for wr in pw_list:
                records.append(_msv_window_record(
                    channel, model_name, wr, include_width=True, width_cm=width_f))
    return pd.DataFrame(records)


def _msv_fwn_refs_to_df(msv_results, channel):
    """Convert msv_results[*]['fwn_refs'] → fits_singlewindow-shaped DataFrame.

    The output covers narrow/wide/full ranges (no `fine`). Used at compute time
    so `plot_multiscale_perwindow`'s reference overlays can be sourced from a
    DataFrame matching the disk schema, without a round-trip through CSV.
    """
    records = []
    for model_name, msv in (msv_results or {}).items():
        if msv is None:
            continue
        for range_name, ref in (msv.get('fwn_refs') or {}).items():
            if not ref:
                continue
            records.append({
                'channel': channel,
                'model': model_name,
                'range': range_name,
                'wn_lo_cm': ref.get('wn_lo_cm'),
                'wn_hi_cm': ref.get('wn_hi_cm'),
                'n_mean': ref.get('n_mean'),
                't': ref.get('t'),
                'nt': ref.get('nt'),
                'phi0': ref.get('phi0'),
                'A': ref.get('A', np.nan),
                'B': ref.get('B', np.nan),
                'n0': ref.get('n0', np.nan),
                'n1': ref.get('n1', np.nan),
                'B1': ref.get('B1', np.nan),
                'C1': ref.get('C1', np.nan),
                'B2': ref.get('B2', np.nan),
                'C2': ref.get('C2', np.nan),
            })
    return pd.DataFrame(records)


def _fft_peaks_records(fits, n_peaks=10):
    """Top-N FFT peaks per (channel, range)."""
    for channel, fit in fits.items():
        if not isinstance(fit, dict) or fit.get('no_fringe', False):
            continue
        fft_info = fit.get('fft_info')
        if not fft_info:
            continue
        # 'narrow' range from main fft_info
        for rng_key, rng_name in [(None, 'narrow'), ('fft_wide', 'wide'), ('fft_full', 'full')]:
            sub = fft_info if rng_key is None else fft_info.get(rng_key)
            if not sub:
                continue
            peaks = sub.get('peaks_sorted')
            freqs = sub.get('freqs')
            amp = sub.get('fft_amp')
            cplx = sub.get('fft_complex')
            if peaks is None or freqs is None or amp is None:
                continue
            for rank, pidx in enumerate(list(peaks)[:n_peaks], start=1):
                yield {
                    'channel': channel,
                    'range': rng_name,
                    'rank': rank,
                    'nt_um': (float(freqs[pidx]) / 2.0) * _NM_TO_UM,
                    'amplitude': float(amp[pidx]),
                    'phase': float(np.angle(cplx[pidx])) if cplx is not None else np.nan,
                }


def _demod_params_records(fits):
    """Yield demod scalar nt values per (channel, variant)."""
    _VARIANTS = [('raw', 'nt_raw'), ('det', 'nt_det'), ('env', 'nt_env'),
                 ('de', 'nt_de'), ('post_trend', 'nt_post_trend'),
                 ('post_midline', 'nt_post_midline'), ('sg', 'nt_sg'),
                 ('us', 'nt_us'), ('als', 'nt_als'), ('rb', 'nt_rb'),
                 ('notch', 'nt_notch'),
                 ('cauchy', 'nt_cauchy'), ('linear', 'nt_linear'), ('constant', 'nt_constant')]
    for channel, fit in fits.items():
        if not isinstance(fit, dict) or fit.get('no_fringe', False):
            continue
        demod = fit.get('demod')
        if not demod:
            continue
        for variant, key in _VARIANTS:
            val = demod.get(key)
            if val is None:
                continue
            yield {'channel': channel, 'variant': variant, 'nt_um': float(val)}


def write_per_spectrum_csvs(fits, abs_df, wl, plotdata_spectrum_dir):
    """Write all per-spectrum fit-result CSVs into plotdata_spectrum_dir.

    Files written (when data is available):
      fits_singlewindow/<range>.csv  (range ∈ {fine, narrow, wide, full})
      fits_multiscale/<W>cm.csv      (one per multiscale width)
      fits_demod/params.csv          (V/phase derivable at render time)
      fft_peaks/<range>.csv          (range ∈ {narrow, wide, full})

    abs_df is currently unused — absorbance is re-derived at render time from
    the input CSV (raw BG, Sample, Dark) plus fits_singlewindow params.
    Notch-sweep results are also re-derived at render time (cheap; fully
    determined by raw + nt + the swept notch half-widths).
    """
    plotdata_spectrum_dir = Path(plotdata_spectrum_dir)

    # Collect all records up front so we can skip mkdir entirely when there's
    # nothing to write (e.g., a spectrum where both channels had no fringe).
    sw_records = list(_singlewindow_records(fits))
    by_width = _multiscale_records_by_width(fits)
    demod_records = list(_demod_params_records(fits))
    peak_records = list(_fft_peaks_records(fits))
    if not (sw_records or by_width or demod_records or peak_records):
        return  # nothing to write — leave no empty folder behind

    plotdata_spectrum_dir.mkdir(parents=True, exist_ok=True)

    # Drop param columns for dispersion models not selected on this run
    # (e.g. with --dispersion constant_n, A/B/n0/n1/B1/C1/B2/C2 are absent).
    drop_unused = _excluded_param_cols(MSV_MODELS_TO_RUN)

    # 1. fits_singlewindow/<range>.csv (one file per range; range moves into file name)
    if sw_records:
        sw_dir = plotdata_spectrum_dir / 'fits_singlewindow'
        sw_dir.mkdir(exist_ok=True)
        sw_df = pd.DataFrame(sw_records)
        _constant_n_to_csv_columns(sw_df)
        # Convenience copy of fine.csv: <out_root>/AccessibleCopies/<dataset>/<stem>_fine.csv
        # (plotdata_spectrum_dir = <out_root>/<folder>_..._plotdata/<stem>)
        out_root = plotdata_spectrum_dir.parent.parent
        plotdata_folder_name = plotdata_spectrum_dir.parent.name  # e.g. Chewy_..._Defringed_eremets_phi0_plotdata
        if plotdata_folder_name.endswith('_plotdata'):
            _dataset_full = plotdata_folder_name[:-len('_plotdata')]
        else:
            _dataset_full = plotdata_folder_name
        # Strip _Defringed_<model>_<phi0> suffix to get the clean dataset name
        if '_Defringed_' in _dataset_full:
            dataset_name = _dataset_full.split('_Defringed_')[0]
        else:
            dataset_name = _dataset_full
        ac_dir = out_root / 'AccessibleCopies' / dataset_name
        stem = plotdata_spectrum_dir.name
        for rng, group in sw_df.groupby('range'):
            drop_cols = ['range'] + [c for c in drop_unused if c in group.columns]
            out = group.drop(columns=drop_cols)
            out.to_csv(sw_dir / f'{rng}.csv', index=False)
            if rng == 'fine':
                ac_dir.mkdir(parents=True, exist_ok=True)
                out.to_csv(ac_dir / f'{stem}_fine.csv', index=False)

    # 2. fits_multiscale/<W>cm.csv
    if by_width:
        ms_dir = plotdata_spectrum_dir / 'fits_multiscale'
        ms_dir.mkdir(exist_ok=True)
        for width_f, recs in by_width.items():
            df = pd.DataFrame(recs)
            _constant_n_to_csv_columns(df)
            ms_drop = [c for c in drop_unused if c in df.columns]
            if ms_drop:
                df = df.drop(columns=ms_drop)
            df.to_csv(ms_dir / f'{int(round(width_f))}cm.csv', index=False)

    # 3. fits_demod/params.csv (curves not stored — derivable from raw + nt)
    if demod_records:
        demod_dir = plotdata_spectrum_dir / 'fits_demod'
        demod_dir.mkdir(exist_ok=True)
        pd.DataFrame(demod_records).to_csv(demod_dir / 'params.csv', index=False)

    # 4. fft_peaks/<range>.csv (one file per range; range moves into file name)
    if peak_records:
        peaks_dir = plotdata_spectrum_dir / 'fft_peaks'
        peaks_dir.mkdir(exist_ok=True)
        peaks_df = pd.DataFrame(peak_records)
        for rng, group in peaks_df.groupby('range'):
            group.drop(columns=['range']).to_csv(peaks_dir / f'{rng}.csv', index=False)

    # notch_sweep and absorbance intentionally not written — both are cheap
    # to re-derive at render time from raw + stored fit params.


def read_per_spectrum_csvs(plotdata_spectrum_dir):
    """Inverse of write. Returns a dict of DataFrames with keys:
      'fits_singlewindow' — concatenated across all per-range files; recovers `range` column from file name.
      'fits_multiscale'   — concatenated across all per-width files; recovers `width_cm` column.
      'demod_params'      — single file as-is.
      'fft_peaks'         — concatenated across all per-range files; recovers `range` column.
    Notch-sweep results are not stored on disk; re-derived at render time.
    Missing files/dirs simply yield missing keys.
    """
    plotdata_spectrum_dir = Path(plotdata_spectrum_dir)
    out = {}
    if not plotdata_spectrum_dir.is_dir():
        return out

    sw_dir = plotdata_spectrum_dir / 'fits_singlewindow'
    if sw_dir.is_dir():
        sw_dfs = []
        for csv in sorted(sw_dir.glob('*.csv')):
            df = pd.read_csv(csv)
            df['range'] = csv.stem
            sw_dfs.append(df)
        if sw_dfs:
            out['fits_singlewindow'] = _constant_n_from_csv_columns(
                pd.concat(sw_dfs, ignore_index=True))

    ms_dir = plotdata_spectrum_dir / 'fits_multiscale'
    if ms_dir.is_dir():
        ms_dfs = []
        for csv in sorted(ms_dir.glob('*cm.csv')):
            stem = csv.stem  # e.g. '1000cm'
            try:
                width_cm = float(stem.replace('cm', ''))
            except ValueError:
                continue
            df = pd.read_csv(csv)
            df['width_cm'] = width_cm
            ms_dfs.append(df)
        if ms_dfs:
            out['fits_multiscale'] = _constant_n_from_csv_columns(
                pd.concat(ms_dfs, ignore_index=True))

    demod_dir = plotdata_spectrum_dir / 'fits_demod'
    if demod_dir.is_dir():
        params_path = demod_dir / 'params.csv'
        if params_path.exists():
            out['demod_params'] = pd.read_csv(params_path)

    peaks_dir = plotdata_spectrum_dir / 'fft_peaks'
    if peaks_dir.is_dir():
        peaks_dfs = []
        for csv in sorted(peaks_dir.glob('*.csv')):
            df = pd.read_csv(csv)
            df['range'] = csv.stem
            peaks_dfs.append(df)
        if peaks_dfs:
            out['fft_peaks'] = pd.concat(peaks_dfs, ignore_index=True)

    return out


def _params_from_singlewindow_row(model_name, row):
    """Build a params list for `_defringe_from_params` from one fits_singlewindow row.

    Returns None if the row lacks required values.

    The CSV's `t` column is in µm; fitter params consume t in nm (paired with
    wn in 1/nm), so we scale up here at the boundary.
    """
    def _get(k):
        v = row.get(k)
        return None if v is None or (isinstance(v, float) and pd.isna(v)) else float(v)
    t_um_val = _get('t')
    phi0 = _get('phi0')
    if phi0 is None:
        phi0 = 0.0
    if t_um_val is None:
        return None
    t_val = t_um_val * 1000.0
    if model_name == 'cauchy':
        A = _get('A'); B = _get('B')
        if A is None or B is None:
            return None
        return [A, B, t_val, phi0]
    if model_name == 'linear_n':
        n0 = _get('n0'); n1 = _get('n1')
        if n0 is None or n1 is None:
            return None
        return [n0, n1, t_val, phi0]
    if model_name == 'sellmeier':
        B1 = _get('B1'); C1 = _get('C1'); B2 = _get('B2'); C2 = _get('C2')
        if any(v is None for v in (B1, C1, B2, C2)):
            return None
        return [B1, C1, B2, C2, t_val, phi0]
    if model_name == 'constant_n':
        n_mean = _get('n_mean')
        if n_mean is None:
            return None
        return [n_mean, t_val, phi0]
    return None


def _rebuild_model_dict(model_name, sw_chan_model_df, wl, raw):
    """Build one channel's model dict (cauchy / linear_n / constant_n_cw shape)
    from the fits_singlewindow rows for that (channel, model). Re-defringes
    each range from the stored params using `_defringe_from_params`.

    Returns None if no wide-range row is present — plot_overview accesses
    `fw['fringe']` unconditionally, and the wide range is what populates that
    field, so a model dict without wide can't render correctly. This honors
    plot_overview's contract (model dict either fully present or absent).
    """
    d = {}
    if sw_chan_model_df is None or len(sw_chan_model_df) == 0:
        return None
    rows_by_range = {r['range']: r for r in sw_chan_model_df.to_dict('records')}
    if 'wide' not in rows_by_range:
        return None
    for rng in ('full', 'wide', 'narrow', 'fine'):
        row = rows_by_range.get(rng)
        if row is None:
            # Wide is required; for optional ranges (full/narrow/fine) omit the
            # keys entirely so `key in d` / `d.get(key)` reflect actual absence.
            if rng == 'wide':
                return None
            continue
        d[f't_um_{rng}'] = row.get('t')
        d[f'n_mean_{rng}'] = row.get('n_mean')
        d[f'nt_um_{rng}'] = row.get('nt')
        d[f'phi0_{rng}'] = row.get('phi0')
        params = _params_from_singlewindow_row(model_name, row)
        if params is None:
            if rng == 'wide':
                return None
            continue
        try:
            _, _, fringe_arr, I_clean_arr, I_laun_arr = _defringe_from_params_impl(
                params, wl, raw, model_name)
        except Exception as e:
            if rng == 'wide':
                print(f"[_rebuild_model_dict] {model_name}: wide-range "
                      f"defringe failed ({e!r}); returning None")
                return None
            continue
        d[f'I_clean_{rng}'] = I_clean_arr
        # Top-level `fringe` and `I_laun` come from the wide-range fit (matches compute path)
        if rng == 'wide':
            d['fringe'] = fringe_arr
            d['I_laun'] = I_laun_arr

    # Cauchy-specific A/B per range (top-level convention used by some callers)
    if model_name == 'cauchy':
        for rng in ('full', 'wide', 'narrow', 'fine'):
            row = rows_by_range.get(rng)
            if row is None:
                continue
            if row.get('A') is not None:
                d[f'A_{rng}'] = row.get('A')
            if row.get('B') is not None:
                d[f'B_{rng}'] = row.get('B')
    elif model_name == 'linear_n':
        for rng in ('full', 'wide', 'narrow', 'fine'):
            row = rows_by_range.get(rng)
            if row is None:
                continue
            if row.get('n0') is not None:
                d[f'n0_{rng}'] = row.get('n0')
            if row.get('n1') is not None:
                d[f'n1_{rng}'] = row.get('n1')

    # Standard wn-range bounds (used by overlays)
    d['wn_fit_lo'] = FINE_WN_LO
    d['wn_fit_hi'] = FINE_WN_HI
    return d


def _rebuild_multiscale_dict_from_df(ms_chan_df, sw_chan_df):
    """Build the multiscale dict {model: msv_dict} from per-channel DataFrames.

    Reproduces the shape that plot_overview reads: each msv_dict has
    `widths_cm`, `per_window`, `model`, and `fwn_refs` keys.
    """
    out = {}
    if ms_chan_df is None or len(ms_chan_df) == 0:
        return out
    for model, model_df in ms_chan_df.groupby('model'):
        widths = sorted({float(w) for w in model_df['width_cm'].unique()})
        per_window = {}
        for width in widths:
            grp = model_df[model_df['width_cm'] == width].sort_values('wn_center_cm')
            wrs = grp.to_dict('records')
            for wr in wrs:
                wr['_model'] = model
            per_window[width] = wrs
        msv = {
            'model': model,
            'widths_cm': np.asarray(widths),
            'per_window': per_window,
            'fwn_refs': {},
        }
        # Populate fwn_refs from singlewindow narrow/wide/full rows for this (channel, model)
        if sw_chan_df is not None and len(sw_chan_df) > 0:
            sw_model = sw_chan_df[sw_chan_df['model'] == model]
            for rng in ('full', 'wide', 'narrow'):
                rrows = sw_model[sw_model['range'] == rng]
                if not rrows.empty:
                    ref = rrows.iloc[0].to_dict()
                    ref['_model'] = model
                    msv['fwn_refs'][rng] = ref
        out[model] = msv
    return out


def _phi0_or_zero(row):
    """Read phi0 from a singlewindow row, defaulting to 0.0 if missing/NaN."""
    val = row.get('phi0', np.nan)
    return 0.0 if pd.isna(val) else float(val)


def _rebuild_fits_for_overview(plotdata_spectrum_dir, input_csv_path, pd_data=None):
    """Reconstruct (wl, fits, abs_df) from disk so plot_overview can replot.

    Reads the input absorbance CSV (raw BG/Sample/Dark) plus the per-spectrum
    plotdata folder (singlewindow, multiscale, demod) and returns the same
    shapes as `process_file` produces at compute time.

    pd_data: optional pre-loaded dict from `read_per_spectrum_csvs`. Caller
    can pass it to avoid re-reading the same files (the replot dispatcher
    needs the same DataFrames separately for multiscale plot calls).
    """
    plotdata_spectrum_dir = Path(plotdata_spectrum_dir)
    input_csv_path = Path(input_csv_path)

    # --- Input CSV ---
    df = pd.read_csv(input_csv_path)
    wl = df[_find_col(df, 'Wavelength')].values.astype(float)
    dark = df[_find_col(df, 'Dark')].values.astype(float)
    bg_raw = df[_find_col(df, 'Background')].values.astype(float)
    s_raw = df[_find_col(df, 'Sample')].values.astype(float)
    bg_dark_sub = bg_raw - dark
    s_dark_sub = s_raw - dark
    noise_floor = local_noise_floor(dark)

    # --- Plotdata ---
    if pd_data is None:
        pd_data = read_per_spectrum_csvs(plotdata_spectrum_dir)
    sw_df = pd_data.get('fits_singlewindow', pd.DataFrame())
    ms_df = pd_data.get('fits_multiscale', pd.DataFrame())
    demod_df = pd_data.get('demod_params', pd.DataFrame())

    # --- Per-channel fit dicts ---
    fits = {}
    for channel, raw in [('Background', bg_raw), ('Sample', s_raw)]:
        raw_minus_dark = raw - dark

        sw_chan = sw_df[sw_df['channel'] == channel] if (
            not sw_df.empty and 'channel' in sw_df.columns) else pd.DataFrame()
        ms_chan = ms_df[ms_df['channel'] == channel] if (
            not ms_df.empty and 'channel' in ms_df.columns) else pd.DataFrame()

        # No-fringe channel: mirror compute-path no_fringe storage by re-running
        # the FFT (narrow + wide + full) so Row 3's diagnostic still has data
        # to plot. plot_overview branches on no_fringe for model-dependent rows.
        if sw_chan.empty:
            narrow_vis_nf = (wl >= FIT_WL_MIN_NM) & (wl <= FIT_WL_MAX_NM)
            try:
                _, fft_info_nf = fft_initial_guess(wl[narrow_vis_nf], raw[narrow_vis_nf])
            except Exception:
                fft_info_nf = None
            if fft_info_nf is not None:
                fft_info_nf['wn_fit_lo'] = 1.0 / FIT_WL_MAX_NM
                fft_info_nf['wn_fit_hi'] = 1.0 / FIT_WL_MIN_NM
                try:
                    wl_wide_lo_nf, wl_wide_hi_nf = 1.0 / WIDE_HI, 1.0 / WIDE_LO
                    wide_vis_nf = (wl >= wl_wide_lo_nf) & (wl <= wl_wide_hi_nf)
                    _, fft_info_wide_nf = fft_initial_guess(wl[wide_vis_nf], raw[wide_vis_nf])
                    fft_info_nf['fft_wide'] = fft_info_wide_nf
                except Exception:
                    fft_info_nf['fft_wide'] = None
                try:
                    _, fft_info_full_nf = fft_initial_guess(wl, raw)
                    fft_info_nf['fft_full'] = fft_info_full_nf
                except Exception:
                    fft_info_nf['fft_full'] = None
            fits[channel] = dict(raw=raw, fft_info=fft_info_nf, no_fringe=True,
                                 dark=dark, noise_floor=noise_floor,
                                 raw_minus_dark=raw_minus_dark,
                                 multiscale=None)
            continue

        # Re-run FFT analysis to mirror process_file: narrow window for the
        # primary `fft_info`, plus wide and full sub-FFTs. This matches what
        # plot_overview's Row 3 expects (narrow + wide + full overlays).
        narrow_vis = (wl >= FIT_WL_MIN_NM) & (wl <= FIT_WL_MAX_NM)
        try:
            nt_est, fft_info = fft_initial_guess(wl[narrow_vis], raw[narrow_vis])
        except Exception:
            nt_est, fft_info = None, None

        if fft_info is not None:
            # Match process_file's wn-range bookkeeping (lines 6062-6063)
            fft_info['wn_fit_lo'] = 1.0 / FIT_WL_MAX_NM
            fft_info['wn_fit_hi'] = 1.0 / FIT_WL_MIN_NM
            # fft_wide / fft_full sub-dicts (process_file lines ~7114-7115)
            try:
                wl_wide_lo, wl_wide_hi = 1.0 / WIDE_HI, 1.0 / WIDE_LO
                wide_vis = (wl >= wl_wide_lo) & (wl <= wl_wide_hi)
                _, fft_info_wide = fft_initial_guess(wl[wide_vis], raw[wide_vis])
                fft_info['fft_wide'] = fft_info_wide
            except Exception:
                fft_info['fft_wide'] = None
            try:
                _, fft_info_full = fft_initial_guess(wl, raw)
                fft_info['fft_full'] = fft_info_full
            except Exception:
                fft_info['fft_full'] = None
            # Cross-validation (narrow vs full FFT) is omitted at replot:
            # if CSVs exist for this spectrum, compute accepted nt_est at write
            # time. With deterministic inputs the check would always pass, so
            # re-running it adds no value — trust the on-disk data.

            # Full-range uniform grids + notch-refined fields (process_file ~6107-6155)
            wn_full = 1.0 / wl
            sidx = np.argsort(wn_full)
            wn_u_full = np.linspace(wn_full[sidx[0]], wn_full[sidx[-1]], len(wl))
            sig_u_full = np.interp(wn_u_full, wn_full[sidx], raw[sidx])
            trend_u_full = np.polyval(np.polyfit(wn_u_full, sig_u_full, 4), wn_u_full)
            trend_u_full = np.maximum(trend_u_full, 0.01 * float(trend_u_full.max()))
            fft_info['wn_u_full'] = wn_u_full
            fft_info['sig_u_full'] = sig_u_full
            fft_info['trend_u_full'] = trend_u_full

            if nt_est is not None and nt_est > 0:
                try:
                    I_notch, _, sig_filtered_wn = defringe_fft_notch(
                        wn_u_full, sig_u_full, wl, raw, nt_est)
                    # Baseline = the notch-filtered signal (raw with the fringe notched out),
                    # matching the original pre-GUI design: the fits' norm_u is the fringe
                    # RELATIVE to that fringe-free baseline. trend_u_full stays the FFT-only
                    # detrend used by fft_initial_guess for peak-finding.
                    notch_baseline = np.clip(sig_filtered_wn, 1e-6, None)
                    norm_u_full = (sig_u_full - notch_baseline) / notch_baseline
                    fft_info['notch_baseline'] = notch_baseline
                    fft_info['norm_u_full'] = norm_u_full
                    # Stash the channel's notch-corrected raw for abs_df reconstruction
                    fft_info['_I_notch'] = I_notch

                    _nr_S = np.fft.rfft(norm_u_full)
                    _nr_freqs = np.fft.rfftfreq(
                        len(norm_u_full), d=np.median(np.abs(np.diff(wn_u_full))))
                    _nr_amp = np.abs(_nr_S) * 2.0 / len(norm_u_full)
                    _nr_f_expect = 2.0 * nt_est
                    _nr_mask = (_nr_freqs > _nr_f_expect * 0.5) & (_nr_freqs < _nr_f_expect * 1.5)
                    if np.any(_nr_mask):
                        _nr_idx_masked = np.argmax(_nr_amp[_nr_mask])
                        _nr_idx = np.where(_nr_mask)[0][_nr_idx_masked]
                        fft_info['notch_refined_nt'] = float(_nr_freqs[_nr_idx]) / 2.0
                        fft_info['notch_refined_amp'] = float(_nr_amp[_nr_idx]) * float(np.mean(notch_baseline))
                        fft_info['notch_refined_phase'] = float(np.angle(_nr_S[_nr_idx]))
                    else:
                        fft_info['notch_refined_nt'] = nt_est
                        fft_info['notch_refined_amp'] = float(fft_info.get('peak_amp', 0))
                        fft_info['notch_refined_phase'] = fft_info.get('peak_phase', 0.0)
                except Exception as e:
                    print(f"    {channel:20s}  notch-refined FFT recompute FAILED: {e!r}")

        # Top-level `wn_u_narrow` / `norm_u_narrow` must match compute path:
        # slice of the full uniform grid (NOT the FFT-on-narrow-input grid).
        # plot_overview pairs these against `fringe_win_wn_narrow` which is also
        # a wn_u_full slice — mismatched grids would crash with shape error.
        wn_u_narrow_slice = None
        norm_u_narrow_slice = None
        if (fft_info is not None and 'wn_u_full' in fft_info
                and 'norm_u_full' in fft_info):
            _narrow_full_mask = ((fft_info['wn_u_full'] >= 1.0 / FIT_WL_MAX_NM)
                                  & (fft_info['wn_u_full'] <= 1.0 / FIT_WL_MIN_NM))
            wn_u_narrow_slice = fft_info['wn_u_full'][_narrow_full_mask]
            norm_u_narrow_slice = fft_info['norm_u_full'][_narrow_full_mask]

        fit = dict(raw=raw, no_fringe=False, dark=dark, noise_floor=noise_floor,
                   raw_minus_dark=raw_minus_dark, fft_info=fft_info,
                   sellmeier=None,
                   **({'norm_u_narrow': norm_u_narrow_slice,
                       'wn_u_narrow': wn_u_narrow_slice}
                      if wn_u_narrow_slice is not None else {}))

        # Per-model dicts (cauchy / linear_n / constant_n_cw)
        for model_name, fit_key in [('cauchy', 'cauchy'),
                                     ('linear_n', 'linear_n'),
                                     ('constant_n', 'constant_n_cw')]:
            sw_chan_model = sw_chan[sw_chan['model'] == model_name]
            if not sw_chan_model.empty:
                fit[fit_key] = _rebuild_model_dict(model_name, sw_chan_model, wl, raw)

        # Per-range fringe_win arrays — needed for plot_overview's Row 1 chunk
        # overlays. Equivalent to what fit_signal_<model> returns at compute time:
        # fringe_win = V(n) * cos(4π n t / λ + φ₀) on the range's wn grid.
        if fft_info is not None and 'wn_u_full' in fft_info:
            wn_u_full_arr = fft_info['wn_u_full']
            _full_mask = np.ones_like(wn_u_full_arr, dtype=bool)
            if FULL_WN_LO is not None:
                _full_mask &= (wn_u_full_arr >= FULL_WN_LO)
            if FULL_WN_CAP is not None:
                _full_mask &= (wn_u_full_arr <= FULL_WN_CAP)
            range_masks = {
                'full': _full_mask,
                'wide': (wn_u_full_arr >= WIDE_LO) & (wn_u_full_arr <= WIDE_HI),
                'narrow': ((wn_u_full_arr >= 1.0 / FIT_WL_MAX_NM)
                           & (wn_u_full_arr <= 1.0 / FIT_WL_MIN_NM)),
                'fine': (wn_u_full_arr >= FINE_WN_LO) & (wn_u_full_arr <= FINE_WN_HI),
            }
            for fit_key, model_name in [('cauchy', 'cauchy'),
                                         ('linear_n', 'linear_n'),
                                         ('constant_n_cw', 'constant_n')]:
                md = fit.get(fit_key)
                if not md:
                    continue
                model_rows = sw_chan[sw_chan['model'] == model_name]
                for rng in ('full', 'wide', 'narrow', 'fine'):
                    row_subset = model_rows[model_rows['range'] == rng]
                    if row_subset.empty:
                        continue
                    params = _params_from_singlewindow_row(model_name, row_subset.iloc[0])
                    if params is None:
                        continue
                    mask = range_masks[rng]
                    if not mask.any():
                        continue
                    wn_u_rng = wn_u_full_arr[mask]
                    wl_on_wn = 1.0 / wn_u_rng
                    try:
                        n_arr, t_val, phi0 = _dispersion_n(params, wl_on_wn, model_name)
                        V_arr = fresnel_V(n_arr, wl_on_wn)
                        phi = 4.0 * np.pi * n_arr * t_val / wl_on_wn + phi0
                        md[f'fringe_win_{rng}'] = V_arr * np.cos(phi)
                        md[f'fringe_win_wn_{rng}'] = wn_u_rng
                    except Exception as e:
                        print(f"    {channel:20s}  fringe_win {model_name}/{rng} FAILED: {e!r}")

        # Multiscale dict
        fit['multiscale'] = _rebuild_multiscale_dict_from_df(ms_chan, sw_chan)

        # Demod dict (uses re-FFT to get norm_u_full + nt for preprocessing)
        if (fft_info is not None and 'norm_u_full' in fft_info
                and 'wn_u_full' in fft_info and 'sig_u_full' in fft_info):
            cauchy_params = None
            linear_n_params = None
            constant_phase = None
            sw_w = sw_chan[sw_chan['range'] == 'wide']
            # CSV stores t / nt in µm; demod's phase math needs nm internally.
            # cauchy / linear_n share `_params_from_singlewindow_row`'s boundary
            # (returns [..., t_nm, phi0]). constant_n's demod expects a different
            # shape — `(nt_nm, phi0)` — so it's built inline here.
            if not sw_w.empty:
                cauchy_row = sw_w[sw_w['model'] == 'cauchy']
                if not cauchy_row.empty:
                    cauchy_params = _params_from_singlewindow_row(
                        'cauchy', cauchy_row.iloc[0])
                linear_row = sw_w[sw_w['model'] == 'linear_n']
                if not linear_row.empty:
                    linear_n_params = _params_from_singlewindow_row(
                        'linear_n', linear_row.iloc[0])
                const_row = sw_w[sw_w['model'] == 'constant_n']
                if not const_row.empty:
                    r = const_row.iloc[0]
                    if not pd.isna(r.get('nt', np.nan)):
                        constant_phase = (float(r['nt']) * 1000.0,
                                          _phi0_or_zero(r))
            # Fallback nt: prefer wide-range singlewindow `nt` over `cauchy_params[2]`
            # (which is `t` thickness, not `nt` — a factor of ~n off).
            _nt_for_demod = nt_est
            if _nt_for_demod is None:
                for _model_name in ('constant_n', 'cauchy', 'linear_n'):
                    _rows = sw_w[sw_w['model'] == _model_name]
                    if not _rows.empty and not pd.isna(_rows.iloc[0].get('nt', np.nan)):
                        _nt_for_demod = float(_rows.iloc[0]['nt']) * 1000.0
                        break
                if _nt_for_demod is None:
                    _nt_for_demod = 1000.0
            try:
                fit['demod'] = _compute_demod_dict(
                    fft_info['wn_u_full'], fft_info['sig_u_full'], wl, raw,
                    _nt_for_demod,
                    norm_u_full=fft_info.get('norm_u_full'),
                    cauchy_params=cauchy_params, linear_n_params=linear_n_params,
                    constant_n_phase_params=constant_phase,
                )
                # Match compute path's override: nt_cauchy/linear/constant come
                # from the wide-range singlewindow fit's `nt` (mean(n_on_wl) × t),
                # not the helper's mean(n_on_wl_on_wn) × t which uses a different
                # averaging grid. Preserves byte-equivalence with compute output.
                for _model_name, _demod_key in [('cauchy', 'nt_cauchy'),
                                                ('linear_n', 'nt_linear'),
                                                ('constant_n', 'nt_constant')]:
                    _rows = sw_w[sw_w['model'] == _model_name]
                    if not _rows.empty:
                        _nt_val = _rows.iloc[0].get('nt')
                        if _nt_val is not None and not pd.isna(_nt_val):
                            fit['demod'][_demod_key] = float(_nt_val)
            except Exception as e:
                print(f"    {channel:20s}  demod rebuild FAILED: {e}")
                fit['demod'] = {}
        else:
            fit['demod'] = {}

        # Re-derive notch_sweep on-the-fly (cheap; fully determined by raw + nt)
        if (fit.get('fft_info') is not None and nt_est is not None and nt_est > 0
                and 'wn_u_full' in fit['fft_info'] and 'sig_u_full' in fit['fft_info']):
            try:
                fit['fft_info']['notch_sweep'] = notch_width_sweep(
                    fit['fft_info']['wn_u_full'], fit['fft_info']['sig_u_full'],
                    nt_est, wl=wl, raw=raw)
            except Exception as e:
                print(f"    {channel:20s}  notch_sweep recompute FAILED: {e!r}")

        fits[channel] = fit

    # --- Reconstruct abs_df ---
    abs_orig = np.full_like(bg_dark_sub, np.nan)
    reliable = (bg_dark_sub > noise_floor) & (s_dark_sub > noise_floor)
    abs_orig[reliable] = np.log10(bg_dark_sub[reliable] / s_dark_sub[reliable])
    abs_bestcase = np.log10(np.clip(bg_dark_sub, noise_floor, None) / np.clip(s_dark_sub, noise_floor, None))
    abs_df = pd.DataFrame({'orig': abs_orig, 'orig_bestcase': abs_bestcase})

    # corr/notch absorbance: prefer per-channel notch-corrected BG/Sample
    # (matches compute path lines 7180-7194); fall back to dark-subtracted raw.
    def _get_notch_clean(channel):
        fit = fits.get(channel, {})
        ffi = fit.get('fft_info') if isinstance(fit, dict) else None
        return ffi.get('_I_notch') if ffi else None

    bg_notch_clean = _get_notch_clean('Background')
    s_notch_clean = _get_notch_clean('Sample')
    bg_notch_valid = bg_notch_clean is not None and np.any(np.isfinite(bg_notch_clean))
    s_notch_valid = s_notch_clean is not None and np.any(np.isfinite(s_notch_clean))
    bg_for_abs = bg_notch_clean - dark if bg_notch_valid else bg_dark_sub
    s_for_abs = s_notch_clean - dark if s_notch_valid else s_dark_sub
    reliable_corr = (bg_for_abs > noise_floor) & (s_for_abs > noise_floor)
    abs_corr = np.full_like(bg_for_abs, np.nan)
    abs_corr[reliable_corr] = np.log10(bg_for_abs[reliable_corr] / s_for_abs[reliable_corr])
    abs_corr_bc = np.log10(np.clip(bg_for_abs, noise_floor, None) / np.clip(s_for_abs, noise_floor, None))
    if bg_notch_valid or s_notch_valid:
        abs_df['notch'] = abs_corr
        abs_df['notch_bestcase'] = abs_corr_bc
    abs_df['corr'] = abs_corr
    abs_df['corr_bestcase'] = abs_corr_bc

    return wl, fits, abs_df


def compute_channel_fit(wl, raw, label, col='', year_month=None, method='lsq',
                        notch_centers_nm=None, run_fits=True, raw_minus_dark=None,
                        halfwidth_um=NOTCH_HALFWIDTH_UM, notch_halfwidths_um=None,
                        lowpass=False, lp_cutoff_um=None, lp_rolloff_um=None,
                        out_dir=None, base_stem="", pressure_medium=None,
                        fig_dir=None, plotdata_dir=None):
    """Per-channel FFT → 2-of-3 cross-validation → notch stage → (optional) fits.

    Extracted from process_file's per-channel loop so the --FFT-GUI can drive the SAME
    notch + reflectivity logic interactively. Returns (fit, I_notch, nt, default_centers):
      fit            – the dict that goes into fits[label]; the full _run_all_fitters
                       result when run_fits, else a partial dict carrying raw + the
                       notch-stage fft_info (enough for _build_channel_state/_draw_row0
                       to render raw + FFT/notch overlays + width sweep, cascades omitted).
      I_notch        – the FFT-notch defringed spectrum (NaN when no fringe / fit failed),
                       consumed by the corrected-absorbance step.
      nt             – accepted fundamental n·t (nm) or None.
      default_centers– [nt] (the fundamental) or [] — the GUI's default notch list.

    notch_centers_nm : explicit notch n·t centers (nm) for the baseline notch + width
                       sweep. None → fundamental only, identical to the batch
                       default. run_fits=False stops after the notch stage (fast live
                       path for the GUI; no optimisers run).
    """
    vis      = (wl >= FIT_WL_MIN_NM) & (wl <= FIT_WL_MAX_NM)
    wl_local = wl[vis]
    wn_full  = 1.0 / wl
    sidx     = np.argsort(wn_full)

    norm_u_full = wn_u_full = sig_u_full = None
    I_notch         = np.full_like(raw, np.nan)
    default_centers = []

    nt, fft_info = fft_initial_guess(wl_local, raw[vis])

    # Additional FFTs on wide and full ranges (diagnostic + cross-validation)
    wl_wide_lo, wl_wide_hi = 1.0 / WIDE_HI, 1.0 / WIDE_LO
    wide_vis = (wl >= wl_wide_lo) & (wl <= wl_wide_hi)
    nt_wide, fft_info_wide = fft_initial_guess(wl[wide_vis], raw[wide_vis])
    nt_full, fft_info_full = fft_initial_guess(wl, raw)
    if fft_info is not None:
        fft_info['fft_wide'] = fft_info_wide
        fft_info['fft_full'] = fft_info_full

    # Cross-validate via 2-of-3 corroboration among the narrow / wide / full FFTs.
    # A window "detects" the fringe when its Fisher p-value clears FRINGE_PVALUE_MAX on
    # its own range; the fringe is accepted when at least two windows detect it AND agree
    # on n*t within NT_AGREE_TOL.  The fit runs in the narrow band, so a usable narrow
    # fft_info is required to accept.
    detections = []   # (name, nt_nm) for windows individually clearing significance
    for wname, winfo in [('narrow', fft_info),
                         ('wide',   fft_info_wide),
                         ('full',   fft_info_full)]:
        if (winfo and winfo.get('nt_est') is not None
                and winfo.get('fisher_pv', 1.0) <= FRINGE_PVALUE_MAX):
            detections.append((wname, float(winfo['nt_est'])))

    # Largest subset of detections that mutually agree on n*t.
    best_group = []
    for _, nti in detections:
        grp = [d for d in detections if abs(d[1] - nti) / nti <= NT_AGREE_TOL]
        if len(grp) > len(best_group):
            best_group = grp

    if len(best_group) >= 2 and fft_info is not None:
        names = [g[0] for g in best_group]
        nt = (float(fft_info['nt_est']) if 'narrow' in names
              else float(np.median([g[1] for g in best_group])))
        fft_info['nt_est'] = nt
        if 'narrow' not in names:
            npv = fft_info.get('fisher_pv')
            nptxt = f"p={npv:.2g}" if npv is not None else "n/a"
            print(f"    {label:20s}  narrow FFT not in agreement ({nptxt}); "
                  f"fringe accepted via {'+'.join(names)} (n*t~{nt/1000:.1f} µm)")
        elif len(names) < 3:
            print(f"    {label:20s}  fringe corroborated by {'+'.join(names)} "
                  f"(n*t~{nt/1000:.1f} µm)")
    else:
        if len(best_group) >= 2 and fft_info is None:
            print(f"    {label:20s}  wide/full agree but narrow FFT unavailable — "
                  f"cannot fit, rejecting fringe")
        elif detections:
            detail = ", ".join(f"{n}={t/1000:.1f}µm" for n, t in detections)
            print(f"    {label:20s}  no 2-of-3 FFT agreement ({detail}) — rejecting fringe")
        nt = None

    if nt is not None:
        default_centers = [float(nt)]   # fundamental only

    if fft_info is not None:
        wn_u_full   = np.linspace(wn_full[sidx[0]], wn_full[sidx[-1]], len(wl))
        sig_u_full  = np.interp(wn_u_full, wn_full[sidx], raw[sidx])
        trend_u_full  = np.polyval(np.polyfit(wn_u_full, sig_u_full, 4), wn_u_full)
        trend_u_full  = np.maximum(trend_u_full, 0.01 * float(trend_u_full.max()))

        # Notch-filter normalization (all methods use this)
        if nt is not None:
            I_notch, _, sig_filtered_wn = defringe_fft_notch(
                wn_u_full, sig_u_full, wl, raw, nt,
                halfwidth_um=halfwidth_um, notch_centers_nm=notch_centers_nm,
                notch_halfwidths_um=notch_halfwidths_um,
                lowpass=lowpass, lp_cutoff_um=lp_cutoff_um, lp_rolloff_um=lp_rolloff_um)
            # Stash the notch-cleaned spectrum (on the wl grid, WITH the low-pass applied) so the
            # GUI Row-0 can draw it directly — no need to run/select from the width sweep. (Key
            # keeps the historical '_1x' suffix; it's the single actual result, no sweep factor.)
            fft_info['I_notch_1x'] = I_notch
            # Baseline for the fit's norm_u is the notch-filtered signal (raw with the notched
            # peaks removed) — the original pre-GUI design. Folding the notched peaks back into
            # norm_u IS intended: the current notch list (fundamental + manual notches) thus
            # feeds the fits, restoring the interactive-notch → fit link. trend_u_full remains
            # the polynomial detrend used ONLY by fft_initial_guess for FFT peak-finding.
            notch_baseline = np.clip(sig_filtered_wn, 1e-6, None)
            norm_u_full = (sig_u_full - notch_baseline) / notch_baseline

            # Band-integrated (spread-aware) amplitude — DIAGNOSTIC only; reported n is
            # unchanged. Integrates the fundamental-band FFT power over the fundamental's
            # absolute µm ±reach (so the GUI width spinbox moves this band too).
            # Operates on the SAME notch-baseline norm_u_full the fits use, so V_band vs the
            # fitted V is a fair same-signal spread comparison (a poly-detrend norm_u would
            # over-read but wouldn't be comparable to the notch fit). The notch's Gaussian
            # shaping gives band-int a small (~2%) negative bias here — acceptable for a
            # diagnostic. Stashed for the Row-0 overlay / n-label / multiscale.
            _fund_hw = halfwidth_um
            if notch_centers_nm is not None and notch_halfwidths_um is not None:
                for _bc, _bw in zip(notch_centers_nm, notch_halfwidths_um):
                    if round(float(_bc), 1) == round(float(nt), 1):
                        _fund_hw = float(_bw)
                        break
            _V_band = band_integrated_amplitude(wn_u_full, norm_u_full, nt, halfwidth_um=_fund_hw)
            # NARROW window (FIT_WL_MIN..MAX = 600-800 nm) — matches the GUI's measured FFT,
            # used by the FFT-plot residual overlays.
            _narrow_m = (wn_u_full >= 1.0 / FIT_WL_MAX_NM) & (wn_u_full <= 1.0 / FIT_WL_MIN_NM)
            _V_band_narrow = (band_integrated_amplitude(
                wn_u_full[_narrow_m], norm_u_full[_narrow_m], nt, halfwidth_um=_fund_hw)
                if int(_narrow_m.sum()) >= 16 else _V_band)
            # TRUE FINE window (FINE_WN_LO..HI) — matches the Row-0 fine I_clean tier, used by
            # the Row-0 blue band-int overlay / n-label so red & blue are on the same window.
            _finew_m = (wn_u_full >= FINE_WN_LO) & (wn_u_full <= FINE_WN_HI)
            _V_band_fine = (band_integrated_amplitude(
                wn_u_full[_finew_m], norm_u_full[_finew_m], nt, halfwidth_um=_fund_hw)
                if int(_finew_m.sum()) >= 16 else _V_band_narrow)
            fft_info['band_amp'] = dict(V_band=_V_band, V_band_narrow=_V_band_narrow,
                                        V_band_fine=_V_band_fine, nt=nt)
            fft_info['band_halfwidth_um'] = _fund_hw     # band_integral MSV model reads this
            if run_fits:
                _wlref_n = 0.5 * (FIT_WL_MIN_NM + FIT_WL_MAX_NM)
                _wlref_f = 1.0 / (0.5 * (FINE_WN_LO + FINE_WN_HI))
                _n_narrow = fresnel_n_from_V(min(_V_band_narrow, 0.9999), _wlref_n)
                _n_fine = fresnel_n_from_V(min(_V_band_fine, 0.9999), _wlref_f)
                # narrow → FFT-plot residuals; fine → Row-0 overlay/label.
                print(f"    {label:20s}  band-int @ ±{_fund_hw:g} µm window:  "
                      f"narrow V={_V_band_narrow:.4f} (n={_n_narrow:.4f})  "
                      f"fine V={_V_band_fine:.4f} (n={_n_fine:.4f})")

            # Notch width sweep (dispersion diagnostic) — cascade of FACTORS around the effective
            # per-peak half-widths. Only the BATCH figure render draws it (_draw_row0 with
            # show_sweep=True and _draw_row4); the GUI always draws with show_sweep=False and
            # instead uses the single cleaned curve fft_info['I_notch_1x']. It's gated on
            # run_fits (True for batch AND the GUI's 'Compute fits' button; False for the fast
            # live GUI redraws) — the cheapest gate that covers every drawing path yet skips this
            # ~5× defringe on every keystroke-driven live update.
            if run_fits:
                _eff_centers = notch_centers_nm if notch_centers_nm is not None else [nt]
                _eff_widths = (notch_halfwidths_um if notch_halfwidths_um is not None
                               else [halfwidth_um] * len(_eff_centers))
                fft_info['notch_sweep'] = notch_width_sweep(
                    wn_u_full, sig_u_full, nt, wl=wl, raw=raw,
                    notch_centers_nm=_eff_centers, notch_halfwidths_um=_eff_widths)

            # Notch-refined FFT: FFT on notch-normalized signal for refined n*t
            _nr_S = np.fft.rfft(norm_u_full)
            _nr_freqs = np.fft.rfftfreq(len(norm_u_full), d=np.median(np.abs(np.diff(wn_u_full))))
            _nr_amp = np.abs(_nr_S) * 2.0 / len(norm_u_full)
            _nr_f_expect = 2.0 * nt
            _nr_mask = (_nr_freqs > _nr_f_expect * 0.5) & (_nr_freqs < _nr_f_expect * 1.5)
            if np.any(_nr_mask):
                _nr_idx_masked = np.argmax(_nr_amp[_nr_mask])
                _nr_idx = np.where(_nr_mask)[0][_nr_idx_masked]
                _nr_nt = _nr_freqs[_nr_idx] / 2.0
                _nr_amp_val = float(_nr_amp[_nr_idx]) * float(np.mean(notch_baseline))
                _nr_phase = float(np.angle(_nr_S[_nr_idx]))
            else:
                _nr_nt = nt
                _nr_amp_val = float(fft_info.get('peak_amp', 0))
                _nr_phase = fft_info.get('peak_phase', 0.0)

            fft_info['wn_u_full']      = wn_u_full
            fft_info['sig_u_full']     = sig_u_full
            fft_info['norm_u_full']    = norm_u_full
            fft_info['trend_u_full']   = trend_u_full
            fft_info['notch_baseline'] = notch_baseline
            fft_info['notch_refined_nt']  = _nr_nt
            fft_info['notch_refined_amp'] = _nr_amp_val
            fft_info['notch_refined_phase'] = _nr_phase

        # Note: fft_info['norm_u_detrend'] is kept as-is from fft_initial_guess (polynomial
        # detrend, peak-finding only). The fits' notch-baseline norm_u is built separately.
        # Envelope-normalised signals for Row 2 are computed in _run_all_fitters.

        if nt is not None:
            # Trim fft_info to 700-900 nm range for initial guess
            wn_fit_lo = 1.0 / FIT_WL_MAX_NM   # 900 nm → lower wn
            wn_fit_hi = 1.0 / FIT_WL_MIN_NM   # 700 nm → upper wn
            fft_info['wn_fit_lo'] = wn_fit_lo
            fft_info['wn_fit_hi'] = wn_fit_hi
            cw_mask = (fft_info['wn_u'] >= wn_fit_lo) & (fft_info['wn_u'] <= wn_fit_hi)
            fft_info['wn_u']   = fft_info['wn_u'][cw_mask]
            fft_info['norm_u_detrend'] = fft_info['norm_u_detrend'][cw_mask]
            print(f"    {label:20s}  FFT    window: {wn_fit_lo*1e7:7.0f}-{wn_fit_hi*1e7:7.0f} cm^-1  ({cw_mask.sum()} pts)")

    if nt is None:
        pv = fft_info['fisher_pv'] if fft_info and 'fisher_pv' in fft_info else 1.0
        print(f"    {label:20s}  no fringe detected (p={pv:.2g} > {FRINGE_PVALUE_MAX})")
        fit = dict(raw=raw, fft_info=fft_info, no_fringe=True,
                   raw_minus_dark=raw_minus_dark)
        return fit, np.full_like(raw, np.nan), None, default_centers

    if not run_fits:
        fit = dict(raw=raw, fft_info=fft_info, no_fringe=False,
                   raw_minus_dark=raw_minus_dark)
        return fit, I_notch, nt, default_centers

    try:
        result, I_clean_c, I_clean_l, I_clean_s = _run_all_fitters(
            method, fft_info, norm_u_full, wn_u_full, sig_u_full,
            wl, raw, nt, label, vis,
            out_dir=out_dir, base_stem=base_stem,
            pressure_medium=pressure_medium,
            fig_dir=fig_dir, plotdata_dir=plotdata_dir,
            year_month=year_month)
        return result, I_notch, nt, default_centers
    except Exception as e:
        print(f"    {label} {method} fit failed: {e}")
        fit = dict(raw=raw, fft_info=fft_info, no_fringe=True,
                   raw_minus_dark=raw_minus_dark)
        return fit, np.full_like(raw, np.nan), nt, default_centers


def process_file(filepath, out_dir, pressure_medium=None, fig_dir=None, csv_dir=None, plotdata_dir=None, year_month=None, notch_overrides=None):
    df   = pd.read_csv(filepath)
    wl   = df[_find_col(df, 'Wavelength')].values.astype(float)
    dark = df[_find_col(df, 'Dark')].values.astype(float)

    bg_raw = df[_find_col(df, 'Background')].values.astype(float)
    s_raw  = df[_find_col(df, 'Sample')].values.astype(float)
    bg_dark_sub = bg_raw - dark
    s_dark_sub  = s_raw  - dark

    noise_floor = local_noise_floor(dark)
    reliable = (bg_dark_sub > noise_floor) & (s_dark_sub > noise_floor)
    abs_orig = np.full_like(bg_dark_sub, np.nan)
    abs_orig[reliable] = np.log10(bg_dark_sub[reliable] / s_dark_sub[reliable])
    abs_bestcase = np.log10(np.clip(bg_dark_sub, noise_floor, None) / np.clip(s_dark_sub, noise_floor, None))
    abs_df = pd.DataFrame({'orig': abs_orig, 'orig_bestcase': abs_bestcase})

    print(f"  {filepath.name}")

    vis    = (wl >= FIT_WL_MIN_NM) & (wl <= FIT_WL_MAX_NM)
    wl_local = wl[vis]

    # Pre-compute shared quantities
    wn_full = 1.0 / wl
    sidx    = np.argsort(wn_full)

    for method in METHODS:
        print(f"    --- Method: {method} ---")
        out  = pd.DataFrame({'Wavelength': wl,
                             'BG_minus_Dark': bg_dark_sub,
                             'Sample_minus_Dark': s_dark_sub})
        fits = {}

        for label, raw, col in [('Background', bg_raw, 'BG'),
                                 ('Sample',     s_raw,  'Sample')]:
            # Per-spectrum/channel notch override (Stage 5): explicit n·t centers chosen
            # in the --FFT-GUI. None → fundamental only (unchanged batch default).
            _ov = (notch_overrides or {}).get((filepath.stem, label))
            centers = _ov['centers'] if _ov else None
            halfwidths = _ov['halfwidths'] if _ov else None
            rmd = bg_dark_sub if label == 'Background' else s_dark_sub
            fit, I_notch, nt, _ = compute_channel_fit(
                wl, raw, label, col, year_month=year_month, method=method,
                notch_centers_nm=centers, notch_halfwidths_um=halfwidths,
                run_fits=True, raw_minus_dark=rmd,
                out_dir=out_dir, base_stem=filepath.stem,
                pressure_medium=pressure_medium if label == 'Background' else None,
                fig_dir=fig_dir, plotdata_dir=plotdata_dir)
            fits[label] = fit
            out[f'{col}_notch'] = I_notch   # exported column name kept: BG_notch / Sample_notch

        # Attach dark, noise floor, and dark-subtracted signal to each fit dict for plotting
        for label in fits:
            fits[label]['dark'] = dark
            fits[label]['noise_floor'] = noise_floor
            if 'raw_minus_dark' not in fits[label]:
                fits[label]['raw_minus_dark'] = bg_dark_sub if label == 'Background' else s_dark_sub

        # Corrected absorbance (subtract dark before taking ratio)
        # For each of BG and Sample independently: use notch-filtered if valid, else original
        bg_notch_valid = 'BG_notch' in out.columns and np.any(np.isfinite(out['BG_notch'].values))
        s_notch_valid  = 'Sample_notch' in out.columns and np.any(np.isfinite(out['Sample_notch'].values))
        bg_for_abs = out['BG_notch'].values - dark if bg_notch_valid else bg_dark_sub
        s_for_abs  = out['Sample_notch'].values - dark if s_notch_valid else s_dark_sub
        reliable_corr = (bg_for_abs > noise_floor) & (s_for_abs > noise_floor)
        abs_corr = np.full_like(bg_for_abs, np.nan)
        abs_corr[reliable_corr] = np.log10(bg_for_abs[reliable_corr] / s_for_abs[reliable_corr])
        abs_corr_bc = np.log10(np.clip(bg_for_abs, noise_floor, None) / np.clip(s_for_abs, noise_floor, None))
        if bg_notch_valid or s_notch_valid:
            abs_df['notch'] = abs_corr
            abs_df['notch_bestcase'] = abs_corr_bc
        abs_df['corr'] = abs_corr
        abs_df['corr_bestcase'] = abs_corr_bc
        out['Absorbance_corrected'] = abs_corr

        # Write per-spectrum CSVs (fits + absorbance) into plotdata_dir/<stem>/
        if plotdata_dir is not None:
            try:
                write_per_spectrum_csvs(fits, abs_df, wl,
                                        Path(plotdata_dir) / filepath.stem)
            except Exception as e:
                print(f"    write_per_spectrum_csvs FAILED: {e}")

        # Save method-specific defringed CSV (opt-in via --save-csv)
        if SAVE_CSV:
            base_stem = filepath.stem
            _csv_out = csv_dir or out_dir
            csv_path = _csv_out / f'{base_stem}_{method}.csv'

            # Straight absorbance (no noise masking; inf/-inf replaced with nan)
            with np.errstate(divide='ignore', invalid='ignore'):
                abs_straight = np.log10(bg_dark_sub / s_dark_sub)
            abs_straight[~np.isfinite(abs_straight)] = np.nan

            csv_df = pd.DataFrame({
                'Wavelength': wl,
                'Dark': dark,
                'Noise Floor': noise_floor,
                'Background': bg_raw,
                'Sample': s_raw,
                'Absorbance': abs_straight,
                'Absorbance Above Noise': abs_orig,
                'Absorbance Best Case': abs_bestcase,
            })
            _has_notch = bg_notch_valid or s_notch_valid
            if _has_notch:
                if 'BG_notch' in out.columns:
                    csv_df['Background_notch'] = out['BG_notch'].values
                if 'Sample_notch' in out.columns:
                    csv_df['Sample_notch'] = out['Sample_notch'].values
                with np.errstate(divide='ignore', invalid='ignore'):
                    abs_notch_straight = np.log10(bg_for_abs / s_for_abs)
                abs_notch_straight[~np.isfinite(abs_notch_straight)] = np.nan
                csv_df['Absorbance_notch'] = abs_notch_straight
                csv_df['Absorbance_notch Above Noise'] = abs_corr
                csv_df['Absorbance_notch Best Case'] = abs_corr_bc

            # Result columns: notch-corrected if available, else original
            csv_df['Absorbance Result Above Noise'] = abs_corr if _has_notch else abs_orig
            csv_df['Absorbance Result Best Case'] = abs_corr_bc if _has_notch else abs_bestcase

            # Single-row columns: possibly-acceptable thicknesses (µm) from each
            # dispersion fit that produced a value. Row 0 holds the t_um; the
            # rest of the column is left blank.
            _disp_models = [('cauchy', 'cauchy'),
                            ('linear_n', 'linear_n'),
                            ('constant_n_cw', 'constant_n')]
            _n_rows = len(wl)
            for _family, _channel, _win in [
                    ('Background fine',   'Background', 'fine'),
                    ('Background narrow', 'Background', 'narrow'),
                    ('Sample fine',       'Sample',     'fine')]:
                _ch_fit = fits.get(_channel)
                if not _ch_fit or _ch_fit.get('no_fringe'):
                    continue
                for _mkey, _mname in _disp_models:
                    _md = _ch_fit.get(_mkey)
                    if not _md:
                        continue
                    _t_val = _md.get(f't_um_{_win}')
                    if _t_val is None:
                        continue
                    _col = [''] * _n_rows
                    _col[0] = float(_t_val)
                    csv_df[f'{_family} ({_mname}) [µm]'] = _col

            csv_df.to_csv(csv_path, index=False)
            print(f"    -> {csv_path.name}")

        # Save method-specific PNGs into a per-dataset directory.
        # Layout:
        #   <fig_out>/<png_stem>/<png_stem>.png          (combined diagnostic)
        #   <fig_out>/<png_stem>/<png_stem>_abs.png      (standalone absorbance)
        #   <fig_out>/<png_stem>/<Channel>/<png_stem>_rowX.png  (per-channel rows)
        if SAVE_FIGS:
            base_stem = filepath.stem
            _fig_out = fig_dir or out_dir
            png_stem = f'{base_stem}_{method}'
            dataset_dir = _fig_out / png_stem
            dataset_dir.mkdir(parents=True, exist_ok=True)
            png_path = dataset_dir / f'{png_stem}.png'
            if png_path.exists():
                n = 2
                while (dataset_dir / f'{png_stem}_{n}.png').exists():
                    n += 1
                png_path = dataset_dir / f'{png_stem}_{n}.png'
            plot_overview(wl, fits, abs_df, png_path, title=filepath.stem, method_tag=method)

            # Standalone Absorbance figure — spans both channels, lives at the
            # dataset directory level.
            abs_path = dataset_dir / f'{png_stem}_abs.png'
            try:
                plot_row_standalone(wl, fits, abs_df, abs_path,
                                    title=filepath.stem, method_tag=method,
                                    row_name='abs')
            except Exception as e:
                print(f"    {filepath.stem}: abs standalone FAILED: {e}")

            # Standalone baseline-signals figure (dark + noise floor + raw + raw−dark)
            # at the dataset directory level.
            signals_path = dataset_dir / f'{png_stem}_signals.png'
            try:
                plot_row_standalone(wl, fits, None, signals_path,
                                    title=filepath.stem, method_tag=method,
                                    row_name='signals')
            except Exception as e:
                print(f"    {filepath.stem}: signals standalone FAILED: {e}")

            # Row 3 FFT comparison: Background over Sample in one column, at the
            # dataset directory level, so their fringe peaks can be compared.
            row3cmp_path = dataset_dir / f'{png_stem}_row3_compare.png'
            try:
                plot_row3_compare(wl, fits, row3cmp_path,
                                  title=filepath.stem, method_tag=method)
            except Exception as e:
                print(f"    {filepath.stem}: row3 compare FAILED: {e}")

            # Standalone per-row figures (fringe channels only), one PNG per
            # row per channel, placed under <dataset_dir>/<Channel>/.
            fringe_ch = [lbl for lbl in ['Background', 'Sample']
                         if lbl in fits and not fits[lbl].get('no_fringe', False)]
            for _ch in fringe_ch:
                ch_dir = dataset_dir / _ch
                ch_dir.mkdir(parents=True, exist_ok=True)
                for _row in ('row0', 'row1', 'row1b', 'row2', 'row3', 'row3b', 'row4'):
                    _out = ch_dir / f'{png_stem}_{_row}.png'
                    try:
                        plot_row_standalone(wl, fits, None, _out,
                                            title=filepath.stem,
                                            method_tag=method,
                                            row_name=_row, channels=[_ch])
                    except Exception as e:
                        print(f"    {filepath.stem} {_ch} {_row}: FAILED: {e}")
                    if _row == 'row0':
                        for _pub_mode, _pub_suffix in [('regular', 'publish'),
                                                       ('multiscale', 'publish_multiscale')]:
                            _pub_out = ch_dir / f'{png_stem}_row0_{_pub_suffix}.png'
                            try:
                                plot_row_standalone(wl, fits, None, _pub_out,
                                                    title=filepath.stem,
                                                    method_tag=method,
                                                    row_name='row0', channels=[_ch],
                                                    publish=_pub_mode)
                            except Exception as e:
                                print(f"    {filepath.stem} {_ch} row0_{_pub_suffix}: FAILED: {e}")
                    else:
                        # Title-free publish variant of the other rows.
                        _pub_out = ch_dir / f'{png_stem}_{_row}_publish.png'
                        try:
                            plot_row_standalone(wl, fits, None, _pub_out,
                                                title=filepath.stem,
                                                method_tag=method,
                                                row_name=_row, channels=[_ch],
                                                publish=True)
                        except Exception as e:
                            print(f"    {filepath.stem} {_ch} {_row}_publish: FAILED: {e}")

    # Return multiscale trends per label for pressure summary.
    # Channels with no_fringe=True emit an {'excluded': True} sentinel so the
    # summary plots can still show them as diamond markers on the diamond-n line.
    msv_out = {}
    for label in fits:
        fit = fits[label]
        if fit.get('no_fringe', False):
            msv_out[label] = dict(excluded=True)
            continue
        msv = fit.get('multiscale')
        # Build fine-scale single-window fit results per model
        fine_res = {}
        for _mkey, _mname in [('cauchy', 'cauchy'), ('linear_n', 'linear_n'),
                               ('constant_n_cw', 'constant_n')]:
            _md = fit.get(_mkey) if isinstance(fit, dict) else None
            if not _md or _md.get('n_mean_fine') is None:
                continue
            _sig = _md.get('sigma_fine') or {}
            fine_res[_mname] = {
                'n_mean': (_md.get('n_mean_fine'), _sig.get('n_mean', 0.0)),
                't':      (_md.get('t_um_fine'),   _sig.get('t_um',   0.0)),
                'nt':     (_md.get('nt_um_fine'),  _sig.get('nt_um',  0.0)),
                'phi0':   (_md.get('phi0_fine'),   _sig.get('phi0',   0.0)),
            }
        if msv or fine_res:
            trends, fwn_refs = _extract_msv_trends(msv, fine_results=fine_res or None)
            msv_out[label] = dict(trends=trends, fwn_refs=fwn_refs)
    return msv_out


# -- Main ---------------------------------------------------------------------

def main():
    # Force UTF-8 console output so unicode prints (µm, t₀, ², …) don't crash
    # with UnicodeEncodeError on a Windows cp1252 terminal.
    import sys
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding='utf-8')
        except Exception:
            pass
    parser = argparse.ArgumentParser(description='Defringe DAC white-light spectra.')
    parser.add_argument('--diamond-model', default='constant',
                        choices=['constant', 'cauchy', 'oscillator', 'eremets'],
                        help='Diamond refractive index model (default: constant)')
    parser.add_argument('--phi0', action=argparse.BooleanOptionalAction, default=True,
                        help='Fit phi0 as free parameter (default: --phi0)')
    parser.add_argument('--dispersion', nargs='*', default=None,
                        choices=['cauchy', 'constant_n', 'linear_n', 'sellmeier'],
                        help='Dispersion model(s) for multiscale analysis '
                             '(default: constant_n)')
    parser.add_argument('--save-csv', action=argparse.BooleanOptionalAction, default=True,
                        help='Write defringed CSV files alongside PNGs (default: --save-csv; '
                             'use --no-save-csv to skip; forced off in --replot mode)')
    parser.add_argument('--save-figs', action=argparse.BooleanOptionalAction, default=True,
                        help='Save PNG figures (default: --save-figs; use --no-save-figs to skip)')
    parser.add_argument('--plot-multiscale', action=argparse.BooleanOptionalAction, default=False,
                        help='Render per-channel multiscale/ figures (variance.png, '
                             'multiscale.png, per-window panels) (default: --no-plot-multiscale)')
    parser.add_argument('--replot', action='store_true', default=False,
                        help='Skip fitting; re-render PNGs from existing _plotdata CSVs.')
    parser.add_argument('--replot-from', default=None, type=Path,
                        help='Override --replot source dir (default: most recent matching out_root).')
    # CWD-relative, not script-relative, and discovered rather than hard-coded:
    # look for './*/Processed CSVs' under the launch directory (plus './Processed
    # CSVs' itself, for a run started inside a dataset folder). A unique hit
    # becomes the default; if several datasets sit side by side the default is
    # left unresolved so --base has to say which one, rather than guessing.
    # Downstream, xlsx and out_root are derived from `base.parent`.
    _base_candidates = _discover_base_candidates(Path.cwd())
    _default_base = _base_candidates[0] if len(_base_candidates) == 1 else None
    if _default_base is not None:
        _base_help = f'default: {_default_base}'
    elif _base_candidates:
        _base_help = ('no default: several candidates under the current directory '
                      f'({", ".join(str(c.relative_to(Path.cwd())) for c in _base_candidates)}) '
                      '— pass --base to choose')
    else:
        _base_help = ('no default: no "*/Processed CSVs" found under the current '
                      'directory — pass --base')
    parser.add_argument('--base', type=Path, default=_default_base,
                        help='Input base folder containing the per-series ProcessedCSV '
                             f'folders ({_base_help}).')
    parser.add_argument('--pressure-medium', default=None,
                        help="Force pressure medium for all folders (e.g. 'air'); "
                             "overrides xlsx/alias lookup.")
    parser.add_argument('--lamp', choices=['old', 'new', 'auto'], default='old',
                        help="Fine-window lamp regime. 'old' = ~13500 cm^-1 center "
                             "(DEFAULT — all current data), 'new' = ~11200 cm^-1 "
                             "(only the older LiF data), 'auto' = pick from folder date.")
    parser.add_argument('--cross-channel', nargs='+', choices=['Background', 'Sample'],
                        default=['Background'],
                        help="Channel(s) whose n*t trend the cross-dataset plots use "
                             "(default: Background). Pass both ('--cross-channel "
                             "Background Sample') for one plot per channel; use 'Sample' "
                             "when only the Sample channel carries the fringe (lamp/air).")
    parser.add_argument('folders', nargs='*',
                        help='Specific folder names under Processed CSVs to process '
                             '(default: all folders)')
    parser.add_argument('--FFT-GUI', dest='fft_gui', action='store_true', default=False,
                        help='Launch the interactive thin-film forward-model FFT GUI '
                             '(tkinter): predicted n·t lines + measured-data overlay. '
                             'Does NOT run the batch defringe pipeline.')
    args = parser.parse_args()

    if args.fft_gui:
        launch_fft_gui(args)
        return

    global DIAMOND_MODEL, FIT_PHI0, MSV_MODELS_TO_RUN, SAVE_CSV, SAVE_FIGS, PLOT_MULTISCALE
    global FINE_WN_LO, FINE_WN_HI, FINE_DATE_TAG, DIAMOND_PRESSURE_GPA
    DIAMOND_MODEL = args.diamond_model
    FIT_PHI0 = args.phi0
    MSV_MODELS_TO_RUN = args.dispersion or ['constant_n']
    SAVE_CSV = args.save_csv and not args.replot
    SAVE_FIGS = args.save_figs
    PLOT_MULTISCALE = args.plot_multiscale
    if args.replot and args.save_csv:
        print("--replot: defringed CSV output disabled (replot path doesn't run fits)")

    # Diagnostic: print diamond n at key wavelengths
    _diag_wl = np.array([400.0, 600.0, 800.0])
    _diag_n = n_diamond(_diag_wl)
    _phi0_tag = 'phi0' if FIT_PHI0 else 'nophi0'
    print(f"Diamond model: {DIAMOND_MODEL}  |  phi0: {FIT_PHI0}  |  dispersion: {MSV_MODELS_TO_RUN}")
    print(f"  n(400nm)={_diag_n[0]:.4f}  n(600nm)={_diag_n[1]:.4f}  n(800nm)={_diag_n[2]:.4f}")

    base = args.base
    if base is None:
        # No unambiguous './*/Processed CSVs' under the launch directory.
        print("No --base given and none could be inferred from the current directory.")
        if _base_candidates:
            print(f"  Several candidates under {Path.cwd()}:")
            for c in _base_candidates:
                print(f"    --base \"{c.relative_to(Path.cwd())}\"")
        else:
            print(f'  Looked for "*/{_BASE_DIR_NAME}" (and "./{_BASE_DIR_NAME}") '
                  f"under {Path.cwd()} and found none.")
        return
    if not base.is_dir():
        print(f"--base path not found: {base}")
        return
    processed_str = f'_Defringed_{DIAMOND_MODEL}_{_phi0_tag}'
    out_root_base = base.parent / (base.name + processed_str)

    replot_source = None
    if args.replot:
        # Resolve the source out_root (where _plotdata CSVs live)
        if args.replot_from is not None:
            replot_source = args.replot_from
            if not replot_source.is_dir():
                print(f"--replot-from path not found: {replot_source}")
                return
        else:
            def _has_plotdata(d):
                try:
                    return any(c.is_dir() and c.name.endswith('_plotdata') for c in d.iterdir())
                except OSError:
                    return False
            candidates = [out_root_base] + list(out_root_base.parent.glob(out_root_base.name + '_*'))
            existing = [c for c in candidates if c.is_dir() and _has_plotdata(c)]
            if not existing:
                print(f"No matching out_root with _plotdata for --replot in {out_root_base.parent}")
                return
            replot_source = max(existing, key=lambda p: p.stat().st_mtime)
        # Build destination: <source>_replot_<n>, smallest non-colliding n
        n = 1
        while (replot_source.parent / f'{replot_source.name}_replot_{n}').exists():
            n += 1
        out_root = replot_source.parent / f'{replot_source.name}_replot_{n}'
        out_root.mkdir()
        print(f"--replot: source={replot_source.name}")
        print(f"          destination={out_root.name}")
    else:
        out_root = out_root_base
        if out_root.exists():
            n = 2
            while Path(f'{str(out_root_base)}_{n}').exists():
                n += 1
            out_root = Path(f'{str(out_root_base)}_{n}')
        out_root.mkdir(exist_ok=True)

    if args.folders:
        # Each argument may be a filesystem path (absolute or relative to the
        # current working directory) OR a bare folder name resolved under
        # `base`. Paths win when they point at a real directory, so the script
        # can be run from anywhere and folders referenced by path without
        # depending on `--base`.
        _folder_list = []
        for f in args.folders:
            cand_path = Path(f)
            if cand_path.is_dir():
                _folder_list.append(cand_path.resolve())
            elif (base / f).is_dir():
                _folder_list.append(base / f)
            else:
                print(f"  WARNING: folder not found as path or under {base}: {f}")
        if not _folder_list:
            print(f"No matching folders found (as paths or under {base})")
            return
    else:
        _folder_list = sorted(f for f in base.iterdir() if f.is_dir())

    # Cross-dataset collection: {pressure_medium: {folder_name: {'series': ..., 'gasket_t0': ...}}}
    _cross_dataset = {}

    for folder in _folder_list:

        # Per-dataset dir names don't repeat the run config (`processed_str`)
        # — that's already in `out_root`. Keeps Windows paths under MAX_PATH.
        out_dir_name = folder.name

        # Figures, CSVs, and plot-data CSVs go into sibling dirs under out_root
        fig_dir = out_root / (out_dir_name + '_figures') if SAVE_FIGS else None
        csv_dir = out_root / (out_dir_name + '_CSV') if SAVE_CSV else None
        plotdata_dir = out_root / (out_dir_name + '_plotdata')
        # out_dir kept as fallback path reference (not created on disk
        # unless neither fig nor csv dirs are needed)
        out_dir = out_root / out_dir_name

        if args.replot:
            src_plotdata_dir = replot_source / (out_dir_name + '_plotdata')
            if not src_plotdata_dir.is_dir():
                print(f"\n{folder.name}  ->  no _plotdata in source, skipping")
                continue
            if fig_dir:
                fig_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n{folder.name}  ->  replot from {src_plotdata_dir.name}")

            # Mirror compute-path xlsx loading so pressure/order/exclusions match
            series_by_label_replot = {}
            xlsx_path = base.parent / 'NSLSII_Experiments Data.xlsx'
            _ctx = _load_folder_xlsx_context(xlsx_path, folder, verbose=False)
            FINE_WN_LO, FINE_WN_HI = _ctx['fine_wn_lo'], _ctx['fine_wn_hi']
            FINE_DATE_TAG = _ctx['fine_date_tag']
            if args.lamp and args.lamp != 'auto':
                _lamp_ym = (2025, 6) if args.lamp == 'old' else (2025, 11)
                FINE_WN_LO, FINE_WN_HI = _fine_window_for_date(_lamp_ym)
                FINE_DATE_TAG = f'lamp-{args.lamp}'
            _folder_pm = args.pressure_medium or _ctx['folder_pm']
            _y_m = _ctx['y_m']
            _all_csvs = _ctx['all_csvs']
            _pre_match = _ctx['pre_match']
            _fringe_excl = _ctx['fringe_excl']

            method = 'lsq'  # only active method
            for csv_path in _all_csvs:
                stem = csv_path.stem
                spectrum_plotdata = src_plotdata_dir / stem
                # Missing _plotdata means the compute path found no FFT pick
                # in either channel (write_per_spectrum_csvs leaves no folder
                # behind when both channels are no_fringe). Don't skip —
                # _rebuild_fits_for_overview handles empty pd_data by marking
                # both channels no_fringe, and plot_overview still renders
                # the raw + absorbance rows so the pressure point gets a PNG.
                if not spectrum_plotdata.is_dir():
                    print(f"    {stem}: no _plotdata (no FFT pick) — rendering raw only")

                pressure = _parse_pressure(csv_path.name)
                DIAMOND_PRESSURE_GPA = pressure if pressure is not None else 0.0

                # Read per-spectrum CSVs once and share across rebuild + multiscale plots
                pd_data = read_per_spectrum_csvs(spectrum_plotdata)
                ms_df = pd_data.get('fits_multiscale', pd.DataFrame())
                sw_df = pd_data.get('fits_singlewindow', pd.DataFrame())

                try:
                    wl_re, fits_re, abs_df_re = _rebuild_fits_for_overview(
                        spectrum_plotdata, csv_path, pd_data=pd_data)
                except Exception as e:
                    print(f"    {stem}: rebuild FAILED: {e}")
                    continue

                if SAVE_FIGS and fig_dir is not None:
                    png_stem = f'{stem}_{method}'
                    dataset_dir = fig_dir / png_stem
                    dataset_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        plot_overview(wl_re, fits_re, abs_df_re,
                                      dataset_dir / f'{png_stem}.png',
                                      title=stem, method_tag=method)
                    except Exception as e:
                        print(f"    {stem}: plot_overview FAILED: {e}")

                    try:
                        plot_row_standalone(wl_re, fits_re, abs_df_re,
                                            dataset_dir / f'{png_stem}_abs.png',
                                            title=stem, method_tag=method,
                                            row_name='abs')
                    except Exception as e:
                        print(f"    {stem}: abs standalone FAILED: {e}")

                    # Row 3 FFT comparison: Background over Sample in one column.
                    try:
                        plot_row3_compare(wl_re, fits_re,
                                          dataset_dir / f'{png_stem}_row3_compare.png',
                                          title=stem, method_tag=method)
                    except Exception as e:
                        print(f"    {stem}: row3 compare FAILED: {e}")

                    fringe_ch = [lbl for lbl in ('Background', 'Sample')
                                 if lbl in fits_re and not fits_re[lbl].get('no_fringe', False)]
                    for _ch in fringe_ch:
                        ch_dir = dataset_dir / _ch
                        ch_dir.mkdir(parents=True, exist_ok=True)
                        for _row in ('row0', 'row1', 'row1b', 'row2', 'row3', 'row3b', 'row4'):
                            try:
                                plot_row_standalone(wl_re, fits_re, None,
                                                    ch_dir / f'{png_stem}_{_row}.png',
                                                    title=stem, method_tag=method,
                                                    row_name=_row, channels=[_ch])
                            except Exception as e:
                                print(f"    {stem} {_ch} {_row}: FAILED: {e}")
                            if _row == 'row0':
                                for _pub_mode, _pub_suffix in [('regular', 'publish'),
                                                               ('multiscale', 'publish_multiscale')]:
                                    try:
                                        plot_row_standalone(wl_re, fits_re, None,
                                                            ch_dir / f'{png_stem}_row0_{_pub_suffix}.png',
                                                            title=stem, method_tag=method,
                                                            row_name='row0', channels=[_ch],
                                                            publish=_pub_mode)
                                    except Exception as e:
                                        print(f"    {stem} {_ch} row0_{_pub_suffix}: FAILED: {e}")
                            else:
                                # Title-free publish variant of the other rows.
                                try:
                                    plot_row_standalone(wl_re, fits_re, None,
                                                        ch_dir / f'{png_stem}_{_row}_publish.png',
                                                        title=stem, method_tag=method,
                                                        row_name=_row, channels=[_ch],
                                                        publish=True)
                                except Exception as e:
                                    print(f"    {stem} {_ch} {_row}_publish: FAILED: {e}")

                    # Per-channel multiscale plots
                    if PLOT_MULTISCALE:
                        for label in ('Background', 'Sample'):
                            if label not in fits_re or fits_re[label].get('no_fringe', False):
                                continue
                            _lbl_clean = label.replace(' ', '_').replace('/', '_')
                            _msv_pw_pm = _folder_pm if label == 'Background' else None
                            _msv_ch_dir = dataset_dir / _lbl_clean
                            _msv_pw_root = _msv_ch_dir / 'multiscale'
                            _msv_pw_root.mkdir(parents=True, exist_ok=True)
                            try:
                                plot_multiscale_variance(
                                    ms_df,
                                    _msv_pw_root / 'variance.png',
                                    label=f'{stem} {label}', channel=label)
                            except Exception as e:
                                print(f"    {label:20s}  multiscale variance plot FAILED: {e}")
                            try:
                                plot_multiscale_perwindow(
                                    ms_df,
                                    _msv_ch_dir / 'multiscale.png',
                                    label=f'{stem} {label}',
                                    pressure_medium=_msv_pw_pm,
                                    fits_singlewindow_df=sw_df, channel=label,
                                    inner_name='perwindow')
                            except Exception as e:
                                print(f"    {label:20s}  multiscale per-window plot FAILED: {e}")
                            # try:
                            #     plot_multiscale_perwindow(
                            #         ms_df,
                            #         fig_dir / f'{stem}_multiscale_perwindow_{_lbl_clean}_smallest.png',
                            #         label=f'{stem} {label}',
                            #         pressure_medium=_msv_pw_pm,
                            #         fits_singlewindow_df=sw_df, channel=label,
                            #         width_indices=0)
                            # except Exception as e:
                            #     print(f"    {label:20s}  multiscale per-window smallest plot FAILED: {e}")

                # series_data entry for pressure summary / cross-dataset.
                # No-fringe channels (no per-channel CSV data on disk) become
                # `excluded=True` entries — plot_multiscale_pressure_summary
                # renders these as diamond markers on the diamond-n line.
                if multiscale and pressure is not None:
                    order = _pre_match.get(csv_path, 0)
                    _is_manual_excl = csv_path in _fringe_excl
                    for label in ('Background', 'Sample'):
                        ms_chan = ms_df[ms_df['channel'] == label] if (
                            'channel' in ms_df.columns) else pd.DataFrame()
                        sw_chan = sw_df[sw_df['channel'] == label] if (
                            'channel' in sw_df.columns) else pd.DataFrame()
                        if ms_chan.empty and sw_chan.empty:
                            # No fits on disk for this channel → excluded
                            entry = dict(pressure=pressure, label=label, order=order,
                                         stem=stem,
                                         excluded=True, fine_excluded=_is_manual_excl,
                                         trends={}, fwn_refs={})
                        else:
                            trends, fwn_refs = _extract_msv_trends_from_df(
                                ms_chan, sw_chan, channel=label)
                            if _is_manual_excl:
                                trends = {m: {w: v for w, v in by_w.items() if w != 'fine'}
                                           for m, by_w in trends.items()}
                            entry = dict(pressure=pressure, label=label, order=order,
                                         stem=stem,
                                         excluded=False, fine_excluded=_is_manual_excl,
                                         trends=trends, fwn_refs=fwn_refs)
                        series_by_label_replot.setdefault(label, []).append(entry)

            # Pressure summary plots and cross-dataset collection
            if multiscale and SAVE_FIGS and fig_dir is not None:
                gasket_t0 = _load_gasket_t0(xlsx_path, folder.name)
                for label, series_data in series_by_label_replot.items():
                    if len(series_data) < 1:   # allow single-pressure summaries
                        continue
                    _lbl_clean = label.replace(' ', '_').replace('/', '_')
                    _pm_for_label = _folder_pm if label == 'Background' else None
                    try:
                        plot_multiscale_pressure_summary(
                            series_data,
                            fig_dir / f'multiscale_pressure_summary_{_lbl_clean}.png',
                            series_name=f'{folder.name} {label}',
                            gasket_t0_um=gasket_t0, pressure_medium=_pm_for_label,
                            year_month=_y_m)
                    except Exception as e:
                        print(f"  multiscale pressure summary FAILED ({label}): {e}")
                    try:
                        plot_multiscale_pressure_summary(
                            series_data,
                            fig_dir / f'multiscale_pressure_summary_{_lbl_clean}_brief.png',
                            series_name=f'{folder.name} {label}',
                            gasket_t0_um=gasket_t0, brief=True,
                            pressure_medium=_pm_for_label,
                            year_month=_y_m)
                    except Exception as e:
                        print(f"  multiscale pressure summary brief FAILED ({label}): {e}")

                pm_key = _folder_pm or 'unknown'
                _xch_done = []
                for _xch in args.cross_channel:
                    if _xch in series_by_label_replot and len(series_by_label_replot[_xch]) >= 1:
                        _cross_dataset.setdefault(_xch, {}).setdefault(
                            pm_key, {})[folder.name] = {
                            'series': series_by_label_replot[_xch],
                            'gasket_t0': gasket_t0,
                            'year_month': _y_m,
                        }
                        _xch_done.append(_xch)
                if _xch_done:
                    print(f"  Pressure medium: {pm_key}  "
                          f"(cross-dataset channels: {', '.join(_xch_done)})")
            continue

        if fig_dir:
            fig_dir.mkdir(exist_ok=True)
        if csv_dir:
            csv_dir.mkdir(exist_ok=True)
        plotdata_dir.mkdir(exist_ok=True)
        if not fig_dir and not csv_dir:
            out_dir.mkdir(exist_ok=True)

        print(f"\n{folder.name}  ->  {out_dir_name}")

        # Collect multiscale trends across all files for pressure summary
        series_by_label = {}  # label -> list of {pressure, trends}
        xlsx_path = base.parent / 'NSLSII_Experiments Data.xlsx'
        _ctx = _load_folder_xlsx_context(xlsx_path, folder, verbose=True)
        FINE_WN_LO, FINE_WN_HI = _ctx['fine_wn_lo'], _ctx['fine_wn_hi']
        FINE_DATE_TAG = _ctx['fine_date_tag']
        if args.lamp and args.lamp != 'auto':
            _lamp_ym = (2025, 6) if args.lamp == 'old' else (2025, 11)
            FINE_WN_LO, FINE_WN_HI = _fine_window_for_date(_lamp_ym)
            FINE_DATE_TAG = f'lamp-{args.lamp}'
        _folder_pm = args.pressure_medium or _ctx['folder_pm']
        _y_m = _ctx['y_m']
        _all_csvs = _ctx['all_csvs']
        _pre_match = _ctx['pre_match']
        _fringe_excl = _ctx['fringe_excl']

        # Per-spectrum/channel notch overrides exported from the --FFT-GUI (if any).
        _notch_ovr = load_notch_overrides(_resolve_gui_csv_dir(args))
        if _notch_ovr:
            print(f"  Applying notch overrides for {len(_notch_ovr)} spectrum/channel(s)")
        for csv in _all_csvs:
            # Set diamond pressure for eremets model before processing
            pressure = _parse_pressure(csv.name)
            DIAMOND_PRESSURE_GPA = pressure if pressure is not None else 0.0
            msv_out = process_file(csv, out_dir, pressure_medium=_folder_pm,
                                   fig_dir=fig_dir, csv_dir=csv_dir,
                                   plotdata_dir=plotdata_dir,
                                   year_month=_y_m, notch_overrides=_notch_ovr)
            if msv_out and multiscale:
                if pressure is not None:
                    order = _pre_match.get(csv)
                    if order is None:
                        order = 0  # fallback: no xlsx match
                    _is_manual_excl = csv in _fringe_excl
                    for label, msv_data in msv_out.items():
                        _trends = msv_data.get('trends', {})
                        if _is_manual_excl:
                            # Manual exclusion drops only the 'fine'/designated
                            # contribution; multiscale fits and fwn_refs (used
                            # for the narrow-fit hexagon overlay on the
                            # designated row) stay in place.
                            _trends = {model: {w: v for w, v in by_w.items()
                                               if w != 'fine'}
                                       for model, by_w in _trends.items()}
                        entry = dict(pressure=pressure, label=label, order=order,
                                     stem=csv.stem,
                                     excluded=msv_data.get('excluded', False),
                                     fine_excluded=_is_manual_excl,
                                     trends=_trends,
                                     fwn_refs=msv_data.get('fwn_refs', {}))
                        series_by_label.setdefault(label, []).append(entry)

        # Generate pressure summary plots per label
        if multiscale and SAVE_FIGS:
            gasket_t0 = _load_gasket_t0(xlsx_path, folder.name)
            if gasket_t0 is not None:
                print(f"  Gasket t\u2080 from xlsx: {gasket_t0} \u00b5m")
            else:
                print(f"  Gasket t\u2080 not found in xlsx")
            for label, series_data in series_by_label.items():
                if len(series_data) < 1:   # allow single-pressure summaries
                    continue
                _lbl_clean = label.replace(' ', '_').replace('/', '_')
                _sum_path = fig_dir / f'multiscale_pressure_summary_{_lbl_clean}.png'
                _brief_path = fig_dir / f'multiscale_pressure_summary_{_lbl_clean}_brief.png'
                _pm_for_label = _folder_pm if label == 'Background' else None
                try:
                    plot_multiscale_pressure_summary(
                        series_data, _sum_path, series_name=f'{folder.name} {label}',
                        gasket_t0_um=gasket_t0, pressure_medium=_pm_for_label,
                        year_month=_y_m)
                except Exception as e:
                    print(f"  multiscale pressure summary FAILED ({label}): {e}")
                try:
                    plot_multiscale_pressure_summary(
                        series_data, _brief_path, series_name=f'{folder.name} {label}',
                        gasket_t0_um=gasket_t0, brief=True, pressure_medium=_pm_for_label,
                        year_month=_y_m)
                except Exception as e:
                    print(f"  multiscale pressure summary brief FAILED ({label}): {e}")
                # # Smallest window width only (index 1 because index 0 is now 'fine')
                # _sw_path = fig_dir / f'multiscale_pressure_summary_{_lbl_clean}_smallest.png'
                # try:
                #     plot_multiscale_pressure_summary(
                #         series_data, _sw_path, series_name=f'{folder.name} {label}',
                #         gasket_t0_um=gasket_t0, pressure_medium=_pm_for_label,
                #         width_indices=1)
                # except Exception as e:
                #     print(f"  multiscale pressure summary smallest FAILED ({label}): {e}")
                # _brief_sw_path = fig_dir / f'multiscale_pressure_summary_brief_{_lbl_clean}_smallest.png'
                # try:
                #     plot_multiscale_pressure_summary(
                #         series_data, _brief_sw_path, series_name=f'{folder.name} {label}',
                #         gasket_t0_um=gasket_t0, brief=True, pressure_medium=_pm_for_label,
                #         width_indices=1)
                # except Exception as e:
                #     print(f"  multiscale pressure summary brief smallest FAILED ({label}): {e}")

            # Collect Background data for cross-dataset plots
            pm_key = _folder_pm or 'unknown'
            _xch_done = []
            for _xch in args.cross_channel:
                if _xch in series_by_label and len(series_by_label[_xch]) >= 1:
                    _cross_dataset.setdefault(_xch, {}).setdefault(
                        pm_key, {})[folder.name] = {
                        'series': series_by_label[_xch],
                        'gasket_t0': gasket_t0,
                        'year_month': _y_m,
                    }
                    _xch_done.append(_xch)
            if _xch_done:
                print(f"  Pressure medium: {pm_key}  "
                      f"(cross-dataset channels: {', '.join(_xch_done)})")

    # --- Cross-dataset plots grouped by pressure medium ---
    if _cross_dataset and SAVE_FIGS:
        print(f"\n--- Cross-dataset plots ---")
        for pm, datasets in sorted(_cross_dataset.items()):
            print(f"  Pressure medium: {pm}  ({len(datasets)} datasets: "
                  f"{', '.join(sorted(datasets.keys()))})")
            for model in MSV_MODELS_TO_RUN:
                for _brief, _sfx in [(True, '_brief'), (False, '')]:
                    _path = out_root / f'cross_dataset_{pm}_{model}{_sfx}.png'
                    try:
                        plot_cross_dataset_pressure_summary(
                            datasets, _path, model, pressure_medium=pm, brief=_brief)
                    except Exception as e:
                        print(f"    cross-dataset {pm}/{model}{_sfx} FAILED: {e}")
                    # Smallest window width only (index 1 because index 0 is now 'fine')
                    # _path_sw = out_root / f'cross_dataset_{pm}_{model}{_sfx}_smallest.png'
                    # try:
                    #     plot_cross_dataset_pressure_summary(
                    #         datasets, _path_sw, model, pressure_medium=pm, brief=_brief,
                    #         width_indices=1)
                    # except Exception as e:
                    #     print(f"    cross-dataset {pm}/{model}{_sfx}_smallest FAILED: {e}")

    # If --replot ran but produced no output (every folder was skipped because
    # source had no _plotdata for it), the destination dir is empty. Clean up
    # so empty `_replot_<n>` dirs don't accumulate.
    if args.replot:
        try:
            if not any(out_root.iterdir()):
                out_root.rmdir()
                print(f"--replot: no output produced; removed empty {out_root.name}")
        except OSError:
            pass


if __name__ == '__main__':
    main()
