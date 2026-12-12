"""Red-noise-aware periodicity features for AGN light curves.

The idea: stochastic (red-noise) AGN variability easily produces a high
Lomb-Scargle peak over a few cycles, but it rarely keeps a *coherent* phase
and amplitude across the baseline, and its structure function keeps rising
with lag instead of dipping at the period. The features target those
differences.
"""
from __future__ import annotations

import numpy as np
from astropy.timeseries import LombScargle

FEATURE_NAMES = [
    "ls_power", "ls_log_fap", "ls_period", "ls_ncycles",
    "white_peak_sig", "peak_contrast",
    "sin_dchi2", "sin_amp_snr", "harm2_gain",
    "half_amp_ratio", "half_phase_diff", "third_phase_scatter",
    "sf_dip", "sf_slope",
    "std", "excess_var", "von_neumann", "skew", "kurt",
    "n_obs", "baseline",
]


def _design(t, period, n_harm=1):
    w = 2 * np.pi * t / period
    cols = [np.ones_like(t)]
    for k in range(1, n_harm + 1):
        cols += [np.sin(k * w), np.cos(k * w)]
    return np.vstack(cols).T


def _wls(X, y, wts):
    sw = np.sqrt(wts)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    resid = y - X @ beta
    return beta, float(np.sum(wts * resid**2))


def _amp_phase(beta):
    return np.hypot(beta[1], beta[2]), np.arctan2(beta[2], beta[1])


def extract(t, mag, err, pmin=50.0, max_frac_baseline=1 / 1.5, oversample=5) -> np.ndarray:
    t = np.asarray(t, float)
    y = np.asarray(mag, float) - np.mean(mag)
    e = np.asarray(err, float)
    wts = 1 / e**2
    base = t.max() - t.min()

    # --- Lomb-Scargle on a uniform frequency grid -------------------------
    fmin = 1 / (base * max_frac_baseline)
    fmax = 1 / pmin
    df = 1 / (oversample * base)
    freq = np.arange(fmin, fmax, df)
    ls = LombScargle(t, y, e)
    power = ls.power(freq, method="fast")
    i_pk = int(np.argmax(power))
    p_pk = float(power[i_pk])
    period = 1 / freq[i_pk]
    fap = float(ls.false_alarm_probability(p_pk, minimum_frequency=fmin,
                                            maximum_frequency=fmax, method="baluev"))

    # --- whitened periodogram: remove power-law (red-noise) trend ---------
    lf, lp = np.log10(freq), np.log10(np.clip(power, 1e-8, None))
    keep = np.abs(np.arange(freq.size) - i_pk) > 3 * oversample
    coef = np.polyfit(lf[keep], lp[keep], 1)
    resid = lp - np.polyval(coef, lf)
    rs = np.std(resid[keep]) + 1e-9
    white_sig = float(resid[i_pk] / rs)
    # contrast to the best peak outside the main lobe
    other = power[keep].max() if keep.any() else 1e-9
    contrast = float(p_pk / (other + 1e-9))

    # --- sinusoid fits at the best period --------------------------------
    chi0 = float(np.sum(wts * (y - np.average(y, weights=wts)) ** 2))
    b1, chi1 = _wls(_design(t, period, 1), y, wts)
    _, chi2h = _wls(_design(t, period, 2), y, wts)
    amp, _ = _amp_phase(b1)
    resid_rms = np.sqrt(chi1 / np.sum(wts)) + 1e-9
    sin_dchi2 = (chi0 - chi1) / t.size
    harm2_gain = (chi1 - chi2h) / (chi1 + 1e-9)

    # --- coherence: same period fit on halves / thirds --------------------
    def seg_fit(mask):
        if mask.sum() < 8:
            return np.nan, np.nan
        b, _ = _wls(_design(t[mask], period, 1), y[mask], wts[mask])
        return _amp_phase(b)

    mid = t.min() + base / 2
    a1, p1 = seg_fit(t < mid)
    a2, p2 = seg_fit(t >= mid)
    half_amp_ratio = np.nan if np.isnan(a1) else min(a1, a2) / (max(a1, a2) + 1e-9)
    half_phase_diff = np.nan if np.isnan(p1) else np.abs(np.angle(np.exp(1j * (p1 - p2))))
    edges = t.min() + base * np.array([0, 1 / 3, 2 / 3, 1.0001])
    phs = [seg_fit((t >= edges[k]) & (t < edges[k + 1]))[1] for k in range(3)]
    phs = np.array([p for p in phs if not np.isnan(p)])
    third_scatter = 1 - np.abs(np.mean(np.exp(1j * phs))) if phs.size >= 2 else np.nan

    # --- structure function: periodic signals dip at lag = P -------------
    dt = np.abs(t[:, None] - t[None, :])
    dm2 = (y[:, None] - y[None, :]) ** 2
    iu = np.triu_indices(t.size, 1)
    dt, dm2 = dt[iu], dm2[iu]

    def sf(lag, w=0.1):
        m = np.abs(dt - lag) < w * lag
        return np.sqrt(np.mean(dm2[m])) if m.sum() > 10 else np.nan

    sf_half, sf_full = sf(period / 2), sf(period)
    sf_dip = sf_full / sf_half if (sf_half and not np.isnan(sf_half)) else np.nan
    lo, hi = sf(30.0), sf(300.0)
    sf_slope = np.log10(hi / lo) if (lo and hi and not np.isnan(lo + hi)) else np.nan

    # --- generic variability ---------------------------------------------
    std = np.std(y)
    excess = (np.var(y) - np.mean(e**2)) / (np.mean(mag) ** 2)
    eta = np.sum(np.diff(y) ** 2) / (t.size - 1) / (np.var(y) + 1e-12)
    z = (y - y.mean()) / (std + 1e-12)

    return np.array([
        p_pk, np.log10(max(fap, 1e-300)), period, base / period,
        white_sig, contrast,
        sin_dchi2, amp / resid_rms, harm2_gain,
        half_amp_ratio, half_phase_diff, third_scatter,
        sf_dip, sf_slope,
        std, excess, eta, np.mean(z**3), np.mean(z**4) - 3,
        t.size, base,
    ], dtype=float)


def extract_many(lcs, n_jobs: int = 1) -> np.ndarray:
    if n_jobs == 1:
        return np.vstack([extract(lc["t"], lc["mag"], lc["err"]) for lc in lcs])
    from multiprocessing import Pool

    with Pool(n_jobs) as pool:
        rows = pool.starmap(extract, [(lc["t"], lc["mag"], lc["err"]) for lc in lcs],
                            chunksize=256)
    return np.vstack(rows)
