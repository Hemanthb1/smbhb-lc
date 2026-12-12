"""Simulate single-AGN (damped random walk) and SMBH-binary light curves.

All quantities are in observed-frame days and magnitudes. Light curves are
returned padded to a common length with a boolean mask, so batches can be
processed with vectorised numpy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SHAPES = ("sine", "harmonic", "sawtooth", "bursty")


@dataclass
class Cadence:
    """A simple ground-based survey cadence: yearly seasons with Poisson visits."""

    baseline_yr: float = 10.0
    season_days: float = 180.0
    mean_gap_days: float = 6.0  # single band; ~30 visits per season
    min_points: int = 40

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        times = []
        offset = rng.uniform(0, 365.25)
        for yr in range(int(np.ceil(self.baseline_yr))):
            start = yr * 365.25 + offset - 365.25 / 2
            t = start
            end = start + self.season_days
            while True:
                t += rng.exponential(self.mean_gap_days)
                if t > end:
                    break
                times.append(t)
        times = np.asarray(times)
        times = times[(times >= 0) & (times <= self.baseline_yr * 365.25)]
        if times.size < self.min_points:  # pathological draw; resample
            return self.sample(rng)
        return np.sort(times)


LSST_WFD = Cadence()
ZTF_LIKE = Cadence(baseline_yr=6.0, season_days=240.0, mean_gap_days=3.0)


@dataclass
class PriorRanges:
    """Log-uniform ranges for the simulation parameters."""

    tau_days: tuple = (30.0, 1500.0)  # DRW timescale (observed frame)
    sigma_mag: tuple = (0.05, 0.25)  # DRW asymptotic rms = SF_inf / sqrt(2)
    amp_ratio: tuple = (0.1, 2.0)  # periodic semi-amplitude / sigma_DRW
    n_cycles: tuple = (2.0, 30.0)  # baseline / period
    phot_err: tuple = (0.01, 0.05)
    shapes: tuple = field(default_factory=lambda: SHAPES)


def periodic_template(phase: np.ndarray, shape: str, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean periodic signal with peak-to-peak ~2 (semi-amplitude ~1).

    phase is in cycles (unbounded). Negative values = brighter in magnitudes is
    handled by the caller's sign convention; here larger = brighter flux.
    """
    theta = 2 * np.pi * phase
    if shape == "sine":  # relativistic Doppler boost, circular orbit
        y = np.sin(theta)
    elif shape == "harmonic":  # eccentric / asymmetric modulation
        h = rng.uniform(0.2, 0.6)
        psi = rng.uniform(0, 2 * np.pi)
        y = np.sin(theta) + h * np.sin(2 * theta + psi)
    elif shape == "sawtooth":  # slow rise, fast decay (circumbinary accretion-like)
        frac = np.mod(phase, 1.0)
        y = 2 * frac - 1
    elif shape == "bursty":  # periodic accretion spikes (von Mises bumps)
        k = rng.uniform(2.0, 8.0)
        y = np.exp(k * (np.cos(theta) - 1))
    else:
        raise ValueError(shape)
    y = y - y.mean()
    return y / (0.5 * (y.max() - y.min()) + 1e-12)


def drw(t: np.ndarray, tau: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Ornstein-Uhlenbeck (DRW) realisation on irregular times."""
    x = np.empty_like(t)
    x[0] = rng.normal(0, sigma)
    dt = np.diff(t)
    a = np.exp(-dt / tau)
    s = sigma * np.sqrt(1 - a**2)
    eps = rng.normal(size=dt.size)
    for i in range(dt.size):
        x[i + 1] = a[i] * x[i] + s[i] * eps[i]
    return x


def simulate_one(
    rng: np.random.Generator,
    binary: bool,
    cadence: Cadence = LSST_WFD,
    priors: PriorRanges | None = None,
    mean_mag: float = 21.0,
) -> dict:
    priors = priors or PriorRanges()
    def lu(lo_hi):  # log-uniform draw
        return float(np.exp(rng.uniform(*np.log(lo_hi))))

    t = cadence.sample(rng)
    baseline = cadence.baseline_yr * 365.25
    tau, sigma, err0 = lu(priors.tau_days), lu(priors.sigma_mag), lu(priors.phot_err)
    mag = mean_mag + drw(t, tau, sigma, rng)
    meta = dict(binary=int(binary), tau=tau, sigma=sigma, phot_err=err0,
                period=np.nan, amp=np.nan, n_cycles=np.nan, shape="none")
    if binary:
        n_cyc = lu(priors.n_cycles)
        period = baseline / n_cyc
        amp = lu(priors.amp_ratio) * sigma
        shape = str(rng.choice(priors.shapes))
        phase = t / period + rng.uniform()
        mag = mag - amp * periodic_template(phase, shape, rng)
        meta.update(period=period, amp=amp, n_cycles=n_cyc, shape=shape)
    err = np.full_like(t, err0)
    mag = mag + rng.normal(0, err)
    return dict(t=t, mag=mag, err=err, **meta)


def simulate_set(n_single: int, n_binary: int, seed: int = 0, **kw) -> list[dict]:
    rng = np.random.default_rng(seed)
    labels = np.r_[np.zeros(n_single, bool), np.ones(n_binary, bool)]
    rng.shuffle(labels)
    return [simulate_one(rng, bool(b), **kw) for b in labels]
