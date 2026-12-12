# smbhb-lc

Classifying **periodic (SMBH-binary candidate)** vs **stochastic (single AGN)** light curves for Rubin/LSST.

Red-noise AGN variability routinely produces high Lomb–Scargle peaks over a few
cycles, so classical periodicity tests give huge false-positive rates. This
package simulates both populations on an LSST-like cadence, extracts
red-noise-aware features, and trains a classifier evaluated where it matters for
~10⁷ LSST quasars: **true-positive rate at FPR ≤ 10⁻³**.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q
python scripts/run_baseline.py --n-train 20000 --n-test-bin 20000 --n-test-single 80000
```

## What's simulated (v0.1)

| Component | Model |
|---|---|
| Cadence | 10-yr, ~180-day seasons, Poisson visits every ~6 d, single band (~290 epochs) |
| Single AGN | Damped random walk, τ ∈ [30, 1500] d, σ ∈ [0.05, 0.25] mag (log-uniform) |
| Binary | DRW + periodic term, amplitude/σ ∈ [0.1, 2], 2–30 cycles in baseline |
| Periodic shapes | sine (Doppler), sine + 2nd harmonic (eccentric), sawtooth, periodic bursts |
| Noise | Gaussian, 0.01–0.05 mag |

## Features

Lomb–Scargle peak power/FAP/period, a **whitened** peak significance (power-law
red-noise trend removed), sinusoid and 2-harmonic fit gains, **phase/amplitude
coherence between baseline halves and thirds**, **structure-function dip at the
period** (SF(P)/SF(P/2)), plus generic variability statistics.

## Baseline results (20k+20k train; 20k binaries / 80k singles test)

| Method | AUC | TPR @ FPR 10⁻² | TPR @ 10⁻³ | TPR @ 10⁻⁴ |
|---|---|---|---|---|
| LS white-noise FAP (classical) | 0.555 | 2.6% | 0.4% | 0.1% |
| LS whitened peak | 0.553 | 1.6% | 0.1% | 0.0% |
| LightGBM, all features | 0.637 | 15.1% | 10.2% | 7.2% |
| LightGBM, no period-location features | 0.632 | 13.6% | 8.0% | 3.9% |

Recovery at FPR 10⁻³ is ~70% for amplitude ≥ σ_DRW with ≥ 15 cycles, and ≈ 0
below amplitude ≈ 0.6 σ_DRW. 95% of detections recover the period within 10%.
See `results/roc_lowfpr.png` and `results/recovery_grid.png`.

**Caveats.** Part of the low-FPR gain (10⁻⁴ column) comes from *where* the
peak falls, which partly reflects the simulated period prior; the ablation row is
the conservative number. TPR at 10⁻⁴ rests on only 8 false positives, so it is noisy.
The overall AUC is low by design: the prior includes many binaries far below
the red-noise floor.

## Robustness to the noise model (`scripts/run_robustness.py`)

Classifier (conservative feature set) trained on DRW, tested on single-AGN noise
it never saw: a **bending power law** (steeper high-frequency slope 2.5–3.5) and
**DRW + stochastic flares**. Test sets: 40k singles / 10k binaries per model.

| Test noise | Classical LS: TPR @ FPR 10⁻³ | LightGBM: TPR @ FPR 10⁻³ | LightGBM: real FPR if threshold set on DRW sims |
|---|---|---|---|
| DRW (seen) | 0.4% | 8.0% | 0.10% (by construction) |
| Bending power law | 0.1% | 4.1% | 0.96% (~10× too high) |
| DRW + flares | 0.4% | 4.4% | 0.36% (~4× too high) |

- The ranking advantage **survives** on unseen noise: about 10–40× the classical test,
  but about half the in-distribution recovery.
- **False-alarm rates calibrated on DRW simulations are not reliable.** They
  underestimate the real rate by up to ~10× for steep-spectrum noise. The classical
  test has the same problem (8× inflation).
- Training on DRW plus one other model did **not** improve results on the held-out
  model (4.0% / 4.1%), so more noise types alone are not the fix.
  Calibration must come from data (e.g., per-object PSD fits or real-AGN control samples).

See `results/robustness.png` and `results/robustness.json`.

## Roadmap

1. **Data-driven false-alarm calibration:** per-object PSD fits and real-AGN control samples (DRW-calibrated thresholds fail on non-DRW noise; see above), plus
   CARMA(2,1) and changing-look events as further unseen-noise tests.
2. **Realistic cadence:** `rubin_sim` OpSim baseline (WFD vs DDF), 6 bands with
   correlated variability; ZTF cadence for real-data validation.
3. **Physical signals:** hydro-sim circumbinary templates, self-lensing flares,
   period/phase drift.
4. **Deep model:** transformer on irregular multi-band light curves vs. this baseline.
5. **Real data:** published ZTF/CRTS/PTF periodic-quasar candidates through ALeRCE as a stress test.
