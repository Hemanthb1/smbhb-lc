# smbhb-lc

Finding supermassive black hole binaries (SMBHBs) in quasar light curves.

Binary black holes can make a quasar's brightness vary periodically. The
problem is that normal quasars also vary randomly ("red noise"), and that
random variability often looks periodic. `smbhb-lc` simulates both kinds of
light curves and trains a machine-learning classifier to tell them apart.

## Installation

```bash
git clone https://github.com/Hemanthb1/smbhb-lc.git
cd smbhb-lc
pip install -e ".[dev]"
pytest -q
```

## Usage

```bash
# Train and test the classifier (~10 min on 2 CPU cores)
python scripts/run_baseline.py

# Test on noise models the classifier never saw
python scripts/run_robustness.py
```

Results (figures and JSON) are written to `results/`.

## How it works

1. **Simulate** 10-year, LSST-like light curves:
   - single quasars: damped random walk (DRW) noise
   - binaries: the same noise plus a periodic signal (sine, eccentric,
     sawtooth or bursty shape)
2. **Extract features**, e.g. periodogram peak strength, whether the period
   keeps the same phase across the light curve, and whether variability dips
   at the period.
3. **Classify** with LightGBM and compare with a standard Lomb–Scargle test.

## Results (simulations)

Binaries recovered when only 1 in 1,000 single quasars is wrongly flagged:

| Test noise | Lomb–Scargle | This classifier |
|---|---|---|
| DRW (seen in training) | 0.4% | 8.0% |
| Bending power law (unseen) | 0.1% | 4.1% |
| DRW + flares (unseen) | 0.4% | 4.4% |

The classifier finds about 20× more binaries than Lomb–Scargle, and keeps a
10–40× advantage on noise it never saw. False-alarm rates calibrated on DRW
simulations, however, can be up to about 10× too low for other noise
types, for both methods. Calibrating them on real data is the next step.

![Robustness](results/robustness.png)

## Planned

- Calibrate false-alarm rates on real ZTF quasar light curves
- Realistic multi-band LSST cadences (OpSim)
- Transformer model, compared with this baseline
- Re-analysis of published periodic-quasar candidates

## Author

Hemanth Bommireddy (Universidad de Chile). MIT License.
