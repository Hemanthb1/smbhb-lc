"""Robustness test: does a classifier trained on DRW noise still work when the
single-AGN variability follows a different model?

Two questions, for each test noise model:
  1. Threshold transfer: if the score threshold is calibrated on DRW simulations
     to give FPR = 1e-3, what FPR do we actually get on the new noise?
  2. Ranking: at FPR = 1e-3 measured on the new noise's own singles, what
     fraction of binaries (same noise + periodic signal) is recovered?

Then: train on DRW + one other noise model and test on the held-out one.
Requires results/features.npz from run_baseline.py (DRW train/test features).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from smbhb_lc.features import FEATURE_NAMES, extract_many  # noqa: E402
from smbhb_lc.simulate import simulate_set  # noqa: E402

DROP = {"ls_period", "ls_ncycles", "baseline", "n_obs"}  # conservative feature set
COLS = [k for k, n in enumerate(FEATURE_NAMES) if n not in DROP]
FPR = 1e-3


def build(n_single, n_bin, seed, noise, jobs):
    lcs = simulate_set(n_single, n_bin, seed=seed, noise=noise)
    X = extract_many(lcs, n_jobs=jobs)
    return X, np.array([lc["binary"] for lc in lcs])


def fit(X, y):
    va = np.random.default_rng(0).random(y.size) < 0.15
    m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                           min_child_samples=40, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, verbose=-1)
    m.fit(X[~va][:, COLS], y[~va], eval_set=[(X[va][:, COLS], y[va])],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return lambda Z: m.predict_proba(Z[:, COLS])[:, 1]


def thr_at(s_neg, fpr):
    s = np.sort(s_neg)[::-1]
    return s[int(fpr * s.size)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-test-single", type=int, default=40000)
    ap.add_argument("--n-test-bin", type=int, default=10000)
    ap.add_argument("--n-train", type=int, default=10000, help="per class, per extra noise")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    z = np.load(out / "features.npz", allow_pickle=True)
    Xtr = {"drw": z["Xtr"]}
    ytr = {"drw": z["mtr"].item()["binary"]}
    Xte = {"drw": z["Xte"]}
    yte = {"drw": z["mte"].item()["binary"]}

    for k, nz in enumerate(["bpl", "drw_flares"]):
        cache = out / f"features_{nz}.npz"
        if cache.exists():
            c = np.load(cache)
            Xte[nz], yte[nz], Xtr[nz], ytr[nz] = c["Xte"], c["yte"], c["Xtr"], c["ytr"]
        else:
            Xte[nz], yte[nz] = build(a.n_test_single, a.n_test_bin, 100 + k, nz, a.jobs)
            Xtr[nz], ytr[nz] = build(a.n_train, a.n_train, 200 + k, nz, a.jobs)
            np.savez_compressed(cache, Xte=Xte[nz], yte=yte[nz], Xtr=Xtr[nz], ytr=ytr[nz])

    i_fap = FEATURE_NAMES.index("ls_log_fap")
    scorers = {"Classical LS FAP": lambda Z: -Z[:, i_fap],
               "LightGBM trained on DRW only": fit(Xtr["drw"], ytr["drw"])}
    # leave-one-noise-out: train on DRW + one alternative, test on the other
    loo = {
        "bpl": fit(np.vstack([Xtr["drw"], Xtr["drw_flares"]]),
                   np.r_[ytr["drw"], ytr["drw_flares"]]),
        "drw_flares": fit(np.vstack([Xtr["drw"], Xtr["bpl"]]), np.r_[ytr["drw"], ytr["bpl"]]),
    }

    res = {}
    for name, score in scorers.items():
        s_drw = score(Xte["drw"])
        thr = thr_at(s_drw[yte["drw"] == 0], FPR)  # calibrated on DRW
        res[name] = {}
        for nz in Xte:
            s, y = score(Xte[nz]), yte[nz]
            own = thr_at(s[y == 0], FPR)
            res[name][nz] = {
                "fpr_at_drw_threshold": float(np.mean(s[y == 0] > thr)),
                "tpr_at_drw_threshold": float(np.mean(s[y == 1] > thr)),
                "tpr_at_own_fpr_1e-3": float(np.mean(s[y == 1] > own)),
            }
    res["LightGBM trained on DRW + other model (held-out test)"] = {}
    for nz, score in loo.items():
        s, y = score(Xte[nz]), yte[nz]
        thr = thr_at(score(Xte["drw"])[yte["drw"] == 0], FPR)
        res["LightGBM trained on DRW + other model (held-out test)"][nz] = {
            "fpr_at_drw_threshold": float(np.mean(s[y == 0] > thr)),
            "tpr_at_drw_threshold": float(np.mean(s[y == 1] > thr)),
            "tpr_at_own_fpr_1e-3": float(np.mean(s[y == 1] > thr_at(s[y == 0], FPR))),
        }
    (out / "robustness.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    # figure: TPR at FPR=1e-3 (own singles) per test-noise model
    labels = {"drw": "DRW\n(seen in training)", "bpl": "Bending power law\n(unseen)",
              "drw_flares": "DRW + flares\n(unseen)"}
    rows = [("Classical LS FAP", "#9aa0a6"), ("LightGBM trained on DRW only", "#1a73e8"),
            ("LightGBM trained on DRW + other model (held-out test)", "#e8710a")]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.26
    for j, (name, col) in enumerate(rows):
        vals = [res[name].get(nz, {}).get("tpr_at_own_fpr_1e-3", np.nan) for nz in labels]
        xs = np.arange(len(labels)) + (j - 1) * w
        ax.bar(xs, vals, w, label=name.replace(" (held-out test)", "\n(held-out noise)"), color=col)
        for x, v in zip(xs, vals):
            if not np.isnan(v):
                ax.text(x, v + 0.003, f"{100 * v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)), labels.values())
    ax.set_ylabel("Binaries recovered at FPR = 10⁻³")
    ax.set_title("Robustness to the single-AGN noise model")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "robustness.png", dpi=150)


if __name__ == "__main__":
    main()
