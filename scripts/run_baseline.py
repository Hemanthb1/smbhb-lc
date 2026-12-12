"""Simulate, extract features, train a LightGBM classifier and compare it with
classical Lomb-Scargle thresholds at very low false-positive rates.

Usage: python scripts/run_baseline.py --n-train 20000 --n-test-bin 20000 --n-test-single 100000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from smbhb_lc.features import FEATURE_NAMES, extract_many
from smbhb_lc.simulate import simulate_set

FPRS = (1e-2, 1e-3, 1e-4)


def tpr_at(scores, y, fpr_target):
    neg = np.sort(scores[y == 0])[::-1]
    k = int(np.floor(fpr_target * neg.size))
    thr = neg[k] if k < neg.size else -np.inf
    return float(np.mean(scores[y == 1] > thr)), float(thr)


def build(n_single, n_bin, seed, jobs):
    lcs = simulate_set(n_single, n_bin, seed=seed)
    X = extract_many(lcs, n_jobs=jobs)
    meta = {k: np.array([lc[k] for lc in lcs]) for k in
            ("binary", "period", "amp", "sigma", "n_cycles", "shape", "tau")}
    return X, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=20000, help="per class")
    ap.add_argument("--n-test-bin", type=int, default=20000)
    ap.add_argument("--n-test-single", type=int, default=100000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    t0 = time.time()
    cache = out / "features.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        Xtr, Xte, mtr, mte = z["Xtr"], z["Xte"], z["mtr"].item(), z["mte"].item()
    else:
        Xtr, mtr = build(a.n_train, a.n_train, seed=1, jobs=a.jobs)
        Xte, mte = build(a.n_test_single, a.n_test_bin, seed=2, jobs=a.jobs)
        np.savez_compressed(cache, Xtr=Xtr, Xte=Xte, mtr=mtr, mte=mte)
    print(f"simulated + features in {time.time() - t0:.0f}s")
    ytr, yte = mtr["binary"], mte["binary"]
    i = {n: k for k, n in enumerate(FEATURE_NAMES)}

    def fit_score(cols):
        # hold out 15% of train for early stopping
        rng = np.random.default_rng(0)
        va = rng.random(ytr.size) < 0.15
        m = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=63,
                               min_child_samples=40, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, verbose=-1)
        m.fit(Xtr[~va][:, cols], ytr[~va], eval_set=[(Xtr[va][:, cols], ytr[va])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m, m.predict_proba(Xte[:, cols])[:, 1]

    all_cols = list(range(len(FEATURE_NAMES)))
    clf, s_ml = fit_score(all_cols)
    # Ablation: drop features that encode *where* the peak is or survey geometry,
    # so the model cannot exploit the simulated period prior.
    drop = {"ls_period", "ls_ncycles", "baseline", "n_obs"}
    _, s_abl = fit_score([k for k, n in enumerate(FEATURE_NAMES) if n not in drop])

    methods = {
        "LS white-noise FAP (classical)": -Xte[:, i["ls_log_fap"]],
        "LS whitened peak (red-noise trend removed)": Xte[:, i["white_peak_sig"]],
        "LightGBM on all features": s_ml,
        "LightGBM without period-location features": s_abl,
    }
    res = {"n_test_single": int((yte == 0).sum()), "n_test_binary": int(yte.sum()),
           "best_iteration": int(clf.best_iteration_), "methods": {}}
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in methods.items():
        s = np.nan_to_num(s, nan=-1e9)
        fpr, tpr, _ = roc_curve(yte, s)
        ax.plot(fpr, tpr, label=name)
        res["methods"][name] = {"auc": float(roc_auc_score(yte, s)),
                                **{f"tpr@fpr={f:g}": tpr_at(s, yte, f)[0] for f in FPRS}}
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1)
    ax.set_xlabel("False-positive rate (single AGN flagged as binary)")
    ax.set_ylabel("True-positive rate (binaries recovered)")
    ax.set_title("Periodic SMBHB vs DRW AGN, LSST-like 10-yr cadence")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "roc_lowfpr.png", dpi=150)

    # --- where does the classifier work? (at FPR = 1e-3) ---------------------
    _, thr = tpr_at(s_ml, yte, 1e-3)
    b = yte == 1
    det = s_ml[b] > thr
    ratio = mte["amp"][b] / mte["sigma"][b]
    ncyc = mte["n_cycles"][b]
    shape = mte["shape"][b]
    grid = {}
    r_edges = [0.1, 0.3, 0.6, 1.0, 2.0]
    c_edges = [2, 4, 8, 15, 30]
    for r0, r1 in zip(r_edges[:-1], r_edges[1:]):
        for c0, c1 in zip(c_edges[:-1], c_edges[1:]):
            m = (ratio >= r0) & (ratio < r1) & (ncyc >= c0) & (ncyc < c1)
            grid[f"amp/sigma {r0}-{r1}, cycles {c0}-{c1}"] = [float(det[m].mean()), int(m.sum())]
    res["tpr_grid@fpr=1e-3"] = grid
    res["tpr_by_shape@fpr=1e-3"] = {s: float(det[shape == s].mean()) for s in np.unique(shape)}
    # period recovery among detections
    p_hat = Xte[b, i["ls_period"]][det]
    p_true = mte["period"][b][det]
    rel = np.abs(p_hat - p_true) / p_true
    half = np.abs(p_hat - p_true / 2) / (p_true / 2)  # harmonic aliases
    res["period_recovery@fpr=1e-3"] = {"within_10pct": float(np.mean(rel < 0.1)),
                                       "at_half_period": float(np.mean(half < 0.1))}
    imp = clf.booster_.feature_importance("gain")
    res["feature_importance_gain"] = dict(sorted(
        zip(FEATURE_NAMES, (imp / imp.sum()).round(4).tolist()), key=lambda kv: -kv[1]))

    # heat map
    M = np.array([[grid[f"amp/sigma {r0}-{r1}, cycles {c0}-{c1}"][0]
                   for c0, c1 in zip(c_edges[:-1], c_edges[1:])]
                  for r0, r1 in zip(r_edges[:-1], r_edges[1:])])
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    im = ax.imshow(M, origin="lower", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(4), [f"{c0}-{c1}" for c0, c1 in zip(c_edges[:-1], c_edges[1:])])
    ax.set_yticks(range(4), [f"{r0}-{r1}" for r0, r1 in zip(r_edges[:-1], r_edges[1:])])
    ax.set_xlabel("Cycles within baseline")
    ax.set_ylabel("Periodic amplitude / DRW rms")
    for (r, c), v in np.ndenumerate(M):
        ax.text(c, r, f"{v:.2f}", ha="center", va="center",
                color="white" if v < 0.6 else "black", fontsize=9)
    ax.set_title("LightGBM recovery at FPR = 1e-3")
    fig.colorbar(im, ax=ax, label="True-positive rate")
    fig.tight_layout()
    fig.savefig(out / "recovery_grid.png", dpi=150)

    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
