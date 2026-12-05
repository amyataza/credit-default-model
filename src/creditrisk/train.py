"""Tune and fit all three families on the training rows; select on the validation set only; save everything.

    python -m creditrisk.train

Reads no test labels (the split hides them). Writes results/validation.json and models/*.
"""
import json
import time

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import models as M
from .data import ROOT, TARGET
from .features import FeatureBuilder
from .metrics import score_all
from .split import SEED, get_split

SEEDS = [0, 1, 2, 3, 4]
TUNE_SEED = 0


def platt(val_scores: np.ndarray, y_val: np.ndarray) -> LogisticRegression:
    """Two-parameter calibration fitted on the validation scores: p = sigmoid(a * logit(score) + b)."""
    z = np.log(np.clip(val_scores, 1e-6, 1 - 1e-6) / (1 - np.clip(val_scores, 1e-6, 1 - 1e-6)))[:, None]
    return LogisticRegression(C=1e6, max_iter=1000).fit(z, y_val)


def apply_platt(cal: LogisticRegression, scores: np.ndarray) -> np.ndarray:
    s = np.clip(scores, 1e-6, 1 - 1e-6)
    return cal.predict_proba(np.log(s / (1 - s))[:, None])[:, 1]


def main() -> None:
    t_start = time.time()
    s = get_split()
    fb = FeatureBuilder().fit(s["train"])
    ytr, yva = s["train"][TARGET].to_numpy(), s["val"][TARGET].to_numpy()
    Xtr, Xva = fb.tabular(s["train"]), fb.tabular(s["val"])
    train_nn, val_nn = (*fb.nn(s["train"]), ytr), (*fb.nn(s["val"]), yva)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(fb, ROOT / "models" / "features.joblib")
    out = {"seed_split": SEED, "trials_per_family": M.TRIALS, "families": {}}
    val_scores = {}

    for family, fit in (("logistic", M.fit_logistic), ("boosting", M.fit_boosting)):
        rng, trials, best = np.random.RandomState(TUNE_SEED), [], None
        for t in range(M.TRIALS):
            p = M.sample_params(family, rng)
            t0 = time.time()
            m = fit(Xtr, ytr, p)
            auc = float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1]))
            trials.append({"params": p, "val_auc": auc, "seconds": round(time.time() - t0, 1)})
            if best is None or auc > best[0]:
                best = (auc, p, m)
        joblib.dump(best[2], ROOT / "models" / f"{family}.joblib")
        val_scores[family] = best[2].predict_proba(Xva)[:, 1]
        out["families"][family] = {"best_params": best[1], "trials": trials}
        print(f"{family}: best val AUC {best[0]:.4f} ({time.time() - t_start:.0f}s elapsed)", flush=True)

    rng, trials, best = np.random.RandomState(TUNE_SEED), [], None
    for t in range(M.TRIALS):
        p = M.sample_params("mlp", rng)
        t0 = time.time()
        _, auc = M.fit_mlp(train_nn, val_nn, fb.cat_cardinalities, p, seed=TUNE_SEED)
        trials.append({"params": p, "val_auc": auc, "seconds": round(time.time() - t0, 1)})
        if best is None or auc > best[0]:
            best = (auc, p)
        print(f"mlp trial {t + 1}/{M.TRIALS}: {auc:.4f}", flush=True)
    seed_runs = []
    for sd in SEEDS:  # the chosen configuration, retrained with five seeds to show run-to-run variance
        net, auc = M.fit_mlp(train_nn, val_nn, fb.cat_cardinalities, best[1], seed=sd)
        torch.save({"state": net.state_dict(), "params": best[1], "cards": fb.cat_cardinalities, "n_num": train_nn[1].shape[1]},
                   ROOT / "models" / f"mlp_seed{sd}.pt")
        seed_runs.append({"seed": sd, "val_auc": auc})
    top = max(seed_runs, key=lambda r: r["val_auc"])
    net_ck = torch.load(ROOT / "models" / f"mlp_seed{top['seed']}.pt")
    net = M.Net(net_ck["cards"], net_ck["n_num"], net_ck["params"])
    net.load_state_dict(net_ck["state"])
    val_scores["mlp"] = M.predict_net(net, val_nn[0], val_nn[1])
    out["families"]["mlp"] = {"best_params": best[1], "trials": trials, "seed_runs": seed_runs, "served_seed": top["seed"],
                              "val_auc_mean": float(np.mean([r["val_auc"] for r in seed_runs])),
                              "val_auc_sd": float(np.std([r["val_auc"] for r in seed_runs]))}

    out["validation_metrics"], out["calibrators"] = {}, {}
    for fam, sc in val_scores.items():
        cal = platt(sc, yva)
        joblib.dump(cal, ROOT / "models" / f"calibrator_{fam}.joblib")
        out["validation_metrics"][fam] = {"raw": score_all(yva, sc), "calibrated": score_all(yva, apply_platt(cal, sc))}
    out["seconds_total"] = round(time.time() - t_start)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "validation.json").write_text(json.dumps(out, indent=2))
    for fam, m in out["validation_metrics"].items():
        print(fam, {k: round(v, 4) for k, v in m["calibrated"].items()})


if __name__ == "__main__":
    main()
