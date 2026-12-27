"""
Full 6-Discipline Maxwell / RF / Photonics Benchmark Runner for BW-EMAG-PRISM
(OP-22B, Physical Engineering Dozen Capstone Pillar #12).

Evaluates 8 models across all 6 disciplines (360 unseen test cases/model,
2,880 total evaluations; 240 disjoint calibration scenarios; zero test leakage),
computes paired 360-case two-sided Wilcoxon p-values, executes live +1e9
test-target corruption audit, and persists JSON/NPZ replay receipts.

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy.stats import wilcoxon

import bw_emag_prism as bep
import emag_datasets as ed

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"

MODEL_ORDER = [
    "BW_EMAG_PRISM",
    "Abl_NoConformalSafety",
    "Abl_NoPhysicsAnchor",
    "GPR_Mat52",
    "CatBoost_Direct",
    "LightGBM_Direct",
    "MLP_Direct",
    "Coarse_EM_Only",
]


def _load_disc_data(npz: Any, disc: str) -> Dict[str, np.ndarray]:
    keys = [
        "X_train", "X_pi_train", "G_train", "yc_train", "y_train",
        "X_cal", "X_pi_cal", "G_cal", "yc_cal", "y_cal",
        "X_test", "X_pi_test", "G_test", "yc_test", "y_test",
    ]
    return {k: np.array(npz[f"{disc}__{k}"], dtype=np.float64) for k in keys}


def _eval_one_discipline(task: Tuple[str, int]) -> Dict[str, Any]:
    disc, seed = task
    npz = np.load(DATA_DIR / "emag_6disc_datasets.npz")
    data = _load_disc_data(npz, disc)
    direction = ed.DISCIPLINE_META[disc]["direction"]
    y_test = data["y_test"]
    y_std = float(np.std(y_test))

    blind_data = {k: v for k, v in data.items() if k != "y_test"}
    t0 = time.time()
    preds = bep.evaluate_all_models_on_discipline(blind_data, direction=direction, seed=seed)
    elapsed = time.time() - t0

    metrics: Dict[str, Dict[str, Any]] = {}
    replay_arrays: Dict[str, np.ndarray] = {"y_test": y_test, "yc_test": data["yc_test"]}
    for m in MODEL_ORDER:
        yp = preds[m]["y_pred"]
        ys = preds[m]["y_safe"]
        sf = preds[m]["sf"]
        rel_err = np.abs(yp - y_test) / np.maximum(np.abs(y_test), 1e-6)
        rmse = float(np.sqrt(np.mean((yp - y_test) ** 2)))
        nrmse = float(rmse / max(y_std, 1e-9))
        mape_pct = float(100.0 * np.mean(rel_err))
        p95_rel_pct = float(100.0 * np.percentile(rel_err, 95))
        max_rel_pct = float(100.0 * np.max(rel_err))

        if direction == "upper":
            safe_mask = (y_test <= ys).astype(np.float64)
            viol_pct = 100.0 * np.maximum(y_test - ys, 0.0) / np.maximum(y_test, 1e-6)
        else:
            safe_mask = (y_test >= ys).astype(np.float64)
            viol_pct = 100.0 * np.maximum(ys - y_test, 0.0) / np.maximum(y_test, 1e-6)

        metrics[m] = {
            "nrmse": nrmse,
            "rmse": rmse,
            "mape_pct": mape_pct,
            "p95_rel_err_pct": p95_rel_pct,
            "max_rel_err_pct": max_rel_pct,
            "safe_coverage_pct": float(100.0 * np.mean(safe_mask)),
            "overdesign_margin_pct": float(100.0 * np.mean(sf - 1.0)),
            "safe_design_gap_pct": float(100.0 * np.mean(np.abs(ys - y_test) / np.maximum(y_test, 1e-6))),
            "mean_unsafe_viol_pct": float(np.mean(viol_pct)),
            "q_hat": float(preds[m]["q_hat"]),
        }
        if "stack_weights" in preds[m]:
            metrics[m]["stack_weights"] = preds[m]["stack_weights"]

        replay_arrays[f"{m}__y_pred"] = yp
        replay_arrays[f"{m}__y_safe"] = ys
        replay_arrays[f"{m}__sf"] = sf
        replay_arrays[f"{m}__rel_err"] = rel_err
        replay_arrays[f"{m}__safe_mask"] = safe_mask

    return {
        "disc": disc,
        "direction": direction,
        "elapsed_s": round(elapsed, 2),
        "metrics": metrics,
        "replay": replay_arrays,
    }


def _live_test_blindness_audit() -> Dict[str, float]:
    npz = np.load(DATA_DIR / "emag_6disc_datasets.npz")
    disc = "Waveguide_Helmholtz_S11"
    data = _load_disc_data(npz, disc)
    d_clean = {k: v.copy() for k, v in data.items()}
    d_corrupt = {k: v.copy() for k, v in data.items()}
    d_corrupt["y_test"] = d_corrupt["y_test"] + 1e9
    r1 = bep.evaluate_all_models_on_discipline(d_clean, direction="upper", seed=2026)["BW_EMAG_PRISM"]
    r2 = bep.evaluate_all_models_on_discipline(d_corrupt, direction="upper", seed=2026)["BW_EMAG_PRISM"]
    return {
        "max_abs_pred_drift": float(np.max(np.abs(r1["y_pred"] - r2["y_pred"]))),
        "max_abs_safe_drift": float(np.max(np.abs(r1["y_safe"] - r2["y_safe"]))),
    }


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    discs = list(ed.DISCIPLINE_META.keys())
    tasks = [(d, 202680 + i * 41) for i, d in enumerate(discs)]

    disc_results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_eval_one_discipline, tasks):
            disc_results[res["disc"]] = res

    macro: Dict[str, Dict[str, float]] = {}
    pooled_rel: Dict[str, np.ndarray] = {}
    pooled_sf_pen: Dict[str, np.ndarray] = {}
    pooled_safe_gap: Dict[str, np.ndarray] = {}
    pooled_cov: Dict[str, np.ndarray] = {}

    for m in MODEL_ORDER:
        nrmses = [disc_results[d]["metrics"][m]["nrmse"] for d in discs]
        mapes = [disc_results[d]["metrics"][m]["mape_pct"] for d in discs]
        p95s = [disc_results[d]["metrics"][m]["p95_rel_err_pct"] for d in discs]
        maxs = [disc_results[d]["metrics"][m]["max_rel_err_pct"] for d in discs]
        covs = [disc_results[d]["metrics"][m]["safe_coverage_pct"] for d in discs]
        ods = [disc_results[d]["metrics"][m]["overdesign_margin_pct"] for d in discs]
        sgaps = [disc_results[d]["metrics"][m]["safe_design_gap_pct"] for d in discs]
        viols = [disc_results[d]["metrics"][m]["mean_unsafe_viol_pct"] for d in discs]

        pooled_rel[m] = np.concatenate([disc_results[d]["replay"][f"{m}__rel_err"] for d in discs])
        pooled_sf_pen[m] = np.concatenate([100.0 * (disc_results[d]["replay"][f"{m}__sf"] - 1.0) for d in discs])
        pooled_cov[m] = np.concatenate([disc_results[d]["replay"][f"{m}__safe_mask"] for d in discs])
        pooled_safe_gap[m] = np.concatenate([
            100.0 * np.abs(disc_results[d]["replay"][f"{m}__y_safe"] - disc_results[d]["replay"]["y_test"])
            / np.maximum(disc_results[d]["replay"]["y_test"], 1e-6)
            for d in discs
        ])

        wins_nrmse = sum(
            1 for d in discs
            if disc_results[d]["metrics"][m]["nrmse"] <= min(
                disc_results[d]["metrics"][other]["nrmse"] for other in MODEL_ORDER if other != "Abl_NoConformalSafety"
            ) + 1e-12
        )
        macro[m] = {
            "macro_nrmse": float(np.mean(nrmses)),
            "macro_mape_pct": float(np.mean(mapes)),
            "macro_p95_rel_err_pct": float(np.mean(p95s)),
            "macro_max_rel_err_pct": float(np.mean(maxs)),
            "global_safe_coverage_pct": float(100.0 * np.mean(pooled_cov[m])),
            "min_disc_coverage_pct": float(np.min(covs)),
            "macro_overdesign_margin_pct": float(np.mean(ods)),
            "macro_safe_design_gap_pct": float(np.mean(sgaps)),
            "macro_mean_unsafe_viol_pct": float(np.mean(viols)),
            "disc_nrmse_wins_out_of_6": int(wins_nrmse),
        }

    wilcoxon_tests: Dict[str, Dict[str, Any]] = {}
    for m in MODEL_ORDER:
        if m == "BW_EMAG_PRISM":
            continue
        p_err = 1.0 if np.allclose(pooled_rel[m], pooled_rel["BW_EMAG_PRISM"]) else float(
            wilcoxon(pooled_rel["BW_EMAG_PRISM"], pooled_rel[m], alternative="two-sided").pvalue
        )
        p_od = 1.0 if np.allclose(pooled_sf_pen[m], pooled_sf_pen["BW_EMAG_PRISM"]) else float(
            wilcoxon(pooled_sf_pen["BW_EMAG_PRISM"], pooled_sf_pen[m], alternative="two-sided").pvalue
        )
        p_gap = 1.0 if np.allclose(pooled_safe_gap[m], pooled_safe_gap["BW_EMAG_PRISM"]) else float(
            wilcoxon(pooled_safe_gap["BW_EMAG_PRISM"], pooled_safe_gap[m], alternative="two-sided").pvalue
        )
        wilcoxon_tests[m] = {
            "n_paired": int(pooled_rel[m].size),
            "p_rel_err": p_err,
            "p_overdesign_margin": p_od,
            "p_safe_design_gap": p_gap,
            "prism_win_rate_rel_err_pct": float(100.0 * np.mean(pooled_rel["BW_EMAG_PRISM"] < pooled_rel[m])),
            "prism_win_rate_overdesign_pct": float(100.0 * np.mean(pooled_sf_pen["BW_EMAG_PRISM"] < pooled_sf_pen[m])),
        }

    blind_audit = _live_test_blindness_audit()
    manifest = json.loads((DATA_DIR / "manifest_emag_sha256.json").read_text(encoding="utf-8"))

    replay_flat: Dict[str, np.ndarray] = {}
    for d in discs:
        for k, arr in disc_results[d]["replay"].items():
            replay_flat[f"{d}__{k}"] = arr
    np.savez_compressed(RES_DIR / "emag_prism_replay.npz", **replay_flat)

    runs_out = {
        d: {"direction": disc_results[d]["direction"], "elapsed_s": disc_results[d]["elapsed_s"], "metrics": disc_results[d]["metrics"]}
        for d in discs
    }
    (RES_DIR / "emag_prism_runs.json").write_text(json.dumps(runs_out, indent=2), encoding="utf-8")

    summary = {
        "benchmark": "BW-EMAG-PRISM (OP-22B) 6-Discipline Maxwell / RF / Photonics Compliance Suite",
        "elapsed_s": round(time.time() - t0, 2),
        "n_disciplines": len(discs),
        "n_test_per_discipline": ed.N_TEST,
        "n_cal_per_discipline": ed.N_CAL,
        "n_train_per_discipline": ed.N_TRAIN,
        "total_test_cases_per_model": len(discs) * ed.N_TEST,
        "total_model_evaluations": len(MODEL_ORDER) * len(discs) * ed.N_TEST,
        "target_conformal_coverage_pct": 90.0,
        "maxwell_law_verification": manifest["maxwell_law_verification"],
        "test_blindness_audit": blind_audit,
        "macro_leaderboard": macro,
        "paired_wilcoxon_360": wilcoxon_tests,
        "per_discipline_summary": runs_out,
    }
    (RES_DIR / "emag_prism_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 108)
    print(f"BW-EMAG-PRISM (OP-22B) 6-DISCIPLINE MAXWELL / RF / PHOTONICS LEADERBOARD ({summary['elapsed_s']}s)")
    print("=" * 108)
    print(f"{'Model':24s} | {'NRMSE':7s} | {'MAPE%':6s} | {'P95%':6s} | {'SafeCov%':8s} | {'OverDes%':8s} | {'SafeGap%':8s} | {'Viol%':6s}")
    print("-" * 108)
    for m in MODEL_ORDER:
        r = macro[m]
        print(
            f"{m:24s} | {r['macro_nrmse']:7.4f} | {r['macro_mape_pct']:6.2f} | "
            f"{r['macro_p95_rel_err_pct']:6.2f} | {r['global_safe_coverage_pct']:8.2f} | "
            f"{r['macro_overdesign_margin_pct']:8.2f} | {r['macro_safe_design_gap_pct']:8.2f} | "
            f"{r['macro_mean_unsafe_viol_pct']:6.3f}"
        )
    print("-" * 108)
    direct_ml = ["GPR_Mat52", "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct"]
    for d in discs:
        pr = runs_out[d]["metrics"]["BW_EMAG_PRISM"]
        bm_name = min(direct_ml, key=lambda mm: runs_out[d]["metrics"][mm]["nrmse"])
        bm = runs_out[d]["metrics"][bm_name]
        print(
            f"  {d:26s}: PRISM NRMSE={pr['nrmse']:.4f} (MAPE={pr['mape_pct']:5.2f}%, Cov={pr['safe_coverage_pct']:5.1f}%, OD={pr['overdesign_margin_pct']:5.2f}%)"
            f"  vs  BestDirect({bm_name:15s}) NRMSE={bm['nrmse']:.4f} (MAPE={bm['mape_pct']:5.2f}%, Cov={bm['safe_coverage_pct']:5.1f}%, OD={bm['overdesign_margin_pct']:5.2f}%)"
        )
    print("-" * 108)
    for m, w in wilcoxon_tests.items():
        print(f"  vs {m:22s}: p_rel_err={w['p_rel_err']:.2e} (win={w['prism_win_rate_rel_err_pct']:5.1f}%), p_OD={w['p_overdesign_margin']:.2e}, p_safeGap={w['p_safe_design_gap']:.2e}")
    print(f"Live +1e9 Test-Blindness Audit: {blind_audit}")


if __name__ == "__main__":
    main()
