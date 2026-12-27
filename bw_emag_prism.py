"""
BW-EMAG-PRISM (OP-22B): Low-Fidelity Analytical Maxwell / Transmission-Line
Residual Anchoring + Dimensionless EM Invariants (Electrical Length k*L,
Impedance Ratio eta_2/eta_1, Skin-Depth Ratio d/delta, Grating Proximity,
Biot/SAR Scaling) + Test-Blind Coarse Sensitivity Gradients + Normalized
Inside-Fold 5-Fold OOF Kennedy-O'Hagan Residual Stacking + One-Sided
Studentized Split-Conformal EMC / Sidelobe / Return-Loss / Thermal Compliance.

Evaluates BW_EMAG_PRISM against 7 strong controlled baselines on identical
Train=90 / Cal=40 / Unseen Test=60 splits:
  1. Coarse_EM_Only        : Analytical coarse Maxwell / TL anchor + conformal SF
  2. GPR_Mat52             : Direct ARD Matern-5/2 GP on raw X + conformal SF
  3. MLP_Direct            : Direct regularized MLP on raw X + conformal SF
  4. LightGBM_Direct       : Direct LightGBM on raw X + conformal SF
  5. CatBoost_Direct       : Direct CatBoost on raw X + conformal SF
  6. Abl_NoPhysicsAnchor   : Full stack + Pi features on direct log(y) WITHOUT coarse anchor
  7. Abl_NoConformalSafety : Full BW_EMAG_PRISM point predictor WITHOUT conformal compliance bound

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings
from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")

ALPHA_RISK = 0.10  # Target >= 90% one-sided conservative EMC / SAR compliance enclosure


def _split_conformal_quantile(scores: np.ndarray, alpha: float = ALPHA_RISK) -> float:
    n = int(scores.size)
    s_sorted = np.sort(np.asarray(scores, dtype=np.float64))
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(s_sorted[idx])


def _apply_one_sided_conformal(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    s_cal: np.ndarray,
    y_test_pred: np.ndarray,
    s_test: np.ndarray,
    direction: str,
    alpha: float = ALPHA_RISK,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """One-sided studentized split-conformal compliance bound strictly on disjoint N_cal=40."""
    y_cp = np.maximum(y_cal_pred, 1e-6)
    y_ct = np.maximum(y_cal_true, 1e-6)
    y_tp = np.maximum(y_test_pred, 1e-6)
    sc = np.maximum(s_cal, 1e-4)
    st = np.maximum(s_test, 1e-4)

    if direction == "upper":
        r_signed = (y_ct / y_cp) - 1.0
    elif direction == "lower":
        r_signed = (y_cp / y_ct) - 1.0
    else:
        raise ValueError(f"Unknown direction: {direction}")

    scores = np.maximum(r_signed, 0.85 * np.abs(r_signed)) / sc
    q_hat = max(_split_conformal_quantile(scores, alpha=alpha), 0.0)
    sf = 1.0 + np.clip(q_hat * st, 0.0, 2.5)
    y_safe = (y_tp * sf) if direction == "upper" else (y_tp / sf)
    return y_safe, sf, float(q_hat)


def _fit_ard_gpr(X: np.ndarray, y: np.ndarray, seed: int, normalize_y: bool = True) -> GaussianProcessRegressor:
    d = X.shape[1]
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=np.full(d, 2.0), length_scale_bounds=(0.15, 80.0), nu=2.5)
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-5, 0.5))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=normalize_y, n_restarts_optimizer=0, random_state=seed)
    gp.fit(X, y)
    return gp


def _fit_iso_gpr(X: np.ndarray, y: np.ndarray, seed: int) -> GaussianProcessRegressor:
    kernel = (
        ConstantKernel(1.0, (1e-2, 1e2))
        * Matern(length_scale=3.0, length_scale_bounds=(0.25, 80.0), nu=2.5)
        + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1.0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=0, random_state=seed)
    gp.fit(X, y)
    return gp


def _fit_lgb(X: np.ndarray, y: np.ndarray, seed: int) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=160,
        learning_rate=0.045,
        max_depth=4,
        num_leaves=12,
        min_child_samples=6,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X, y)
    return model


def _fit_catboost(X: np.ndarray, y: np.ndarray, seed: int) -> CatBoostRegressor:
    model = CatBoostRegressor(
        iterations=320,
        depth=4,
        learning_rate=0.045,
        l2_leaf_reg=5.0,
        random_seed=seed,
        thread_count=1,
        allow_writing_files=False,
        verbose=0,
    )
    model.fit(X, y)
    return model


def _fit_mlp(X: np.ndarray, y: np.ndarray, seed: int) -> MLPRegressor:
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        alpha=0.08,
        learning_rate_init=0.006,
        max_iter=900,
        random_state=seed,
    )
    model.fit(X, y)
    return model


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 10.0) -> Ridge:
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def _simplex_stack_weights(oof_preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    m = oof_preds.shape[1]
    scale = float(max(np.var(y_true), 1e-8))

    def loss(w: np.ndarray) -> float:
        diff = oof_preds @ w - y_true
        return float(np.mean(diff * diff) / scale + 1e-4 * np.sum(w * w))

    res = minimize(
        loss,
        x0=np.full(m, 1.0 / m),
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return w / s if s > 1e-12 else np.full(m, 1.0 / m)


def _fit_stack_core(
    Z_tr: np.ndarray,
    t_tr: np.ndarray,
    Z_ca: np.ndarray,
    Z_te: np.ndarray,
    seed: int,
    residual_mode: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    tr_std = np.std(Z_tr, axis=0)
    keep = tr_std > 1e-2
    if not np.any(keep):
        keep = np.ones(Z_tr.shape[1], dtype=bool)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Z_tr[:, keep])
    Xca = scaler.transform(Z_ca[:, keep])
    Xte = scaler.transform(Z_te[:, keep])
    if residual_mode:
        Xtr = 5.0 * np.tanh(Xtr / 5.0)
        Xca = 5.0 * np.tanh(Xca / 5.0)
        Xte = 5.0 * np.tanh(Xte / 5.0)

    n = Xtr.shape[0]
    n_cands = 6 if residual_mode else 5
    oof = np.zeros((n, n_cands), dtype=np.float64)
    oof_gp_std = np.zeros(n, dtype=np.float64)
    splits = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(np.arange(n)))

    for fold_i, (itr, iva) in enumerate(splits):
        fs = seed + 17 * (fold_i + 1)
        gp = _fit_ard_gpr(Xtr[itr], t_tr[itr], fs, normalize_y=(not residual_mode))
        mu_g, sd_g = gp.predict(Xtr[iva], return_std=True)
        oof[iva, 0] = mu_g
        if residual_mode:
            iso = _fit_iso_gpr(Xtr[itr], t_tr[itr], fs)
            mu_iso, sd_iso = iso.predict(Xtr[iva], return_std=True)
            oof[iva, 1] = mu_iso
            oof_gp_std[iva] = np.minimum(sd_g, sd_iso)
            oof[iva, 2] = _fit_lgb(Xtr[itr], t_tr[itr], fs).predict(Xtr[iva])
            oof[iva, 3] = _fit_catboost(Xtr[itr], t_tr[itr], fs).predict(Xtr[iva])
            oof[iva, 4] = _fit_ridge(Xtr[itr], t_tr[itr], alpha=15.0).predict(Xtr[iva])
            oof[iva, 5] = float(np.mean(t_tr[itr]))
        else:
            oof_gp_std[iva] = sd_g
            oof[iva, 1] = _fit_lgb(Xtr[itr], t_tr[itr], fs).predict(Xtr[iva])
            oof[iva, 2] = _fit_catboost(Xtr[itr], t_tr[itr], fs).predict(Xtr[iva])
            oof[iva, 3] = _fit_mlp(Xtr[itr], t_tr[itr], fs).predict(Xtr[iva])
            oof[iva, 4] = _fit_ridge(Xtr[itr], t_tr[itr], alpha=1.5).predict(Xtr[iva])

    w = _simplex_stack_weights(oof, t_tr)
    oof_ens_sd = np.sqrt(oof_gp_std ** 2 + np.var(oof[:, :5], axis=1))
    s_med = float(max(np.median(oof_ens_sd), 0.01))

    gp_f = _fit_ard_gpr(Xtr, t_tr, seed + 101, normalize_y=(not residual_mode))
    iso_f = _fit_iso_gpr(Xtr, t_tr, seed + 101) if residual_mode else None
    lgb_f = _fit_lgb(Xtr, t_tr, seed + 101)
    cb_f = _fit_catboost(Xtr, t_tr, seed + 101)
    mlp_f = None if residual_mode else _fit_mlp(Xtr, t_tr, seed + 101)
    rdg_f = _fit_ridge(Xtr, t_tr, alpha=(15.0 if residual_mode else 1.5))
    const_mean = float(np.mean(t_tr))

    def _predict_split(Xs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu_g, sd_g = gp_f.predict(Xs, return_std=True)
        if residual_mode:
            mu_iso, sd_iso = iso_f.predict(Xs, return_std=True)
            P = np.column_stack([
                mu_g, mu_iso, lgb_f.predict(Xs), cb_f.predict(Xs),
                rdg_f.predict(Xs), np.full_like(mu_g, const_mean),
            ])
            raw_sd = np.sqrt(np.minimum(sd_g, sd_iso) ** 2 + np.var(P[:, :5], axis=1))
        else:
            P = np.column_stack([mu_g, lgb_f.predict(Xs), cb_f.predict(Xs), mlp_f.predict(Xs), rdg_f.predict(Xs)])
            raw_sd = np.sqrt(sd_g ** 2 + np.var(P, axis=1))
        mu = P @ w
        sd = np.clip(raw_sd / s_med, 0.75, 2.25)
        return mu, sd

    pred_ca, unc_ca = _predict_split(Xca)
    pred_te, unc_te = _predict_split(Xte)
    return pred_ca, pred_te, unc_ca, unc_te, w


def evaluate_all_models_on_discipline(
    data: Dict[str, np.ndarray],
    direction: str,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """Run BW_EMAG_PRISM and all 7 controlled baselines strictly test-blind on one discipline."""
    X_tr, X_pi_tr, G_tr, yc_tr, y_tr = (
        data["X_train"], data["X_pi_train"], data["G_train"], data["yc_train"], data["y_train"]
    )
    X_ca, X_pi_ca, G_ca, yc_ca, y_ca = (
        data["X_cal"], data["X_pi_cal"], data["G_cal"], data["yc_cal"], data["y_cal"]
    )
    X_te, X_pi_te, G_te, yc_te = (
        data["X_test"], data["X_pi_test"], data["G_test"], data["yc_test"]
    )

    log_y_tr = np.log(np.maximum(y_tr, 1e-6))
    log_yc_tr = np.log(np.maximum(yc_tr, 1e-6))
    log_yc_ca = np.log(np.maximum(yc_ca, 1e-6))
    log_yc_te = np.log(np.maximum(yc_te, 1e-6))
    res_tr = log_y_tr - log_yc_tr

    Phi_tr = np.hstack([X_tr, X_pi_tr, log_yc_tr[:, None], G_tr])
    Phi_ca = np.hstack([X_ca, X_pi_ca, log_yc_ca[:, None], G_ca])
    Phi_te = np.hstack([X_te, X_pi_te, log_yc_te[:, None], G_te])

    sc_raw = StandardScaler()
    Xr_tr = sc_raw.fit_transform(X_tr)
    Xr_ca = sc_raw.transform(X_ca)
    Xr_te = sc_raw.transform(X_te)

    Phi_nophys_tr = np.hstack([X_tr, X_pi_tr])
    Phi_nophys_ca = np.hstack([X_ca, X_pi_ca])
    Phi_nophys_te = np.hstack([X_te, X_pi_te])

    out: Dict[str, Dict[str, Any]] = {}

    # 1. Coarse_EM_Only
    ys_c, sf_c, q_c = _apply_one_sided_conformal(y_ca, yc_ca, np.ones_like(yc_ca), yc_te, np.ones_like(yc_te), direction)
    out["Coarse_EM_Only"] = {"y_pred": yc_te.copy(), "y_safe": ys_c, "sf": sf_c, "q_hat": q_c}

    # 2. GPR_Mat52
    gp_d = _fit_ard_gpr(Xr_tr, log_y_tr, seed + 11)
    mu_ca_g, sd_ca_g = gp_d.predict(Xr_ca, return_std=True)
    mu_te_g, sd_te_g = gp_d.predict(Xr_te, return_std=True)
    yp_ca_g = np.exp(np.clip(mu_ca_g, -10.0, 15.0))
    yp_te_g = np.exp(np.clip(mu_te_g, -10.0, 15.0))
    ys_g, sf_g, q_g = _apply_one_sided_conformal(y_ca, yp_ca_g, np.maximum(sd_ca_g, 0.01), yp_te_g, np.maximum(sd_te_g, 0.01), direction)
    out["GPR_Mat52"] = {"y_pred": yp_te_g, "y_safe": ys_g, "sf": sf_g, "q_hat": q_g}

    # 3. MLP_Direct
    mlp_d = _fit_mlp(Xr_tr, log_y_tr, seed + 22)
    yp_ca_m = np.exp(np.clip(mlp_d.predict(Xr_ca), -10.0, 15.0))
    yp_te_m = np.exp(np.clip(mlp_d.predict(Xr_te), -10.0, 15.0))
    ys_m, sf_m, q_m = _apply_one_sided_conformal(y_ca, yp_ca_m, np.ones_like(yp_ca_m), yp_te_m, np.ones_like(yp_te_m), direction)
    out["MLP_Direct"] = {"y_pred": yp_te_m, "y_safe": ys_m, "sf": sf_m, "q_hat": q_m}

    # 4. LightGBM_Direct
    lgb_d = _fit_lgb(Xr_tr, log_y_tr, seed + 33)
    yp_ca_l = np.exp(np.clip(lgb_d.predict(Xr_ca), -10.0, 15.0))
    yp_te_l = np.exp(np.clip(lgb_d.predict(Xr_te), -10.0, 15.0))
    ys_l, sf_l, q_l = _apply_one_sided_conformal(y_ca, yp_ca_l, np.ones_like(yp_ca_l), yp_te_l, np.ones_like(yp_te_l), direction)
    out["LightGBM_Direct"] = {"y_pred": yp_te_l, "y_safe": ys_l, "sf": sf_l, "q_hat": q_l}

    # 5. CatBoost_Direct
    cb_d = _fit_catboost(Xr_tr, log_y_tr, seed + 44)
    yp_ca_cb = np.exp(np.clip(cb_d.predict(Xr_ca), -10.0, 15.0))
    yp_te_cb = np.exp(np.clip(cb_d.predict(Xr_te), -10.0, 15.0))
    ys_cb, sf_cb, q_cb = _apply_one_sided_conformal(y_ca, yp_ca_cb, np.ones_like(yp_ca_cb), yp_te_cb, np.ones_like(yp_te_cb), direction)
    out["CatBoost_Direct"] = {"y_pred": yp_te_cb, "y_safe": ys_cb, "sf": sf_cb, "q_hat": q_cb}

    # 6. Abl_NoPhysicsAnchor
    p_ca_np, p_te_np, u_ca_np, u_te_np, w_np = _fit_stack_core(Phi_nophys_tr, log_y_tr, Phi_nophys_ca, Phi_nophys_te, seed + 55)
    yp_ca_np = np.exp(np.clip(p_ca_np, -10.0, 15.0))
    yp_te_np = np.exp(np.clip(p_te_np, -10.0, 15.0))
    ys_np, sf_np, q_np = _apply_one_sided_conformal(y_ca, yp_ca_np, u_ca_np, yp_te_np, u_te_np, direction)
    out["Abl_NoPhysicsAnchor"] = {
        "y_pred": yp_te_np, "y_safe": ys_np, "sf": sf_np, "q_hat": q_np,
        "stack_weights": [float(v) for v in w_np],
    }

    # 7 & 8. BW_EMAG_PRISM (OP-22B) + Abl_NoConformalSafety
    r_ca, r_te, u_ca, u_te, w_prism = _fit_stack_core(Phi_tr, res_tr, Phi_ca, Phi_te, seed + 77, residual_mode=True)
    yp_ca_pr = yc_ca * np.exp(np.clip(r_ca, -4.0, 4.0))
    yp_te_pr = yc_te * np.exp(np.clip(r_te, -4.0, 4.0))
    ys_pr, sf_pr, q_pr = _apply_one_sided_conformal(y_ca, yp_ca_pr, u_ca, yp_te_pr, u_te, direction)
    out["Abl_NoConformalSafety"] = {
        "y_pred": yp_te_pr.copy(), "y_safe": yp_te_pr.copy(), "sf": np.ones_like(yp_te_pr), "q_hat": 0.0,
    }
    out["BW_EMAG_PRISM"] = {
        "y_pred": yp_te_pr, "y_safe": ys_pr, "sf": sf_pr, "q_hat": q_pr,
        "stack_weights": [float(v) for v in w_prism],
    }
    return out
