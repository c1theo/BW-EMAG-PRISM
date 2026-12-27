"""
SHA-256-Pinned 6-Discipline Maxwell / RF / Photonics Dataset Generator for
BW-EMAG-PRISM (Physical Engineering Dozen Capstone Pillar #12, OP-22B).

Disciplines (strictly disjoint Train=90 / Cal=40 / Unseen Test=60 per discipline;
1,140 rigorous HF solves, 360 unseen tolerance/geometry test cases/model):
  1. TMM_ThinFilm_Optics      : 8-Layer Dispersive Optical Stack In-Band Peak R% (upper-critical)
  2. Waveguide_Helmholtz_S11  : 2D Sparse Helmholtz FEM Waveguide Iris |S11|%    (upper-critical)
  3. Microstrip_Patch_Mismatch: Dispersive Patch Antenna Worst-Case |S11|%       (upper-critical)
  4. Ferromag_Eddy_CoreLoss   : Nonlinear B-H Saturated Eddy-Current Loss W/m^2  (upper-critical)
  5. PhasedArray_Mutual_SLL   : 16-Element Carter Mutual-Coupled Array Peak SLL% (upper-critical)
  6. RF_SAR_ThermalRise       : Coupled 3-Layer Lossy Helmholtz + Bio-Heat dT_K  (upper-critical)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

import emag_physics as ep

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

N_TRAIN = 90
N_CAL = 40
N_TEST = 60

DISCIPLINE_META: Dict[str, Dict[str, Any]] = {
    "TMM_ThinFilm_Optics": {
        "direction": "upper",
        "target_name": "R_peak_pct",
        "unit": "%",
        "raw_names": ["lam_center", "bw_nm", "n_high0", "n_low0", "B_disp", "n_sub", "theta_deg", "scale_H", "scale_L", "grad_drift"],
        "tol_sigma": 0.010,
    },
    "Waveguide_Helmholtz_S11": {
        "direction": "upper",
        "target_name": "S11_pct",
        "unit": "%",
        "raw_names": ["freq_GHz", "a_mm", "L_iris_mm", "w_frac", "eps_r", "y_off_frac"],
        "tol_sigma": 0.010,
    },
    "Microstrip_Patch_Mismatch": {
        "direction": "upper",
        "target_name": "S11_pct",
        "unit": "%",
        "raw_names": ["L_mm", "W_mm", "h_mm", "eps_r", "tan_d", "x_feed_frac", "f_GHz"],
        "tol_sigma": 0.010,
    },
    "Ferromag_Eddy_CoreLoss": {
        "direction": "upper",
        "target_name": "P_loss_W_m2",
        "unit": "W/m^2",
        "raw_names": ["freq_Hz", "d_mm", "sigma_MS", "mu_r0", "H0_Am", "H_sat_Am"],
        "tol_sigma": 0.010,
    },
    "PhasedArray_Mutual_SLL": {
        "direction": "upper",
        "target_name": "SLL_pct",
        "unit": "%",
        "raw_names": ["d_lam", "scan_deg", "taper_edge", "phase_err_deg", "gain_err_frac", "phase_skew", "Z_gen"],
        "tol_sigma": 0.010,
    },
    "RF_SAR_ThermalRise": {
        "direction": "upper",
        "target_name": "dT_peak_K",
        "unit": "K",
        "raw_names": ["freq_GHz", "S_inc_Wm2", "d_skin_mm", "d_fat_mm", "sigma_skin", "eps_skin", "h_conv", "w_perf", "k_th"],
        "tol_sigma": 0.010,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _lhs_sample(rng: np.random.Generator, n: int, bounds: List[Tuple[float, float]]) -> np.ndarray:
    d = len(bounds)
    X = np.zeros((n, d), dtype=np.float64)
    for j, (lo, hi) in enumerate(bounds):
        u = (np.arange(n, dtype=np.float64) + rng.uniform(0.0, 1.0, size=n)) / float(n)
        rng.shuffle(u)
        X[:, j] = lo + u * (hi - lo)
    return X


def _coarse_log_grad(
    x: np.ndarray,
    coarse_fn: Callable[[np.ndarray], float],
    active_cols: List[int],
) -> np.ndarray:
    """Strictly test-blind central-FD log-sensitivity of the coarse Maxwell anchor."""
    grads = np.zeros(len(active_cols), dtype=np.float64)
    for k, j in enumerate(active_cols):
        step = max(0.015 * abs(x[j]), 1e-4)
        xp = x.copy(); xp[j] += step
        xm = x.copy(); xm[j] = max(xm[j] - step, 1e-5) if x[j] > 0 else xm[j] - step
        yp = max(abs(coarse_fn(xp)), 1e-5)
        ym = max(abs(coarse_fn(xm)), 1e-5)
        dx_eff = max(xp[j] - xm[j], 1e-9)
        grads[k] = float((np.log(yp) - np.log(ym)) / dx_eff * max(abs(x[j]), 1.0))
    return np.clip(grads, -15.0, 15.0)


# ---------------------------------------------------------------------------
# Per-Discipline Coarse Anchors, Dimensionless EM Pi Invariants, HF Solvers
# ---------------------------------------------------------------------------
def _tmm_c(x: np.ndarray) -> float:
    return ep.solve_tmm_optics_coarse(*[float(v) for v in x])["R_peak_pct"]


def _tmm_hf(x: np.ndarray) -> float:
    return ep.solve_tmm_optics(*[float(v) for v in x])["R_peak_pct"]


def _tmm_pi(x: np.ndarray) -> np.ndarray:
    lam_c, bw, nH, nL, Bd, nsub, th, sH, sL, gdr = x
    eta_ratio = nH / max(nL, 1.0)
    frac_bw = bw / max(lam_c, 100.0)
    disp_shift = Bd / ((lam_c * 1e-3) ** 2)
    cos_t = np.cos(np.deg2rad(th))
    opt_detune = 0.5 * (sH + sL) * cos_t - 1.0
    return np.array([eta_ratio, eta_ratio ** 2, frac_bw, disp_shift, nsub / nL, cos_t, opt_detune, abs(sH - sL), abs(gdr)], dtype=np.float64)


def _wg_c(x: np.ndarray) -> float:
    return ep.solve_waveguide_s11_coarse(*[float(v) for v in x])["S11_pct"]


def _wg_hf(x: np.ndarray) -> float:
    return ep.solve_waveguide_s11(*[float(v) for v in x])["S11_pct"]


def _wg_pi(x: np.ndarray) -> np.ndarray:
    fG, a_mm, L_mm, wf, er, yoff = x
    k0 = 2.0 * np.pi * (fG * 1e9) / ep.C0
    a = a_mm * 1e-3
    L = L_mm * 1e-3
    kc = np.pi / a
    fc_ratio = k0 / kc                                       # f / f_c (TE10 cutoff ratio)
    beta0_L = np.sqrt(max(k0 * k0 - kc * kc, 1e-4)) * L      # Electrical length beta_10 * L_iris
    eta_imp = np.sqrt(er)                                    # Dielectric impedance ratio
    return np.array([fc_ratio, beta0_L, beta0_L * eta_imp, wf, er - 1.0, (er - 1.0) * wf, abs(yoff), L_mm / a_mm], dtype=np.float64)


def _patch_c(x: np.ndarray) -> float:
    return ep.solve_patch_mismatch_coarse(*[float(v) for v in x])["S11_pct"]


def _patch_hf(x: np.ndarray) -> float:
    return ep.solve_patch_mismatch(*[float(v) for v in x])["S11_pct"]


def _patch_pi(x: np.ndarray) -> np.ndarray:
    L_mm, W_mm, h_mm, er, tand, xf, fG = x
    L = L_mm * 1e-3; W = W_mm * 1e-3; h = h_mm * 1e-3; f = fG * 1e9
    eps_e = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) / np.sqrt(1.0 + 12.0 * h / W)
    k_eff_L = 2.0 * np.pi * f * np.sqrt(eps_e) * L / ep.C0  # Electrical length (pi at resonance!)
    f_h_prod = fG * h_mm                                    # Dispersion parameter f*h
    return np.array([k_eff_L, k_eff_L - np.pi, abs(k_eff_L - np.pi), W_mm / h_mm, L_mm / W_mm, f_h_prod, tand * 100.0, np.cos(np.pi * xf) ** 2], dtype=np.float64)


def _eddy_c(x: np.ndarray) -> float:
    return ep.solve_eddy_loss_coarse(*[float(v) for v in x])["P_loss_W_m2"]


def _eddy_hf(x: np.ndarray) -> float:
    return ep.solve_eddy_loss(*[float(v) for v in x])["P_loss_W_m2"]


def _eddy_pi(x: np.ndarray) -> np.ndarray:
    fHz, d_mm, sigMS, mur0, H0, Hsat = x
    omega = 2.0 * np.pi * fHz
    delta0 = np.sqrt(2.0 / (omega * ep.MU0 * mur0 * sigMS * 1e6))
    d_over_delta = (d_mm * 1e-3) / max(delta0, 1e-9)        # Skin-depth ratio d / delta
    sat_ratio = H0 / max(Hsat, 1.0)                         # Nonlinear B-H saturation drive H0 / H_sat
    mu_eff_ratio = 1.0 / (1.0 + sat_ratio)
    return np.array([d_over_delta, np.log1p(d_over_delta), sat_ratio, sat_ratio ** 2, mu_eff_ratio, d_over_delta * np.sqrt(mu_eff_ratio), np.log(H0)], dtype=np.float64)


def _arr_c(x: np.ndarray) -> float:
    return ep.solve_phased_array_coarse(*[float(v) for v in x])["SLL_pct"]


def _arr_hf(x: np.ndarray) -> float:
    return ep.solve_phased_array(*[float(v) for v in x])["SLL_pct"]


def _arr_pi(x: np.ndarray) -> np.ndarray:
    d_lam, scan_deg, taper, ph_err, g_err, skew, Zg = x
    u0 = np.sin(np.deg2rad(scan_deg))
    grating_prox = d_lam * (1.0 + abs(u0))                  # Grating-lobe proximity d/lambda*(1+|sin theta|)
    coupling_str = 1.0 / max(d_lam * (Zg + 73.13), 1.0)     # Mutual-coupling loading strength
    err_rms = np.hypot(np.deg2rad(ph_err), g_err)
    return np.array([d_lam, u0, grating_prox, coupling_str * 100.0, taper, err_rms, np.sin(skew), np.cos(skew), Zg / 50.0], dtype=np.float64)


def _sar_c(x: np.ndarray) -> float:
    return ep.solve_rf_sar_coarse(*[float(v) for v in x])["dT_peak_K"]


def _sar_hf(x: np.ndarray) -> float:
    return ep.solve_rf_sar_thermal(*[float(v) for v in x])["dT_peak_K"]


def _sar_pi(x: np.ndarray) -> np.ndarray:
    fG, Sinc, d1_mm, d2_mm, sig, eps_s, hc, wp, kth = x
    omega = 2.0 * np.pi * fG * 1e9
    eps_c = ep.EPS0 * eps_s - 1j * sig / omega
    k_c = omega * np.sqrt(ep.MU0 * eps_c)
    alpha = max(-float(np.imag(k_c)), 1.0)
    beta_em = abs(float(np.real(k_c)))
    L_perf = np.sqrt(kth / max(wp, 100.0))
    Bi_surf = hc * L_perf / max(kth, 0.05)                  # Surface Biot number
    elec_skin = beta_em * (d1_mm * 1e-3)                    # Electrical thickness of skin layer
    elec_fat = (omega * np.sqrt(ep.MU0 * ep.EPS0 * 5.3)) * (d2_mm * 1e-3)
    atten_skin = alpha * (d1_mm * 1e-3)
    return np.array([elec_skin, elec_fat, atten_skin, Bi_surf, np.log(Sinc), sig / (omega * ep.EPS0 * eps_s), d2_mm / max(d1_mm, 0.2), np.log(wp)], dtype=np.float64)


# ---------------------------------------------------------------------------
# Parallel 6-Discipline Builder
# ---------------------------------------------------------------------------
def _build_one_discipline(task: Tuple[str, int]) -> Dict[str, Any]:
    disc, seed = task
    rng = np.random.default_rng(seed)
    tol_s = float(DISCIPLINE_META[disc]["tol_sigma"])

    if disc == "TMM_ThinFilm_Optics":
        # 8-layer dielectric bandpass/AR coating with Cauchy dispersion & tilt (rich 8%-75% R_peak)
        b_tr = [(520.0, 780.0), (50.0, 140.0), (1.62, 1.96), (1.32, 1.46), (0.010, 0.040), (1.48, 1.62), (0.0, 34.0), (0.92, 1.08), (0.92, 1.08), (-0.06, 0.06)]
        b_te = [(490.0, 820.0), (40.0, 165.0), (1.58, 2.02), (1.30, 1.48), (0.005, 0.048), (1.46, 1.65), (0.0, 40.0), (0.90, 1.10), (0.90, 1.10), (-0.08, 0.08)]
        coarse_fn, hf_fn, pi_fn, g_cols = _tmm_c, _tmm_hf, _tmm_pi, [0, 1, 2, 3, 5, 7, 8]
    elif disc == "Waveguide_Helmholtz_S11":
        # WR-90 X-band rectangular waveguide (8.5-11.5 GHz) with off-center dielectric iris
        b_tr = [(8.4, 11.4), (21.5, 24.0), (4.5, 11.5), (0.30, 0.72), (2.2, 6.0), (-0.14, 0.14)]
        b_te = [(8.1, 11.8), (21.0, 24.5), (4.0, 12.5), (0.26, 0.78), (2.0, 6.8), (-0.18, 0.18)]
        coarse_fn, hf_fn, pi_fn, g_cols = _wg_c, _wg_hf, _wg_pi, [0, 1, 2, 3, 4, 5]
    elif disc == "Microstrip_Patch_Mismatch":
        # 2.45 GHz ISM patch under realistic substrate permittivity, height, & etch tolerances
        b_tr = [(27.8, 29.8), (33.0, 39.0), (1.2, 2.2), (4.0, 4.8), (0.008, 0.025), (0.22, 0.34), (2.38, 2.52)]
        b_te = [(27.4, 30.2), (32.0, 40.5), (1.0, 2.5), (3.85, 5.0), (0.005, 0.030), (0.20, 0.36), (2.35, 2.55)]
        coarse_fn, hf_fn, pi_fn, g_cols = _patch_c, _patch_hf, _patch_pi, [0, 1, 2, 3, 5, 6]
    elif disc == "Ferromag_Eddy_CoreLoss":
        # Electrical steel lamination under high-field Frohlich-Kennelly B-H saturation
        b_tr = [(80.0, 600.0), (0.25, 0.75), (2.2, 6.5), (900.0, 2600.0), (400.0, 2200.0), (220.0, 650.0)]
        b_te = [(60.0, 750.0), (0.22, 0.85), (1.8, 7.5), (750.0, 3000.0), (300.0, 2800.0), (180.0, 750.0)]
        coarse_fn, hf_fn, pi_fn, g_cols = _eddy_c, _eddy_hf, _eddy_pi, [0, 1, 2, 3, 4]
    elif disc == "PhasedArray_Mutual_SLL":
        # 16-element half-wave dipole phased array under mutual coupling + RFIC phase/gain tolerances
        b_tr = [(0.42, 0.62), (0.0, 42.0), (0.22, 0.55), (2.0, 11.0), (0.02, 0.14), (0.0, 2.8), (35.0, 75.0)]
        b_te = [(0.38, 0.66), (0.0, 48.0), (0.18, 0.62), (1.5, 13.5), (0.01, 0.17), (0.0, 3.1), (30.0, 85.0)]
        coarse_fn, hf_fn, pi_fn, g_cols = _arr_c, _arr_hf, _arr_pi, [0, 1, 2, 3, 4, 6]
    elif disc == "RF_SAR_ThermalRise":
        # Multi-layer skin/fat/muscle RF phantom (1.5-5.5 GHz) with standing-wave SAR & bio-heat
        b_tr = [(1.6, 5.2), (40.0, 140.0), (1.4, 3.2), (2.5, 7.5), (1.0, 2.6), (32.0, 46.0), (8.0, 22.0), (1800.0, 4800.0), (0.34, 0.52)]
        b_te = [(1.3, 5.8), (30.0, 165.0), (1.1, 3.7), (2.0, 9.0), (0.85, 3.1), (29.0, 49.0), (6.5, 26.0), (1500.0, 5600.0), (0.30, 0.58)]
        coarse_fn, hf_fn, pi_fn, g_cols = _sar_c, _sar_hf, _sar_pi, [0, 1, 4, 5, 6, 7, 8]
    else:
        raise ValueError(disc)

    X_tr = _lhs_sample(rng, N_TRAIN, b_tr)
    X_ca = _lhs_sample(rng, N_CAL, b_tr)
    X_te = _lhs_sample(rng, N_TEST, b_te)

    out: Dict[str, Any] = {"disc": disc}
    for split, X in (("train", X_tr), ("cal", X_ca), ("test", X_te)):
        n = X.shape[0]
        y_c = np.zeros(n, dtype=np.float64)
        y_h = np.zeros(n, dtype=np.float64)
        pis: List[np.ndarray] = []
        grads: List[np.ndarray] = []
        for i in range(n):
            xi = X[i]
            yc = float(coarse_fn(xi))
            yh = float(hf_fn(xi))
            noise = float(np.exp(rng.normal(0.0, tol_s)))
            y_c[i] = max(yc, 1e-4)
            y_h[i] = max(yh * noise, 1e-4)
            pis.append(pi_fn(xi))
            grads.append(_coarse_log_grad(xi, coarse_fn, g_cols))
        out[f"X_{split}"] = X
        out[f"X_pi_{split}"] = np.vstack(pis)
        out[f"G_{split}"] = np.vstack(grads)
        out[f"yc_{split}"] = y_c
        out[f"y_{split}"] = y_h
    return out


def generate_all_datasets() -> Dict[str, Any]:
    t0 = time.time()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    discs = list(DISCIPLINE_META.keys())
    tasks = [(d, 20263000 + i * 107) for i, d in enumerate(discs)]

    results: Dict[str, Dict[str, Any]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_build_one_discipline, tasks):
            results[res["disc"]] = res

    npz_path = DATA_DIR / "emag_6disc_datasets.npz"
    arrays: Dict[str, np.ndarray] = {}
    stats: Dict[str, Dict[str, Any]] = {}
    for d in discs:
        r = results[d]
        for k in (
            "X_train", "X_pi_train", "G_train", "yc_train", "y_train",
            "X_cal", "X_pi_cal", "G_cal", "yc_cal", "y_cal",
            "X_test", "X_pi_test", "G_test", "yc_test", "y_test",
        ):
            arrays[f"{d}__{k}"] = r[k]
        coarse_rel = float(np.mean(np.abs(r["yc_test"] - r["y_test"]) / np.maximum(np.abs(r["y_test"]), 1e-6)) * 100.0)
        stats[d] = {
            "direction": DISCIPLINE_META[d]["direction"],
            "n_train": int(r["y_train"].size),
            "n_cal": int(r["y_cal"].size),
            "n_test": int(r["y_test"].size),
            "y_test_mean": float(np.mean(r["y_test"])),
            "y_test_std": float(np.std(r["y_test"])),
            "coarse_test_mape_pct": coarse_rel,
        }
    np.savez_compressed(npz_path, **arrays)

    laws_ver = ep.verify_all_maxwell_laws()
    manifest = {
        "benchmark": "BW-EMAG-PRISM-6Disc-Maxwell-v1",
        "elapsed_s": round(time.time() - t0, 2),
        "maxwell_law_verification": laws_ver,
        "dataset_npz": {
            "file": "data/emag_6disc_datasets.npz",
            "bytes": int(npz_path.stat().st_size),
            "sha256": sha256_file(npz_path),
        },
        "disciplines": stats,
    }
    man_path = DATA_DIR / "manifest_emag_sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_all_datasets()
    print(json.dumps({
        "elapsed_s": m["elapsed_s"],
        "npz_sha256": m["dataset_npz"]["sha256"][:16],
        "disciplines": {
            k: {"y_mean": round(v["y_test_mean"], 2), "y_std": round(v["y_test_std"], 2), "coarse_mape_pct": round(v["coarse_test_mape_pct"], 2)}
            for k, v in m["disciplines"].items()
        },
    }, indent=2))
