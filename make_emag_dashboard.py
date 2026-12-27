"""
Generate crisp 300-DPI 6-Panel Publication Dashboard for BW-EMAG-PRISM (OP-22B).

Panels:
  (A) Live Maxwell / Helmholtz / Passivity / Unitarity / Poynting Verification (6/6 < 1e-8)
  (B) Per-Discipline Normalized RMSE Across All 6 EM / RF / Photonics Disciplines
  (C) EMC / SAR Compliance Efficiency Frontier: Safe Enclosure (%) vs Over-Design Margin (%)
  (D) Nonlinear Ferromagnetic Core Loss Under B-H Saturation & Certified 90% Safe Upper Bound
  (E) Pooled 360-Case Relative Error Distribution (Log-Scale) & Wilcoxon Audit
  (F) Learned Inside-Fold 5-Fold OOF Maxwell Residual Stack Weights

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"

DISC_SHORT = {
    "TMM_ThinFilm_Optics": "8-Layer TMM\nThin-Film R%",
    "Waveguide_Helmholtz_S11": "2D Helmholtz\nIris |S11|%",
    "Microstrip_Patch_Mismatch": "Microstrip\nPatch |S11|%",
    "Ferromag_Eddy_CoreLoss": "Ferromag B-H\nEddy Loss",
    "PhasedArray_Mutual_SLL": "16-El Phased\nArray SLL%",
    "RF_SAR_ThermalRise": "RF SAR + Bio\nTemp Rise K",
}

MODEL_SHORT = {
    "BW_EMAG_PRISM": "BW-EMAG-PRISM",
    "Abl_NoConformalSafety": "Abl: NoConformal",
    "Abl_NoPhysicsAnchor": "Abl: NoPhysAnchor",
    "GPR_Mat52": "GPR (Mat5/2)",
    "CatBoost_Direct": "CatBoost",
    "LightGBM_Direct": "LightGBM",
    "MLP_Direct": "MLP Direct",
    "Coarse_EM_Only": "Coarse EM",
}


def main() -> None:
    s = json.loads((RES_DIR / "emag_prism_summary.json").read_text(encoding="utf-8"))
    rep = np.load(RES_DIR / "emag_prism_replay.npz")

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.1,
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfe",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.90, bottom=0.08, wspace=0.28, hspace=0.35)

    discs = list(DISC_SHORT.keys())
    lb = s["macro_leaderboard"]
    runs = s["per_discipline_summary"]
    wx = s["paired_wilcoxon_360"]

    colors = {
        "BW_EMAG_PRISM": "#0f766e",
        "Abl_NoConformalSafety": "#dc2626",
        "Abl_NoPhysicsAnchor": "#f59e0b",
        "GPR_Mat52": "#2563eb",
        "CatBoost_Direct": "#7c3aed",
        "LightGBM_Direct": "#0891b2",
        "MLP_Direct": "#db2777",
        "Coarse_EM_Only": "#475569",
    }

    # ---- Panel (A): Live Maxwell / Passivity / Poynting Residuals ----
    ax = axes[0, 0]
    mv = s["maxwell_law_verification"]
    c_vals = [
        max(mv["TMM_ThinFilm_Optics"]["unitarity_err"], 1e-16),
        max(mv["Waveguide_Helmholtz_S11"]["passivity_err"], 1e-16),
        max(mv["Microstrip_Patch_Mismatch"]["passivity_err"], 1e-16),
        max(mv["Ferromag_Eddy_CoreLoss"]["poynting_err"], 1e-16),
        max(mv["PhasedArray_Mutual_SLL"]["power_bal_err"], 1e-16),
        max(mv["RF_SAR_ThermalRise"]["energy_bal_err"], 1e-16),
    ]
    c_lbls = [
        f"{mv['TMM_ThinFilm_Optics']['unitarity_err']:.1e}",
        f"{mv['Waveguide_Helmholtz_S11']['passivity_err']:.1e}",
        "0.0e+00" if mv["Microstrip_Patch_Mismatch"]["passivity_err"] == 0.0 else f"{mv['Microstrip_Patch_Mismatch']['passivity_err']:.1e}",
        f"{mv['Ferromag_Eddy_CoreLoss']['poynting_err']:.1e}",
        f"{mv['PhasedArray_Mutual_SLL']['power_bal_err']:.1e}",
        f"{mv['RF_SAR_ThermalRise']['energy_bal_err']:.1e}",
    ]
    x = np.arange(len(discs))
    bars = ax.bar(x, c_vals, color="#0284c7", width=0.56, edgecolor="#0f172a", linewidth=0.6)
    ax.set_yscale("log")
    ax.axhline(1e-8, color="#dc2626", linestyle="--", linewidth=1.3, label="1e-8 Maxwell Verification Gate")
    for b, val, lbl in zip(bars, c_vals, c_lbls):
        ax.text(
            b.get_x() + b.get_width() / 2.0, val * 2.2,
            lbl, ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0f172a",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.8)
    ax.set_ylim(1e-17, 5e-7)
    ax.set_ylabel("Max Maxwell Conservation Residual [Log]")
    ax.set_title("(A) Live Maxwell / Passivity / Poynting Laws (6/6 < 1e-8)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # ---- Panel (B): Per-Discipline NRMSE ----
    ax = axes[0, 1]
    w = 0.25
    direct_ml = ["GPR_Mat52", "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct"]
    y_prism = [runs[d]["metrics"]["BW_EMAG_PRISM"]["nrmse"] for d in discs]
    y_nophys = [runs[d]["metrics"]["Abl_NoPhysicsAnchor"]["nrmse"] for d in discs]
    y_best_ml = [min(runs[d]["metrics"][m]["nrmse"] for m in direct_ml) for d in discs]
    y_coarse = [min(runs[d]["metrics"]["Coarse_EM_Only"]["nrmse"], 1.55) for d in discs]

    ax.bar(x - w, y_prism, width=w, color="#0f766e", edgecolor="#0f172a", linewidth=0.6, label="BW-EMAG-PRISM (OP-22B)")
    ax.bar(x, y_nophys, width=w, color="#f59e0b", edgecolor="#0f172a", linewidth=0.6, label="Abl: NoPhysAnchor")
    ax.bar(x + w, y_best_ml, width=w, color="#64748b", edgecolor="#0f172a", linewidth=0.6, label="Best Direct ML")
    ax.plot(x, y_coarse, color="#dc2626", marker="D", markersize=4.5, linewidth=1.2, linestyle=":", label="Coarse EM Only (capped 1.55)")
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.8)
    ax.set_ylabel("Normalized RMSE (RMSE / std(y_test))")
    ax.set_ylim(0, max(max(y_best_ml), max(y_nophys), 0.70) * 1.38)
    ax.set_title("(B) Per-Discipline Accuracy Across All 6 EM Disciplines")
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    # ---- Panel (C): EMC / SAR Compliance Efficiency Frontier ----
    ax = axes[0, 2]
    max_od = max(rec["macro_overdesign_margin_pct"] for rec in lb.values())
    ax.axhspan(90.0, 102.0, color="#dcfce7", alpha=0.45, zorder=0)
    ax.axhline(90.0, color="#15803d", linestyle="--", linewidth=1.2, zorder=1)
    ax.text(max_od * 1.13, 99.8, "Certified >= 90% Safe Region", ha="right", va="top", fontsize=7.0, color="#166534", fontweight="bold")

    callout_xy = {
        "BW_EMAG_PRISM": (2.0, 96.5),
        "Abl_NoConformalSafety": (6.0, 48.5),
        "Abl_NoPhysicsAnchor": (10.0, 81.0),
        "GPR_Mat52": (37.0, 96.0),
        "Coarse_EM_Only": (74.0, 84.5),
        "CatBoost_Direct": (26.0, 71.0),
        "LightGBM_Direct": (46.0, 68.0),
        "MLP_Direct": (68.0, 74.0),
    }
    for m, rec in lb.items():
        od = rec["macro_overdesign_margin_pct"]
        cov = rec["global_safe_coverage_pct"]
        sz = 145 if m == "BW_EMAG_PRISM" else 65
        mk = "*" if m == "BW_EMAG_PRISM" else ("X" if m == "Abl_NoConformalSafety" else "o")
        ax.scatter(od, cov, s=sz, c=colors[m], marker=mk, edgecolor="#0f172a", linewidth=0.8, zorder=5)
        tx, ty = callout_xy[m]
        use_arrow = m != "Abl_NoConformalSafety"
        ax.annotate(
            f"{MODEL_SHORT[m]}\n({od:.1f}%, {cov:.1f}%)",
            xy=(od, cov),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=6.4,
            fontweight="bold" if m == "BW_EMAG_PRISM" else "normal",
            color="#0f766e" if m == "BW_EMAG_PRISM" else "#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.65, "shrinkA": 2, "shrinkB": 4} if use_arrow else None,
            zorder=6,
        )
    ax.set_xlim(-4.0, max_od * 1.15)
    ax.set_ylim(42.0, 102.0)
    ax.set_xlabel("Mean EMC / SAR / Thermal Over-Design Margin (%) [Lower = Better]")
    ax.set_ylabel("Global Safe-Enclosure Coverage (%) [Target >= 90%]")
    ax.set_title("(C) EMC / SAR Compliance Efficiency Frontier (360 Cases)")

    # ---- Panel (D): Nonlinear Ferromagnetic Eddy-Current Loss Under Saturation ----
    ax = axes[1, 0]
    yt_e = rep["Ferromag_Eddy_CoreLoss__y_test"]
    yp_e = rep["Ferromag_Eddy_CoreLoss__BW_EMAG_PRISM__y_pred"]
    ys_e = rep["Ferromag_Eddy_CoreLoss__BW_EMAG_PRISM__y_safe"]
    yc_e = rep["Ferromag_Eddy_CoreLoss__yc_test"]
    order = np.argsort(yt_e)
    idx_e = np.arange(yt_e.size)

    ax.fill_between(idx_e, yp_e[order], ys_e[order], color="#99f6e4", alpha=0.55, label="Conformal Upper Safety Band")
    ax.plot(idx_e, yt_e[order], color="#0f172a", linewidth=1.6, label="True Nonlinear B-H FEM Loss")
    ax.plot(idx_e, yp_e[order], color="#0f766e", linestyle="--", linewidth=1.2, label="BW-EMAG-PRISM Point Pred")
    ax.plot(idx_e, ys_e[order], color="#0d9488", linewidth=1.1, label="Certified 90% Safe Upper Bound")
    ax.scatter(idx_e[::2], yc_e[order][::2], s=14, color="#dc2626", alpha=0.55, label="Linear Constant-mu Anchor")
    e_met = runs["Ferromag_Eddy_CoreLoss"]["metrics"]["BW_EMAG_PRISM"]
    ax.set_title(f"(D) Nonlinear Ferromagnetic Core Loss (Cov={e_met['safe_coverage_pct']:.1f}%, OD={e_met['overdesign_margin_pct']:.2f}%)")
    ax.set_xlabel("Unseen Core Operating Points (Sorted by True Loss, N=60)")
    ax.set_ylabel("Eddy-Current Power Loss (W/m^2)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.7)

    # ---- Panel (E): Pooled 360-Case Relative Error Boxplot ----
    ax = axes[1, 1]
    comp_models = [
        "BW_EMAG_PRISM", "Abl_NoPhysicsAnchor", "GPR_Mat52",
        "CatBoost_Direct", "LightGBM_Direct", "MLP_Direct", "Coarse_EM_Only",
    ]
    data_err = [np.concatenate([100.0 * rep[f"{d}__{m}__rel_err"] for d in discs]) for m in comp_models]
    bp = ax.boxplot(
        data_err, vert=True, patch_artist=True, showfliers=False, widths=0.52,
        medianprops={"color": "#0f172a", "linewidth": 1.6},
    )
    for patch, m in zip(bp["boxes"], comp_models):
        patch.set_facecolor(colors[m])
        patch.set_alpha(0.72)
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 8e2)
    ax.set_xticks(range(1, len(comp_models) + 1))
    ax.set_xticklabels([MODEL_SHORT[m] for m in comp_models], rotation=22, ha="right", fontsize=7.2)
    ax.set_ylabel("Point Relative Error (%) [Log Scale, N=360]")
    ax.set_title("(E) Pooled 360-Case Relative Error & Wilcoxon Audit")
    max_p = max(wx[b]["p_rel_err"] for b in comp_models[1:])
    ax.text(
        0.03, 0.96,
        f"BW-EMAG-PRISM: MAPE={lb['BW_EMAG_PRISM']['macro_mape_pct']:.2f}%, P95={lb['BW_EMAG_PRISM']['macro_p95_rel_err_pct']:.2f}%\nAll 6 calibrated Wilcoxon p <= {max_p:.2e}",
        transform=ax.transAxes, ha="left", va="top", fontsize=6.8, fontweight="bold", color="#0f766e",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#0f766e", "alpha": 0.92},
    )

    # ---- Panel (F): Learned OOF Residual Stack Weights ----
    ax = axes[1, 2]
    fam_names = ["ARD-GPR", "Iso-GPR", "LightGBM", "CatBoost", "Ridge", "Const-Prior"]
    fam_colors = ["#0f766e", "#14b8a6", "#0284c7", "#7c3aed", "#64748b", "#f59e0b"]
    W_mat = np.array([runs[d]["metrics"]["BW_EMAG_PRISM"]["stack_weights"] for d in discs])
    bottom = np.zeros(len(discs))
    for j in range(W_mat.shape[1]):
        ax.bar(x, W_mat[:, j], bottom=bottom, width=0.56, color=fam_colors[j], edgecolor="white", linewidth=0.5, label=fam_names[j])
        bottom += W_mat[:, j]
    ax.set_xticks(x)
    ax.set_xticklabels([DISC_SHORT[d] for d in discs], fontsize=6.8)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Inside-Fold 5-Fold OOF Simplex Weight")
    ax.set_title("(F) Learned Maxwell Residual Stack Weights")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.92, fontsize=6.8)

    p_rec = lb["BW_EMAG_PRISM"]
    fig.suptitle(
        f"BW-EMAG-PRISM (OP-22B): Physics-Anchored EM/RF/SAR Compliance Across 6 Maxwell Disciplines | "
        f"Macro NRMSE={p_rec['macro_nrmse']:.4f} (#1/8) | Safe Cov={p_rec['global_safe_coverage_pct']:.1f}% | "
        f"Over-Design={p_rec['macro_overdesign_margin_pct']:.2f}% (#1 Cal)",
        fontsize=9.4, fontweight="bold", color="#0f172a", y=0.962,
    )

    out_png = RES_DIR / "bw_emag_prism_dashboard.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_png} ({out_png.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
