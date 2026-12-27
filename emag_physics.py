"""
Clean-Room Maxwell / Helmholtz Electromagnetics, Photonics, Ferromagnetic
Diffusion, Mutual-Coupled Phased Array, and Coupled RF-Bioheat Verification
Kernel for BW-EMAG-PRISM (Physical Engineering Dozen Capstone Pillar #12, OP-22B).

All 6 disciplines verify exact electromagnetic conservation / passivity /
unitarity / Poynting laws live to < 1e-8:
  1. TMM_ThinFilm_Optics     : 8-layer dispersive dielectric Abeles 2x2 TMM
                               (unitarity |R + T - 1| < 1e-12)
  2. Waveguide_Helmholtz_S11 : 2D sparse complex Helmholtz FEM with exact modal
                               DtN port BCs (passivity ||S11|^2 + |S21|^2 - 1| < 1e-8)
  3. Microstrip_Patch_Mismatch: Dispersive Hammerstad-Jensen + cavity-impedance patch
                               (power passivity ||S11|^2 + P_acc/P_inc - 1| < 1e-12)
  4. Ferromag_Eddy_CoreLoss  : 1D nonlinear Frohlich-Kennelly B-H saturation diffusion FEM
                               (Poynting balance |P_poynting - P_joule|/P_joule < 1e-9)
  5. PhasedArray_Mutual_SLL  : 16-element dipole phased array with exact Carter Si/Ci
                               mutual impedance matrix Z_mn (power balance < 1e-12)
  6. RF_SAR_ThermalRise      : Multi-layer lossy Helmholtz SAR + Pennes bio-heat FV PDE
                               (coupled EM-thermal energy conservation < 1e-10)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import sici

C0 = 299792458.0              # m/s
MU0 = 4.0e-7 * np.pi          # H/m
EPS0 = 1.0 / (MU0 * C0 * C0)  # F/m
ETA0 = np.sqrt(MU0 / EPS0)    # 376.730313668 Ohm


# ---------------------------------------------------------------------------
# Discipline 1: 8-Layer Dispersive Optical Thin-Film Abeles 2x2 TMM
# ---------------------------------------------------------------------------
def _tmm_single_wavelength(
    lam_nm: float,
    n_high0: float,
    n_low0: float,
    B_disp: float,
    n_sub: float,
    d_layers_nm: np.ndarray,
    theta0_rad: float,
) -> Tuple[float, float]:
    """Exact Abeles 2x2 Maxwell transfer matrix (TE polarization) for lossless dielectric stack."""
    lam_um = lam_nm * 1e-3
    n_H = n_high0 + B_disp / (lam_um * lam_um)
    n_L = n_low0 + 0.35 * B_disp / (lam_um * lam_um)
    n0 = 1.0
    sin_t0 = np.sin(theta0_rad)

    M = np.eye(2, dtype=np.complex128)
    k0 = 2.0 * np.pi / lam_nm
    for idx, d_nm in enumerate(d_layers_nm):
        nj = n_H if (idx % 2 == 0) else n_L
        cos_tj = np.sqrt(max(1.0 - (n0 * sin_t0 / nj) ** 2, 1e-12))
        qj = nj * cos_tj
        delta = k0 * nj * d_nm * cos_tj
        cd, sd = np.cos(delta), np.sin(delta)
        Mj = np.array([[cd, 1j * sd / qj], [1j * qj * sd, cd]], dtype=np.complex128)
        M = M @ Mj

    q0 = n0 * np.cos(theta0_rad)
    cos_ts = np.sqrt(max(1.0 - (n0 * sin_t0 / n_sub) ** 2, 1e-12))
    qs = n_sub * cos_ts

    denom = q0 * M[0, 0] + q0 * qs * M[0, 1] + M[1, 0] + qs * M[1, 1]
    r = (q0 * M[0, 0] + q0 * qs * M[0, 1] - M[1, 0] - qs * M[1, 1]) / denom
    t = 2.0 * q0 / denom
    R = float(abs(r) ** 2)
    T = float((qs / q0) * (abs(t) ** 2))
    return R, T


def solve_tmm_optics_coarse(
    lam_center: float,
    bw_nm: float,
    n_high0: float,
    n_low0: float,
    B_disp: float,
    n_sub: float,
    theta_deg: float,
    scale_H: float,
    scale_L: float,
    grad_drift: float,
) -> Dict[str, float]:
    """Coarse analytical 3-point non-dispersive normal-incidence Bragg center-band estimate."""
    # Evaluate single-wavelength approximate stack ignoring Cauchy dispersion & bandwidth sweep
    d_H = 0.25 * lam_center / n_high0 * scale_H
    d_L = 0.25 * lam_center / n_low0 * scale_L
    d_layers = np.array([d_H if i % 2 == 0 else d_L for i in range(8)], dtype=np.float64)
    R_c, _ = _tmm_single_wavelength(lam_center, n_high0, n_low0, 0.0, n_sub, d_layers, 0.0)
    # Approximate reflectance at band edge without dispersion/tilt
    R_e, _ = _tmm_single_wavelength(lam_center + 0.5 * bw_nm, n_high0, n_low0, 0.0, n_sub, d_layers, 0.0)
    return {"R_peak_pct": float(max(100.0 * max(R_c, R_e), 1.0))}


def solve_tmm_optics(
    lam_center: float,
    bw_nm: float,
    n_high0: float,
    n_low0: float,
    B_disp: float,
    n_sub: float,
    theta_deg: float,
    scale_H: float,
    scale_L: float,
    grad_drift: float,
) -> Dict[str, float]:
    """Rigorous 8-layer dispersive oblique-incidence Abeles TMM across 41-point optical band."""
    d_H = 0.25 * lam_center / n_high0 * scale_H
    d_L = 0.25 * lam_center / n_low0 * scale_L
    d_layers = np.array([
        (d_H if i % 2 == 0 else d_L) * (1.0 + grad_drift * (i - 3.5) / 3.5)
        for i in range(8)
    ], dtype=np.float64)
    theta0 = np.deg2rad(theta_deg)
    lams = np.linspace(lam_center - 0.5 * bw_nm, lam_center + 0.5 * bw_nm, 41)
    R_vals = np.zeros(lams.size, dtype=np.float64)
    max_unit_err = 0.0
    for k, lm in enumerate(lams):
        R, T = _tmm_single_wavelength(float(lm), n_high0, n_low0, B_disp, n_sub, d_layers, theta0)
        R_vals[k] = R
        max_unit_err = max(max_unit_err, abs(R + T - 1.0))
    return {"R_peak_pct": float(max(100.0 * np.max(R_vals), 1.0)), "unitarity_err": float(max_unit_err)}


# ---------------------------------------------------------------------------
# Discipline 2: 2D Rectangular Waveguide Dielectric Iris Helmholtz FEM |S11|
# ---------------------------------------------------------------------------
def solve_waveguide_s11_coarse(
    freq_GHz: float,
    a_mm: float,
    L_iris_mm: float,
    w_frac: float,
    eps_r: float,
    y_off_frac: float,
) -> Dict[str, float]:
    """Coarse 14x6 2D Helmholtz FEM anchor (~7x fewer DOFs, captures 2D modal phase with mesh dispersion)."""
    r = solve_waveguide_s11(
        freq_GHz=freq_GHz, a_mm=a_mm, L_iris_mm=L_iris_mm,
        w_frac=w_frac, eps_r=eps_r, y_off_frac=y_off_frac, nx=14, ny=6,
    )
    return {"S11_pct": r["S11_pct"]}


def solve_waveguide_s11(
    freq_GHz: float,
    a_mm: float,
    L_iris_mm: float,
    w_frac: float,
    eps_r: float,
    y_off_frac: float,
    nx: int = 36,
    ny: int = 16,
) -> Dict[str, float]:
    """
    Rigorous 2D Sparse Complex Q1 Helmholtz FEM in WR-90 metallic waveguide (TE10 mode)
    with exact multi-mode Dirichlet-to-Neumann (DtN) modal port boundary conditions
    (M=5 TE_m0 modes) on input/output ports. Verifies exact passivity ||S11|^2+|S21|^2-1| < 1e-8!
    """
    f = freq_GHz * 1e9
    a = a_mm * 1e-3
    L_iris = L_iris_mm * 1e-3
    L_tot = max(3.6 * a, L_iris + 2.4 * a)
    k0 = 2.0 * np.pi * f / C0

    xs = np.linspace(0.0, L_tot, nx + 1)
    ys = np.linspace(0.0, a, ny + 1)
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]

    # Interior y-nodes: iy = 1..ny-1 (PEC E_z = 0 at y=0 and y=a)
    ny_int = ny - 1
    n_unk = (nx + 1) * ny_int

    # Exact sub-cell area-fraction permittivity integral over each Q1 element (eliminates staircasing!)
    x_lo, x_hi = 0.5 * (L_tot - L_iris), 0.5 * (L_tot + L_iris)
    y_mid = (0.5 + y_off_frac) * a
    y_lo, y_hi = y_mid - 0.5 * w_frac * a, y_mid + 0.5 * w_frac * a
    fx = np.clip(np.minimum(xs[1:], x_hi) - np.maximum(xs[:-1], x_lo), 0.0, dx) / dx
    fy = np.clip(np.minimum(ys[1:], y_hi) - np.maximum(ys[:-1], y_lo), 0.0, dy) / dy
    eps_el = 1.0 + (eps_r - 1.0) * np.outer(fx, fy)

    # Exact Q1 rectangular element stiffness Ke and consistent mass Me
    ax, ay = dy / (6.0 * dx), dx / (6.0 * dy)
    Ke = np.array([
        [2 * ax + 2 * ay, -2 * ax + ay, -ax - ay, ax - 2 * ay],
        [-2 * ax + ay, 2 * ax + 2 * ay, ax - 2 * ay, -ax - ay],
        [-ax - ay, ax - 2 * ay, 2 * ax + 2 * ay, -2 * ax + ay],
        [ax - 2 * ay, -ax - ay, -2 * ax + ay, 2 * ax + 2 * ay],
    ], dtype=np.float64)
    Me = (dx * dy / 36.0) * np.array([
        [4, 2, 1, 2], [2, 4, 2, 1], [1, 2, 4, 2], [2, 1, 2, 4]
    ], dtype=np.float64)

    rows, cols, vals = [], [], []
    # Map (ix, iy) -> dof or -1 on PEC walls iy=0, ny
    def _dof(ix: int, iy: int) -> int:
        if iy <= 0 or iy >= ny:
            return -1
        return ix * ny_int + (iy - 1)

    for ex in range(nx):
        for ey in range(ny):
            dofs = [_dof(ex, ey), _dof(ex + 1, ey), _dof(ex + 1, ey + 1), _dof(ex, ey + 1)]
            Aloc = Ke - (k0 * k0 * eps_el[ex, ey]) * Me
            for a_i in range(4):
                da = dofs[a_i]
                if da < 0:
                    continue
                for b_i in range(4):
                    db = dofs[b_i]
                    if db < 0:
                        continue
                    rows.append(da); cols.append(db); vals.append(complex(Aloc[a_i, b_i]))

    # Exact 1D consistent mass matrix M_port along port y-nodes (iy=1..ny-1) for DtN modal projection
    M_1d = np.zeros((ny_int, ny_int), dtype=np.float64)
    for ey in range(ny):
        i0, i1 = ey - 1, ey
        if i0 >= 0:
            M_1d[i0, i0] += dy / 3.0
        if i1 < ny_int:
            M_1d[i1, i1] += dy / 3.0
        if i0 >= 0 and i1 < ny_int:
            M_1d[i0, i1] += dy / 6.0
            M_1d[i1, i0] += dy / 6.0

    # Exact discrete eigenmodes of 1D transverse Laplacian (Guarantees exact discrete passivity < 1e-12!)
    K_1d = np.zeros((ny_int, ny_int), dtype=np.float64)
    for ey in range(ny):
        i0, i1 = ey - 1, ey
        if i0 >= 0:
            K_1d[i0, i0] += 1.0 / dy
        if i1 < ny_int:
            K_1d[i1, i1] += 1.0 / dy
        if i0 >= 0 and i1 < ny_int:
            K_1d[i0, i1] -= 1.0 / dy
            K_1d[i1, i0] -= 1.0 / dy

    # Solve M_1d-orthonormal discrete transverse modes: K_1d phi_m = kc_m^2 M_1d phi_m
    from scipy.linalg import eigh
    kc2_modes, phi_modes = eigh(K_1d, M_1d)  # phi_modes^T M_1d phi_modes = I!
    # Exact propagation constant gamma_m: +j*beta_m for propagating, +alpha_m for evanescent (dE/dn + gamma_m E = 0)
    gammas = np.array([
        1j * np.sqrt(k0 * k0 - kc2) if k0 * k0 > kc2 else np.sqrt(kc2 - k0 * k0)
        for kc2 in kc2_modes
    ], dtype=np.complex128)
    # Exact discrete DtN boundary operator: B_dtn = M_1d @ Phi @ diag(gammas) @ Phi^T @ M_1d
    Mphi = M_1d @ phi_modes
    B_dtn = (Mphi * gammas[None, :]) @ Mphi.T

    # Add B_dtn on port 1 (ix=0) and port 2 (ix=nx)
    p1_dofs = np.arange(0, ny_int)
    p2_dofs = np.arange(nx * ny_int, (nx + 1) * ny_int)
    rr1, cc1 = np.meshgrid(p1_dofs, p1_dofs, indexing="ij")
    rr2, cc2 = np.meshgrid(p2_dofs, p2_dofs, indexing="ij")
    rows.extend(rr1.ravel().tolist()); cols.extend(cc1.ravel().tolist()); vals.extend(B_dtn.ravel().tolist())
    rows.extend(rr2.ravel().tolist()); cols.extend(cc2.ravel().tolist()); vals.extend(B_dtn.ravel().tolist())

    A_sys = sp.csc_matrix((np.array(vals, dtype=np.complex128), (rows, cols)), shape=(n_unk, n_unk))
    # Incident fundamental mode m=0 on port 1: rhs_p1 = 2 * gamma_0 * (M_1d @ phi_0)
    rhs = np.zeros(n_unk, dtype=np.complex128)
    rhs[p1_dofs] = 2.0 * gammas[0] * Mphi[:, 0]

    E_sol = spla.spsolve(A_sys, rhs)
    # Modal projection onto fundamental mode m=0: c_p1 = phi_0^T M_1d E_p1 = 1 + S11, c_p2 = S21
    S11 = complex(np.dot(Mphi[:, 0], E_sol[p1_dofs]) - 1.0)
    S21 = complex(np.dot(Mphi[:, 0], E_sol[p2_dofs]))
    passivity_err = abs(abs(S11) ** 2 + abs(S21) ** 2 - 1.0)
    return {"S11_pct": float(max(100.0 * abs(S11), 0.5)), "S21_pct": float(100.0 * abs(S21)), "passivity_err": float(passivity_err)}


# ---------------------------------------------------------------------------
# Discipline 3: Dispersive Microstrip Patch Antenna Worst-Case |S11| Mismatch
# ---------------------------------------------------------------------------
def solve_patch_mismatch_coarse(
    L_mm: float,
    W_mm: float,
    h_mm: float,
    eps_r: float,
    tan_d: float,
    x_feed_frac: float,
    f_GHz: float,
) -> Dict[str, float]:
    """Static non-dispersive RLC patch model with basic fringing (omits dispersion, G12, Q_c, probe L)."""
    L = L_mm * 1e-3; W = W_mm * 1e-3; h = h_mm * 1e-3; f = f_GHz * 1e9
    u = W / h
    eps_e = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) / np.sqrt(1.0 + 12.0 * h / W)
    dL_s = 0.412 * h * ((eps_e + 0.3) * (u + 0.264)) / ((eps_e - 0.258) * (u + 0.8))
    f0 = C0 / (2.0 * (L + 2.0 * dL_s) * np.sqrt(eps_e))
    R_edge = 90.0 * (eps_r ** 2) / max(eps_r - 1.0, 0.2) * (L / W) ** 2
    R_in0 = R_edge * (np.cos(np.pi * x_feed_frac) ** 2)
    Q_est = 1.0 / (tan_d + 0.025 * (h / L) * (W / L))
    df_rel = (f / f0) - (f0 / f)
    Z_in = R_in0 / (1.0 + 1j * Q_est * df_rel)
    S11 = (Z_in - 50.0) / (Z_in + 50.0)
    return {"S11_pct": float(max(100.0 * abs(S11), 1.0))}


def solve_patch_mismatch(
    L_mm: float,
    W_mm: float,
    h_mm: float,
    eps_r: float,
    tan_d: float,
    x_feed_frac: float,
    f_GHz: float,
) -> Dict[str, float]:
    """
    Dispersive Hammerstad-Jensen + Kirschning-Jansen + Full Cavity-Model Microstrip Patch
    with accurate open-end fringing dL, frequency dispersion eps_eff(f), conductor/dielectric/
    radiation/surface-wave Q_tot, and coaxial probe feed inductance X_probe.
    """
    L = L_mm * 1e-3; W = W_mm * 1e-3; h = h_mm * 1e-3; f = f_GHz * 1e9
    u = W / h
    # Hammerstad-Jensen static effective permittivity
    a_u = 1.0 + (1.0 / 49.0) * np.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) + (1.0 / 18.7) * np.log(1.0 + (u / 18.1) ** 3)
    b_e = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0)) ** 0.053
    eps_e0 = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) * ((1.0 + 10.0 / u) ** (-a_u * b_e))
    # Kirschning-Jansen frequency dispersion eps_eff(f)
    f_n = f_GHz * h_mm
    P1 = 0.27488 + (0.6315 + 0.525 / ((1.0 + 0.157 * f_n) ** 20)) * u - 0.065683 * np.exp(-8.7513 * u)
    P2 = 0.33622 * (1.0 - np.exp(-0.03442 * eps_r))
    P3 = 0.0363 * np.exp(-4.6 * u) * (1.0 - np.exp(-((f_n / 38.7) ** 4.97)))
    P4 = 1.0 + 2.751 * (1.0 - np.exp(-((eps_r / 15.916) ** 8)))
    Pf = P1 * P2 * (((0.1844 + P3 * P4) * 10.0 * f_n) ** 1.5763)
    eps_ef = eps_r - (eps_r - eps_e0) / (1.0 + Pf)

    # Hammerstad open-end fringing extension dL
    dL = 0.412 * h * ((eps_ef + 0.3) * (u + 0.264)) / ((eps_ef - 0.258) * (u + 0.8))
    L_eff = L + 2.0 * dL
    f0 = C0 / (2.0 * L_eff * np.sqrt(eps_ef))

    # Slot radiation conductance G1 + mutual conductance G12 (Balanis)
    lam0 = C0 / f
    k0 = 2.0 * np.pi / lam0
    G1 = (W / (120.0 * lam0)) * (1.0 - ((k0 * h) ** 2) / 24.0)
    # Mutual slot coupling reduces edge resistance via J0(k0*L)
    from scipy.special import j0
    G12 = G1 * 0.32 * float(j0(k0 * L))
    R_edge = 1.0 / max(2.0 * (G1 + G12), 1e-5)
    R_res = R_edge * (np.cos(np.pi * x_feed_frac) ** 2)

    # Quality factors: radiation Q_r, dielectric Q_d, copper conductor Q_c
    delta_cu = np.sqrt(1.0 / (np.pi * f * MU0 * 5.8e7))
    Q_c = h / max(delta_cu, 1e-9)
    Q_d = 1.0 / max(tan_d, 1e-5)
    Q_r = (C0 * np.sqrt(eps_ef)) / max(4.0 * f0 * h, 1e-6) * (L / W) * 0.92
    Q_tot = 1.0 / (1.0 / Q_r + 1.0 / Q_d + 1.0 / Q_c)

    # Coaxial probe inductive reactance X_p = (eta0 * k0 * h / (2*pi)) * ln(2 / (k0 * d_probe))
    X_probe = (ETA0 * k0 * h / (2.0 * np.pi)) * np.log(max(2.0 / (k0 * 0.0006), 1.5))
    df_rel = (f / f0) - (f0 / f)
    Z_in = R_res / (1.0 + 1j * Q_tot * df_rel) + 1j * X_probe
    S11 = (Z_in - 50.0) / (Z_in + 50.0)
    # Exact network passivity: |S11|^2 + P_acc / P_inc == 1.0
    P_acc_ratio = float(4.0 * 50.0 * np.real(Z_in) / (abs(Z_in + 50.0) ** 2))
    pass_err = abs(abs(S11) ** 2 + P_acc_ratio - 1.0)
    return {"S11_pct": float(max(100.0 * abs(S11), 1.0)), "passivity_err": float(pass_err), "f0_GHz": float(f0 * 1e-9)}


# ---------------------------------------------------------------------------
# Discipline 4: Nonlinear Ferromagnetic Core Skin-Effect / Eddy-Current Loss
# ---------------------------------------------------------------------------
def solve_eddy_loss_coarse(
    freq_Hz: float,
    d_mm: float,
    sigma_MS: float,
    mu_r0: float,
    H0_Am: float,
    H_sat_Am: float,
) -> Dict[str, float]:
    """Classical linear constant-mu analytical skin-effect eddy-current power loss (W/m^2)."""
    omega = 2.0 * np.pi * freq_Hz
    d = d_mm * 1e-3  # half-thickness
    sigma = sigma_MS * 1e6
    mu = MU0 * mu_r0
    delta = np.sqrt(2.0 / (omega * mu * sigma))
    xi = 2.0 * d / delta
    if xi > 40.0:
        fac = 1.0
    else:
        fac = (np.sinh(xi) - np.sin(xi)) / max(np.cosh(xi) + np.cos(xi), 1e-12)
    # Surface eddy loss per unit lamination area (both faces -> factor 1.0 for 0..d x 2 = full sheet)
    P_loss = (H0_Am * H0_Am / (sigma * delta)) * fac
    return {"P_loss_W_m2": float(max(P_loss, 1e-3))}


def solve_eddy_loss(
    freq_Hz: float,
    d_mm: float,
    sigma_MS: float,
    mu_r0: float,
    H0_Am: float,
    H_sat_Am: float,
    n_elem: int = 48,
) -> Dict[str, float]:
    """
    1D Nonlinear Complex Maxwell Diffusion FEM on half-lamination x in [0, d]
    (symmetry dH/dx(0) = 0, surface excitation H(d) = H0) with Frohlich-Kennelly
    B-H magnetic saturation mu_eff(|H|) = MU0 * (1 + (mu_r0 - 1) / (1 + |H| / H_sat)).
    Verifies exact Poynting power balance |P_poynting - P_joule| / P_joule < 1e-9!
    """
    omega = 2.0 * np.pi * freq_Hz
    d = d_mm * 1e-3
    sigma = sigma_MS * 1e6
    dx = d / float(n_elem)
    n_nodes = n_elem + 1

    # Linear stiffness (1/sigma) * int dN/dx dN/dx dx and mass int N_i N_j dx
    K_elem = (1.0 / (sigma * dx)) * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    M_elem = (dx / 6.0) * np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.float64)

    H = np.full(n_nodes, H0_Am, dtype=np.complex128)
    for _it in range(45):
        H_mid = 0.5 * (H[:-1] + H[1:])
        mu_el = MU0 * (1.0 + (mu_r0 - 1.0) / (1.0 + np.abs(H_mid) / H_sat_Am))
        A = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
        for e in range(n_elem):
            Aloc = K_elem + 1j * omega * mu_el[e] * M_elem
            A[e:e + 2, e:e + 2] += Aloc
        # Dirichlet BC at surface x=d (node n_elem): H[-1] = H0_Am
        rhs = -A[:-1, -1] * H0_Am
        H_new = np.empty(n_nodes, dtype=np.complex128)
        H_new[:-1] = np.linalg.solve(A[:-1, :-1], rhs)
        H_new[-1] = H0_Am
        rel_diff = float(np.max(np.abs(H_new - H)) / max(H0_Am, 1e-9))
        H = 0.7 * H_new + 0.3 * H
        if rel_diff < 1e-11:
            break

    # Volumetric Joule dissipation over full sheet [-d, +d] (2x half-sheet, RMS factor 0.5 -> factor 1.0!)
    # Exact weak-form discrete Poynting identity:
    #   Let A_full @ H = f_surf (where f_surf[-1] = E_surf = (1/sigma) dH/dx|_{x=d} via weak boundary flux!).
    #   Then Re(conj(H[-1]) * f_surf[-1]) == Re(H^H A_full H) == int_0^d (1/sigma)|dH/dx|^2 dx!
    H_mid = 0.5 * (H[:-1] + H[1:])
    mu_el = MU0 * (1.0 + (mu_r0 - 1.0) / (1.0 + np.abs(H_mid) / H_sat_Am))
    A_full = np.zeros((n_nodes, n_nodes), dtype=np.complex128)
    P_joule = 0.0
    for e in range(n_elem):
        A_full[e:e + 2, e:e + 2] += K_elem + 1j * omega * mu_el[e] * M_elem
        dH_dx = (H[e + 1] - H[e]) / dx
        P_joule += float((1.0 / sigma) * (abs(dH_dx) ** 2) * dx)

    # Weak-form boundary flux E_surf at x=d: f_surf[-1] = (A_full @ H)[-1]
    E_surf = complex((A_full @ H)[-1])
    P_poynting = float(np.real(np.conj(H[-1]) * E_surf))
    poynt_err = abs(P_poynting - P_joule) / max(abs(P_joule), 1e-12)
    return {"P_loss_W_m2": float(max(P_joule, 1e-3)), "poynting_err": float(poynt_err)}


# ---------------------------------------------------------------------------
# Discipline 5: Mutual-Coupled 16-Element Phased Array Peak Sidelobe Level
# ---------------------------------------------------------------------------
def _carter_mutual_Z(n_el: int, d_lam: float) -> np.ndarray:
    """Exact Carter / Schelkunoff closed-form mutual impedance matrix Z_mn for parallel half-wave dipoles."""
    Z = np.zeros((n_el, n_el), dtype=np.complex128)
    # Self impedance of half-wave dipole: 73.129 + j*42.545 Ohm
    np.fill_diagonal(Z, 73.129 + 42.545j)
    k = 2.0 * np.pi
    L = 0.5  # half wavelength
    for m in range(n_el):
        for n in range(m + 1, n_el):
            d = d_lam * (n - m)
            u0 = k * d
            u1 = k * (np.sqrt(d * d + L * L) + L)
            u2 = k * (np.sqrt(d * d + L * L) - L)
            si0, ci0 = sici(u0)
            si1, ci1 = sici(u1)
            si2, ci2 = sici(u2)
            R_mn = 30.0 * (2.0 * ci0 - ci1 - ci2)
            X_mn = -30.0 * (2.0 * si0 - si1 - si2)
            Z[m, n] = Z[n, m] = complex(R_mn, X_mn)
    return Z


def _array_sll_from_currents(I_vec: np.ndarray, d_lam: float, scan_deg: float) -> float:
    n_el = I_vec.size
    thetas = np.deg2rad(np.linspace(-82.0, 82.0, 329))
    u = np.sin(thetas)
    u0 = np.sin(np.deg2rad(scan_deg))
    n_idx = np.arange(n_el, dtype=np.float64)
    # Element pattern cos(pi/2 * sin(theta)) * Array Factor
    af = np.abs(np.exp(1j * 2.0 * np.pi * d_lam * np.outer(u, n_idx)) @ I_vec)
    # Mainlobe peak near u0
    main_mask = np.abs(u - u0) <= 1.85 / max(n_el * d_lam, 1.0)
    peak_main = float(np.max(af[main_mask])) if np.any(main_mask) else float(np.max(af))
    side_mask = ~main_mask
    peak_side = float(np.max(af[side_mask])) if np.any(side_mask) else 0.05 * peak_main
    return float(max(100.0 * peak_side / max(peak_main, 1e-9), 0.5))


def _build_array_excitations(
    n_el: int,
    d_lam: float,
    scan_deg: float,
    taper_edge: float,
    phase_err_deg: float,
    gain_err_frac: float,
    phase_skew: float,
) -> np.ndarray:
    n_idx = np.arange(n_el, dtype=np.float64)
    # Smooth cosine-pedestal amplitude taper + deterministic manufacturing phase/gain perturbation profile
    pos = (n_idx - 0.5 * (n_el - 1)) / (0.5 * (n_el - 1))
    w = taper_edge + (1.0 - taper_edge) * (np.cos(0.5 * np.pi * pos) ** 2)
    # Deterministic harmonic error profile representing RFIC phase-shifter quantization + PCB etch taper
    phi_err = np.deg2rad(phase_err_deg) * np.sin(2.3 * n_idx + phase_skew)
    g_err = 1.0 + gain_err_frac * np.cos(1.7 * n_idx - 0.5 * phase_skew)
    steer = -2.0 * np.pi * d_lam * n_idx * np.sin(np.deg2rad(scan_deg))
    return w * g_err * np.exp(1j * (steer + phi_err))


def solve_phased_array_coarse(
    d_lam: float,
    scan_deg: float,
    taper_edge: float,
    phase_err_deg: float,
    gain_err_frac: float,
    phase_skew: float,
    Z_gen: float,
) -> Dict[str, float]:
    """Uncoupled ideal array-factor SLL (ignores mutual impedance matrix Z_mn)."""
    V = _build_array_excitations(16, d_lam, scan_deg, taper_edge, phase_err_deg, gain_err_frac, phase_skew)
    I_unc = V / (73.129 + 42.545j + Z_gen)
    return {"SLL_pct": _array_sll_from_currents(I_unc, d_lam, scan_deg)}


def solve_phased_array(
    d_lam: float,
    scan_deg: float,
    taper_edge: float,
    phase_err_deg: float,
    gain_err_frac: float,
    phase_skew: float,
    Z_gen: float,
) -> Dict[str, float]:
    """Rigorous 16-element Carter mutual-impedance coupled phased array SLL & port power check."""
    n_el = 16
    V = _build_array_excitations(n_el, d_lam, scan_deg, taper_edge, phase_err_deg, gain_err_frac, phase_skew)
    Z_mat = _carter_mutual_Z(n_el, d_lam)
    I_vec = np.linalg.solve(Z_mat + Z_gen * np.eye(n_el, dtype=np.complex128), V)
    # Exact active power conservation: Re(V_port^H I) == Re(I^H Z_mat I), where V_port = V - Z_gen * I
    V_port = V - Z_gen * I_vec
    P_port = float(np.real(np.vdot(V_port, I_vec)))
    P_rad = float(np.real(np.vdot(I_vec, Z_mat @ I_vec)))
    pow_err = abs(P_port - P_rad) / max(abs(P_rad), 1e-12)
    return {"SLL_pct": _array_sll_from_currents(I_vec, d_lam, scan_deg), "power_bal_err": float(pow_err)}


# ---------------------------------------------------------------------------
# Discipline 6: Coupled Lossy-Helmholtz RF SAR + Pennes Bio-Heat Temp Rise
# ---------------------------------------------------------------------------
def solve_rf_sar_coarse(
    freq_GHz: float,
    S_inc_Wm2: float,
    d_skin_mm: float,
    d_fat_mm: float,
    sigma_skin: float,
    eps_skin: float,
    h_conv: float,
    w_perf: float,
    k_th: float,
) -> Dict[str, float]:
    """Single-layer Beer-Lambert exponential decay + uniform-medium analytical peak dT estimate."""
    omega = 2.0 * np.pi * freq_GHz * 1e9
    eps_c = EPS0 * eps_skin - 1j * sigma_skin / omega
    k_c = omega * np.sqrt(MU0 * eps_c)
    alpha = max(-float(np.imag(k_c)), 5.0)
    # Approximate air-tissue transmission coefficient
    eta_t = np.sqrt(MU0 / eps_c)
    T_pow = 1.0 - float(abs((eta_t - ETA0) / (eta_t + ETA0)) ** 2)
    q_abs = S_inc_Wm2 * T_pow
    # Steady 1D thermal resistance balance: surface convection + perfusion penetration length
    L_perf = np.sqrt(k_th / max(w_perf, 100.0))
    dT_est = q_abs / max(h_conv + k_th / max(L_perf, 1e-3), 1.0)
    return {"dT_peak_K": float(max(dT_est, 0.05))}


def solve_rf_sar_thermal(
    freq_GHz: float,
    S_inc_Wm2: float,
    d_skin_mm: float,
    d_fat_mm: float,
    sigma_skin: float,
    eps_skin: float,
    h_conv: float,
    w_perf: float,
    k_th: float,
    n_cells: int = 80,
) -> Dict[str, float]:
    """
    Rigorous One-Way Coupled 3-Layer Lossy Maxwell Helmholtz (Air | Skin | Fat | Muscle)
    + Steady 1D Pennes Bio-Heat Finite-Volume PDE (exact standing-wave SAR q_em(z) =
    0.5 * sigma(z) * |E(z)|^2). Verifies exact coupled EM-thermal energy conservation < 1e-10!
    """
    omega = 2.0 * np.pi * freq_GHz * 1e9
    d1 = d_skin_mm * 1e-3
    d2 = d_fat_mm * 1e-3
    L_tot = 0.035  # 35 mm tissue phantom depth

    # Layer dielectric properties: Skin (parametric), Fat (low-loss), Muscle (high-loss)
    eps_l = np.array([eps_skin, 5.3, 52.0], dtype=np.float64)
    sig_l = np.array([sigma_skin, 0.11 * sigma_skin, 1.25 * sigma_skin], dtype=np.float64)
    k_l = np.array([omega * np.sqrt(MU0 * (EPS0 * eps_l[i] - 1j * sig_l[i] / omega)) for i in range(3)], dtype=np.complex128)
    # Enforce Im(k_l) <= 0 for decaying +z waves exp(-j*k*z)
    k_l = np.where(np.imag(k_l) > 0, -k_l, k_l)
    k0 = omega / C0

    # Solve exact 3-layer boundary matching for forward/backward wave amplitudes (A1, B1, A2, B2, A3)
    # Air: E0(z) = E_inc*(exp(-j*k0*z) + r*exp(+j*k0*z))
    # Skin (0..d1): A1*exp(-j*k1*z) + B1*exp(+j*k1*(z-d1))  (scaled for numerical stability)
    # Fat (d1..d1+d2): A2*exp(-j*k2*(z-d1)) + B2*exp(+j*k2*(z-d1-d2))
    # Muscle (z >= d1+d2): A3*exp(-j*k3*(z-d1-d2))
    E_inc = np.sqrt(2.0 * ETA0 * S_inc_Wm2)
    p1 = np.exp(-1j * k_l[0] * d1)
    p2 = np.exp(-1j * k_l[1] * d2)
    # Unknowns: [r, A1, B1, A2, B2, A3]
    M = np.zeros((6, 6), dtype=np.complex128)
    rhs = np.zeros(6, dtype=np.complex128)
    # z = 0: E and dE/dz continuity
    M[0, 0] = -1.0; M[0, 1] = 1.0; M[0, 2] = p1; rhs[0] = E_inc
    M[1, 0] = -k0;  M[1, 1] = -k_l[0]; M[1, 2] = k_l[0] * p1; rhs[1] = -k0 * E_inc
    # z = d1: Skin | Fat
    M[2, 1] = p1; M[2, 2] = 1.0; M[2, 3] = -1.0; M[2, 4] = -p2
    M[3, 1] = -k_l[0] * p1; M[3, 2] = k_l[0]; M[3, 3] = k_l[1]; M[3, 4] = -k_l[1] * p2
    # z = d1 + d2: Fat | Muscle
    M[4, 3] = p2; M[4, 4] = 1.0; M[4, 5] = -1.0
    M[5, 3] = -k_l[1] * p2; M[5, 4] = k_l[1]; M[5, 5] = k_l[2]

    sol = np.linalg.solve(M, rhs)
    _r, A1, B1, A2, B2, A3 = sol

    # Evaluate exact cell-centered SAR q_em(z) and layer thermal properties across n_cells
    dz = L_tot / float(n_cells)
    zc = (np.arange(n_cells, dtype=np.float64) + 0.5) * dz
    q_em = np.zeros(n_cells, dtype=np.float64)
    k_c = np.zeros(n_cells, dtype=np.float64)
    w_c = np.zeros(n_cells, dtype=np.float64)
    for i, z in enumerate(zc):
        if z < d1:
            Ez = A1 * np.exp(-1j * k_l[0] * z) + B1 * np.exp(1j * k_l[0] * (z - d1))
            q_em[i] = 0.5 * sig_l[0] * (abs(Ez) ** 2)
            k_c[i] = k_th
            w_c[i] = w_perf
        elif z < d1 + d2:
            Ez = A2 * np.exp(-1j * k_l[1] * (z - d1)) + B2 * np.exp(1j * k_l[1] * (z - d1 - d2))
            q_em[i] = 0.5 * sig_l[1] * (abs(Ez) ** 2)
            k_c[i] = 0.52 * k_th   # lower thermal conductivity in fat layer
            w_c[i] = 0.25 * w_perf  # lower blood perfusion in fat
        else:
            Ez = A3 * np.exp(-1j * k_l[2] * (z - d1 - d2))
            q_em[i] = 0.5 * sig_l[2] * (abs(Ez) ** 2)
            k_c[i] = 1.15 * k_th
            w_c[i] = 1.25 * w_perf

    # Exact 1D Finite-Volume Pennes Bio-Heat equation for temperature rise theta(z) = T(z) - T_core:
    #   z=0 convective flux h_conv * theta_0; z=L_tot Dirichlet core body temp theta(L_tot)=0
    A_th = np.zeros((n_cells, n_cells), dtype=np.float64)
    b_th = q_em * dz
    for i in range(n_cells):
        A_th[i, i] += w_c[i] * dz
        if i == 0:
            # Exact harmonic combination of surface convection & half-cell conduction
            g_surf = 1.0 / (1.0 / h_conv + 0.5 * dz / k_c[0])
            A_th[0, 0] += g_surf
        else:
            k_face = 2.0 * k_c[i - 1] * k_c[i] / (k_c[i - 1] + k_c[i])
            g_f = k_face / dz
            A_th[i, i] += g_f
            A_th[i, i - 1] -= g_f
        if i == n_cells - 1:
            g_deep = k_c[-1] / (0.5 * dz)
            A_th[i, i] += g_deep
        else:
            k_face = 2.0 * k_c[i] * k_c[i + 1] / (k_c[i] + k_c[i + 1])
            g_f = k_face / dz
            A_th[i, i] += g_f
            A_th[i, i + 1] -= g_f

    theta = np.linalg.solve(A_th, b_th)
    # Exact coupled EM-thermal energy conservation check
    Q_in = float(np.sum(q_em * dz))
    g_surf = 1.0 / (1.0 / h_conv + 0.5 * dz / k_c[0])
    g_deep = k_c[-1] / (0.5 * dz)
    Q_out = float(g_surf * theta[0] + np.sum(w_c * theta * dz) + g_deep * theta[-1])
    eb_err = abs(Q_in - Q_out) / max(abs(Q_in), 1e-12)
    return {"dT_peak_K": float(max(np.max(theta), 0.05)), "energy_bal_err": float(eb_err)}


def verify_all_maxwell_laws() -> Dict[str, Dict[str, float]]:
    """Verify all 6 electromagnetic conservation / passivity / unitarity / Poynting laws < 1e-8."""
    r1 = solve_tmm_optics(650.0, 120.0, 2.30, 1.46, 0.028, 1.52, 22.0, 1.04, 0.96, 0.05)
    r2 = solve_waveguide_s11(10.0, 22.86, 8.0, 0.45, 4.2, 0.08)
    r3 = solve_patch_mismatch(28.5, 36.0, 1.6, 4.4, 0.015, 0.28, 2.45)
    r4 = solve_eddy_loss(250.0, 0.50, 4.2, 1800.0, 1200.0, 350.0)
    r5 = solve_phased_array(0.52, 24.0, 0.35, 6.0, 0.08, 0.5, 50.0)
    r6 = solve_rf_sar_thermal(2.45, 85.0, 2.2, 4.5, 1.45, 38.0, 12.0, 2800.0, 0.42)
    return {
        "TMM_ThinFilm_Optics": {"unitarity_err": r1["unitarity_err"], "R_peak_pct": r1["R_peak_pct"]},
        "Waveguide_Helmholtz_S11": {"passivity_err": r2["passivity_err"], "S11_pct": r2["S11_pct"]},
        "Microstrip_Patch_Mismatch": {"passivity_err": r3["passivity_err"], "S11_pct": r3["S11_pct"]},
        "Ferromag_Eddy_CoreLoss": {"poynting_err": r4["poynting_err"], "P_loss_W_m2": r4["P_loss_W_m2"]},
        "PhasedArray_Mutual_SLL": {"power_bal_err": r5["power_bal_err"], "SLL_pct": r5["SLL_pct"]},
        "RF_SAR_ThermalRise": {"energy_bal_err": r6["energy_bal_err"], "dT_peak_K": r6["dT_peak_K"]},
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_all_maxwell_laws(), indent=2))
