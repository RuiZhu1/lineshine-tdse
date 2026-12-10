#!/usr/bin/env python3
"""Energy-constrained Fock & displaced threshold-detector majorization witness analyzer for tdse1e_qed RDMs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def load_rdm_csv(path: Path) -> np.ndarray:
    rows = []
    max_idx = -1
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            m = int(r["m"])
            n = int(r["n"])
            val = complex(float(r["re"]), float(r["im"]))
            rows.append((m, n, val))
            max_idx = max(max_idx, m, n)
    if max_idx < 0:
        raise ValueError(f"Empty RDM CSV: {path}")
    dim = max_idx + 1
    rho = np.zeros((dim, dim), dtype=np.complex128)
    for m, n, val in rows:
        rho[m, n] = val
    herm_err = float(np.max(np.abs(rho - rho.conj().T)))
    if herm_err > 1e-6:
        raise ValueError(f"RDM not Hermitian (err={herm_err:.2e})")
    rho = 0.5 * (rho + rho.conj().T)
    tr = float(np.real(np.trace(rho)))
    if abs(tr - 1.0) > 1e-4 or tr <= 0.0:
        raise ValueError(f"RDM trace invalid: {tr}")
    rho /= tr
    return rho


def lgamma_table(n_max: int) -> np.ndarray:
    return np.array([math.lgamma(k + 1) for k in range(n_max)], dtype=np.float64)


def compute_fock_majorization(p_diag: np.ndarray, mean_n: float) -> dict:
    dim = len(p_diag)
    ref_len = max(dim * 4, 512, int(12 * mean_n + 64))
    n_idx = np.arange(ref_len, dtype=np.float64)

    # Descending sorted state photon-number probabilities (padded cleanly)
    p_state = np.zeros(ref_len, dtype=np.float64)
    p_state[:dim] = np.maximum(0.0, p_diag)
    p_state /= float(np.sum(p_state))
    p_desc = np.sort(p_state)[::-1]

    # Thermal state at exact same mean_n: (1/(1+nbar)) * (nbar/(1+nbar))^n
    if mean_n <= 1e-15:
        p_th = np.zeros(ref_len, dtype=np.float64)
        p_th[0] = 1.0
        p_coh = np.zeros(ref_len, dtype=np.float64)
        p_coh[0] = 1.0
    else:
        ratio = mean_n / (1.0 + mean_n)
        p_th = (1.0 / (1.0 + mean_n)) * (ratio ** n_idx)
        p_th_desc = np.sort(p_th)[::-1]
        lg = lgamma_table(ref_len)
        log_p_coh = -mean_n + n_idx * math.log(mean_n) - lg
        p_coh = np.exp(log_p_coh)
        p_th = p_th_desc
        p_coh = np.sort(p_coh)[::-1]

    c_state = np.cumsum(p_desc)
    c_th = np.cumsum(p_th)
    c_coh = np.cumsum(p_coh)

    diff_th = c_state - c_th
    diff_coh = c_state - c_coh

    excess_th = float(np.max(diff_th))
    min_th = float(np.min(diff_th))
    excess_coh = float(np.max(diff_coh))
    min_coh = float(np.min(diff_coh))

    return {
        "fock_majorization_vs_thermal_excess": excess_th,
        "fock_majorization_vs_thermal_min_diff": min_th,
        "fock_majorization_vs_coherent_excess": excess_coh,
        "fock_majorization_vs_coherent_min_diff": min_coh,
        "strictly_majorizes_thermal": bool(min_th >= -1e-10 and excess_th > 1e-8),
        "strictly_majorizes_coherent": bool(min_coh >= -1e-10 and excess_coh > 1e-8),
        "violates_fock_coh_majorization": bool(excess_coh > 1e-6),
    }


def analyze_rdm(rho: np.ndarray, beta_max: float = 1.6, n_beta: int = 41, n_theta: int = 24) -> dict:
    dim = rho.shape[0]
    p_diag = np.maximum(0.0, np.real(np.diag(rho)))
    p_diag /= float(np.sum(p_diag))
    n_idx = np.arange(dim, dtype=np.float64)
    mean_n = float(np.sum(n_idx * p_diag))
    purity = float(np.real(np.trace(rho @ rho)))

    fock_metrics = compute_fock_majorization(p_diag, mean_n)

    # Displaced threshold-detector exact classical lower bound on no-click prob q0(beta) = <beta|rho|beta>:
    # Since phi_b(E) = exp(-(sqrt(E)+b)^2) has phi_b''(E) > 0 for all E > 0 and b >= 0,
    # Jensen's inequality gives q0_cl_min(|beta|, n_bar) = exp(-(sqrt(n_bar) + |beta|)^2) analytically.
    lg = lgamma_table(dim)
    half_lg = 0.5 * lg
    r_vals = np.linspace(0.0, beta_max, max(2, n_beta))
    thetas = np.linspace(0.0, 2.0 * math.pi, max(1, n_theta), endpoint=False)
    exp_in = np.exp(1j * np.outer(n_idx, thetas))  # [dim, n_theta]

    max_excess = -1e30
    opt_r = 0.0
    opt_theta = 0.0
    opt_pclick = 0.0
    opt_pclick_cl_max = 0.0
    radial_profile = []

    for r in r_vals:
        r_f = float(r)
        q0_cl_min = math.exp(-((math.sqrt(max(0.0, mean_n)) + r_f) ** 2))
        pclick_cl_max = 1.0 - q0_cl_min

        if r_f == 0.0:
            q0_vals = np.full(len(thetas), float(np.real(rho[0, 0])), dtype=np.float64)
        else:
            mag = np.exp(-0.5 * (r_f * r_f) + n_idx * math.log(r_f) - half_lg)
            psi_beta = mag[:, None] * exp_in  # [dim, n_theta]
            rho_psi = rho @ psi_beta
            q0_vals = np.real(np.sum(np.conj(psi_beta) * rho_psi, axis=0))

        q0_min_here = float(np.min(q0_vals))
        th_idx = int(np.argmin(q0_vals))
        excess_here = q0_cl_min - q0_min_here

        radial_profile.append({
            "beta_abs": r_f,
            "min_q0_state": q0_min_here,
            "classical_min_q0": q0_cl_min,
            "max_pclick_state": 1.0 - q0_min_here,
            "classical_max_pclick": pclick_cl_max,
            "threshold_majorization_excess": float(excess_here),
        })

        if excess_here > max_excess:
            max_excess = float(excess_here)
            opt_r = r_f
            opt_theta = float(thetas[th_idx])
            opt_pclick = 1.0 - q0_min_here
            opt_pclick_cl_max = pclick_cl_max

    out = {
        "dim_Nph": dim,
        "mean_n": mean_n,
        "purity": purity,
        **fock_metrics,
        "max_threshold_majorization_excess": max_excess,
        "optimal_beta_abs": opt_r,
        "optimal_beta_theta": opt_theta,
        "optimal_pclick_state": opt_pclick,
        "optimal_pclick_classical_bound": opt_pclick_cl_max,
        "violates_displaced_threshold_bound": bool(max_excess > 1e-6),
        "radial_profile": radial_profile,
    }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze photonic RDM with energy-constrained Fock & displaced threshold majorization."
    )
    parser.add_argument("--rdm-csv", required=True, help="Input photonic RDM CSV from tdse1e_qed --rdm-csv")
    parser.add_argument("--out-json", required=True, help="Output JSON witness report path")
    parser.add_argument("--beta-max", type=float, default=1.6)
    parser.add_argument("--n-beta", type=int, default=41)
    parser.add_argument("--n-theta", type=int, default=24)
    args = parser.parse_args()

    rho = load_rdm_csv(Path(args.rdm_csv))
    res = analyze_rdm(rho, beta_max=args.beta_max, n_beta=args.n_beta, n_theta=args.n_theta)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "radial_profile"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
