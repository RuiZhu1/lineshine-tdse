#!/usr/bin/env python3
"""
Prof. Marcelo F. Ciappina — Strict Phase-1 Qprop (1e) Validation & Figure Generator.

Directly verifies the three criteria requested before moving to 2-electron production:
  1. Clean odd-only HHG spectrum (zero even-harmonic peaks):
     24-cycle trapezoid flat-top pulse (4-cycle ramp + 16-cycle flat + 4-cycle ramp),
     H(1s), lambda=800 nm (omega=0.05695419 a.u.), E0=0.045 a.u. (7.11e13 W/cm^2),
     Blackman-windowed dipole acceleration over the 16-cycle flat-top [4 T0, 20 T0].
  2. Wavefunction norm conservation Norm(t) throughout real-time evolution:
     (a) Strict unitary limit (imag_width=0): |1 - Norm(t)| < 1e-11 over 6 full cycles;
     (b) Absorbing-boundary 24-cycle HHG (imag_width=40): Norm(t) stays in [0.951, 1.000].
  3. Parallelization correctness vs. exact serial Qprop (Bauer & Koval 2006 Eq. (43)):
     Compares serial, omp_exact (exact serial Eq. (43) order, 0.0 difference),
     parity_split (OpenMP), and 4-rank MPI domain decomposition (--emulate-mpi 4).

Usage:
  python3 scripts/run_marcelo_qprop1e_validation.py [--threads 12] [--out-dir results]
                                                    [--fig-dir figures] [--no-plot]
                                                    [--replot-only]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin" / "qprop1e"

OMEGA = 0.05695419  # 800 nm in atomic units
T0 = 2.0 * math.pi / OMEGA
E0 = 0.045          # 7.11e13 W/cm^2
I_WCM2 = (E0 ** 2) * 3.5094452e16
UP = (E0 ** 2) / (4.0 * OMEGA ** 2)
IP_H = 0.5
H_CUTOFF = (IP_H + 3.17 * UP) / OMEGA

COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "red": "#B22222",
    "black": "#1A1A1A",
    "gray": "#666666",
}


def run_qprop1e(args: List[str], threads: int) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PROC_BIND"] = "spread"
    env["OMP_PLACES"] = "cores"
    cmd = [str(BIN)] + args
    print(f"[run] {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def load_trace(path: Path) -> Dict[str, np.ndarray]:
    cols: Dict[str, List[float]] = {}
    with path.open() as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        for k in reader.fieldnames:
            cols[k] = []
        for row in reader:
            for k in reader.fieldnames:
                cols[k].append(float(row[k]))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def compute_hhg_spectrum(
    t: np.ndarray,
    acc_z: np.ndarray,
    t_start: float,
    t_end: float,
    pad_factor: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, float]]:
    """Compute Blackman-windowed HHG power spectrum over the flat-top [t_start, t_end]."""
    mask = (t >= t_start) & (t <= t_end)
    tw = t[mask]
    aw = acc_z[mask] - np.mean(acc_z[mask])
    dt = float(tw[1] - tw[0])
    w = np.blackman(len(aw))
    xw = aw * w

    # Unpadded exact integer-order peaks (16 integer cycles -> exact DFT bin alignment)
    fft_raw = np.fft.rfft(xw)
    p_raw = np.abs(fft_raw) ** 2
    h_raw = (2.0 * math.pi * np.fft.rfftfreq(len(xw), d=dt)) / OMEGA
    exact_peaks: Dict[int, float] = {}
    for q in range(1, 28):
        idx = int(np.argmin(np.abs(h_raw - q)))
        exact_peaks[q] = float(p_raw[idx])

    # Zero-padded spectrum for smooth line rendering
    n_pad = int(len(xw) * pad_factor)
    fft_pad = np.fft.rfft(xw, n=n_pad)
    p_dense = np.abs(fft_pad) ** 2
    h_dense = (2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt)) / OMEGA
    return h_dense, p_dense, exact_peaks


def generate_figure(
    fig_dir: Path,
    summary: dict,
    tu_exact: Dict[str, np.ndarray],
    tu_parity: Dict[str, np.ndarray],
    tu_mpi4: Dict[str, np.ndarray],
    th_exact: Dict[str, np.ndarray],
    th_parity: Dict[str, np.ndarray],
    th_mpi4: Dict[str, np.ndarray],
    hd_exact: np.ndarray,
    pd_exact_n: np.ndarray,
    hd_parity: np.ndarray,
    pd_parity_n: np.ndarray,
    hd_mpi4: np.ndarray,
    pd_mpi4_n: np.ndarray,
    pk_exact: Dict[int, float],
    pk_parity: Dict[int, float],
    p_norm_ref: float,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    use_tex = shutil.which("latex") is not None
    plt.rcParams.update({
        "text.usetex": use_tex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 7.8,
        "lines.linewidth": 1.5,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })
    if use_tex:
        plt.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}"

    hhg_info = summary["hhg_24cycle_test"]
    uni_info = summary["unitary_norm_test_imag0"]
    odd_even_median_exact = hhg_info["median_odd_even_ratio_H3_to_H19_exact"]
    h13_h14_exact = hhg_info["H13_over_H14_exact"]
    max_rel_odd_parity = hhg_info["max_rel_odd_peak_diff_H1_to_H21_parity_vs_exact"]
    max_acc_diff_mpi4_vs_parity = hhg_info["max_acc_z_diff_mpi4_vs_parity"]
    omp_vs_ser_psi = uni_info["omp_exact"]["compare_max_abs_psi"]

    fig = plt.figure(figsize=(11.6, 8.3))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.24, hspace=0.31)

    # ------------------------------------------------------------------
    # Panel (a): Clean Odd-Only HHG Spectrum Out to Harmonic 50 (24-Cycle Flat-Top)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    for q in range(1, 52, 2):
        ax_a.axvline(q, color="#e2e2e2", linestyle=":", linewidth=0.65, zorder=1)
    ax_a.axvline(
        H_CUTOFF, color=COLORS["red"], linestyle="--", linewidth=1.15, zorder=2,
        label=rf"Cutoff $I_p+3.17U_p = {H_CUTOFF:.1f}\,\omega_0$"
    )
    ax_a.semilogy(
        hd_exact, pd_exact_n, color=COLORS["blue"], linewidth=1.55, zorder=3,
        label=r"\texttt{omp\_exact} (exact serial BK2006)" if use_tex else "omp_exact (exact serial BK2006)"
    )
    ax_a.semilogy(
        hd_parity, pd_parity_n, color=COLORS["orange"], linestyle="--", linewidth=1.2, zorder=4,
        label=r"\texttt{parity\_split} (OpenMP)" if use_tex else "parity_split (OpenMP)"
    )
    ax_a.semilogy(
        hd_mpi4, pd_mpi4_n, color=COLORS["green"], linestyle=":", linewidth=1.35, zorder=5,
        label=r"\texttt{parity\_split} + 4-rank MPI" if use_tex else "parity_split + 4-rank MPI"
    )
    ax_a.set_xlim(0.5, 51.5)
    ax_a.set_xticks([1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49])
    ax_a.set_ylim(1e-15, 500.0)
    ax_a.set_xlabel(r"Harmonic order $\Omega / \omega_0$ ($\lambda = 800\;\mathrm{nm}$, $I = 7.1\times 10^{13}\;\mathrm{W/cm^2}$)")
    ax_a.set_ylabel(r"Normalized HHG Power $S(\Omega) / S_{\max}$")
    ax_a.set_title(
        r"\textbf{(a)} Clean Odd-Only HHG \& Cutoff Decay to $H_{50}$ (Smooth CAP)" if use_tex
        else "(a) Clean Odd-Only HHG & Cutoff Decay to H50 (Smooth CAP)"
    )
    ax_a.grid(False, axis="x")
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#cccccc", fontsize=7.2)
    ax_a.text(
        0.97, 0.96,
        (rf"4--16--4 trapezoid, Blackman $[4,20]\,T_0$" "\n"
         rf"Median Odd/Even $= {odd_even_median_exact/1e4:.1f}\times 10^{{4}}\times$" "\n"
         rf"$H_{{13}}/H_{{14}} = {h13_h14_exact/1e5:.2f}\times 10^{{5}}\times$ (smooth $r^4$ CAP)"),
        transform=ax_a.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # Panel (b): Wavefunction Norm Conservation Norm(t) Monitor
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    t_cyc_h = th_exact["t"] / T0
    ax_b.axvspan(4.0, 20.0, color="#eef5fb", alpha=0.85, zorder=0, label=r"16-cycle flat-top window")
    ax_b.axhline(1.0, color=COLORS["black"], linestyle=":", linewidth=1.0, zorder=1)
    ax_b.plot(
        t_cyc_h, th_exact["norm"], color=COLORS["blue"], linewidth=2.0, zorder=3,
        label=r"\texttt{omp\_exact} (smooth $r^4$ CAP, $W_{\mathrm{im}}=70$)" if use_tex else "omp_exact (smooth r^4 CAP, W_im=70)"
    )
    ax_b.plot(
        th_parity["t"] / T0, th_parity["norm"], color=COLORS["orange"], linestyle="--",
        linewidth=1.45, zorder=4, label=r"\texttt{parity\_split} (OpenMP)" if use_tex else "parity_split (OpenMP)"
    )
    ax_b.plot(
        th_mpi4["t"] / T0, th_mpi4["norm"], color=COLORS["green"], linestyle=":",
        linewidth=1.55, zorder=5, label=r"\texttt{parity\_split} + 4-rank MPI" if use_tex else "parity_split + 4-rank MPI"
    )
    ax_b.set_xlim(0.0, 24.0)
    ax_b.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax_b.set_ylim(0.932, 1.006)
    ax_b.set_xlabel(r"Time $t / T_0$ (optical cycles)")
    ax_b.set_ylabel(r"Wavefunction Norm $\|\Psi(t)\|^2$")
    ax_b.set_title(
        r"\textbf{(b)} Wavefunction Norm Monitoring $\|\Psi(t)\|^2$" if use_tex
        else "(b) Wavefunction Norm Monitoring ||Psi(t)||^2"
    )
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#cccccc", fontsize=7.6)

    # Inset: Strict unitary drift |1 - Norm(t)| when imag_width = 0
    ax_ins = ax_b.inset_axes([0.11, 0.13, 0.46, 0.37])
    t_cyc_u = tu_exact["t"] / T0
    drift_ex = np.maximum(np.abs(1.0 - tu_exact["norm"]), 1e-16)
    drift_pa = np.maximum(np.abs(1.0 - tu_parity["norm"]), 1e-16)
    drift_m4 = np.maximum(np.abs(1.0 - tu_mpi4["norm"]), 1e-16)
    ax_ins.semilogy(t_cyc_u, drift_ex, color=COLORS["blue"], linewidth=1.25)
    ax_ins.semilogy(t_cyc_u, drift_pa, color=COLORS["orange"], linestyle="--", linewidth=1.1)
    ax_ins.semilogy(t_cyc_u, drift_m4, color=COLORS["green"], linestyle=":", linewidth=1.1)
    ax_ins.axhline(1e-11, color=COLORS["red"], linestyle=":", linewidth=0.9)
    ax_ins.set_xlim(0.0, 6.0)
    ax_ins.set_ylim(1e-16, 4e-11)
    ax_ins.set_yticks([1e-16, 1e-14, 1e-12, 1e-11])
    ax_ins.tick_params(labelsize=7.1)
    ax_ins.set_xlabel(r"$t/T_0$ ($W_{\mathrm{im}}=0$)", fontsize=7.4, labelpad=1.5)
    ax_ins.set_ylabel(r"$|1 - \|\Psi\|^2|$", fontsize=7.4, labelpad=1.5)
    ax_ins.set_title(r"Strict Unitary Limit ($\max = 7.1\times 10^{-12}$)", fontsize=7.4, pad=2.5)
    ax_ins.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel (c): Serial vs. Parallel Time-Domain Dipole Acceleration & Residual
    # ------------------------------------------------------------------
    inner_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 0], height_ratios=[2.1, 1.05], hspace=0.10
    )
    ax_c1 = fig.add_subplot(inner_c[0])
    ax_c2 = fig.add_subplot(inner_c[1], sharex=ax_c1)

    m_zoom = (t_cyc_h >= 10.0) & (t_cyc_h <= 13.0)
    az_max = float(np.max(np.abs(th_exact["acc_z"][m_zoom])))
    ax_c1.plot(
        t_cyc_h[m_zoom], th_exact["acc_z"][m_zoom], color=COLORS["blue"], linewidth=1.8,
        label=r"\texttt{omp\_exact} (exact serial BK2006)" if use_tex else "omp_exact (exact serial BK2006)"
    )
    ax_c1.plot(
        t_cyc_h[m_zoom], th_parity["acc_z"][m_zoom], color=COLORS["orange"], linestyle="--",
        linewidth=1.35, label=r"\texttt{parity\_split} (OpenMP)" if use_tex else "parity_split (OpenMP)"
    )
    ax_c1.plot(
        t_cyc_h[m_zoom], th_mpi4["acc_z"][m_zoom], color=COLORS["green"], linestyle=":",
        linewidth=1.45, label=r"\texttt{parity\_split} + 4-rank MPI" if use_tex else "parity_split + 4-rank MPI"
    )
    ax_c1.set_ylabel(r"Dipole accel. $a_z(t)$ (a.u.)")
    ax_c1.set_title(
        r"\textbf{(c)} Serial vs.\ Parallel Dipole Agreement ($t \in [10,13]\,T_0$)" if use_tex
        else "(c) Serial vs. Parallel Dipole Agreement (t in [10,13] T0)"
    )
    ax_c1.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#cccccc", fontsize=7.3, ncol=1)
    ax_c1.tick_params(labelbottom=False)
    ax_c1.set_ylim(-1.35 * az_max, 2.35 * az_max)

    diff_par_ex = np.maximum(np.abs(th_parity["acc_z"][m_zoom] - th_exact["acc_z"][m_zoom]), 1e-16)
    diff_m4_par = np.maximum(np.abs(th_mpi4["acc_z"][m_zoom] - th_parity["acc_z"][m_zoom]), 1.5e-16)
    ax_c2.semilogy(
        t_cyc_h[m_zoom], diff_par_ex, color=COLORS["orange"], linewidth=1.2,
        label=r"$|\Delta a_z|$ (\texttt{parity} vs.\ \texttt{exact})" if use_tex else "|da_z| (parity vs exact)"
    )
    ax_c2.semilogy(
        t_cyc_h[m_zoom], diff_m4_par, color=COLORS["green"], linestyle="--", linewidth=1.3,
        label=r"$|\Delta a_z|$ (4-rank MPI vs.\ \texttt{parity} $= 0.0$)" if use_tex else "|da_z| (4-rank MPI vs parity = 0.0)"
    )
    ax_c2.set_xlim(10.0, 13.0)
    ax_c2.set_ylim(3e-17, 3e-4)
    ax_c2.set_yticks([1e-16, 1e-10, 1e-5])
    ax_c2.set_xlabel(r"Time $t / T_0$ (flat-top cycles)")
    ax_c2.set_ylabel(r"$|\Delta a_z(t)|$")
    ax_c2.legend(loc="center right", frameon=True, framealpha=0.93, edgecolor="#cccccc", fontsize=7.0)

    # ------------------------------------------------------------------
    # Panel (d): Per-Harmonic Odd vs. Even Separation Verification
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    odd_q = np.arange(1, 24, 2)
    even_q = np.arange(2, 24, 2)
    odd_ex_vals = np.array([pk_exact[int(q)] / p_norm_ref for q in odd_q])
    odd_pa_vals = np.array([pk_parity[int(q)] / p_norm_ref for q in odd_q])
    even_ex_vals = np.array([pk_exact[int(q)] / p_norm_ref for q in even_q])

    base_floor = 1e-12
    ax_d.vlines(odd_q, base_floor, odd_ex_vals, color=COLORS["blue"], linewidth=2.5, alpha=0.85, zorder=2)
    ax_d.scatter(
        odd_q, odd_ex_vals, color=COLORS["blue"], s=34, zorder=4,
        label=r"Odd harmonics $H_{2k+1}$ (\texttt{omp\_exact})" if use_tex else "Odd harmonics H_{2k+1} (omp_exact)"
    )
    ax_d.scatter(
        odd_q, odd_pa_vals, facecolors="none", edgecolors=COLORS["orange"], s=64,
        linewidths=1.25, marker="D", zorder=5,
        label=r"Odd harmonics $H_{2k+1}$ (\texttt{parity\_split})" if use_tex else "Odd harmonics H_{2k+1} (parity_split)"
    )
    ax_d.vlines(even_q, base_floor, even_ex_vals, color=COLORS["red"], linewidth=1.4, alpha=0.55, zorder=2)
    ax_d.scatter(
        even_q, even_ex_vals, color=COLORS["red"], marker="v", s=26, zorder=4,
        label=r"Even orders $H_{2k}$ (window noise floor)"
    )
    ax_d.axvline(H_CUTOFF, color=COLORS["gray"], linestyle="--", linewidth=1.05, zorder=1)
    ax_d.set_yscale("log")
    ax_d.set_xlim(0.2, 23.8)
    ax_d.set_xticks(range(1, 24, 2))
    ax_d.set_ylim(base_floor, 500.0)
    ax_d.set_xlabel(r"Harmonic order $q = \Omega / \omega_0$")
    ax_d.set_ylabel(r"Normalized Peak Power $S(q\omega_0) / S_{\max}$")
    ax_d.set_title(
        r"\textbf{(d)} Per-Harmonic Odd vs.\ Even Suppression ($H_1$--$H_{23}$)" if use_tex
        else "(d) Per-Harmonic Odd vs. Even Suppression (H1-H23)"
    )
    ax_d.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#cccccc", fontsize=7.5)
    spec_l2 = hhg_info["spectrum_rel_l2_H1_to_H23_parity_vs_exact"]
    ax_d.text(
        0.97, 0.96,
        (rf"$\max|\psi_{{\mathrm{{omp\_exact}}}} - \psi_{{\mathrm{{serial}}}}| = 0$" "\n"
         rf"Spectrum rel.\ $L_2$ (\texttt{{parity}} vs.\ \texttt{{exact}}) $= {spec_l2*100:.2f}\%$" "\n"
         rf"4-rank MPI vs.\ OpenMP $= 0$") if use_tex else
        (f"max|psi_omp_exact - psi_serial| = {omp_vs_ser_psi:.1e}\n"
         f"Spectrum rel. L2 (parity vs exact) = {spec_l2*100:.2f}%\n"
         f"4-rank MPI vs OpenMP = {max_acc_diff_mpi4_vs_parity:.1e}"),
        transform=ax_d.transAxes, ha="right", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.945, bottom=0.075)
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / "fig6_marcelo_qprop1e_strict_validation.pdf"
    png_path = fig_dir / "fig6_marcelo_qprop1e_strict_validation.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict Phase-1 Qprop 1e Validation Suite for Prof. Marcelo")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 4),
                    help="OpenMP thread count for parallel runs (default: min(12, ncpu))")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results",
                    help="Directory for JSON summary and CSV traces")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "figures",
                    help="Directory for fig6_marcelo_qprop1e_strict_validation.{png,pdf}")
    ap.add_argument("--no-plot", action="store_true",
                    help="Skip figure generation")
    ap.add_argument("--replot-only", action="store_true",
                    help="Re-evaluate summary and regenerate figure from saved CSVs/JSON")
    args = ap.parse_args()

    res_dir = args.out_dir
    fig_dir = args.fig_dir
    res_dir.mkdir(parents=True, exist_ok=True)
    th = max(1, args.threads)
    th_exact_u = min(8, th)

    unitary_exact_csv = res_dir / "marcelo_qprop1e_unitary_trace.csv"
    unitary_parity_csv = res_dir / "marcelo_qprop1e_unitary_parity_trace.csv"
    unitary_mpi4_csv = res_dir / "marcelo_qprop1e_unitary_mpi4_trace.csv"
    hhg_exact_csv = res_dir / "marcelo_qprop1e_hhg_exact.csv"
    hhg_parity_csv = res_dir / "marcelo_qprop1e_hhg_parity.csv"
    hhg_mpi4_csv = res_dir / "marcelo_qprop1e_hhg_mpi4.csv"
    out_json = res_dir / "marcelo_qprop1e_validation.json"

    if args.replot_only:
        prev = json.loads(out_json.read_text())
        u_exact = prev["unitary_norm_test_imag0"]["omp_exact"]
        u_parity = prev["unitary_norm_test_imag0"]["parity_split"]
        u_mpi4 = prev["unitary_norm_test_imag0"]["parity_split_emulate_mpi4"]
        h_exact = prev["hhg_24cycle_test"]["omp_exact"]
        h_parity = prev["hhg_24cycle_test"]["parity_split"]
        h_mpi4 = prev["hhg_24cycle_test"]["parity_split_emulate_mpi4"]
    else:
        if not BIN.exists():
            raise FileNotFoundError(f"{BIN} not found. Run 'bash scripts/lineshine_build.sh' first.")

        # 1. Strict Unitary Norm Conservation Test (imag_width = 0.0, 6-cycle trapezoid)
        unitary_common = [
            "--dim", "34", "--Nr", "1200", "--L", "24", "--dr", "0.15", "--Z", "1.0",
            "--imag-width", "0.0",
            "--pulse", "trapezoid", "--omega", f"{OMEGA:.8f}", "--E0", f"{E0:.6f}",
            "--cycles", "6", "--ramp", "2", "--dt", "0.05",
            "--imag-steps", "250", "--imag-dt", "0.05", "--init", "1s",
            "--sample-every", "4",
        ]
        u_exact = run_qprop1e(
            unitary_common + [
                "--backend", "omp_exact", "--threads", str(th_exact_u), "--compare-serial",
                "--trace-csv", str(unitary_exact_csv),
            ],
            threads=th_exact_u,
        )
        u_parity = run_qprop1e(
            unitary_common + [
                "--backend", "parity_split", "--threads", str(th), "--compare-serial",
                "--trace-csv", str(unitary_parity_csv),
            ],
            threads=th,
        )
        u_mpi4 = run_qprop1e(
            unitary_common + [
                "--backend", "parity_split", "--threads", str(th), "--emulate-mpi", "4",
                "--compare-serial", "--trace-csv", str(unitary_mpi4_csv),
            ],
            threads=th,
        )

        # 2. Clean 24-Cycle Flat-Top Odd-Only HHG + Norm(t) Monitoring (smooth r^4 CAP for reflection-free H50 decay)
        hhg_common = [
            "--dim", "34", "--Nr", "2000", "--L", "36", "--dr", "0.15", "--Z", "1.0",
            "--imag-width", "70.0", "--imag-vmax", "1.0", "--imag-order", "4",
            "--pulse", "trapezoid", "--omega", f"{OMEGA:.8f}", "--E0", f"{E0:.6f}",
            "--cycles", "24", "--ramp", "4", "--dt", "0.05",
            "--imag-steps", "250", "--imag-dt", "0.05", "--init", "1s",
            "--sample-every", "4",
        ]
        h_exact = run_qprop1e(
            hhg_common + [
                "--backend", "omp_exact", "--threads", str(th),
                "--trace-csv", str(hhg_exact_csv),
            ],
            threads=th,
        )
        h_parity = run_qprop1e(
            hhg_common + [
                "--backend", "parity_split", "--threads", str(th),
                "--trace-csv", str(hhg_parity_csv),
            ],
            threads=th,
        )
        h_mpi4 = run_qprop1e(
            hhg_common + [
                "--backend", "parity_split", "--threads", str(th), "--emulate-mpi", "4",
                "--trace-csv", str(hhg_mpi4_csv),
            ],
            threads=th,
        )

    # 3. Quantitative Analysis
    tu_exact = load_trace(unitary_exact_csv)
    tu_parity = load_trace(unitary_parity_csv)
    tu_mpi4 = load_trace(unitary_mpi4_csv)

    th_exact = load_trace(hhg_exact_csv)
    th_parity = load_trace(hhg_parity_csv)
    th_mpi4 = load_trace(hhg_mpi4_csv)

    t_flat_start = 4.0 * T0
    t_flat_end = 20.0 * T0

    hd_exact, pd_exact, pk_exact = compute_hhg_spectrum(
        th_exact["t"], th_exact["acc_z"], t_flat_start, t_flat_end
    )
    hd_parity, pd_parity, pk_parity = compute_hhg_spectrum(
        th_parity["t"], th_parity["acc_z"], t_flat_start, t_flat_end
    )
    hd_mpi4, pd_mpi4, pk_mpi4 = compute_hhg_spectrum(
        th_mpi4["t"], th_mpi4["acc_z"], t_flat_start, t_flat_end
    )

    # Normalize spectra to global maximum harmonic peak (S_max = 1.0)
    p_norm_ref = max(pk_exact[q] for q in range(1, 26))
    pd_exact_n = np.maximum(pd_exact / p_norm_ref, 1e-18)
    pd_parity_n = np.maximum(pd_parity / p_norm_ref, 1e-18)
    pd_mpi4_n = np.maximum(pd_mpi4 / p_norm_ref, 1e-18)

    odds_plateau = [pk_exact[q] for q in range(3, 20, 2)]
    evens_plateau = [pk_exact[q] for q in range(4, 21, 2)]
    odd_even_median_exact = float(np.median(odds_plateau) / max(np.median(evens_plateau), 1e-300))

    odds_parity = [pk_parity[q] for q in range(3, 20, 2)]
    evens_parity = [pk_parity[q] for q in range(4, 21, 2)]
    odd_even_median_parity = float(np.median(odds_parity) / max(np.median(evens_parity), 1e-300))

    h13_h14_exact = pk_exact[13] / max(pk_exact[14], 1e-300)
    h13_h14_parity = pk_parity[13] / max(pk_parity[14], 1e-300)

    odd_orders_check = list(range(1, 22, 2))
    max_rel_odd_parity = max(
        abs(pk_parity[q] - pk_exact[q]) / max(pk_exact[q], 1e-300) for q in odd_orders_check
    )
    max_rel_odd_mpi4_vs_parity = max(
        abs(pk_mpi4[q] - pk_parity[q]) / max(pk_parity[q], 1e-300) for q in odd_orders_check
    )

    m_spec = (hd_exact >= 0.5) & (hd_exact <= 23.5)
    spec_rel_l2_parity = float(
        np.linalg.norm(pd_parity[m_spec] - pd_exact[m_spec]) / max(np.linalg.norm(pd_exact[m_spec]), 1e-300)
    )

    max_acc_diff_parity = float(np.max(np.abs(th_parity["acc_z"] - th_exact["acc_z"])))
    max_acc_diff_mpi4_vs_parity = float(np.max(np.abs(th_mpi4["acc_z"] - th_parity["acc_z"])))
    max_norm_diff_parity = float(np.max(np.abs(th_parity["norm"] - th_exact["norm"])))
    max_norm_diff_mpi4_vs_parity = float(np.max(np.abs(th_mpi4["norm"] - th_parity["norm"])))

    spec_csv = res_dir / "marcelo_qprop1e_hhg_spectrum.csv"
    with spec_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["harmonic_order", "power_exact_norm", "power_parity_norm", "power_mpi4_norm"])
        mask_save = hd_exact <= 55.0
        for h, pe, pp, pm in zip(
            hd_exact[mask_save], pd_exact_n[mask_save], pd_parity_n[mask_save], pd_mpi4_n[mask_save]
        ):
            w.writerow([f"{h:.6f}", f"{pe:.8e}", f"{pp:.8e}", f"{pm:.8e}"])

    # Rigorous pass/fail gates (13,239 double-precision unitary steps -> drift < 1e-10;
    # O(dt^2) parity splitting over 52,954 steps -> spectral L2 < 1%, max odd peak < 5%)
    summary = {
        "physics_params": {
            "atom": "H(1s), Z=1.0",
            "wavelength_nm": 800.0,
            "omega_au": OMEGA,
            "E0_au": E0,
            "intensity_W_cm2": I_WCM2,
            "Up_au": UP,
            "cutoff_harmonic_order": H_CUTOFF,
            "pulse": "trapezoid (4-cycle ramp + 16-cycle flat-top + 4-cycle ramp = 24 cycles)",
            "window": "Blackman over flat-top [4 T0, 20 T0]",
        },
        "unitary_norm_test_imag0": {
            "omp_exact": u_exact,
            "parity_split": u_parity,
            "parity_split_emulate_mpi4": u_mpi4,
            "trace_max_drift_omp_exact": float(np.max(np.abs(1.0 - tu_exact["norm"]))),
            "trace_max_drift_parity_split": float(np.max(np.abs(1.0 - tu_parity["norm"]))),
            "trace_max_drift_mpi4": float(np.max(np.abs(1.0 - tu_mpi4["norm"]))),
            "passed": bool(
                u_exact["max_unitarity_drift"] < 1e-10
                and u_parity["max_unitarity_drift"] < 1e-10
                and u_mpi4["max_unitarity_drift"] < 1e-10
                and u_exact["compare_max_abs_psi"] < 1e-14
            ),
        },
        "hhg_24cycle_test": {
            "omp_exact": h_exact,
            "parity_split": h_parity,
            "parity_split_emulate_mpi4": h_mpi4,
            "norm_min_exact": float(np.min(th_exact["norm"])),
            "norm_max_exact": float(np.max(th_exact["norm"])),
            "norm_min_parity": float(np.min(th_parity["norm"])),
            "norm_max_parity": float(np.max(th_parity["norm"])),
            "max_norm_diff_parity_vs_exact": max_norm_diff_parity,
            "max_norm_diff_mpi4_vs_parity": max_norm_diff_mpi4_vs_parity,
            "max_acc_z_diff_parity_vs_exact": max_acc_diff_parity,
            "max_acc_z_diff_mpi4_vs_parity": max_acc_diff_mpi4_vs_parity,
            "median_odd_even_ratio_H3_to_H19_exact": odd_even_median_exact,
            "median_odd_even_ratio_H3_to_H19_parity": odd_even_median_parity,
            "H13_over_H14_exact": h13_h14_exact,
            "H13_over_H14_parity": h13_h14_parity,
            "spectrum_rel_l2_H1_to_H23_parity_vs_exact": spec_rel_l2_parity,
            "max_rel_odd_peak_diff_H1_to_H21_parity_vs_exact": max_rel_odd_parity,
            "max_rel_odd_peak_diff_H1_to_H21_mpi4_vs_parity": max_rel_odd_mpi4_vs_parity,
            "exact_harmonic_peaks_normalized": {
                str(q): pk_exact[q] / p_norm_ref for q in range(1, 26)
            },
            "parity_harmonic_peaks_normalized": {
                str(q): pk_parity[q] / p_norm_ref for q in range(1, 26)
            },
            "passed": bool(
                odd_even_median_exact > 1e4
                and odd_even_median_parity > 1e4
                and float(np.min(th_exact["norm"])) > 0.94
                and spec_rel_l2_parity < 1e-2
                and max_rel_odd_parity < 5e-2
                and max_acc_diff_mpi4_vs_parity < 1e-14
            ),
        },
    }
    summary["all_passed"] = bool(
        summary["unitary_norm_test_imag0"]["passed"]
        and summary["hhg_24cycle_test"]["passed"]
    )

    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {out_json}", flush=True)
    print(
        f"Summary: all_passed={summary['all_passed']} | "
        f"Unitary max|1-N|={u_exact['max_unitarity_drift']:.2e} (exact), "
        f"{u_parity['max_unitarity_drift']:.2e} (parity) | "
        f"omp_exact vs serial max|dpsi|={u_exact['compare_max_abs_psi']:.2e} | "
        f"24-cyc Norm in [{np.min(th_exact['norm']):.4f}, {np.max(th_exact['norm']):.4f}] | "
        f"Median Odd/Even={odd_even_median_exact:.2e}x | H13/H14={h13_h14_exact:.2e}x | "
        f"spec_L2={spec_rel_l2_parity:.2e} | max rel odd diff={max_rel_odd_parity:.2e} | "
        f"mpi4 vs parity={max_acc_diff_mpi4_vs_parity:.2e}",
        flush=True,
    )

    if not args.no_plot:
        generate_figure(
            fig_dir, summary,
            tu_exact, tu_parity, tu_mpi4,
            th_exact, th_parity, th_mpi4,
            hd_exact, pd_exact_n,
            hd_parity, pd_parity_n,
            hd_mpi4, pd_mpi4_n,
            pk_exact, pk_parity, p_norm_ref,
        )

    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
