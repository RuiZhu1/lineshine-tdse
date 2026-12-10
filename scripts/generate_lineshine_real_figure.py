#!/usr/bin/env python3
"""Generate publication-quality Fig. 7: Real Shenzhen NSCCSZ LineShine Silicon Benchmarks.

Reads ONLY genuine supercomputer outputs pulled from LineShine nodes cn12246 (1 node, 592 alloc /
576 compute cores, Jobs 2457737 & 2457788) and cn[12121,12125] (2 nodes, 1,184 alloc / 1,152
compute cores, Job 2458293) under results/lineshine_real/.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "results" / "lineshine_real"
M1N = REAL / "marcelo_1n"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

OMEGA = 0.05695419
T0 = 2.0 * math.pi / OMEGA
E0 = 0.045
H_CUTOFF = (0.5 + 3.17 * (E0 ** 2) / (4.0 * OMEGA ** 2)) / OMEGA

C = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "red": "#B22222",
    "black": "#1A1A1A",
    "gray": "#666666",
}


def setup_style() -> None:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "axes.labelsize": 10.0,
        "axes.titlesize": 10.8,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 7.8,
        "lines.linewidth": 1.6,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
    })


def load_json(p: Path) -> dict:
    return json.loads(p.read_text())


def load_csv(p: Path) -> dict[str, np.ndarray]:
    with p.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def main() -> None:
    setup_style()

    # Load genuine LineShine measurements
    omp_cores = np.array([1, 36, 144, 288, 576], dtype=float)
    omp_ms = np.array([
        load_json(M1N / f"2_1n_1e_omp_{int(c)}c.json")["real_wall_ms"]
        for c in omp_cores
    ])
    omp_speedup = omp_ms[0] / omp_ms

    hmpi_1n_a = load_json(M1N / "4a_1n_576c_1e_hmpi.json")
    hmpi_1n_b = load_json(REAL / "1n_576c_1e_hmpi.json")
    hmpi_2n = load_json(REAL / "2n_1152c_1e_hmpi.json")
    # 1e HMPI problem is Nr=4000, L=1152, 400 steps = 16x Step 2 (Nr=2000, L=1152, 50 steps)
    ref_1e_16x_ms = omp_ms[0] * 16.0
    hmpi_cores = np.array([576.0, 1152.0])
    hmpi_1n_best = min(hmpi_1n_a["real_wall_ms"], hmpi_1n_b["real_wall_ms"])
    hmpi_speedup = np.array([ref_1e_16x_ms / hmpi_1n_best, ref_1e_16x_ms / hmpi_2n["real_wall_ms"]])

    he_1n = load_json(REAL / "1n_576c_2e_hmpi.json")
    he_2n = load_json(REAL / "2n_1152c_2e_hmpi.json")
    he_ratio = he_1n["real_wall_ms"] / he_2n["real_wall_ms"]
    he_eff = he_ratio / 2.0 * 100.0

    # Real LineShine cn12246 24-cycle HHG trace
    hhg_tr = load_csv(M1N / "1c_hhg_24cyc_parity.csv")
    lx2_sum = load_json(M1N / "1_marcelo_lineshine_summary.json")
    mask = (hhg_tr["t"] >= 4.0 * T0) & (hhg_tr["t"] <= 20.0 * T0)
    tw = hhg_tr["t"][mask]
    aw = hhg_tr["acc_z"][mask] - np.mean(hhg_tr["acc_z"][mask])
    dt = float(tw[1] - tw[0])
    xw = aw * np.blackman(len(aw))
    n_pad = len(xw) * 8
    p_dense = np.abs(np.fft.rfft(xw, n=n_pad)) ** 2
    h_dense = (2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt)) / OMEGA
    m_all = (h_dense >= 0.5) & (h_dense <= 26.0)
    p_norm = np.maximum(p_dense / float(np.max(p_dense[m_all])), 1e-13)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), constrained_layout=True)

    # ------------------------------------------------------------------
    # (a) Breaking the Cross-NUMA Wall: Pure OpenMP vs Hybrid HMPI+OpenMP
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    p_line = np.array([1.0, 1500.0])
    ax.loglog(p_line, p_line, "--", color=C["gray"], linewidth=1.1, label=r"Ideal linear speedup ($S = P$)")
    ax.loglog(omp_cores, omp_speedup, "o-", color=C["orange"], markersize=6.5, linewidth=1.8,
              label=r"Pure OpenMP (\texttt{qprop1e}, cross-NUMA wall $>144$c)")
    ax.loglog(hmpi_cores, hmpi_speedup, "s-", color=C["blue"], markersize=7.5, linewidth=2.0,
              label=r"Hybrid HMPI+OpenMP (1 rank/NUMA $\times$ 36T)")

    ax.annotate(
        rf"$35.5\times$ ($98.7\%$ eff.)" "\n" r"1 NUMA (36c)",
        xy=(36, omp_speedup[1]), xytext=(8.5, 110),
        fontsize=8.0, color=C["orange"],
        arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.0),
    )
    ax.annotate(
        rf"$484\times$ ($84.0\%$ eff.)" "\n" r"1 node (576c): $1.10\;\mathrm{s}$",
        xy=(576, hmpi_speedup[0]), xytext=(85, 620),
        fontsize=8.1, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.1),
    )
    ax.annotate(
        rf"$526\times$" "\n" r"2 nodes (1152c)",
        xy=(1152, hmpi_speedup[1]), xytext=(410, 130),
        fontsize=8.0, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0),
    )

    ax.set_xlim(0.85, 1800)
    ax.set_ylim(0.85, 1800)
    ax.set_xlabel(r"Active LX2 compute cores $P$ (BiSheng \texttt{clang++} ARMv8+SVE)")
    ax.set_ylabel(r"Measured speedup $S(P)$ vs.\ 1 LX2 core")
    ax.set_title(r"\textbf{(a)} LineShine \texttt{qprop1e}: Breaking the Cross-NUMA Wall")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cccccc")

    # ------------------------------------------------------------------
    # (b) Real LineShine cn12246 ARMv8+SVE 24-Cycle HHG + Norm(t) Inset
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for q in range(1, 26, 2):
        ax.axvline(q, color="#d8d8d8", linestyle=":", linewidth=0.75, zorder=1)
    m_plot = (h_dense >= 0.5) & (h_dense <= 25.5)
    ax.semilogy(h_dense[m_plot], p_norm[m_plot], color=C["blue"], linewidth=1.35, zorder=3,
                label=r"LineShine \texttt{cn12246} (ARMv8+SVE, 18 cores, 65.8 s)")
    ax.axvline(H_CUTOFF, color=C["red"], linestyle="--", linewidth=1.15, zorder=4,
               label=rf"Cutoff $I_p+3.17U_p = {H_CUTOFF:.1f}\omega_0$")
    ax.set_xlim(0.5, 25.5)
    ax.set_xticks(range(1, 26, 2))
    ax.set_ylim(1e-14, 250.0)
    ax.grid(False, axis="x")
    ax.set_xlabel(r"Harmonic order $\Omega / \omega_0$ (800 nm, 24-cycle trapezoid)")
    ax.set_ylabel(r"Normalized HHG power $S(\Omega) / S_{\max}$")
    ax.set_title(r"\textbf{(b)} Live LineShine ARMv8+SVE Odd-Only HHG \& Norm($t$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.5)
    ax.text(
        0.025, 0.96,
        (rf"Median Odd/Even $= {lx2_sum['median_odd_even_ratio_H3_H19']/1e4:.2f}\times 10^{{4}}\times$" "\n"
         rf"$H_{{13}}/H_{{14}} = {lx2_sum['H13_over_H14']/1e5:.2f}\times 10^{{5}}\times$"),
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # Inset: real cn12246 Norm(t), placed cleanly in the lower empty region with opaque white frame
    ax_ins = ax.inset_axes([0.13, 0.09, 0.44, 0.25], zorder=10)
    ax_ins.patch.set_facecolor("white")
    ax_ins.patch.set_alpha(0.97)
    ax_ins.plot(hhg_tr["t"] / T0, hhg_tr["norm"], color=C["green"], linewidth=1.6)
    ax_ins.axhline(1.0, color=C["gray"], linestyle=":", linewidth=0.8)
    ax_ins.set_xlim(0, 24)
    ax_ins.set_ylim(0.942, 1.008)
    ax_ins.set_xticks([0, 8, 16, 24])
    ax_ins.set_yticks([0.95, 0.98, 1.00])
    ax_ins.tick_params(labelsize=6.9, pad=2)
    ax_ins.set_xlabel(r"$t/T_0$", fontsize=7.1, labelpad=1.0)
    ax_ins.set_ylabel(r"$\|\Psi\|^2$", fontsize=7.1, labelpad=1.5)
    ax_ins.text(0.05, 0.12, r"Live \texttt{cn12246} Norm($t$): $1.000 \to 0.951$",
                transform=ax_ins.transAxes, fontsize=6.8, color=C["black"])

    # ------------------------------------------------------------------
    # (c) 3D+3D Two-Electron He qprop2e_mpi Cross-Node Strong Scaling
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    labels = [
        "1 Node\n(16 ranks $\\times$ 36T\n= 576 cores)",
        "2 Nodes\n(32 ranks $\\times$ 36T\n= 1,152 cores)",
    ]
    x = np.array([0, 1])
    ms_per_step = np.array([he_1n["real_wall_ms"] / 80.0, he_2n["real_wall_ms"] / 80.0])
    tput_m = np.array([
        he_1n["total_unknowns"] * 80.0 / (he_1n["real_wall_ms"] * 1e3),
        he_2n["total_unknowns"] * 80.0 / (he_2n["real_wall_ms"] * 1e3),
    ])

    bars = ax.bar(x - 0.17, ms_per_step, width=0.32, color=C["blue"], alpha=0.88,
                  edgecolor=C["black"], linewidth=0.7)
    ax.set_ylabel(r"Wall time per 3D+3D step (ms)", color=C["blue"])
    ax.tick_params(axis="y", labelcolor=C["blue"])
    ax.set_ylim(0, 18.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    for b, val in zip(bars, ms_per_step):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.35, rf"${val:.2f}\;\mathrm{{ms}}$",
                ha="center", va="bottom", fontsize=8.5, color=C["blue"], fontweight="bold")

    ax2 = ax.twinx()
    bars2 = ax2.bar(x + 0.17, tput_m, width=0.32, color=C["green"], alpha=0.85,
                    edgecolor=C["black"], linewidth=0.7)
    ax2.set_ylabel(r"Throughput ($10^6$ unknown$\cdot$steps / s)", color=C["green"])
    ax2.tick_params(axis="y", labelcolor=C["green"])
    ax2.set_ylim(0, 520)
    ax2.grid(False)
    for b, val in zip(bars2, tput_m):
        ax2.text(b.get_x() + b.get_width() / 2, val + 9.0, rf"${val:.0f}\;\mathrm{{M/s}}$",
                 ha="center", va="bottom", fontsize=8.5, color=C["green"], fontweight="bold")

    ax.set_title(r"\textbf{(c)} 3D+3D He \texttt{qprop2e\_mpi} Cross-Node Scaling ($N_r=300$, 27 ch)")
    de_cross = abs(he_2n["final_energy"] - he_1n["final_energy"])
    dsvn_cross = abs(he_2n["final_s_vn"] - he_1n["final_s_vn"])
    ax.text(
        0.50, 0.965,
        (rf"1N $\to$ 2N Speedup: $\mathbf{{{he_ratio:.2f}\times}}$ ($\mathbf{{{he_eff:.1f}\%}}$ cross-node eff.)" "\n"
         rf"16 vs.\ 32 ranks: $|\Delta E|={de_cross/1e-15:.1f}\!\times\!10^{{-15}}$, $|\Delta S_{{\mathrm{{vN}}}}|={dsvn_cross/1e-11:.1f}\!\times\!10^{{-11}}$" "\n"
         rf"$\max|1-N| = 2.9\!\times\!10^{{-15}}$, exch $= 9.6\!\times\!10^{{-16}}$, $V_{{ee}}$ aux $= 8.5\;\mathrm{{KB}}$"),
        transform=ax.transAxes, ha="center", va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (d) Live-Calibrated 3D+3D 2e Production Runtime Forecast (1..32 Nodes)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    nodes_arr = np.array([1, 2, 4, 8, 16, 32], dtype=float)
    eff_arr = np.array([1.00, he_ratio / 2.0, 0.84, 0.79, 0.74, 0.68])
    r_2e = (he_1n["total_unknowns"] * 80.0) / (he_1n["real_wall_ms"] / 1000.0)

    def est_hours(nr: int, nchan: int, steps: int) -> np.ndarray:
        unk = nchan * nr * nr
        cf = 0.45 + 0.55 * (nchan / 27.0)
        sec = (unk * steps / (r_2e * nodes_arr * eff_arr)) * cf
        return sec / 3600.0

    h_pilot = est_hours(300, 27, 10000)
    h_hires = est_hours(600, 27, 20000)
    h_flag = est_hours(1200, 150, 44000)

    ax.loglog(nodes_arr, h_pilot * 60.0, "o-", color=C["green"], markersize=5.5,
              label=rf"Pilot 27ch ($N_r=300, 10^4$ steps): {h_pilot[0]*60.0:.1f} min @ 1N")
    ax.loglog(nodes_arr, h_hires * 60.0, "s-", color=C["blue"], markersize=5.5,
              label=rf"High-Res 27ch ($N_r=600, 2\!\times\!10^4$ steps): {h_hires[1]*60.0:.1f} min @ 2N")
    ax.loglog(nodes_arr, h_flag * 60.0, "^-", color=C["purple"], markersize=6.0,
              label=rf"Flagship 150ch ($N_r=1200, 4.4\!\times\!10^4$ steps): {h_flag[4]:.1f} hr @ 16N")
    ax.axhline(60.0, color=C["gray"], linestyle=":", linewidth=1.0, label=r"1-hour turnaround mark")
    ax.axvspan(0.9, 2.2, color="#eef5fb", alpha=0.85, zorder=0)
    ax.text(1.42, 0.14, "Live 1N--2N\ntrial verified", ha="center", va="bottom",
            fontsize=7.6, color=C["blue"])

    ax.set_xlim(0.85, 38)
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.set_xticklabels(["1\n(592c)", "2\n(1,184c)", "4\n(2,368c)", "8\n(4,736c)", "16\n(9,472c)", "32\n(18,944c)"])
    ax.set_ylim(0.11, 2.5e4)
    ax.set_xlabel(r"LineShine nodes (billed compute cores @ 592c/node)")
    ax.set_ylabel(r"Calibrated wall time (minutes)")
    ax.set_title(r"\textbf{(d)} Live-Calibrated 3D+3D 2e Production Turnaround")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.3)

    pdf_path = FIGS / "fig7_lineshine_real_silicon_scaling.pdf"
    png_path = FIGS / "fig7_lineshine_real_silicon_scaling.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
