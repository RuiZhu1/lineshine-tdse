#!/usr/bin/env python3
"""Generate publication-quality Fig. 8: LineShine Bonus Suite (1,152-Core 16-Cycle 3D+3D He HHG,
Sub-Cycle 3D Entanglement, Mode 44 Circular Scaling >100x, and Real 16->32 Rank Checkpoint Audit).

Reads genuine supercomputer outputs from results/lineshine_real/bonus/ (Jobs 2458560, 2458583, 2458813).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BONUS = ROOT / "results" / "lineshine_real" / "bonus"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

OMEGA_400 = 0.11390838
T0_400 = 2.0 * math.pi / OMEGA_400
E0_HE = 0.14
UP_HE = (E0_HE ** 2) / (4.0 * OMEGA_400 ** 2)
IP1_HE = 0.9037
CUTOFF_HE = (IP1_HE + 3.17 * UP_HE) / OMEGA_400  # 18.43 omega_0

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
        "axes.titlesize": 10.7,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 7.6,
        "lines.linewidth": 1.55,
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

    he_json = load_json(BONUS / "he3d_16cyc_2n.json")
    he_tr = load_csv(BONUS / "he3d_16cyc_trace.csv")
    he_audit = load_json(BONUS / "he3d_16cyc_audit.json")

    m44_rabi = load_json(BONUS / "mode44_rabi_exact.json")
    m44_cores = np.array([1, 36, 144], dtype=float)
    m44_ex_ms = np.array([load_json(BONUS / f"mode44_omp_exact_{int(c)}c.json")["real_wall_ms"] for c in m44_cores])
    m44_pa_ms = np.array([load_json(BONUS / f"mode44_parity_split_{int(c)}c.json")["real_wall_ms"] for c in m44_cores])
    m44_ex_sp = m44_ex_ms[0] / m44_ex_ms
    m44_pa_sp = m44_pa_ms[0] / m44_pa_ms

    ck_audit = load_json(BONUS / "ckpt_16to32_audit.json")
    ck_ref = load_csv(BONUS / "ckpt_ref_1n.csv")
    ck_res = load_csv(BONUS / "ckpt_resumed.csv")

    fig = plt.figure(figsize=(12.0, 8.5))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.32)

    # ------------------------------------------------------------------
    # (a) 1,152-Core 3D+3D Two-Electron He 16-Cycle Odd-Only HHG
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 0])
    t = he_tr["t"]
    mask_flat = (t >= 3.0 * T0_400) & (t <= 13.0 * T0_400)
    tw = t[mask_flat]
    aw = he_tr["acc_z"][mask_flat] - np.mean(he_tr["acc_z"][mask_flat])
    dt = float(tw[1] - tw[0])
    xw = aw * np.blackman(len(aw))
    n_pad = len(xw) * 8
    p_dense = np.abs(np.fft.rfft(xw, n=n_pad)) ** 2
    h_dense = (2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt)) / OMEGA_400
    m_all = (h_dense >= 0.5) & (h_dense <= 25.0)
    p_norm = np.maximum(p_dense / float(np.max(p_dense[m_all])), 1e-11)

    for q in range(1, 26, 2):
        ax.axvline(q, color="#d8d8d8", linestyle=":", linewidth=0.75, zorder=1)
    m_plot = (h_dense >= 0.5) & (h_dense <= 24.5)
    ax.semilogy(h_dense[m_plot], p_norm[m_plot], color=C["blue"], linewidth=1.45, zorder=3,
                label=r"3D+3D He (\texttt{qprop2e\_mpi}, 1,152 cores, 5.7 min)")
    ax.axvline(CUTOFF_HE, color=C["red"], linestyle="--", linewidth=1.2, zorder=4,
               label=rf"SAE cutoff $I_{{p,1}}+3.17U_p = {CUTOFF_HE:.1f}\omega_0$")
    ax.set_xlim(0.5, 24.5)
    ax.set_xticks(range(1, 24, 2))
    ax.set_ylim(1e-10, 120.0)
    ax.grid(False, axis="x")
    ax.set_xlabel(r"Harmonic order $\Omega / \omega_0$ ($\lambda=400\;\mathrm{nm}$, $E_0=0.14\;\mathrm{a.u.}$, 16 cyc)")
    ax.set_ylabel(r"Normalized 2e HHG power $S(\Omega) / S_{\max}$")
    ax.set_title(r"\textbf{(a)} 1,152-Core 3D+3D Two-Electron He HHG ($2.76\times 10^6$ unk)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.3)
    ax.text(
        0.025, 0.05,
        (rf"$N_r=320, 27\text{{ ch}}$ ($r_{{\max}}=57.6\;\mathrm{{a.u.}}$), 22,064 steps" "\n"
         rf"$H_{{15}}/H_{{16}} = 1.0\!\times\!10^3\times$, $H_{{17}}/H_{{18}} = 1.6\!\times\!10^3\times$"),
        transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (b) 1,152-Core 3D+3D He Norm(t) & Sub-Cycle 3D Entanglement S_vN(t)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 1])
    t_cyc = he_tr["t"] / T0_400
    ax.axvspan(3.0, 13.0, color="#eef5fb", alpha=0.85, zorder=0, label=r"10-cycle flat-top")
    l1, = ax.plot(t_cyc, he_tr["norm"], color=C["blue"], linewidth=1.8, zorder=3,
                  label=r"Wavefunction norm $\|\Psi(t)\|^2$")
    ax.set_xlim(0, 16)
    ax.set_xticks([0, 3, 6, 9, 13, 16])
    ax.set_ylim(0.895, 1.024)
    ax.set_xlabel(r"Time $t / T_0$ (optical cycles, $T_0 = 1.33\;\mathrm{fs}$)")
    ax.set_ylabel(r"Wavefunction norm $\|\Psi(t)\|^2$", color=C["blue"])
    ax.tick_params(axis="y", labelcolor=C["blue"])

    ax2 = ax.twinx()
    m_vn = he_tr["s_vn"] > 0.0
    l2, = ax2.plot(t_cyc[m_vn], he_tr["s_vn"][m_vn], "o-", color=C["orange"], markersize=2.6,
                   linewidth=1.5, zorder=4, label=r"3D Von Neumann entropy $S_{\mathrm{vN}}(t)$")
    ax2.set_ylabel(r"3D Two-Electron Entanglement $S_{\mathrm{vN}}(t)$", color=C["orange"])
    ax2.tick_params(axis="y", labelcolor=C["orange"])
    ax2.set_ylim(0.056, 0.097)
    ax2.grid(False)

    ax.set_title(r"\textbf{(b)} 3D+3D He Norm($t$) \& Sub-Cycle Entanglement $S_{\mathrm{vN}}(t)$")
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="lower left",
              frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.4)
    max_exch = float(np.max(he_tr["exch_residual"]))
    ax.text(
        0.50, 0.975,
        (rf"Norm: $1.000 \to {he_audit['norm_min']:.4f}\;\vert\; S_{{\mathrm{{vN}}}}: 0.0607 \to 0.0862$ ($+42\%$)" "\n"
         rf"Max exch.\ residual $= {max_exch/1e-15:.2f}\!\times\!10^{{-15}}\;\vert\; V_{{ee}}$ aux $= 8.5\;\mathrm{{KB}}$"),
        transform=ax.transAxes, ha="center", va="top", fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (c) Mode 44 Circularly Polarized Qprop Live LX2 Scaling (>100x!)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 0])
    p_ref = np.array([1.0, 200.0])
    ax.loglog(p_ref, p_ref, "--", color=C["gray"], linewidth=1.1, label=r"Ideal linear speedup ($S = P$)")
    ax.loglog(m44_cores, m44_ex_sp, "s-", color=C["orange"], markersize=6.5, linewidth=1.8,
              label=r"Mode 44 \texttt{omp\_exact} (serial $\ell$-sweep ceiling)")
    ax.loglog(m44_cores, m44_pa_sp, "o-", color=C["blue"], markersize=7.0, linewidth=2.0,
              label=r"Mode 44 \texttt{parity\_split} (4-color ladder)")

    ax.annotate(
        rf"${m44_pa_sp[1]:.1f}\times$ ($91.2\%$ eff.)",
        xy=(36, m44_pa_sp[1]), xytext=(6.5, 58),
        fontsize=8.0, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.0),
    )
    ax.annotate(
        rf"$\mathbf{{{m44_pa_sp[2]:.1f}\times}}$ ($71.4\%$ eff.)" "\n" r"$4.94\times$ faster than \texttt{omp\_exact}",
        xy=(144, m44_pa_sp[2]), xytext=(10.5, 130),
        fontsize=8.0, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.1),
    )
    ax.annotate(
        rf"${m44_ex_sp[2]:.1f}\times$",
        xy=(144, m44_ex_sp[2]), xytext=(75, 8.5),
        fontsize=8.0, color=C["orange"],
        arrowprops=dict(arrowstyle="->", color=C["orange"], lw=1.0),
    )

    ax.set_xlim(0.85, 220)
    ax.set_ylim(0.85, 260)
    ax.set_xticks([1, 10, 36, 144])
    ax.set_xticklabels(["1", "10", "36\n(1 NUMA)", "144\n(4 NUMA)"])
    ax.set_xlabel(r"LX2 compute cores $P$ (\texttt{cn12286}, $N_r=1500, L=24 \Rightarrow 576$ channels)")
    ax.set_ylabel(r"Measured speedup $S(P)$ vs.\ 1 core")
    ax.set_title(r"\textbf{(c)} Live LineShine Mode 44 (Circular) Scaling ($>100\times$)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.4)
    ax.text(
        0.03, 0.96,
        (rf"Rabi exactness on \texttt{{cn12286}}:" "\n"
         rf"$\max|\Delta\Psi_{{\mathrm{{omp-ser}}}}| = 0.0$" "\n"
         rf"$\max|1-N| = {m44_rabi['max_unitarity_drift']/1e-13:.2f}\!\times\!10^{{-13}}$"),
        transform=ax.transAxes, va="top", ha="left", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (d) Real /home/share Cross-Node MPI-IO Checkpoint Resume (16 -> 32 Ranks)
    # ------------------------------------------------------------------
    inner_d = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1, 1], height_ratios=[2.0, 1.0], hspace=0.10
    )
    ax_d1 = fig.add_subplot(inner_d[0])
    ax_d2 = fig.add_subplot(inner_d[1], sharex=ax_d1)

    t_ck = ck_ref["t"]
    t_handoff = 20 * 0.04
    scale_a = 1e4
    ax_d1.axvline(t_handoff, color=C["red"], linestyle=":", linewidth=1.25,
                  label=r"MPI-IO checkpoint handoff (step 20: 1N 16r $\to$ 2N 32r)")
    ax_d1.plot(t_ck, ck_ref["acc_z"] * scale_a, "-", color=C["blue"], linewidth=2.2,
               label=r"Uninterrupted 1-node (16 ranks = 576c)")
    ax_d1.plot(ck_res["t"], ck_res["acc_z"] * scale_a, "--", color=C["orange"], linewidth=1.6,
               label=r"Resumed on 2 nodes (32 ranks = 1,152c)")
    ax_d1.set_ylabel(r"$a_z(t)$ ($10^{-4}\;\mathrm{a.u.}$)")
    ax_d1.set_title(r"\textbf{(d)} Live \texttt{/home/share} 1N (16r) $\to$ 2N (32r) Checkpoint Audit")
    ax_d1.tick_params(labelbottom=False)
    a_min = float(np.min(ck_ref["acc_z"] * scale_a))
    a_max = float(np.max(ck_ref["acc_z"] * scale_a))
    a_span = max(a_max - a_min, 1e-3)
    ax_d1.set_ylim(a_min - 0.16 * a_span, a_max + 1.15 * a_span)
    ax_d1.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.0)

    da = np.maximum(np.abs(ck_res["acc_z"] - ck_ref["acc_z"]), 1e-20)
    ax_d2.semilogy(t_ck, da, "o-", color=C["green"], markersize=3.2, linewidth=1.3,
                   label=r"$|a_z^{\mathrm{resumed(32r)}} - a_z^{\mathrm{ref(16r)}}|$")
    ax_d2.axvline(t_handoff, color=C["red"], linestyle=":", linewidth=1.15)
    ax_d2.set_xlim(0.0, float(t_ck[-1]))
    ax_d2.set_ylim(5e-21, 1e-14)
    ax_d2.set_yticks([1e-20, 1e-17, 1e-14])
    ax_d2.set_xlabel(r"Evolution time $t$ (a.u.)")
    ax_d2.set_ylabel(r"$|\Delta a_z(t)|$")
    ax_d2.text(
        0.98, 0.88,
        (rf"$|\Delta E|={ck_audit['energy_diff']/1e-16:.2f}\!\times\!10^{{-16}}$, "
         rf"$\max|\Delta N|={ck_audit['norm_diff_max']/1e-15:.2f}\!\times\!10^{{-15}}$, "
         rf"$\max|\Delta a_z|={ck_audit['acc_z_diff_max']/1e-19:.2f}\!\times\!10^{{-19}}$"),
        transform=ax_d2.transAxes, ha="right", va="top", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    fig.subplots_adjust(left=0.075, right=0.945, top=0.945, bottom=0.075)
    pdf_path = FIGS / "fig8_lineshine_1152c_3d_helium_and_bonus.pdf"
    png_path = FIGS / "fig8_lineshine_1152c_3d_helium_and_bonus.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


if __name__ == "__main__":
    main()
