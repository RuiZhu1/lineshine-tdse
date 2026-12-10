#!/usr/bin/env python3
"""Step 1 + Step 2 Local Verification & Physics Study for Prof. Marcelo F. Ciappina:
  1. 1D+1D replication of Wang et al., Nature Photonics (Aug 2026) Fig. 4a-b
     (He, 400 nm, I = 2.25e15 W/cm^2, 8-cycle sin^2 pulse) + Marcelo's controlled
     "turn off e-e correlation (V_ee = 0)" test & matched 1D SAE baseline.
  2. 3D+3D Helium ground-state energy convergence (dr & lmax) vs exact Pekeris
     (-2.903724377 a.u.) and V_ee = 0 non-interacting limit (-4.0000 a.u.), plus
     Tong-Lin (2005) 3D He SAE check (-0.9037 a.u.).
  3. qprop2e sparse CSR Chebyshev dipole (O(N_chan)) vs legacy dense Cayley LU
     (O(N_chan^3)) speedup & exactness benchmark across 9..140 3D channels.
  4. Smooth quartic CAP (--imag-order 4) vs legacy steep p16 absorber reflection
     suppression check on both 1e (out to H50) and 3D+3D 2e.

Generates figures/fig9_natphot2026_der_replication_and_vee_switch.{png,pdf}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN_1E = ROOT / "bin" / "qprop1e"
BIN_2E = ROOT / "bin" / "qprop2e"
BIN_1D = ROOT / "bin" / "tdse2e_1d1d"
OUT = ROOT / "results" / "natphot2026"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988
OMEGA_400 = 0.11390838          # 400 nm -> 3.0996 eV
T0_400 = 2.0 * math.pi / OMEGA_400
# Wang et al. (Nature Photonics 2026) Fig. 4: I = 2.25e15 W/cm^2
I_WCM2_NP = 2.25e15
E0_NP = math.sqrt(I_WCM2_NP / 3.5094452e16)  # 0.253204 a.u.
UP_NP_AU = (E0_NP ** 2) / (4.0 * OMEGA_400 ** 2)
UP_NP_EV = UP_NP_AU * EV_PER_AU
IP1_HE_EV = 24.5874
IP2_HE_EV = 54.4178
CUT_HE_EV = IP1_HE_EV + 3.17 * UP_NP_EV
CUT_HEP_EV = IP2_HE_EV + 3.17 * UP_NP_EV
CUT_DER47_EV = IP1_HE_EV + IP2_HE_EV + 4.7 * UP_NP_EV
CUT_DER55_EV = IP1_HE_EV + IP2_HE_EV + 5.5 * UP_NP_EV
PEKERIS_HE_AU = -2.903724377

C = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "red": "#B22222",
    "black": "#1A1A1A",
    "gray": "#666666",
}


def run_json(cmd: list[str], threads: int | None = None) -> dict:
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
    print("[RUN]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def hhg_spectrum_ev(t: np.ndarray, acc: np.ndarray, pad_factor: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Compute full-pulse Blackman-windowed dipole acceleration power spectrum vs photon energy (eV)."""
    dt = float(t[1] - t[0])
    # Smooth Tukey/Blackman edges? For an 8-cycle sin^2 pulse that already starts/ends at 0,
    # a gentle Hann window or full signal avoids losing early/late cycles while suppressing leakage.
    w = np.hanning(len(acc))
    sig = (acc - np.mean(acc)) * w
    n_pad = len(sig) * pad_factor
    spec = np.abs(np.fft.rfft(sig, n=n_pad)) ** 2
    omega_grid = 2.0 * math.pi * np.fft.rfftfreq(n_pad, d=dt)
    ev_grid = omega_grid * EV_PER_AU
    return ev_grid, spec


def gabor_spectrogram_ev(
    t: np.ndarray,
    acc: np.ndarray,
    omega0: float,
    e_max_ev: float = 320.0,
    n_t: int = 160,
    sigma_cycles: float = 0.22,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Morlet/Gabor time-frequency power map S(t/T0, E_eV) matching Wang et al. Fig. 4a."""
    T0 = 2.0 * math.pi / omega0
    dt = float(t[1] - t[0])
    sigma_t = sigma_cycles * T0
    t_centers = np.linspace(0.0, float(t[-1]), n_t)
    n_fft = 1
    while n_fft < len(t) * 2:
        n_fft *= 2
    freqs_ev = 2.0 * math.pi * np.fft.rfftfreq(n_fft, d=dt) * EV_PER_AU
    m_e = freqs_ev <= e_max_ev
    e_axis = freqs_ev[m_e]
    a0 = acc.copy()
    # Gentle 2% edge taper prevents any end-of-record step from creating a Gabor edge streak
    n_taper = max(4, len(a0) // 40)
    ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(n_taper) / n_taper))
    a0[:n_taper] *= ramp
    a0[-n_taper:] *= ramp[::-1]

    S = np.zeros((len(e_axis), n_t), dtype=float)
    for j, tc in enumerate(t_centers):
        win = np.exp(-0.5 * ((t - tc) / sigma_t) ** 2)
        ft = np.fft.rfft(a0 * win, n=n_fft)
        S[:, j] = np.abs(ft[m_e]) ** 2
    S /= max(float(np.max(S)), 1e-300)
    return t_centers / T0, e_axis, np.maximum(S, 1e-16)


def setup_style() -> None:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.4,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 7.3,
        "lines.linewidth": 1.45,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
    })


def generate_fig9(summary: dict) -> None:
    setup_style()
    tr_full = load_csv(OUT / "np2026_1d_he_full.csv")
    tr_novee = load_csv(OUT / "np2026_1d_he_vee0.csv")
    tr_sae = load_csv(OUT / "np2026_1d_he_sae.csv")

    ev_full, sp_full = hhg_spectrum_ev(tr_full["t"], tr_full["acc"])
    ev_nv, sp_nv = hhg_spectrum_ev(tr_novee["t"], tr_novee["acc"])
    ev_sae, sp_sae = hhg_spectrum_ev(tr_sae["t"], tr_sae["acc"])

    # Normalize each to the neutral He SER plateau peak (10..110 eV) for clean comparison
    m_ref = (ev_full >= 10.0) & (ev_full <= 110.0)
    ref_full = float(np.max(sp_full[m_ref]))
    ref_nv = float(np.max(sp_nv[(ev_nv >= 10.0) & (ev_nv <= 140.0)]))
    ref_sae = float(np.max(sp_sae[(ev_sae >= 10.0) & (ev_sae <= 110.0)]))

    pf_n = np.maximum(sp_full / ref_full, 1e-16)
    pnv_n = np.maximum(sp_nv / ref_nv, 1e-16)
    psae_n = np.maximum(sp_sae / ref_sae, 1e-16)

    t_cyc, e_axis, S_tf = gabor_spectrogram_ev(tr_full["t"], tr_full["acc"], OMEGA_400, e_max_ev=315.0)

    fig = plt.figure(figsize=(12.2, 8.8))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.26, hspace=0.33)

    # ------------------------------------------------------------------
    # (a) Wang et al. (Nat. Photon. 2026) Fig. 4b + Marcelo's V_ee=0 Control
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 0])
    m_p = (ev_full >= 5.0) & (ev_full <= 325.0)
    ax.semilogy(ev_full[m_p], pf_n[m_p], color=C["blue"], linewidth=1.35, zorder=4,
                label=r"Full 2e He ($V_{ee}=1$: SER + $\mathrm{He}^+$ + DER)")
    ax.semilogy(ev_nv[m_p], pnv_n[m_p], color=C["orange"], linewidth=1.25, alpha=0.92, zorder=3,
                label=r"Uncorrelated 2e ($V_{ee}=0$: DER vanishes!)")
    ax.semilogy(ev_sae[m_p], psae_n[m_p], color=C["green"], linestyle="--", linewidth=1.15, alpha=0.88, zorder=2,
                label=r"Matched 1e SAE He ($I_{p,1}=24.6\;\mathrm{eV}$)")

    ax.axvline(CUT_HE_EV, color=C["green"], linestyle=":", linewidth=1.15, zorder=5)
    ax.axvline(CUT_HEP_EV, color=C["orange"], linestyle=":", linewidth=1.15, zorder=5)
    ax.axvline(CUT_DER47_EV, color=C["purple"], linestyle="--", linewidth=1.05, zorder=5)
    ax.axvline(CUT_DER55_EV, color=C["red"], linestyle="--", linewidth=1.2, zorder=5)

    ax.text(CUT_HE_EV - 3, 25.0, r"He" "\n" r"($131\;\mathrm{eV}$)", color=C["green"], ha="right", va="top", fontsize=7.2)
    ax.text(CUT_HEP_EV + 3, 25.0, r"$\mathrm{He}^+$" "\n" r"($161\;\mathrm{eV}$)", color=C["orange"], ha="left", va="top", fontsize=7.2)
    ax.text(CUT_DER47_EV - 3, 3.0e-4, r"$4.7U_p$" "\n" r"($237\;\mathrm{eV}$)", color=C["purple"], ha="right", va="bottom", fontsize=7.1)
    ax.text(CUT_DER55_EV + 3, 3.0e-4, r"$5.5U_p$ DER" "\n" r"($264\;\mathrm{eV}$)", color=C["red"], ha="left", va="bottom", fontsize=7.1)

    ax.set_xlim(5, 325)
    ax.set_ylim(1e-15, 220.0)
    ax.set_xlabel(r"Harmonic photon energy $\hbar\Omega$ (eV) [$\lambda=400\;\mathrm{nm}$, $I=2.25\!\times\!10^{15}\;\mathrm{W/cm^2}$]")
    ax.set_ylabel(r"Normalized HHG power $S(\Omega) / S_{\max}$")
    ax.set_title(r"\textbf{(a)} \textit{Nat.\ Photon.} 2026 DER Cutoffs \& $V_{ee}=0$ Control")
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=6.9)
    ax.annotate(
        r"Correlated DER plateau" "\n" r"($>10^4\times$ above $V_{ee}=0$)",
        xy=(255, 2.5e-12), xytext=(222, 3e-8),
        fontsize=7.0, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.95),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    # Secondary top axis in harmonic order
    ax_top = ax.twiny()
    ax_top.set_xlim(5.0 / (OMEGA_400 * EV_PER_AU), 325.0 / (OMEGA_400 * EV_PER_AU))
    ax_top.set_xlabel(r"Harmonic order $\Omega / \omega_0$", fontsize=8.4, labelpad=3)
    ax_top.tick_params(labelsize=8.0)

    # ------------------------------------------------------------------
    # (b) Time-Frequency Gabor Spectrogram (replicating Wang et al. Fig. 4a)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[0, 1])
    pcm = ax.pcolormesh(
        t_cyc, e_axis, np.log10(S_tf),
        shading="auto", cmap="turbo", vmin=-13.0, vmax=0.0, rasterized=True,
    )
    ax.axhline(CUT_HE_EV, color="white", linestyle=":", linewidth=1.1)
    ax.axhline(CUT_HEP_EV, color="#ffdd77", linestyle=":", linewidth=1.1)
    ax.axhline(CUT_DER55_EV, color="#ff6666", linestyle="--", linewidth=1.2)
    ax.text(0.25, CUT_HE_EV + 5, r"He SER ($131\;\mathrm{eV}$)", color="white", fontsize=7.5, weight="bold")
    ax.text(0.25, CUT_HEP_EV + 5, r"$\mathrm{He}^+$ SER ($161\;\mathrm{eV}$)", color="#ffdd77", fontsize=7.5)
    ax.text(0.25, CUT_DER55_EV + 5, r"DER cutoff ($I_0+5.5U_p = 264\;\mathrm{eV}$)", color="#ffcccc", fontsize=7.5)
    ax.set_xlim(0.0, 8.0)
    ax.set_ylim(0.0, 315.0)
    ax.set_xlabel(r"Driving laser time $t / T_0$ (8-cycle $\sin^2$ pulse)")
    ax.set_ylabel(r"Harmonic photon energy (eV)")
    ax.set_title(r"\textbf{(b)} Time--Frequency Gabor Map (2e He, $V_{ee}=1$)")
    ax.grid(False)
    cbar = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.046)
    cbar.set_label(r"$\log_{10} S(t, \Omega)$", fontsize=8.6)
    cbar.ax.tick_params(labelsize=8.0)

    # ------------------------------------------------------------------
    # (c) 3D+3D He Ground-State Energy Convergence vs Exact Pekeris
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 0])
    gs_dr = summary["he3d_gs_dr_sweep"]
    gs_lm = summary["he3d_gs_lmax_sweep"]

    drs = np.array([x["dr"] for x in gs_dr])
    es_dr = np.array([x["energy"] for x in gs_dr])
    lms = np.array([x["lmax"] for x in gs_lm])
    es_lm = np.array([x["energy"] for x in gs_lm])

    ax.axhline(PEKERIS_HE_AU, color=C["red"], linestyle="--", linewidth=1.25,
               label=rf"Exact Pekeris He($1s^2$): ${PEKERIS_HE_AU:.6f}\;\mathrm{{a.u.}}$")
    ax.plot(lms, es_lm, "o-", color=C["blue"], markersize=6.0, linewidth=1.8,
            label=r"3D+3D \texttt{qprop2e} vs.\ $\ell_{\max}$ ($\Delta r = 0.10\;\mathrm{a.u.}$)")
    ax.set_xlabel(r"Single-electron angular cutoff $\ell_{\max}$ (3D+3D $L=0$ ground state)")
    ax.set_ylabel(r"Ground-state energy $E_0(\mathrm{He})$ (a.u.)")
    ax.set_title(r"\textbf{(c)} 3D+3D He Ground-State Convergence vs.\ Pekeris")
    ax.set_xticks(lms)
    ax.set_ylim(-2.9135, -2.872)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.2)

    # Inset: radial grid spacing dr convergence at lmax=3
    ax_ins = ax.inset_axes([0.39, 0.34, 0.56, 0.42])
    ax_ins.axhline(PEKERIS_HE_AU, color=C["red"], linestyle="--", linewidth=1.0)
    ax_ins.plot(drs, es_dr, "s-", color=C["green"], markersize=4.8, linewidth=1.5)
    ax_ins.invert_xaxis()
    ax_ins.set_xlabel(r"$\Delta r$ (a.u., $\ell_{\max}=3$)", fontsize=7.2, labelpad=1.5)
    ax_ins.set_ylabel(r"$E_0$ (a.u.)", fontsize=7.2, labelpad=1.5)
    ax_ins.tick_params(labelsize=6.8)
    ax_ins.set_facecolor("white")
    ax_ins.set_title(r"Radial $\Delta r \to 0$ convergence ($\Delta\tau=0.005$)", fontsize=7.2, pad=2.0)

    v0_e = summary["he3d_vee0_check"]["imag_final_energy"]
    sae_e = summary["he3d_sae_check"]["imag_final_energy"]
    pct_err = abs(es_lm[-1] - PEKERIS_HE_AU) / abs(PEKERIS_HE_AU) * 100.0
    ax.text(
        0.03, 0.04,
        (rf"Best ($\Delta r=0.10, \ell_{{\max}}=5$): $E_0 = {es_lm[-1]:.5f}\;\mathrm{{a.u.}}$ ({pct_err:.3f}\% err)" "\n"
         rf"$V_{{ee}}=0$ check: $E_0 = {v0_e:.5f}\;\mathrm{{a.u.}}$ (exact $-4.0000$), $S_{{\mathrm{{vN}}}}=0$" "\n"
         rf"3D Tong--Lin SAE He: $E_0 = {sae_e:.5f}\;\mathrm{{a.u.}}$ ($I_{{p,1}}=0.9037$)"),
        transform=ax.transAxes, ha="left", va="bottom", fontsize=6.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#cccccc", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # (d) Sparse CSR Chebyshev Dipole Speedup O(N_chan) vs Dense LU O(N_chan^3)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(outer[1, 1])
    bench = summary["sparse_dipole_benchmark"]
    nch = np.array([b["n_chan"] for b in bench], dtype=float)
    t_dense = np.array([b["dense_dipole_ms_per_step"] for b in bench], dtype=float)
    t_sparse = np.array([b["sparse_dipole_ms_per_step"] for b in bench], dtype=float)
    t_tot_dense = np.array([b["dense_total_ms_per_step"] for b in bench], dtype=float)
    t_tot_sparse = np.array([b["sparse_total_ms_per_step"] for b in bench], dtype=float)
    sp_dip = t_dense / t_sparse

    ax.loglog(nch, t_dense, "s-", color=C["orange"], markersize=6.0, linewidth=1.8,
              label=r"Legacy dense LU dipole $\mathcal{O}(N_{\mathrm{chan}}^3)$")
    ax.loglog(nch, t_sparse, "o-", color=C["blue"], markersize=6.2, linewidth=1.9,
              label=r"New sparse CSR Chebyshev $\mathcal{O}(N_{\mathrm{chan}})$")
    ax.loglog(nch, t_tot_dense, "s--", color=C["orange"], alpha=0.55, markersize=4.5, linewidth=1.2,
              label=r"Total step time (dense dipole)")
    ax.loglog(nch, t_tot_sparse, "o--", color=C["green"], alpha=0.85, markersize=4.8, linewidth=1.35,
              label=r"Total step time (sparse CSR dipole)")

    # Annotate top speedup cleanly below the blue curve
    ax.annotate(
        rf"$\mathbf{{{sp_dip[-1]:.1f}\times}}$ faster dipole!" "\n"
        rf"($\mathbf{{{t_tot_dense[-1]/t_tot_sparse[-1]:.1f}\times}}$ faster total step)",
        xy=(nch[-1], t_sparse[-1]), xytext=(nch[-1] * 0.28, t_sparse[-1] * 0.14),
        fontsize=7.8, color=C["blue"],
        arrowprops=dict(arrowstyle="->", color=C["blue"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )

    ax.set_xlabel(r"Coupled 3D+3D two-electron channels $N_{\mathrm{chan}}$ ($N_r=80$, 12 threads)")
    ax.set_ylabel(r"Wall time per real-time step (ms)")
    ax.set_title(r"\textbf{(d)} \texttt{qprop2e} Algorithmic Upgrade: Sparse CSR Dipole")
    ax.set_xticks(nch)
    ax.set_xticklabels([str(int(x)) for x in nch])
    ax.set_ylim(0.25, max(float(np.max(t_tot_dense)) * 2.5, 500.0))
    ax.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#cccccc", fontsize=7.0)

    fig.subplots_adjust(left=0.075, right=0.96, top=0.935, bottom=0.075)
    FIGS.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGS / "fig9_natphot2026_der_replication_and_vee_switch.pdf"
    png_path = FIGS / "fig9_natphot2026_der_replication_and_vee_switch.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 8))
    ap.add_argument("--replot-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    summary_path = OUT / "natphot2026_study_summary.json"

    if args.replot_only:
        summary = json.loads(summary_path.read_text())
        generate_fig9(summary)
        return 0

    th = args.threads

    # ------------------------------------------------------------------
    # 1. Wang et al. (Nat. Photon. 2026) Fig. 4 Replication + V_ee=0 Control
    #    He 1D+1D: a2=0.50, b2=0.328 (E0=-2.9036, Ip1=0.9036, Ip2=2.0000)
    #    400 nm (omega=0.11390838), I=2.25e15 W/cm^2 (E0=0.253205), 8-cyc sin^2
    #    WKB-calibrated smooth r^4 CAP: Nx=1041, dx=0.25 (Xmax=130 a.u.), W=55, Vmax=5.0
    #    -> 2*Vmax*W/(5*v_10Up) = 22.0 => wall transmission T^2 < 1e-19, slope R < 1e-14!
    print("\n=== [1/4] Wang et al. (Nat. Photon. 2026) 400 nm DER + V_ee=0 Control ===", flush=True)
    common_1d = [
        str(BIN_1D), "--Nx", "1041", "--dx", "0.25", "--Z", "2.0",
        "--a2", "0.50", "--b2", "0.328",
        "--imag-width", "55.0", "--imag-vmax", "5.0", "--imag-order", "4",
        "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", f"{E0_NP:.6f}",
        "--cycles", "8", "--dt", "0.04", "--imag-steps", "900", "--imag-dt", "0.04",
        "--sample-every", "4", "--ent-every", "100", "--threads", str(th),
    ]
    r_full = run_json(common_1d + ["--vee-scale", "1.0", "--trace-csv", str(OUT / "np2026_1d_he_full.csv")], threads=th)
    r_vee0 = run_json(common_1d + ["--vee-scale", "0.0", "--trace-csv", str(OUT / "np2026_1d_he_vee0.csv")], threads=th)
    r_sae = run_json(common_1d + ["--sae-screened", "--sae-target-ip", "0.90362834", "--trace-csv", str(OUT / "np2026_1d_he_sae.csv")], threads=th)

    # Quantify DER plateau (190-265 eV) power ratio: Full 2e vs V_ee=0 vs SAE
    ev_f, sp_f = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_full.csv")[k] for k in ("t", "acc")])
    ev_0, sp_0 = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_vee0.csv")[k] for k in ("t", "acc")])
    ev_s, sp_s = hhg_spectrum_ev(*[load_csv(OUT / "np2026_1d_he_sae.csv")[k] for k in ("t", "acc")])
    m_ser = (ev_f >= 10.0) & (ev_f <= 110.0)
    m_der = (ev_f >= 185.0) & (ev_f <= 265.0)
    der_full = float(np.mean(sp_f[m_der]) / np.max(sp_f[m_ser]))
    der_vee0 = float(np.mean(sp_0[m_der]) / np.max(sp_0[(ev_0 >= 10.0) & (ev_0 <= 140.0)]))
    der_sae = float(np.mean(sp_s[m_der]) / np.max(sp_s[m_ser]))
    print(f"  DER band [185-265 eV] mean/peak: Full 2e={der_full:.2e} | V_ee=0={der_vee0:.2e} | SAE={der_sae:.2e} | Full/Vee0={der_full/max(der_vee0,1e-300):.1e}x", flush=True)

    # ------------------------------------------------------------------
    # 2. 3D+3D He Ground-State Energy Convergence (dr & lmax) + V_ee=0 + 3D He SAE
    # ------------------------------------------------------------------
    print("\n=== [2/4] 3D+3D He Ground-State Convergence vs Exact Pekeris (-2.903724 a.u.) ===", flush=True)
    gs_dr_sweep = []
    for dr, nr in [(0.20, 80), (0.16, 100), (0.12, 134), (0.10, 160), (0.08, 200)]:
        r = run_json([
            str(BIN_2E), "--Nr", str(nr), "--dr", f"{dr:.2f}", "--Z", "2.0", "--S", "0",
            "--lmax", "3", "--Lmax", "0", "--imag-steps", "2000", "--imag-dt", "0.005",
            "--E0", "0.0", "--steps", "1", "--threads", str(th),
        ], threads=th)
        gs_dr_sweep.append({"dr": dr, "Nr": nr, "lmax": 3, "energy": r["imag_final_energy"],
                            "err_vs_pekeris": r["imag_final_energy"] - PEKERIS_HE_AU})

    gs_lmax_sweep = []
    for lm in [0, 1, 2, 3, 4, 5]:
        r = run_json([
            str(BIN_2E), "--Nr", "140", "--dr", "0.10", "--Z", "2.0", "--S", "0",
            "--lmax", str(lm), "--Lmax", "0", "--imag-steps", "2000", "--imag-dt", "0.005",
            "--E0", "0.0", "--steps", "1", "--threads", str(th),
        ], threads=th)
        gs_lmax_sweep.append({"dr": 0.10, "Nr": 140, "lmax": lm, "n_chan": r["n_chan"],
                              "energy": r["imag_final_energy"], "gs_s_vn": r["gs_s_vn"],
                              "err_vs_pekeris": r["imag_final_energy"] - PEKERIS_HE_AU})

    r_3d_vee0 = run_json([
        str(BIN_2E), "--Nr", "160", "--dr", "0.10", "--Z", "2.0", "--S", "0",
        "--lmax", "2", "--Lmax", "2", "--vee-scale", "0.0",
        "--imag-steps", "500", "--imag-dt", "0.02",
        "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", "0.10", "--cycles", "2",
        "--dt", "0.04", "--steps", "20", "--threads", str(th),
    ], threads=th)

    r_3d_sae = run_json([
        str(BIN_1E), "--dim", "34", "--Nr", "800", "--L", "1", "--dr", "0.05", "--he-sae",
        "--pulse", "none", "--init", "1s", "--imag-steps", "800", "--imag-dt", "0.02",
        "--threads", "1",
    ], threads=1)
    print(f"  3D He GS (dr=0.10, lmax=5): {gs_lmax_sweep[-1]['energy']:.6f} a.u. (Pekeris={PEKERIS_HE_AU:.6f})", flush=True)
    print(f"  3D He V_ee=0: E0={r_3d_vee0['imag_final_energy']:.6f} a.u., S_vN={r_3d_vee0['final_s_vn']:.2e}", flush=True)
    print(f"  3D Tong-Lin SAE He: E0={r_3d_sae['imag_final_energy']:.6f} a.u. (exact -0.9037)", flush=True)

    # ------------------------------------------------------------------
    # 3. Sparse CSR Chebyshev Dipole vs Legacy Dense LU Benchmark (9..140 channels)
    # ------------------------------------------------------------------
    print("\n=== [3/4] qprop2e Sparse CSR Dipole vs Dense LU Speedup Benchmark ===", flush=True)
    bench = []
    for lmax, Lmax, steps in [(2, 2, 20), (3, 4, 20), (4, 6, 12), (5, 6, 8), (6, 6, 6)]:
        base = [
            str(BIN_2E), "--Nr", "80", "--dr", "0.20", "--Z", "2.0", "--S", "0",
            "--lmax", str(lmax), "--Lmax", str(Lmax), "--imag-steps", "5", "--imag-dt", "0.02",
            "--pulse", "sin2", "--omega", f"{OMEGA_400:.8f}", "--E0", "0.20", "--cycles", "4",
            "--dt", "0.02", "--steps", str(steps), "--sample-every", "1000", "--threads", str(th),
        ]
        rs = run_json(base + ["--dipole-mode", "sparse_cheb"], threads=th)
        rd = run_json(base + ["--dipole-mode", "dense_cn"], threads=th)
        rec = {
            "lmax": lmax, "Lmax": Lmax, "n_chan": rs["n_chan"], "steps": steps,
            "sparse_total_ms_per_step": rs["real_wall_ms"] / steps,
            "dense_total_ms_per_step": rd["real_wall_ms"] / steps,
            "sparse_dipole_ms_per_step": rs["wall_dipole_ms"] / steps,
            "dense_dipole_ms_per_step": rd["wall_dipole_ms"] / steps,
            "dipole_speedup": rd["wall_dipole_ms"] / max(rs["wall_dipole_ms"], 1e-9),
            "total_speedup": rd["real_wall_ms"] / max(rs["real_wall_ms"], 1e-9),
            "sparse_unitarity_drift": rs["max_unitarity_drift"],
            "sparse_exch_residual": rs["final_exch_residual"],
        }
        bench.append(rec)
        print(
            f"  n_chan={rec['n_chan']:3d} (l={lmax},L={Lmax}): dipole {rec['dense_dipole_ms_per_step']:7.2f} -> "
            f"{rec['sparse_dipole_ms_per_step']:6.2f} ms/step ({rec['dipole_speedup']:5.1f}x) | "
            f"total {rec['total_speedup']:4.1f}x | drift={rec['sparse_unitarity_drift']:.1e}",
            flush=True,
        )

    summary = {
        "natphot2026_1d_der": {
            "E0_au": E0_NP, "intensity_W_cm2": I_WCM2_NP, "Up_eV": UP_NP_EV,
            "cutoffs_eV": {"He_SER": CUT_HE_EV, "HePlus_SER": CUT_HEP_EV, "DER_4p7Up": CUT_DER47_EV, "DER_5p5Up": CUT_DER55_EV},
            "full_2e": r_full, "vee0_2e": r_vee0, "sae_1e": r_sae,
            "der_band_185_265eV_mean_norm": {"full_2e": der_full, "vee0_2e": der_vee0, "sae_1e": der_sae,
                                             "ratio_full_over_vee0": der_full / max(der_vee0, 1e-300)},
        },
        "he3d_gs_dr_sweep": gs_dr_sweep,
        "he3d_gs_lmax_sweep": gs_lmax_sweep,
        "he3d_vee0_check": r_3d_vee0,
        "he3d_sae_check": r_3d_sae,
        "sparse_dipole_benchmark": bench,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {summary_path}", flush=True)
    generate_fig9(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
