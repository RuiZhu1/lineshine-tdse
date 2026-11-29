#!/usr/bin/env python3
"""Generate publication-quality validation, parallel scaling, and 2e Helium figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "lines.linewidth": 1.6,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


COLORS = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "cyan": "#56B4E9",
    "black": "#1A1A1A",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = FIGS / f"{stem}.pdf"
    png_path = FIGS / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


def make_fig1(ver: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)

    # (a) H(1s) imaginary-time convergence vs BK2006
    ax = axes[0, 0]
    curve = ver["test_1"]["convergence_curve"]
    steps = np.array([c["imag_steps"] for c in curve], dtype=float)
    energies = np.array([c["energy"] for c in curve], dtype=float)
    ref = ver["test_1"]["bk2006_ref"]
    err = np.maximum(np.abs(energies - ref), 1e-16)
    ax.semilogy(steps, err, "o-", color=COLORS["blue"], markersize=5.5,
                label=r"$|\mathcal{E}(N_{\tau}) - \mathcal{E}_{\mathrm{BK2006}}|$")
    ax.axhline(1e-12, color=COLORS["black"], linestyle=":", linewidth=1.0, label=r"Verification threshold ($10^{-12}$)")
    ax.set_xlabel(r"Imaginary-time steps $N_{\tau}$ ($\Delta\tau = 0.05\;\mathrm{a.u.}$)")
    ax.set_ylabel(r"Energy residual $|\Delta\mathcal{E}|$ (a.u.)")
    ax.set_title(r"\textbf{(a)} $\mathrm{H}(1s)$ Numerov + Kato Cusp Relaxation")
    ax.set_ylim(3e-17, 5.0)
    ax.text(0.05, 0.14,
            rf"$\mathcal{{E}}_{{2000}} = {ver['test_1']['energy_2000']:.14f}$" "\n"
            rf"$|\Delta\mathcal{{E}}| = {ver['test_1']['abs_error_vs_bk2006']:.2e}\;\mathrm{{a.u.}}$",
            transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", frameon=True)

    # (b) Mode 44 Circularly Polarized Rabi Flopping
    ax = axes[0, 1]
    rabi = np.genfromtxt(RES / "rabi_44_trace.csv", delimiter=",", names=True)
    omega_r = ver["test_3"]["omega_r"]
    t_cycles = rabi["t"] * omega_r / (2.0 * np.pi)
    p_ana = np.cos(0.5 * omega_r * rabi["t"]) ** 2
    ax.plot(t_cycles[::3], p_ana[::3], "o", color=COLORS["orange"], markersize=4.0, alpha=0.85,
            label=r"Exact two-level $\cos^2(\Omega_{\mathrm{R}} t / 2)$")
    ax.plot(t_cycles, rabi["p_init"], "-", color=COLORS["blue"], linewidth=1.6,
            label=r"TDSE Mode 44 (\texttt{omp\_exact}, 8 threads)")
    ax.set_xlabel(r"Normalized Rabi cycles $\Omega_{\mathrm{R}} t / (2\pi)$")
    ax.set_ylabel(r"Ground-state survival $P_{1s}(t)$")
    ax.set_title(r"\textbf{(b)} Mode 44 Circular Rabi Flopping ($1s \leftrightarrow 2p_{-1}$)")
    ax.set_ylim(-0.04, 1.08)
    ax.text(0.05, 0.08,
            rf"$\Omega_{{\mathrm{{R}}}} = \frac{{256}}{{243}}\hat E = {omega_r:.3e}$" "\n"
            rf"$\max|\Delta\Psi_{{\mathrm{{omp-ser}}}}| = {ver['test_3']['omp_vs_serial_max_abs_psi']:.1e}$",
            transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", frameon=True)

    # (c) Mode 34 800 nm HHG Spectrum
    ax = axes[1, 0]
    spec = np.genfromtxt(RES / "hhg_1e_spectrum.csv", delimiter=",", names=True)
    p_norm = spec["power"] / max(1e-30, float(np.max(spec["power"])))
    ax.semilogy(spec["harmonic_order"], np.maximum(p_norm, 1e-13), color=COLORS["blue"], linewidth=1.2)
    c_ord = ver["test_4"]["cutoff_harmonic_order"]
    ax.axvline(c_ord, color=COLORS["orange"], linestyle="--", linewidth=1.4,
               label=rf"Cutoff $I_p + 3.17 U_p = {c_ord:.1f}\omega_0$")
    ax.set_xlim(0.5, 39.0)
    ax.set_ylim(1e-12, 2.0)
    ax.set_xticks([1, 5, 9, 13, 17, 21, 25, 29, 33, 37])
    ax.set_xlabel(r"Harmonic order $\Omega / \omega_0$ ($\lambda = 800\;\mathrm{nm}$)")
    ax.set_ylabel(r"Normalized $|\langle \ddot d_\Omega\rangle|^2$")
    ax.set_title(r"\textbf{(c)} Mode 34 Strong-Field HHG Spectrum ($10^{14}\;\mathrm{W/cm^2}$)")
    ax.text(0.56, 0.72,
            rf"Odd/Even: ${ver['test_4']['odd_even_ratio']:.0f}\times$" "\n"
            rf"Cutoff drop: ${ver['test_4']['plateau_to_postcutoff_drop']:.1e}\times$",
            transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", frameon=True)

    # (d) Parity-split O(dt^2) convergence + exact MPI halo verification
    ax = axes[1, 1]
    dts = np.array([d["dt"] for d in ver["test_2"]["dt_convergence"]], dtype=float)
    l2_errs = np.array([d["l2_rel_psi"] for d in ver["test_2"]["dt_convergence"]], dtype=float)
    acc_errs = np.array([d["acc_diff"] for d in ver["test_2"]["dt_convergence"]], dtype=float)
    ax.loglog(dts, l2_errs, "s-", color=COLORS["blue"], label=r"$\|\Psi_{\mathrm{parity}} - \Psi_{\mathrm{serial}}\|_{2}$")
    ax.loglog(dts, acc_errs, "^--", color=COLORS["green"], label=r"$|\Delta \langle\ddot z(T)\rangle|$")
    # O(dt^2) reference slope
    ref_line = l2_errs[1] * (dts / dts[1]) ** 2 * 1.6
    ax.loglog(dts, ref_line, ":", color=COLORS["black"], linewidth=1.2, label=r"Reference $\mathcal{O}(\Delta t^2)$ slope")
    ax.set_xlabel(r"Time step $\Delta t$ (a.u.)")
    ax.set_ylabel(r"Splitting deviation vs. serial Eq. (43)")
    ax.set_title(r"\textbf{(d)} Parity-Split Convergence \& MPI Domain Check")
    ax.text(0.05, 0.68,
            rf"\texttt{{omp\_exact}} $|\Delta\Psi| = {ver['test_2']['omp_exact_max_abs_psi']:.1e}$" "\n"
            rf"4-rank halo $|\Delta E| = {ver['test_2']['mpi_emulation_energy_diff']:.1e}$",
            transform=ax.transAxes, fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="lower right", frameon=True)

    save_fig(fig, "fig1_phase1_qprop1e_validation")


def make_fig2(bench: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), constrained_layout=True)

    ps = np.array(bench["thread_counts"], dtype=float)
    sp_34 = np.array([r["speedup"] for r in bench["strong_1e_mode34_parity"]], dtype=float)
    sp_44_p = np.array([r["speedup"] for r in bench["strong_1e_mode44_parity"]], dtype=float)
    sp_44_e = np.array([r["speedup"] for r in bench["strong_1e_mode44_omp_exact"]], dtype=float)
    sp_2e = np.array([r["speedup"] for r in bench["strong_2e_3d_qprop2e"]], dtype=float)
    sp_34_exact = np.array([r["speedup_vs_parity_p1"] for r in bench["strong_1e_mode34_omp_exact"]], dtype=float)
    ps_34_exact = np.array([r["threads"] for r in bench["strong_1e_mode34_omp_exact"]], dtype=float)

    # (a) Strong Scaling Speedup on 12C / 20T Host
    ax = axes[0]
    ax.plot([1, 12], [1, 12], "--", color="#888888", linewidth=1.1, label=r"Ideal physical-core scaling ($1:1$)")
    ax.axvline(12, color=COLORS["black"], linestyle=":", linewidth=1.0, label=r"12 physical cores (8P+4E)")
    ax.plot(ps, sp_34, "o-", color=COLORS["blue"], label=r"1e Mode 34 Parity-Split ($L=400$)")
    ax.plot(ps, sp_44_p, "s-", color=COLORS["green"], label=r"1e Mode 44 Parity-Split ($L^2=576$)")
    ax.plot(ps, sp_44_e, "d--", color=COLORS["cyan"], alpha=0.85, label=r"1e Mode 44 Exact Order")
    ax.plot(ps, sp_2e, "^-", color=COLORS["orange"], label=r"2e 3D+3D ADI (\texttt{qprop2e}, 11 ch)")
    ax.plot(ps_34_exact, sp_34_exact, "x:", color=COLORS["purple"], label=r"1e Mode 34 Exact (serial $\ell$)")
    ax.set_xlabel(r"OpenMP threads $P$")
    ax.set_ylabel(r"Measured wall-clock speedup $T_1 / T_P$")
    ax.set_title(r"\textbf{(a)} Strong Scaling on 12C/20T i7-12700")
    ax.set_xticks([1, 2, 4, 8, 12, 16, 20])
    ax.set_xlim(0.5, 20.8)
    max_sp = float(max(np.max(sp_34), np.max(sp_44_p), np.max(sp_2e), 12.0))
    ax.set_ylim(0.0, max(14.5, max_sp * 1.15))
    ax.legend(loc="upper left", fontsize=7.5, frameon=True)

    # (b) Weak Scaling Throughput
    ax = axes[1]
    weak = bench["weak_1e_mode34_parity"]
    pw = np.array([r["threads"] for r in weak], dtype=float)
    mupd = np.array([r["mupdates_per_s"] for r in weak], dtype=float)
    weff = np.array([100.0 * r["weak_efficiency"] for r in weak], dtype=float)
    ax.bar(pw, mupd, width=1.1, color=COLORS["blue"], alpha=0.85, label=r"Throughput (M updates / s)")
    ax.set_xlabel(r"OpenMP threads $P$ ($L = 32 P$, $N_r = 2000$)")
    ax.set_ylabel(r"Grid-channel throughput (M updates/s)", color=COLORS["blue"])
    ax.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax.set_xticks([1, 2, 4, 8, 12, 16, 20])
    ax2 = ax.twinx()
    ax2.plot(pw, weff, "o-", color=COLORS["orange"], linewidth=1.7, label=r"Weak efficiency (\%)")
    ax2.set_ylabel(r"Weak parallel efficiency (\%)", color=COLORS["orange"])
    ax2.tick_params(axis="y", labelcolor=COLORS["orange"])
    ax2.set_ylim(0.0, 115.0)
    ax2.grid(False)
    ax.set_title(r"\textbf{(b)} Weak Scaling Throughput (\texttt{parity\_split})")

    # (c) Modeled LineShine 304-Core Armv9 Node Scaling Projections
    ax = axes[2]
    proj = bench["lineshine_projections_modeled"]
    med = proj["scenario_medium_2e"]["nodes"]
    hero = proj["scenario_hero_2e"]["nodes"]
    ncores = np.array([r["cores"] for r in med], dtype=float)
    med_h = np.array([r["wall_hours"] for r in med], dtype=float)
    hero_h = np.array([r["wall_hours"] for r in hero], dtype=float)
    ax.loglog(ncores, hero_h, "o-", color=COLORS["orange"], label=r"Grand 2e ($N_r=2400, 300\,\mathrm{ch}, 60\mathrm{k}$)")
    ax.loglog(ncores, med_h, "s-", color=COLORS["blue"], label=r"Prod 2e ($N_r=1200, 150\,\mathrm{ch}, 44\mathrm{k}$)")
    ax.axhline(24.0, color=COLORS["black"], linestyle=":", linewidth=1.0, label=r"24 h SLURM single-job cap")
    ax.set_xlabel(r"LineShine cores ($N_{\mathrm{nodes}} \times 304$ Armv9 LX2)")
    ax.set_ylabel(r"Modeled wall time (hours)")
    ax.set_title(r"\textbf{(c)} LineShine Multi-Node Model Projections")
    ax.text(0.05, 0.08,
            rf"Anchored at $T_{{1\mathrm{{c}}}}^{{2\mathrm{{e}}}} = {proj['anchor_host_2e_1core_ns_per_unk_step']:.1f}\;\mathrm{{ns/(unk\cdot step)}}$" "\n"
            r"100k RMB $\approx 1.25\text{--}2.50\times 10^6$ core-h",
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    save_fig(fig, "fig2_parallel_scaling_and_lineshine")


def make_fig3(ver: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6), constrained_layout=True)

    # (a) 3D+3D Helium partial-wave convergence
    ax = axes[0, 0]
    pw = ver["test_6"]["partial_wave_convergence"]
    lvals = np.array([r["lmax"] for r in pw], dtype=float)
    evals = np.array([r["energy"] for r in pw], dtype=float)
    hf = ver["test_6"]["hartree_fock_ref"]
    pek = ver["test_6"]["pekeris_exact_ref"]
    ax.axhline(hf, color=COLORS["purple"], linestyle="--", linewidth=1.3, label=rf"Hartree--Fock limit (${hf:.4f}\;\mathrm{{a.u.}}$)")
    ax.axhline(pek, color=COLORS["orange"], linestyle="-.", linewidth=1.3, label=rf"Exact Pekeris He (${pek:.5f}\;\mathrm{{a.u.}}$)")
    ax.plot(lvals, evals, "o-", color=COLORS["blue"], markersize=6.5, label=r"3D+3D \texttt{qprop2e} ($N_r=110, \Delta r=0.11$)")
    offsets = [(16, 4), (16, 8), (-2, -16), (-18, 9)]
    for l, e, (ox, oy) in zip(lvals, evals, offsets):
        ax.annotate(rf"${e:.4f}$", xy=(l, e), xytext=(ox, oy),
                    textcoords="offset points", ha="center", fontsize=8.2)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([r"$\ell_{\max}=0$" "\n" r"($s^2$)", r"$\ell_{\max}=1$" "\n" r"($s^2\!+\!p^2$)",
                        r"$\ell_{\max}=2$" "\n" r"($sp\!d$)", r"$\ell_{\max}=3$" "\n" r"($spdf$)"])
    ax.set_ylabel(r"Helium $^1S^e$ ground energy $E_0$ (a.u.)")
    ax.set_ylim(-2.908, -2.855)
    ax.set_title(r"\textbf{(a)} 3D+3D Helium Correlation Energy Convergence")
    ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    # (b) Two-electron radial pair density |\Phi_{000}(r1, r2)|^2
    ax = axes[0, 1]
    pdf = np.loadtxt(RES / "he2e_3d_s0_pdf.csv", delimiter=",")
    n_sub = min(45, pdf.shape[0]) # show inner 0..5 a.u. where bound state resides
    r_max_sub = n_sub * 0.11
    sub = np.maximum(pdf[:n_sub, :n_sub], 1e-10)
    im = ax.imshow(np.log10(sub), origin="lower", extent=[0.11, r_max_sub, 0.11, r_max_sub],
                   cmap="viridis", aspect="equal", vmin=-6.0, vmax=np.log10(np.max(sub)))
    ax.plot([0.11, r_max_sub], [0.11, r_max_sub], "w--", linewidth=0.9, alpha=0.8, label=r"$r_1 = r_2$")
    cbar = fig.colorbar(im, ax=ax, shrink=0.88)
    cbar.set_label(r"$\log_{10}|\Phi_{000}(r_1, r_2)|^2$")
    ax.set_xlabel(r"$r_1$ (a.u.)")
    ax.set_ylabel(r"$r_2$ (a.u.)")
    ax.set_title(r"\textbf{(b)} Singlet He Radial Pair Density ($\Delta_{\mathrm{exch}} = 0$)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # (c) 3D+3D qprop2e Real-Time Laser Dipole Acceleration & Entanglement Growth
    ax = axes[1, 0]
    t2e = np.genfromtxt(RES / "he2e_3d_laser_trace.csv", delimiter=",", names=True)
    ax.plot(t2e["t"], t2e["acc_z"], "-", color=COLORS["blue"], linewidth=1.2,
            label=r"$\langle \ddot z_1 + \ddot z_2\rangle$")
    ax.set_xlabel(r"Time $t$ (a.u.)")
    ax.set_ylabel(r"Two-electron dipole acceleration (a.u.)", color=COLORS["blue"])
    ax.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax.set_ylim(-0.085, 0.085)
    ax_ent = ax.twinx()
    mask_ent = t2e["s_lin"] > 1e-4
    ax_ent.plot(t2e["t"][mask_ent], t2e["s_lin"][mask_ent], "o-", color=COLORS["orange"],
                markersize=3.2, linewidth=1.5, label=r"$S_{\mathrm{lin}}(t) = 1 - \mathrm{Tr}(\rho_1^2)$")
    ax_ent.set_ylabel(r"Single-electron entanglement $S_{\mathrm{lin}}(t)$", color=COLORS["orange"])
    ax_ent.tick_params(axis="y", labelcolor=COLORS["orange"])
    ax_ent.set_ylim(0.0155, 0.0195)
    ax_ent.grid(False)
    ax.set_title(r"\textbf{(c)} 3D+3D Driven He Acceleration \& Entanglement")
    ax.text(0.04, 0.05,
            rf"\texttt{{omp12}} $|\Delta\Psi| = {ver['test_7']['omp12_vs_serial_max_abs_psi']:.1e}$, "
            rf"$\Delta_{{\mathrm{{exch}}}} = {ver['test_7']['final_exch_residual']:.1e}$",
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_ent.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, frameon=True)

    # (d) Correlated 1D+1D 2e vs SAE HHG Spectra + NSDR Cutoff Markers
    ax = axes[1, 1]
    sp2e = np.genfromtxt(RES / "hhg_2e_1d1d_spectra.csv", delimiter=",", names=True)
    ho = sp2e["harmonic_order"]
    p2e = sp2e["power_2e"] / max(1e-30, float(np.max(sp2e["power_2e"])))
    psae = sp2e["power_sae"] / max(1e-30, float(np.max(sp2e["power_sae"])))
    ax.semilogy(ho, np.maximum(psae, 1e-13), "-", color=COLORS["cyan"], linewidth=1.0, alpha=0.85, label=r"SAE Model ($V_{ee} \equiv 0$)")
    ax.semilogy(ho, np.maximum(p2e, 1e-13), "-", color=COLORS["blue"], linewidth=1.1, label=r"Correlated 2e He ($E_0 = -2.904\;\mathrm{a.u.}$)")
    c_sae = ver["test_8"]["cutoff_sae_w"]
    c_n1 = ver["test_8"]["cutoff_nsdr1_w"]
    c_n2 = ver["test_8"]["cutoff_nsdr2_w"]
    ax.axvline(c_sae, color=COLORS["black"], linestyle="--", linewidth=1.1, label=rf"$I_1 + 3.17 U_p = {c_sae:.0f}\omega_0$")
    ax.axvline(c_n1, color=COLORS["green"], linestyle="--", linewidth=1.2, label=rf"$I_0 + 4.68 U_p = {c_n1:.0f}\omega_0$")
    ax.axvline(c_n2, color=COLORS["orange"], linestyle="-.", linewidth=1.2, label=rf"$I_0 + 5.53 U_p = {c_n2:.0f}\omega_0$")
    ax.set_xlim(1.0, 230.0)
    ax.set_ylim(1e-12, 2.0)
    ax.set_xlabel(r"Harmonic order $\Omega / \omega_0$ ($\lambda = 800\;\mathrm{nm}, E_0 = 0.14$)")
    ax.set_ylabel(r"Normalized HHG yield")
    ax.set_title(r"\textbf{(d)} Correlated 2e vs.\ SAE HHG \& NSDR Cutoff Markers")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    save_fig(fig, "fig3_phase2_2e_helium_and_hhg")


def main() -> int:
    setup_style()
    ver = json.loads((RES / "verification_summary.json").read_text(encoding="utf-8"))
    bench = json.loads((RES / "scaling_benchmarks.json").read_text(encoding="utf-8"))
    make_fig1(ver)
    make_fig2(bench)
    make_fig3(ver)
    return 0


if __name__ == "__main__":
    sys.exit(main())
