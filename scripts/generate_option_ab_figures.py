#!/usr/bin/env python3
"""Generate publication-quality Option A (NSDR Cutoff Scaling & 3D Anchor) and Option B (2e & Matter-Light Entanglement) figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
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
        "legend.fontsize": 8.2,
        "lines.linewidth": 1.5,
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
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {pdf_path} & {png_path}", flush=True)


def harmonic_envelope(order: np.ndarray, power: np.ndarray, max_order: float, step: float = 2.0):
    """Extract peak harmonic envelope at odd-order bins for crisp multi-curve comparison."""
    centers = np.arange(1.0, max_order + 0.1, step)
    vals = np.zeros_like(centers)
    for i, c in enumerate(centers):
        m = np.abs(order - c) <= 0.6
        vals[i] = float(np.max(power[m])) if np.any(m) else 1e-30
    return centers, vals


def make_fig4(summary: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)
    a1_runs = summary["campaign_a1"]["runs"]
    run_14 = next(r for r in a1_runs if abs(r["E0"] - 0.14) < 1e-6)

    # (a) Correlated 2e Helium vs Hartree-Screened SAE at E0 = 0.14 a.u.
    ax = axes[0, 0]
    sp14 = np.genfromtxt(RES / "optionA_hhg_E0_0.14.csv", delimiter=",", names=True)
    ho = sp14["harmonic_order"]
    p2e = np.maximum(sp14["power_2e"], 1e-13)
    psae = np.maximum(sp14["power_sae"], 1e-13)
    ax.semilogy(ho, psae, "-", color=COLORS["cyan"], linewidth=0.95, alpha=0.88,
                label=r"Matched Hartree SAE ($I_{p,1}=0.904\;\mathrm{a.u.}$)")
    ax.semilogy(ho, p2e, "-", color=COLORS["blue"], linewidth=1.05, alpha=0.95,
                label=r"Correlated 2e He ($E_0=-2.904\;\mathrm{a.u.}$)")
    ax.axvline(run_14["cutoff_sae_w"], color=COLORS["black"], linestyle="--", linewidth=1.2,
               label=rf"SAE: $I_{{p,1}}+3.17U_p={run_14['cutoff_sae_w']:.0f}\omega_0$")
    ax.axvline(run_14["cutoff_nsdr1_w"], color=COLORS["green"], linestyle="--", linewidth=1.3,
               label=rf"NSDR-I: $I_0+4.68U_p={run_14['cutoff_nsdr1_w']:.0f}\omega_0$")
    ax.axvline(run_14["cutoff_nsdr2_w"], color=COLORS["orange"], linestyle="-.", linewidth=1.3,
               label=rf"NSDR-II: $I_0+5.53U_p={run_14['cutoff_nsdr2_w']:.0f}\omega_0$")
    ax.set_xlim(1.0, 235.0)
    ax.set_ylim(1e-11, 80.0)
    ax.set_xlabel(r"Harmonic order $\Omega/\omega_0$ ($\lambda=800\;\mathrm{nm}, E_0=0.14\;\mathrm{a.u.}$)")
    ax.set_ylabel(r"HHG spectral power $|\langle \ddot{d}_\Omega\rangle|^2$ (arb.\ u.)")
    ax.set_title(r"\textbf{(a)} Correlated 2e vs.\ Matched Screened SAE HHG")
    ax.text(0.03, 0.06,
            rf"NSDR-band enhancement: $\mathbf{{{run_14['nsdr_vs_sae_ratio']:.2f}\times}}$ vs.\ SAE",
            transform=ax.transAxes, fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # (b) Multi-intensity NSDR Cutoff Scaling (E0 = 0.10 .. 0.16)
    ax = axes[0, 1]
    palette = [COLORS["purple"], COLORS["green"], COLORS["blue"], COLORS["orange"]]
    offsets = [1e-12, 1e-8, 1e-4, 1.0]
    for r, col, off in zip(a1_runs, palette, offsets):
        tag = f"{r['E0']:.2f}"
        sp = np.genfromtxt(RES / f"optionA_hhg_E0_{tag}.csv", delimiter=",", names=True)
        c_ord, p_env = harmonic_envelope(sp["harmonic_order"], sp["power_2e"], 260.0, step=2.0)
        p_norm = np.maximum(p_env / max(1e-30, float(np.max(p_env))), 1e-13)
        ax.semilogy(c_ord, p_norm * off, "-", color=col, linewidth=1.35,
                    label=rf"$E_0={tag}\;\mathrm{{a.u.}}$ ($U_p={r['Up_au']:.2f}$)")
        for cut_w, mk in [(r["cutoff_sae_w"], "o"), (r["cutoff_nsdr1_w"], "s"), (r["cutoff_nsdr2_w"], "^")]:
            idx_c = int(np.argmin(np.abs(c_ord - cut_w)))
            ax.plot(c_ord[idx_c], p_norm[idx_c] * off, marker=mk, color=col, markersize=5.2,
                    markeredgecolor="black", markeredgewidth=0.6)

    # Guide trajectories connecting SAE, NSDR-I, and NSDR-II markers
    for key, ls, lbl in [
        ("cutoff_sae_w", ":", r"$I_{p,1}+3.17U_p$"),
        ("cutoff_nsdr1_w", "--", r"$I_0+4.68U_p$"),
        ("cutoff_nsdr2_w", "-.", r"$I_0+5.53U_p$"),
    ]:
        xs, ys = [], []
        for r, off in zip(a1_runs, offsets):
            tag = f"{r['E0']:.2f}"
            sp = np.genfromtxt(RES / f"optionA_hhg_E0_{tag}.csv", delimiter=",", names=True)
            c_ord, p_env = harmonic_envelope(sp["harmonic_order"], sp["power_2e"], 260.0, step=2.0)
            p_norm = np.maximum(p_env / max(1e-30, float(np.max(p_env))), 1e-13)
            idx_c = int(np.argmin(np.abs(c_ord - r[key])))
            xs.append(c_ord[idx_c])
            ys.append(p_norm[idx_c] * off)
        ax.semilogy(xs, ys, ls, color=COLORS["black"], linewidth=1.05, alpha=0.85, label=lbl)

    ax.set_xlim(1.0, 260.0)
    ax.set_ylim(1e-24, 5.0)
    ax.set_xlabel(r"Harmonic order $\Omega/\omega_0$ (odd-harmonic envelope, offset $\times 10^{4}$)")
    ax.set_ylabel(r"Offset normalized HHG yield")
    ax.set_title(r"\textbf{(b)} Intensity Scaling of SAE \& NSDR Cutoffs")
    ax.legend(loc="lower left", ncol=2, fontsize=7.2, frameon=True)

    # (c) Sub-cycle Recollision Entanglement & Double-Continuum Jumps (E0 = 0.14)
    ax = axes[1, 0]
    tr = np.genfromtxt(RES / "optionA_trace_2e_E014.csv", delimiter=",", names=True)
    omega = summary["campaign_a1"]["omega"]
    t_cyc = tr["t"] * omega / (2.0 * np.pi)
    m_vn = tr["s_vn"] >= 0.0
    l1, = ax.plot(t_cyc[m_vn], tr["s_vn"][m_vn], "-", color=COLORS["blue"], linewidth=1.6,
                  label=r"$S_{\mathrm{vN}}(t) = -\mathrm{Tr}(\rho_1\ln\rho_1)$")
    l2, = ax.plot(t_cyc[m_vn], 2.5 * tr["s_lin"][m_vn], "--", color=COLORS["green"], linewidth=1.35,
                  label=r"$2.5 \times S_{\mathrm{lin}}(t)$")
    ax.set_xlabel(r"Laser cycles $t / T_0$ ($E_0 = 0.14\;\mathrm{a.u.}, \lambda=800\;\mathrm{nm}$)")
    ax.set_ylabel(r"Electron--electron entanglement entropy", color=COLORS["blue"])
    ax.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax.set_xlim(0.0, 6.0)
    ax.set_ylim(0.062, 0.142)

    ax_r = ax.twinx()
    l3, = ax_r.semilogy(t_cyc, np.maximum(tr["p_ii"], 1e-8), "-", color=COLORS["orange"],
                        linewidth=1.15, alpha=0.88, label=r"$P_{II}(t)$ ($|x_1|,|x_2|>5\;\mathrm{a.u.}$)")
    ax_r.set_ylabel(r"Double-continuum fraction $P_{II}(t)$", color=COLORS["orange"])
    ax_r.tick_params(axis="y", labelcolor=COLORS["orange"])
    ax_r.set_ylim(3e-8, 6e-3)
    ax_r.grid(False)
    ax.set_title(r"\textbf{(c)} Sub-Cycle Recollision Jumps in $S_{\mathrm{vN}}$ \& $P_{II}$")
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              loc="upper left", fontsize=7.6, frameon=True)

    # (d) 3D+3D qprop2e 27-Channel Coupled-Channel Helium Anchor
    ax = axes[1, 1]
    a2 = summary["campaign_a2"]
    h3 = np.genfromtxt(RES / "optionA_he3d_28ch_hhg.csv", delimiter=",", names=True)
    p3n = np.maximum(h3["power"] / max(1e-30, float(np.max(h3["power"]))), 1e-10)
    ax.semilogy(h3["harmonic_order"], p3n, "-", color=COLORS["blue"], linewidth=1.25,
                label=r"3D+3D \texttt{qprop2e} (27 ch, $\ell_{\max}=3, L_{\max}=4$)")
    ax.axvline(a2["cutoff_sae_w"], color=COLORS["orange"], linestyle="--", linewidth=1.35,
               label=rf"$I_{{p,1}}+3.17U_p={a2['cutoff_sae_w']:.1f}\omega_0$")
    ax.set_xlim(0.5, 34.0)
    ax.set_ylim(1e-7, 6.0)
    ax.set_xlabel(r"Harmonic order $\Omega/\omega_0$ ($\omega=0.114, E_0=0.14\;\mathrm{a.u.}$)")
    ax.set_ylabel(r"Normalized 3D+3D HHG yield")
    ax.set_title(r"\textbf{(d)} Full 3D+3D \texttt{qprop2e} Helium Anchor (Low-Mem $V_{ee}$)")
    exp10 = int(np.floor(np.log10(a2["final_exch_residual"])))
    mant = a2["final_exch_residual"] / (10.0 ** exp10)
    ax.text(0.03, 0.05,
            rf"$V_{{ee}}$ aux mem: $\mathbf{{{a2['vee_aux_bytes']}\;\mathrm{{B}}}}$" "\n"
            rf"$S_{{\mathrm{{lin}}}}: {a2['gs_s_lin']:.4f}\to {a2['final_s_lin']:.4f}$, "
            rf"$\Delta_{{\mathrm{{exch}}}}={mant:.1f}\times 10^{{{exp10}}}$",
            transform=ax.transAxes, fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))
    ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Inset in (d): final excited L-sector populations (L = 1..4)
    inset = ax.inset_axes([0.60, 0.12, 0.36, 0.35])
    ls = [1, 2, 3, 4]
    lp = [a2["L_pops"][str(L)] for L in ls]
    inset.bar(ls, lp, width=0.55, color=COLORS["green"], alpha=0.88)
    inset.set_yscale("log")
    inset.set_xticks(ls)
    inset.set_xticklabels([r"$L\!=\!1$", r"$2$", r"$3$", r"$4$"], fontsize=7.5)
    inset.tick_params(axis="y", labelsize=6.8)
    inset.set_ylim(5e-7, 1.2e-3)
    inset.set_title(r"Final $L$-sector pop.", fontsize=7.6, pad=3)

    save_fig(fig, "fig4_optionA_nsdr_scaling_and_sae")


def make_fig5(summary: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)
    a1_runs = summary["campaign_a1"]["runs"]
    b_res = summary["campaign_b"]
    sw = b_res["sweep"]

    # (a) 2e Entanglement (S_vN, S_lin) & NSDR Band Yield vs Up + Schmidt Inset
    ax = axes[0, 0]
    ups = np.array([r["Up_au"] for r in a1_runs], dtype=float)
    svns = np.array([r["final_s_vn"] for r in a1_runs], dtype=float)
    slins = np.array([r["final_s_lin"] for r in a1_runs], dtype=float)
    nsdr_y = np.array([r["yield_2e_nsdr_band"] for r in a1_runs], dtype=float)
    l1, = ax.plot(ups, svns, "o-", color=COLORS["blue"], markersize=6.0, label=r"Final $S_{\mathrm{vN}}(T_p)$")
    l2, = ax.plot(ups, 2.5 * slins, "s--", color=COLORS["green"], markersize=5.2, label=r"$2.5 \times S_{\mathrm{lin}}(T_p)$")
    ax.set_xlabel(r"Ponderomotive energy $U_p = E_0^2 / (4\omega_0^2)$ (a.u.)")
    ax.set_ylabel(r"Two-electron entanglement entropy", color=COLORS["blue"])
    ax.tick_params(axis="y", labelcolor=COLORS["blue"])
    ax.set_ylim(0.010, 0.132)

    ax_r = ax.twinx()
    l3, = ax_r.semilogy(ups, nsdr_y, "^-", color=COLORS["orange"], markersize=5.8,
                        label=r"NSDR-band yield ($\Omega > I_{p,1}+3.5U_p$)")
    ax_r.set_ylabel(r"Integrated NSDR HHG yield (arb.\ u.)", color=COLORS["orange"])
    ax_r.tick_params(axis="y", labelcolor=COLORS["orange"])
    ax_r.set_ylim(5e-4, 1.6e-1)
    ax_r.grid(False)
    ax.set_title(r"\textbf{(a)} 2e Entanglement Co-Scaling \& Schmidt Modes")
    ax.legend([l1, l2, l3], [l1.get_label(), l2.get_label(), l3.get_label()],
              loc="upper left", fontsize=7.4, frameon=True)

    # Inset: Schmidt spectrum at E0=0.14 placed cleanly in open lower region
    ins = ax.inset_axes([0.46, 0.11, 0.46, 0.30])
    sch = np.genfromtxt(RES / "optionA_schmidt_E014.csv", delimiter=",", names=True)
    k = sch["k"]
    m_gs = sch["lambda_gs"] > 1e-12
    m_fn = sch["lambda_final"] > 1e-12
    ins.semilogy(k[m_gs], sch["lambda_gs"][m_gs], "o--", color=COLORS["black"], markersize=2.5, linewidth=1.0, label=r"GS")
    ins.semilogy(k[m_fn], sch["lambda_final"][m_fn], "s-", color=COLORS["purple"], markersize=2.5, linewidth=1.1, label=r"Post-pulse")
    ins.set_xlim(-0.5, 22.0)
    ins.set_ylim(1e-9, 2.0)
    ins.set_xlabel(r"Schmidt mode $k$", fontsize=7.0, labelpad=1)
    ins.set_title(r"Schmidt weights $\lambda_k$", fontsize=7.2, pad=2)
    ins.tick_params(labelsize=6.6)
    ins.legend(loc="upper right", fontsize=6.5, frameon=True)

    # (b) Matter-Light Entanglement S_vN^ML and Mean Photon Emission <n_q> vs Harmonic Order Q
    ax = axes[0, 1]
    qs = np.array([r["Q"] for r in sw], dtype=float)
    vac_n = np.maximum([r["vac_mean_n"] for r in sw], 1e-16)
    vac_svn = np.maximum([r["vac_s_vn_ml"] for r in sw], 1e-16)
    ln1, = ax.semilogy(qs, vac_n, "o-", color=COLORS["blue"], markersize=4.6,
                       label=r"Emitted photons $\langle \hat{n}_Q\rangle$ (vacuum init)")
    ln2, = ax.semilogy(qs, vac_svn, "s--", color=COLORS["orange"], markersize=4.4,
                       label=r"Matter--light $S_{\mathrm{vN}}^{\mathrm{ML}}(\Omega_Q)$")
    c_qed = b_res["cutoff_sae_w"]
    ax.axvline(c_qed, color=COLORS["black"], linestyle=":", linewidth=1.4,
               label=rf"SAE cutoff $I_{{p,1}}+3.17U_p={c_qed:.1f}\omega_0$")
    ax.set_xlim(1.5, 44.5)
    ax.set_ylim(1e-12, 5e-4)
    ax.set_xlabel(r"Quantized mode harmonic order $Q = \Omega_q / \omega_0$ ($E_0=0.065$)")
    ax.set_ylabel(r"Vacuum emission $\langle\hat{n}_Q\rangle$ \& Entropy $S_{\mathrm{vN}}^{\mathrm{ML}}$")
    ax.set_title(r"\textbf{(b)} Matter--Light Entanglement Across HHG Spectrum")
    ax.legend(loc="lower left", fontsize=7.5, frameon=True)

    # (c) Quantum-Light Driving: Squeezed Vacuum (r=0.6) vs Vacuum
    ax = axes[1, 0]
    sq_svn = np.maximum([r["sqz_s_vn_ml"] for r in sw], 1e-16)
    sq_qm = np.array([r["sqz_final_mandel_Q"] for r in sw], dtype=float)
    ls1, = ax.semilogy(qs, sq_svn, "o-", color=COLORS["purple"], markersize=4.8,
                       label=r"Squeezed ($r=0.6$): $S_{\mathrm{vN}}^{\mathrm{ML}}$")
    ls2, = ax.semilogy(qs, vac_svn, "s--", color=COLORS["cyan"], markersize=4.2,
                       label=r"Vacuum ($r=0$): $S_{\mathrm{vN}}^{\mathrm{ML}}$")
    ax.set_xlim(1.5, 44.5)
    ax.set_ylim(1e-12, 1.5e-1)
    ax.set_xlabel(r"Harmonic order $Q = \Omega_q / \omega_0$")
    ax.set_ylabel(r"Matter--light entanglement $S_{\mathrm{vN}}^{\mathrm{ML}}$", color=COLORS["purple"])
    ax.tick_params(axis="y", labelcolor=COLORS["purple"])

    ax_qm = ax.twinx()
    ls3, = ax_qm.plot(qs, sq_qm, "^-", color=COLORS["green"], markersize=4.5,
                      label=r"Squeezed final Mandel $Q_M$")
    ls4 = ax_qm.axhline(sw[0]["sqz_init_mandel_Q"], color=COLORS["black"], linestyle=":", linewidth=1.0,
                        label=rf"Init squeezed $Q_M(0)={sw[0]['sqz_init_mandel_Q']:.2f}$")
    ax_qm.set_ylabel(r"Mandel $Q_M = (\Delta n^2 - \langle n\rangle)/\langle n\rangle$", color=COLORS["green"])
    ax_qm.tick_params(axis="y", labelcolor=COLORS["green"])
    ax_qm.set_ylim(0.8, 2.05)
    ax_qm.grid(False)
    ax.set_title(r"\textbf{(c)} Squeezed-Vacuum Entanglement Boost \& $Q_M$ Dip")
    h_all = [ls1, ls2, ls3, ls4]
    l_all = [h.get_label() for h in h_all]
    ax.legend(h_all, l_all, loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.1, frameon=True)

    # (d) 2D Phase-Space Wigner Function of Heralded Q=15 State
    ax = axes[1, 1]
    wdata = np.loadtxt(RES / "optionB_wigner_Q15.csv", delimiter=",")
    wq = b_res["wigner_Q15"]
    lim = float(wq["wigner_lim"])
    v_abs = float(max(abs(wq["wigner_min"]), abs(wq["wigner_max"])))
    norm_div = mcolors.TwoSlopeNorm(vmin=-v_abs, vcenter=0.0, vmax=v_abs)
    im = ax.imshow(wdata, origin="lower", extent=[-lim, lim, -lim, lim],
                   cmap="RdBu_r", norm=norm_div, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.90)
    cbar.set_label(r"$W(q, p)$")
    ax.contour(np.linspace(-lim, lim, wdata.shape[1]),
               np.linspace(-lim, lim, wdata.shape[0]),
               wdata, levels=[0.0], colors=["black"], linewidths=0.9, linestyles="--")
    ax.set_xlabel(r"Optical quadrature $q$")
    ax.set_ylabel(r"Optical quadrature $p$")
    ax.set_title(r"\textbf{(d)} Heralded HHG State Wigner Function ($Q=15$)")
    ax.text(0.04, 0.05,
            rf"$W_{{\min}} = \mathbf{{{wq['wigner_min']:.4f}}} < 0$" "\n"
            rf"$\iint W\,dq\,dp = {wq['wigner_integral']:.5f}$",
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92))

    save_fig(fig, "fig5_optionB_entanglement_and_quantum_light")


def main() -> int:
    setup_style()
    summary = json.loads((RES / "option_ab_summary.json").read_text(encoding="utf-8"))
    make_fig4(summary)
    make_fig5(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
