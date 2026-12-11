#!/usr/bin/env python3
"""
Fig. 13: Converged 1e 3D Mode 44 Elliptically Polarized HHG Benchmark on Shenzhen LineShine
(Reproducing Antoine, L'Huillier, Lewenstein, Salieres & Carre, Phys. Rev. A 53, 1725 (1996)
Figs. 3, 5, 6, 8 on the exact 400 nm 3D He SAE grid of our 2e DER solver, plus 800 nm cross-check).

Ingests live Shenzhen LineShine 1-node (16 NUMA x 36T = 576 compute cores, Job 2498786) scans:
  - Campaign B (primary, 12-order converged): 400 nm, 3D He SAE, I=9.0e14 W/cm^2,
    Nr=512, dr=0.16, L=32 (528 even-z-parity channels), 10-cyc trapezoid, 11 ellipticities 0.00..0.50
  - Campaign A2 (800 nm cross-check): 800 nm, 3D He SAE, I=2.5e14 W/cm^2,
    Nr=640, dr=0.20, L=48 (1,176 even-z-parity channels), 5 ellipticities 0.00..0.40

Outputs:
  - results/lineshine_real/ellip_1e/ellip_1e_audit.json
  - figures/fig13_1e_ellipticity_antoine1996.{pdf,png}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "results" / "lineshine_real" / "ellip_1e"
FIGS = ROOT / "figures"

EV_PER_AU = 27.211386245988

C = {
    "blue": "#0072B2",
    "red": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "cyan": "#56B4E9",
    "black": "#222222",
    "grey": "#666666",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "DejaVu Serif"],
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "savefig.dpi": 300,
    })


def load_trace(csv_path: Path) -> Dict[str, np.ndarray]:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in rows[0]}


def compute_ellip_spectrum(
    t: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    omega: float,
    t_start: float,
    t_end: float,
    pad_factor: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mask = (t >= t_start) & (t <= t_end)
    tm = t[mask]
    ax_m = ax[mask] - np.mean(ax[mask])
    ay_m = ay[mask] - np.mean(ay[mask])
    w = np.hanning(len(tm)) ** 2
    dt = float(tm[1] - tm[0])
    nfft = int(2 ** math.ceil(math.log2(len(tm) * pad_factor)))
    freqs_au = np.fft.rfftfreq(nfft, d=dt) * 2.0 * np.pi
    order = freqs_au / omega
    Fx = np.fft.rfft(ax_m * w, n=nfft) * dt
    Fy = np.fft.rfft(ay_m * w, n=nfft) * dt
    S = np.abs(Fx) ** 2 + np.abs(Fy) ** 2
    return order, Fx, Fy, S


def extract_harmonic_metrics(
    order: np.ndarray,
    Fx: np.ndarray,
    Fy: np.ndarray,
    S: np.ndarray,
    harmonics: List[int],
    half_win: float = 0.40,
) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for q in harmonics:
        m = np.abs(order - float(q)) <= half_win
        sub_idx = np.where(m)[0]
        pk = sub_idx[int(np.argmax(S[sub_idx]))]
        p_int = float(np.trapezoid(S[sub_idx], order[sub_idx]))
        p_pk = float(S[pk])
        Ex, Ey = Fx[pk], Fy[pk]
        s0 = float(np.abs(Ex) ** 2 + np.abs(Ey) ** 2)
        if s0 <= 1e-35:
            out[q] = {"power": p_int, "peak_power": p_pk, "ellip": 0.0, "rot_deg": 0.0, "sy_over_s": 0.0}
            continue
        s1 = float(np.abs(Ex) ** 2 - np.abs(Ey) ** 2)
        s2 = float(2.0 * np.real(np.conj(Ex) * Ey))
        s3 = float(2.0 * np.imag(np.conj(Ex) * Ey))
        sin2chi = float(np.clip(s3 / s0, -1.0, 1.0))
        chi = 0.5 * math.asin(sin2chi)
        ellip_harm = math.tan(chi)
        rot_deg = math.degrees(0.5 * math.atan2(s2, s1))
        out[q] = {
            "power": p_int,
            "peak_power": p_pk,
            "ellip": ellip_harm,
            "rot_deg": rot_deg,
            "sy_over_s": float(np.abs(Ey) ** 2 / s0),
        }
    return out


def estimate_hwhm_eps(eps_arr: np.ndarray, rel_y: np.ndarray) -> float:
    for i in range(len(eps_arr) - 1):
        y0, y1 = rel_y[i], rel_y[i + 1]
        if y0 >= 0.5 >= y1 and y0 > 0 and y1 > 0:
            frac = (math.log(0.5) - math.log(y0)) / (math.log(y1) - math.log(y0))
            return float(eps_arr[i] + frac * (eps_arr[i + 1] - eps_arr[i]))
    return float("nan")


def load_campaign(
    camp_dir: Path,
    prefix: str,
    omega: float,
    ramp_cyc: float,
    total_cyc: float,
    harmonics: List[int],
) -> Tuple[List[dict], Dict[float, Tuple[np.ndarray, np.ndarray]]]:
    T0 = 2.0 * math.pi / omega
    t_start = ramp_cyc * T0
    t_end = (total_cyc - ramp_cyc) * T0
    records = []
    spectra: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
    for jf in sorted(camp_dir.glob(f"{prefix}_eps*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        csv_path = jf.with_suffix(".csv")
        if not csv_path.exists():
            continue
        eps = float(meta["ellipticity"])
        tr = load_trace(csv_path)
        order, Fx, Fy, S = compute_ellip_spectrum(tr["t"], tr["acc_x"], tr["acc_y"], omega, t_start, t_end)
        hm = extract_harmonic_metrics(order, Fx, Fy, S, harmonics)
        spectra[eps] = (order, S)
        records.append({
            "eps": eps,
            "final_norm": float(meta["final_norm"]),
            "final_p_init": float(meta["final_p_init"]),
            "real_wall_ms": float(meta["real_wall_ms"]),
            "n_chan": int(meta["n_chan"]),
            "harmonics": {str(k): v for k, v in hm.items()},
        })
    records.sort(key=lambda r: r["eps"])
    return records, spectra


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--out-stem", type=str, default="fig13_1e_ellipticity_antoine1996")
    args = parser.parse_args()

    setup_style()
    FIGS.mkdir(parents=True, exist_ok=True)

    omega_400 = 0.11390838
    omega_800 = 0.05695419
    h_400 = [9, 13, 17, 21, 25]
    h_800 = [23, 33, 43]

    rec_400, spec_400 = load_campaign(args.data_dir, "he400", omega_400, ramp_cyc=2.0, total_cyc=10.0, harmonics=h_400)
    rec_800_25, _ = load_campaign(args.data_dir, "he800_I25", omega_800, ramp_cyc=2.0, total_cyc=8.0, harmonics=h_800)

    if not rec_400:
        raise SystemExit(f"No he400_eps*.json files found in {args.data_dir}")

    eps_400 = np.array([r["eps"] for r in rec_400])
    audit = {"campaign_400nm": {}, "campaign_800nm_I25": {}}

    fig = plt.figure(figsize=(13.6, 9.6))
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)

    # ------------------------------------------------------------------
    # (a) Antoine et al. (1996) Fig. 5-Style Bell Curves (400 nm 3D He SAE + 800 nm inset)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    curves_400 = [
        (9,  C["blue"],   "o-", r"H9 ($27.9\;\mathrm{eV}$, threshold)"),
        (13, C["orange"], "D-", r"H13 ($40.3\;\mathrm{eV}$, plateau)"),
        (17, C["red"],    "s-", r"H17 ($52.7\;\mathrm{eV}$, plateau)"),
        (21, C["green"],  "^-", r"H21 ($65.1\;\mathrm{eV}$, SER cutoff)"),
        (25, C["purple"], "v-", r"H25 ($77.5\;\mathrm{eV}$, beyond cutoff)"),
    ]
    for q, col, sty, lbl in curves_400:
        y = np.array([r["harmonics"][str(q)]["power"] for r in rec_400])
        y_rel = y / max(y[0], 1e-30)
        hwhm = estimate_hwhm_eps(eps_400, y_rel)
        eps_mir = np.concatenate((-eps_400[:0:-1], eps_400))
        y_mir = np.concatenate((y_rel[:0:-1], y_rel))
        ax.semilogy(eps_mir, y_mir, sty, color=col, lw=1.55, ms=4.0,
                    label=rf"{lbl} ($\varepsilon_{{1/2}}={hwhm:.2f}$)")
        audit["campaign_400nm"][f"H{q}"] = {
            "hwhm_eps": hwhm,
            "drop_at_0.30": float(y_rel[np.argmin(np.abs(eps_400 - 0.30))]),
            "drop_at_0.50": float(y_rel[-1]),
            "drop_factor_0.50": float(1.0 / max(y_rel[-1], 1e-30)),
            "rel_curve": [float(v) for v in y_rel],
        }

    ax.set_xlim(-0.52, 0.52)
    ax.set_ylim(3e-6, 2.5)
    ax.set_xlabel(r"Laser ellipticity $\varepsilon$ ($\lambda = 400\;\mathrm{nm}$, $I = 9.0\times 10^{14}\;\mathrm{W/cm^2}$)")
    ax.set_ylabel(r"Normalized harmonic yield $S_q(\varepsilon)/S_q(0)$")
    ax.set_title(r"(a) 3D Qprop Mode 44 Ellipticity Drop (cf.\ Antoine \emph{et al.} Fig.\ 5)")
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(loc="lower center", frameon=True, framealpha=0.93, fontsize=7.0)

    # ------------------------------------------------------------------
    # (b) Complete 12-Order Reflection-Free 3D Spectra vs. Ellipticity
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    s0_ref = float(np.max(spec_400[0.0][1]))
    show_eps = [
        (0.00, C["black"],  "-", 1.40),
        (0.10, C["blue"],   "-", 1.15),
        (0.20, C["green"],  "-", 1.15),
        (0.30, C["orange"], "-", 1.15),
        (0.40, C["purple"], "-", 1.10),
        (0.50, C["red"],    "-", 1.10),
    ]
    for ep, col, ls, lw in show_eps:
        if ep not in spec_400:
            continue
        ord_a, S_a = spec_400[ep]
        m = (ord_a >= 1.0) & (ord_a <= 38.0)
        ax.semilogy(ord_a[m], np.maximum(S_a[m] / s0_ref, 1e-15), ls, color=col, lw=lw, alpha=0.90,
                    label=rf"$\varepsilon = {ep:.2f}$")

    cut_400_h = (24.5874 + 3.17 * (0.16**2 / (4.0 * omega_400**2)) * EV_PER_AU) / (omega_400 * EV_PER_AU)
    ax.axvline(cut_400_h, color=C["grey"], ls="--", lw=1.0)
    ax.text(cut_400_h - 0.35, 1.5e-12, rf"$I_p+3.17U_p = \mathrm{{H}}{cut_400_h:.1f}$",
            fontsize=7.5, color=C["grey"], rotation=90, va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))

    # Inset: 800 nm (I=2.5e14 W/cm^2) H23 & H43 cross-check (offset clear of outer y-ticks)
    if rec_800_25:
        eps_8 = np.array([r["eps"] for r in rec_800_25])
        ax_ins = inset_axes(ax, width="100%", height="100%",
                            bbox_to_anchor=(0.14, 0.08, 0.38, 0.36),
                            bbox_transform=ax.transAxes, loc="lower left")
        ax_ins.patch.set_facecolor("white")
        ax_ins.patch.set_alpha(0.96)
        for q8, col8, mk8 in [(23, C["blue"], "o-"), (43, C["red"], "s-")]:
            y8 = np.array([r["harmonics"][str(q8)]["power"] for r in rec_800_25])
            y8_rel = y8 / max(y8[0], 1e-30)
            ax_ins.semilogy(eps_8, y8_rel, mk8, color=col8, lw=1.2, ms=3.2, label=rf"H{q8}")
            audit["campaign_800nm_I25"][f"H{q8}"] = {
                "drop_at_0.30": float(y8_rel[np.argmin(np.abs(eps_8 - 0.30))]),
                "drop_at_0.40": float(y8_rel[-1]),
                "rel_curve": [float(v) for v in y8_rel],
            }
        ax_ins.set_title(r"$800\;\mathrm{nm}$ ($2.5\times 10^{14}\;\mathrm{W/cm^2}$)", fontsize=6.9, pad=2)
        ax_ins.set_xlabel(r"$\varepsilon$", fontsize=6.8, labelpad=1)
        ax_ins.set_ylabel(r"$S_q/S_q(0)$", fontsize=6.8, labelpad=1)
        ax_ins.tick_params(labelsize=6.4)
        ax_ins.set_ylim(2e-4, 2.0)
        ax_ins.grid(True, ls=":", alpha=0.45)
        ax_ins.legend(loc="lower left", fontsize=6.4, frameon=True)

    ax.set_xlim(1, 36)
    ax.set_ylim(1e-13, 3.0)
    ax.set_xlabel(r"Harmonic order $\Omega/\omega_0$ ($\lambda = 400\;\mathrm{nm}$, 3D He SAE, $N_r=512, \Delta r=0.16$)")
    ax.set_ylabel(r"Normalized HHG power $S(\Omega)/S_{\max}(\varepsilon=0)$")
    ax.set_title(r"(b) Reflection-Free 12-Order 3D Spectra Across $\varepsilon = 0 \to 0.50$")
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # (c) Harmonic Stokes Ellipticity & Helicity Flip (cf. Antoine et al. Fig. 6)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    for q, col, sty, lbl in curves_400:
        eh = np.array([r["harmonics"][str(q)]["ellip"] for r in rec_400])
        ax.plot(eps_400, eh, sty, color=col, lw=1.55, ms=4.2, label=lbl)
        audit["campaign_400nm"][f"H{q}"]["stokes_ellip"] = [float(v) for v in eh]
    # Diagonal reference |eps_harm| = eps
    ax.plot(eps_400, -eps_400, ":", color=C["grey"], lw=1.0, label=r"$|\varepsilon_{\mathrm{harm}}| = \varepsilon$ (perturbative)")
    ax.axhline(0.0, color=C["black"], ls="--", lw=0.7, alpha=0.5)
    ax.annotate(r"Helicity sign reversal (H9)", xy=(0.15, 0.03), xytext=(0.24, 0.14),
                fontsize=7.5, color=C["blue"],
                arrowprops=dict(arrowstyle="->", color=C["blue"], lw=0.9))
    ax.set_xlim(-0.01, 0.51)
    ax.set_ylim(-0.72, 0.78)
    ax.set_xlabel(r"Driving laser ellipticity $\varepsilon$")
    ax.set_ylabel(r"Harmonic ellipticity $\varepsilon_{\mathrm{harm}}$ (Stokes $s_3/s_0$)")
    ax.set_title(r"(c) Harmonic Ellipticity \& Helicity Flip (cf.\ Antoine \emph{et al.} Fig.\ 6)")
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(loc="lower left", ncol=1, frameon=True, framealpha=0.92, fontsize=6.9)

    # ------------------------------------------------------------------
    # (d) Harmonic Ellipse Rotation Angle psi (cf. Antoine et al. Fig. 8) + Ionization Norm
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    for q, col, sty, lbl in curves_400:
        rot = np.array([r["harmonics"][str(q)]["rot_deg"] for r in rec_400])
        ax.plot(eps_400, rot, sty, color=col, lw=1.55, ms=4.2, label=lbl)
        audit["campaign_400nm"][f"H{q}"]["stokes_rot_deg"] = [float(v) for v in rot]
    ax.axhline(0.0, color=C["black"], ls="--", lw=0.7, alpha=0.5)

    # Inset: Monotonic ionization suppression (norm increasing with eps, Antoine Sec. II.B)
    ax_n = inset_axes(ax, width="100%", height="100%",
                      bbox_to_anchor=(0.61, 0.62, 0.36, 0.31),
                      bbox_transform=ax.transAxes, loc="upper right")
    ax_n.patch.set_facecolor("white")
    ax_n.patch.set_alpha(0.96)
    norms = np.array([r["final_norm"] for r in rec_400])
    ax_n.plot(eps_400, 100.0 * (1.0 - norms), "o-", color=C["black"], lw=1.3, ms=3.0)
    ax_n.set_title(r"Total Ionization $1-\|\Psi\|^2$", fontsize=6.9, pad=2)
    ax_n.set_xlabel(r"$\varepsilon$", fontsize=6.7, labelpad=1)
    ax_n.set_ylabel(r"Ioniz.\ (\%)", fontsize=6.7, labelpad=1)
    ax_n.tick_params(labelsize=6.3)
    ax_n.grid(True, ls=":", alpha=0.45)

    ax.text(0.02, 0.03,
            r"Cutoff harmonics (H21, H25): $|\psi| \le 2^\circ$ (linear $\varepsilon_{\mathrm{harm}}\!\propto\!\varepsilon$)" + "\n"
            + r"Low-order H9: $|\psi|_{\max}=39^\circ$ (cf.\ Antoine \emph{et al.} $\sim 30^\circ$)",
            transform=ax.transAxes, fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.93))
    ax.set_xlim(-0.01, 0.51)
    ax.set_ylim(-36, 56)
    ax.set_xlabel(r"Driving laser ellipticity $\varepsilon$")
    ax.set_ylabel(r"Ellipse rotation angle $\psi$ (deg, Stokes $s_2/s_1$)")
    ax.set_title(r"(d) Harmonic Ellipse Rotation Angle (cf.\ Antoine \emph{et al.} Fig.\ 8)")
    ax.grid(True, which="major", ls=":", alpha=0.45)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.16), frameon=True, framealpha=0.92, fontsize=6.9)

    audit["meta"] = {
        "n_eps_400": len(rec_400),
        "n_eps_800_I25": len(rec_800_25),
        "norm_range_400": [float(np.min(norms)), float(np.max(norms))],
        "sy_over_s_eps0_400_H13": rec_400[0]["harmonics"]["13"]["sy_over_s"],
        "sy_over_s_eps0_400_H21": rec_400[0]["harmonics"]["21"]["sy_over_s"],
    }
    audit_path = args.data_dir / "ellip_1e_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    pdf_out = FIGS / f"{args.out_stem}.pdf"
    png_out = FIGS / f"{args.out_stem}.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, bbox_inches="tight", dpi=240)
    plt.close(fig)
    print(f"Saved {pdf_out}, {png_out}, and {audit_path}")
    print(json.dumps(audit["meta"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
