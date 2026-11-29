#!/usr/bin/env python3
"""Joint Option A (NSDR Cutoff Scaling & 3D Anchor) + Option B (2e & Matter-Light Entanglement) Study."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
RES = ROOT / "results"
CKPT = ROOT / "checkpoints"
RES.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)


def run_json_cmd(cmd: list[str], label: str) -> dict:
    t0 = time.perf_counter()
    print(f"[RUN] {label}...", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
    dt = time.perf_counter() - t0
    data = json.loads(proc.stdout)
    print(f"      done in {dt:.1f} s", flush=True)
    return data


def compute_hhg_spectrum(t: np.ndarray, acc: np.ndarray, omega: float, t0: float, t1: float):
    mask = (t >= t0) & (t <= t1)
    w = np.zeros_like(t)
    w[mask] = np.sin(np.pi * (t[mask] - t0) / (t1 - t0)) ** 2
    sig = acc * w
    dt = float(t[1] - t[0])
    n_pad = 1
    while n_pad < 8 * len(t):
        n_pad *= 2
    spec = np.fft.rfft(sig, n=n_pad) * dt
    freqs = 2.0 * np.pi * np.fft.rfftfreq(n_pad, d=dt)
    order = freqs / omega
    power = np.abs(spec) ** 2
    return order, power


def run_campaign_a1() -> dict:
    print("\n================ Campaign A1: 1D+1D NSDR Scaling vs Hartree-Screened SAE ================", flush=True)
    omega = 0.05695419
    T0 = 2.0 * np.pi / omega
    e0_list = [0.10, 0.12, 0.14, 0.16]
    rows = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for e0 in e0_list:
            tag = f"{e0:.2f}"
            is_ref = abs(e0 - 0.14) < 1e-9
            tr_2e = (RES / "optionA_trace_2e_E014.csv") if is_ref else (tmp / f"tr_2e_{tag}.csv")
            tr_sae = (RES / "optionA_trace_sae_E014.csv") if is_ref else (tmp / f"tr_sae_{tag}.csv")

            cmd_2e = [
                str(BIN / "tdse2e_1d1d"),
                "--Nx", "551", "--dx", "0.24", "--a2", "0.50", "--b2", "0.328",
                "--imag-width", "14.0", "--omega", str(omega), "--E0", str(e0),
                "--cycles", "6", "--ramp", "1", "--dt", "0.05",
                "--imag-steps", "1000", "--imag-dt", "0.04", "--threads", "12",
                "--core-radius", "5.0", "--trace-csv", str(tr_2e), "--sample-every", "2",
            ]
            if is_ref:
                cmd_2e.extend([
                    "--extended-trace", "--vn-every", "8",
                    "--schmidt-csv", str(RES / "optionA_schmidt_E014.csv"),
                ])
            res_2e = run_json_cmd(cmd_2e, f"A1_2e_E0={tag}")

            cmd_sae = [
                str(BIN / "tdse2e_1d1d"),
                "--Nx", "551", "--dx", "0.24", "--a2", "0.50",
                "--sae-screened", "--sae-target-ip", "0.90362834",
                "--imag-width", "14.0", "--omega", str(omega), "--E0", str(e0),
                "--cycles", "6", "--ramp", "1", "--dt", "0.05",
                "--imag-steps", "1000", "--imag-dt", "0.04", "--threads", "12",
                "--core-radius", "5.0", "--trace-csv", str(tr_sae), "--sample-every", "2",
            ]
            if is_ref:
                cmd_sae.append("--extended-trace")
            res_sae = run_json_cmd(cmd_sae, f"A1_SAE_E0={tag}")

            d2 = np.genfromtxt(tr_2e, delimiter=",", names=True)
            ds = np.genfromtxt(tr_sae, delimiter=",", names=True)
            o2, p2 = compute_hhg_spectrum(d2["t"], d2["acc"], omega, 1.0 * T0, 5.0 * T0)
            os_, ps = compute_hhg_spectrum(ds["t"], ds["acc"], omega, 1.0 * T0, 5.0 * T0)

            spec_path = RES / f"optionA_hhg_E0_{tag}.csv"
            with open(spec_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["harmonic_order", "power_2e", "power_sae"])
                mask_out = o2 <= 280.0
                for ho, pw2, pws in zip(o2[mask_out], p2[mask_out], ps[mask_out]):
                    w.writerow([f"{ho:.8f}", f"{pw2:.12e}", f"{pws:.12e}"])

            up = e0 * e0 / (4.0 * omega * omega)
            ip1 = abs(res_sae["imag_final_energy"])
            i0 = abs(res_2e["imag_final_energy"])
            c_sae_w = (ip1 + 3.17 * up) / omega
            c_nsdr1_w = (i0 + 4.68 * up) / omega
            c_nsdr2_w = (i0 + 5.53 * up) / omega

            d_ord = float(o2[1] - o2[0])
            m_prim = (o2 >= 7.0) & (o2 <= c_sae_w)
            m_sec_lo = (ip1 + 3.5 * up) / omega
            m_sec_hi = (i0 + 5.8 * up) / omega
            m_sec = (o2 >= m_sec_lo) & (o2 <= m_sec_hi)

            y_2e_prim = float(np.sum(p2[m_prim]) * d_ord)
            y_sae_prim = float(np.sum(ps[m_prim]) * d_ord)
            y_2e_sec = float(np.sum(p2[m_sec]) * d_ord)
            y_sae_sec = float(np.sum(ps[m_sec]) * d_ord)
            sec_enhancement = y_2e_sec / max(1e-30, y_sae_sec)

            row = {
                "E0": e0,
                "I_W_cm2": 3.509445e16 * (e0 ** 2),
                "Up_au": up,
                "sae_sigma": res_sae["sae_sigma"],
                "e0_2e_au": res_2e["imag_final_energy"],
                "e0_sae_au": res_sae["imag_final_energy"],
                "cutoff_sae_w": c_sae_w,
                "cutoff_nsdr1_w": c_nsdr1_w,
                "cutoff_nsdr2_w": c_nsdr2_w,
                "yield_2e_primary": y_2e_prim,
                "yield_sae_primary": y_sae_prim,
                "yield_2e_nsdr_band": y_2e_sec,
                "yield_sae_nsdr_band": y_sae_sec,
                "nsdr_vs_sae_ratio": sec_enhancement,
                "gs_s_lin": res_2e["gs_s_lin"],
                "final_s_lin": res_2e["final_s_lin"],
                "gs_s_vn": res_2e["gs_s_vn"],
                "final_s_vn": res_2e["final_s_vn"],
                "final_k_eff": res_2e["final_k_eff"],
                "final_norm_2e": res_2e["final_norm"],
                "final_norm_sae": res_sae["final_norm"],
                "final_p_bb": res_2e["final_p_bb"],
                "final_p_bi": res_2e["final_p_bi"],
                "final_p_ii": res_2e["final_p_ii"],
            }
            rows.append(row)
            print(f"  E0={e0:.2f} (Up={up:.3f}): SAE cut={c_sae_w:.1f}w, NSDR1={c_nsdr1_w:.1f}w, NSDR2={c_nsdr2_w:.1f}w | "
                  f"2e/SAE band ratio={sec_enhancement:.2e} | S_vN: {res_2e['gs_s_vn']:.4f}->{res_2e['final_s_vn']:.4f} | "
                  f"P_II={res_2e['final_p_ii']:.3e}", flush=True)

    return {"omega": omega, "runs": rows}


def run_campaign_a2() -> dict:
    print("\n================ Campaign A2: 3D+3D qprop2e 28-Channel Strong-Field Anchor ================", flush=True)
    ckpt_path = CKPT / "he3d_gs_lmax3.ckpt"
    gs_out = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "140", "--dr", "0.16", "--Z", "2.0", "--S", "0", "--lmax", "3", "--Lmax", "0",
        "--imag-steps", "2000", "--imag-dt", "0.008", "--threads", "12",
        "--save-ckpt", str(ckpt_path),
    ], "A2_3d_gs_relax_lmax3_Lmax0")

    omega = 0.114
    e0 = 0.14
    trace_path = RES / "optionA_he3d_28ch_trace.csv"
    rt_out = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "140", "--dr", "0.16", "--Z", "2.0", "--S", "0", "--lmax", "3", "--Lmax", "4",
        "--omega", str(omega), "--E0", str(e0), "--cycles", "5", "--dt", "0.04",
        "--imag-width", "4.0", "--threads", "12", "--core-radius", "5.0",
        "--load-ckpt", str(ckpt_path), "--trace-csv", str(trace_path), "--sample-every", "2",
    ], "A2_3d_28ch_5cyc_realtime")

    d3 = np.genfromtxt(trace_path, delimiter=",", names=True)
    T0 = 2.0 * np.pi / omega
    o3, p3 = compute_hhg_spectrum(d3["t"], d3["acc_z"], omega, 0.5 * T0, 4.5 * T0)
    spec_path = RES / "optionA_he3d_28ch_hhg.csv"
    with open(spec_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["harmonic_order", "power"])
        m = o3 <= 40.0
        for ho, pw in zip(o3[m], p3[m]):
            w.writerow([f"{ho:.8f}", f"{pw:.12e}"])

    # Group final channel populations by L=0..4
    # Reconstruct L labels matching Qprop2eSolver::build_channels order
    lmax, Lmax = 3, 4
    L_pops = {str(L): 0.0 for L in range(Lmax + 1)}
    idx = 0
    for L in range(Lmax + 1):
        for l1 in range(lmax + 1):
            for l2 in range(lmax + 1):
                if L < abs(l1 - l2) or L > l1 + l2:
                    continue
                if ((l1 + l2 + L) & 1) != 0:
                    continue
                L_pops[str(L)] += rt_out["channel_pops"][idx]
                idx += 1

    up = e0 * e0 / (4.0 * omega * omega)
    cutoff_3d_w = (0.9037 + 3.17 * up) / omega
    print(f"  3D 28ch E0_gs={gs_out['imag_final_energy']:.6f} a.u., vee_aux={rt_out['vee_aux_bytes']} B, "
          f"S_lin: {rt_out['gs_s_lin']:.5f}->{rt_out['final_s_lin']:.5f}, norm={rt_out['final_norm']:.5f}, "
          f"P_BB={rt_out['final_p_bb']:.5f}, P_BI={rt_out['final_p_bi']:.5f}, P_II={rt_out['final_p_ii']:.3e}", flush=True)

    return {
        "Nr": 140,
        "dr": 0.16,
        "lmax": lmax,
        "Lmax": Lmax,
        "n_chan": rt_out["n_chan"],
        "omega": omega,
        "E0": e0,
        "Up_au": up,
        "cutoff_sae_w": cutoff_3d_w,
        "vee_aux_bytes": rt_out["vee_aux_bytes"],
        "gs_energy_au": gs_out["imag_final_energy"],
        "gs_s_lin": rt_out["gs_s_lin"],
        "final_s_lin": rt_out["final_s_lin"],
        "final_norm": rt_out["final_norm"],
        "final_exch_residual": rt_out["final_exch_residual"],
        "final_p_bb": rt_out["final_p_bb"],
        "final_p_bi": rt_out["final_p_bi"],
        "final_p_ii": rt_out["final_p_ii"],
        "L_pops": L_pops,
        "real_wall_ms": rt_out["real_wall_ms"],
    }


def run_campaign_b() -> dict:
    print("\n================ Campaign B: Matter-Light Entanglement & Squeezed-Vacuum HHG ================", flush=True)
    omega = 0.05695419
    e0 = 0.065
    g_coup = 0.015
    q_orders = list(range(3, 44, 2))
    sweep_rows = []
    max_p_top = 0.0

    for q in q_orders:
        vac = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "401", "--dx", "0.25", "--Nph", "36", "--atom", "he_sae",
            "--imag-width", "12.0", "--omega", str(omega), "--E0", str(e0),
            "--cycles", "6", "--ramp", "1", "--harm-order", str(q), "--g-coup", str(g_coup),
            "--photon-init", "vacuum", "--threads", "12",
        ], f"B_vac_Q={q}")
        sq = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "401", "--dx", "0.25", "--Nph", "36", "--atom", "he_sae",
            "--imag-width", "12.0", "--omega", str(omega), "--E0", str(e0),
            "--cycles", "6", "--ramp", "1", "--harm-order", str(q), "--g-coup", str(g_coup),
            "--photon-init", "squeezed", "--squeeze-r", "0.6", "--threads", "12",
        ], f"B_sqz_Q={q}")

        max_p_top = max(max_p_top, vac["p_n_top"], sq["p_n_top"])
        assert sq["p_n_top"] < 1e-6, f"Fock cutoff boundary reflection at Q={q}: p_n_top={sq['p_n_top']}"

        sweep_rows.append({
            "Q": q,
            "omega_q": vac["omega_q"],
            "vac_mean_n": vac["final_mean_n"],
            "vac_s_lin_ml": vac["final_s_lin_ml"],
            "vac_s_vn_ml": vac["final_s_vn_ml"],
            "vac_mandel_Q": vac["final_mandel_Q"],
            "vac_p_excited": vac["p_excited_photons"],
            "sqz_init_mean_n": sq["init_mean_n"],
            "sqz_final_mean_n": sq["final_mean_n"],
            "sqz_delta_mean_n": sq["delta_mean_n"],
            "sqz_s_lin_ml": sq["final_s_lin_ml"],
            "sqz_s_vn_ml": sq["final_s_vn_ml"],
            "sqz_init_mandel_Q": sq["init_mandel_Q"],
            "sqz_final_mandel_Q": sq["final_mandel_Q"],
            "sqz_final_norm": sq["final_norm"],
        })

    sweep_csv = RES / "optionB_qed_sweep.csv"
    with open(sweep_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader()
        w.writerows(sweep_rows)

    wig_res = run_json_cmd([
        str(BIN / "tdse1e_qed"),
        "--Nx", "401", "--dx", "0.25", "--Nph", "36", "--atom", "he_sae",
        "--imag-width", "12.0", "--omega", str(omega), "--E0", str(e0),
        "--cycles", "6", "--ramp", "1", "--harm-order", "15", "--g-coup", "0.025",
        "--photon-init", "vacuum", "--threads", "12",
        "--wigner-state", "heralded_gs", "--wigner-grid", "81", "--wigner-lim", "3.5",
        "--wigner-csv", str(RES / "optionB_wigner_Q15.csv"),
        "--pdist-csv", str(RES / "optionB_pdist_Q15.csv"),
    ], "B_heralded_Wigner_Q15")

    up = e0 * e0 / (4.0 * omega * omega)
    cutoff_w = (0.903628 + 3.17 * up) / omega
    print(f"  QED sweep done (max p_n_top={max_p_top:.2e}, cutoff={cutoff_w:.1f}w) | "
          f"Q=15 Wigner_min={wig_res['wigner_min']:.4f}, int={wig_res['wigner_integral']:.5f}", flush=True)

    return {
        "omega": omega,
        "E0": e0,
        "Up_au": up,
        "cutoff_sae_w": cutoff_w,
        "g_coup": g_coup,
        "Nph": 36,
        "squeeze_r": 0.6,
        "max_p_n_top": max_p_top,
        "sweep": sweep_rows,
        "wigner_Q15": {
            "g_coup": 0.025,
            "harm_order": 15,
            "wigner_grid": 81,
            "wigner_lim": 3.5,
            "wigner_min": wig_res["wigner_min"],
            "wigner_max": wig_res["wigner_max"],
            "wigner_integral": wig_res["wigner_integral"],
            "final_s_vn_ml": wig_res["final_s_vn_ml"],
            "final_mean_n": wig_res["final_mean_n"],
        },
    }


def main() -> int:
    summary = {
        "campaign_a1": run_campaign_a1(),
        "campaign_a2": run_campaign_a2(),
        "campaign_b": run_campaign_b(),
    }
    out_file = RES / "option_ab_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL OPTION A + B CAMPAIGNS COMPLETE -> saved {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
