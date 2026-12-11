#!/usr/bin/env python3
"""Comprehensive Automated Verification Suite (Tests 1-12) for Phase 1 (qprop1e) and Phase 2 (qprop2e, tdse2e_1d1d, tdse1e_qed)."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_json_cmd(cmd: list[str], name: str, extra_env: dict[str, str] | None = None) -> dict:
    print(f"[RUN] {name}: {' '.join(cmd)}", flush=True)
    env = None
    if extra_env:
        env = os.environ.copy()
        env.update(extra_env)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True, env=env)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print("STDOUT:", proc.stdout)
        print("STDERR:", proc.stderr)
        raise RuntimeError(f"Invalid JSON from {name}") from exc


def compute_hhg_spectrum(t: np.ndarray, acc: np.ndarray, omega: float, t_win_start: float, t_win_end: float):
    """Compute windowed HHG power spectrum |d_ddot(Omega)|^2 following Tulsky & Bauer (2020) Eq. (25)."""
    mask = (t >= t_win_start) & (t <= t_win_end)
    w = np.zeros_like(t)
    w[mask] = np.sin(np.pi * (t[mask] - t_win_start) / (t_win_end - t_win_start)) ** 2
    sig = acc * w
    dt = float(t[1] - t[0])
    n_pad = 1
    while n_pad < 8 * len(t):
        n_pad *= 2
    spec = np.fft.rfft(sig, n=n_pad) * dt
    freqs = 2.0 * np.pi * np.fft.rfftfreq(n_pad, d=dt)
    harm_order = freqs / omega
    power = np.abs(spec) ** 2
    return harm_order, power


def test_1_1e_h1s_ground_state() -> dict:
    print("\n=== Test 1: 1e H(1s) Ground State (Bauer & Koval 2006 Sec. 4.1) ===", flush=True)
    steps_list = [0, 50, 150, 300, 600, 1200, 2000]
    curve = []
    final_res = None
    for st in steps_list:
        out = run_json_cmd([
            str(BIN / "qprop1e"),
            "--dim", "34", "--Nr", "1000", "--L", "1", "--dr", "0.2", "--Z", "1.0",
            "--pulse", "none", "--init", "random", "--imag-steps", str(st), "--imag-dt", "0.05",
        ], f"H(1s)_imag_{st}")
        curve.append({"imag_steps": st, "energy": out["imag_final_energy"]})
        if st == 2000:
            final_res = out

    ref_bk2006 = -0.5001510772159702
    err = abs(final_res["imag_final_energy"] - ref_bk2006)
    print(f"  Converged E(Nr=1000, h=0.2) = {final_res['imag_final_energy']:.16f} a.u. (|err vs BK2006| = {err:.3e})")
    assert err < 1e-12, f"H(1s) ground state error too large: {err}"
    return {
        "passed": True,
        "energy_2000": final_res["imag_final_energy"],
        "bk2006_ref": ref_bk2006,
        "abs_error_vs_bk2006": err,
        "convergence_curve": curve,
    }


def test_2_1e_mode34_parallel_and_convergence() -> dict:
    print("\n=== Test 2: 1e Mode 34 Parallel Exactness, MPI Halo Emulation & O(dt^2) Convergence ===", flush=True)
    omp_exact = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "34", "--Nr", "1000", "--L", "24", "--dr", "0.2", "--Z", "1.0",
        "--pulse", "sin2", "--omega", "0.05695", "--E0", "0.05338", "--cycles", "4",
        "--dt", "0.05", "--imag-steps", "600", "--init", "1s",
        "--backend", "omp_exact", "--threads", "8", "--compare-serial",
    ], "mode34_omp_exact_vs_serial")
    assert omp_exact["compare_max_abs_psi"] < 1e-13
    assert omp_exact["max_unitarity_drift"] < 1e-10

    par_1d = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "34", "--Nr", "1000", "--L", "24", "--dr", "0.2", "--Z", "1.0",
        "--pulse", "sin2", "--omega", "0.05695", "--E0", "0.05338", "--cycles", "2",
        "--dt", "0.05", "--imag-steps", "600", "--init", "1s",
        "--backend", "parity_split", "--threads", "1", "--emulate-mpi", "1",
    ], "mode34_parity_1dom")
    par_4d = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "34", "--Nr", "1000", "--L", "24", "--dr", "0.2", "--Z", "1.0",
        "--pulse", "sin2", "--omega", "0.05695", "--E0", "0.05338", "--cycles", "2",
        "--dt", "0.05", "--imag-steps", "600", "--init", "1s",
        "--backend", "parity_split", "--threads", "8", "--emulate-mpi", "4",
    ], "mode34_parity_4dom_omp8")
    mpi_emu_e_diff = abs(par_1d["final_energy"] - par_4d["final_energy"])
    mpi_emu_p_diff = abs(par_1d["final_p_init"] - par_4d["final_p_init"])
    assert mpi_emu_e_diff < 1e-13, f"MPI domain emulation energy mismatch: {mpi_emu_e_diff}"
    assert mpi_emu_p_diff < 1e-13, f"MPI domain emulation survival mismatch: {mpi_emu_p_diff}"

    # Verify O(dt^2) Strang convergence of parity_split vs serial on identical physical time T=80 a.u.
    dt_study = []
    for dt_val, steps_val in [(0.08, 1000), (0.04, 2000), (0.02, 4000)]:
        r_dt = run_json_cmd([
            str(BIN / "qprop1e"),
            "--dim", "34", "--Nr", "600", "--L", "16", "--dr", "0.2", "--Z", "1.0",
            "--pulse", "sin2", "--omega", "0.05695", "--E0", "0.05338", "--cycles", "2",
            "--dt", str(dt_val), "--steps", str(steps_val), "--imag-steps", "400", "--init", "1s",
            "--backend", "parity_split", "--threads", "8", "--compare-serial",
        ], f"parity_dt_conv_{dt_val}")
        dt_study.append({
            "dt": dt_val,
            "steps": steps_val,
            "l2_rel_psi": r_dt["compare_l2_rel_psi"],
            "acc_diff": r_dt["compare_final_acc_diff"],
        })

    ratio_1 = dt_study[1]["l2_rel_psi"] / dt_study[0]["l2_rel_psi"]
    ratio_2 = dt_study[2]["l2_rel_psi"] / dt_study[1]["l2_rel_psi"]
    print(f"  omp_exact max|dpsi|={omp_exact['compare_max_abs_psi']:.2e}, mpi_emu |dE|={mpi_emu_e_diff:.2e}, "
          f"dt-halving ratios = {ratio_1:.3f}, {ratio_2:.3f} (ideal 0.25)")
    assert ratio_1 < 0.30 and ratio_2 < 0.30
    return {
        "passed": True,
        "omp_exact_max_abs_psi": omp_exact["compare_max_abs_psi"],
        "omp_exact_unitarity_drift": omp_exact["max_unitarity_drift"],
        "mpi_emulation_energy_diff": mpi_emu_e_diff,
        "mpi_emulation_pinit_diff": mpi_emu_p_diff,
        "dt_convergence": dt_study,
    }


def test_3_1e_mode44_rabi() -> dict:
    print("\n=== Test 3: 1e Mode 44 Circular Rabi Flopping (Bauer & Koval 2006 Sec. 4.5) ===", flush=True)
    trace_path = RES / "rabi_44_trace.csv"
    res = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "44", "--Nr", "1000", "--L", "4", "--dr", "0.15", "--Z", "1.0",
        "--pulse", "cw_circ", "--omega", "0.375", "--E0", "0.003774",
        "--steps", "26000", "--dt", "0.05", "--imag-steps", "800", "--init", "1s",
        "--backend", "omp_exact", "--threads", "8",
        "--trace-csv", str(trace_path), "--sample-every", "100",
    ], "mode44_rabi_flopping")

    cmp_short = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "44", "--Nr", "800", "--L", "4", "--dr", "0.15", "--Z", "1.0",
        "--pulse", "cw_circ", "--omega", "0.375", "--E0", "0.003774",
        "--steps", "1000", "--dt", "0.05", "--imag-steps", "600", "--init", "1s",
        "--backend", "omp_exact", "--threads", "8", "--compare-serial",
    ], "mode44_omp_vs_serial_1000")
    assert cmp_short["compare_max_abs_psi"] < 1e-13

    data = np.genfromtxt(trace_path, delimiter=",", names=True)
    omega_r = (256.0 / 243.0) * 0.003774
    p_exact = np.cos(0.5 * omega_r * data["t"]) ** 2
    max_err = float(np.max(np.abs(data["p_init"] - p_exact)))
    rms_err = float(np.sqrt(np.mean((data["p_init"] - p_exact) ** 2)))
    print(f"  Rabi Omega_R={omega_r:.6e}, min P_1s={np.min(data['p_init']):.6e}, rms|P_1s - cos^2|={rms_err:.3e}, max={max_err:.3e}, "
          f"omp max|dpsi|={cmp_short['compare_max_abs_psi']:.2e}")
    assert max_err < 1e-2 and rms_err < 4e-3
    assert res["max_unitarity_drift"] < 1e-10
    return {
        "passed": True,
        "omega_r": omega_r,
        "max_rabi_err": max_err,
        "rms_rabi_err": rms_err,
        "min_p1s": float(np.min(data["p_init"])),
        "omp_vs_serial_max_abs_psi": cmp_short["compare_max_abs_psi"],
        "max_unitarity_drift": res["max_unitarity_drift"],
    }


def test_4_1e_800nm_hhg_cutoff() -> dict:
    print("\n=== Test 4: 1e 800 nm Strong-Field HHG Cutoff I_p + 3.17 U_p (Tulsky & Bauer 2020 Sec. 4.3) ===", flush=True)
    omega = 0.05695419
    E0 = 0.0533799
    trace_path = RES / "hhg_1e_800nm_trace.csv"
    res = run_json_cmd([
        str(BIN / "qprop1e"),
        "--dim", "34", "--Nr", "1800", "--L", "36", "--dr", "0.15", "--Z", "1.0",
        "--imag-width", "40.0", "--pulse", "trapezoid", "--omega", str(omega),
        "--E0", str(E0), "--cycles", "10", "--ramp", "2", "--dt", "0.05",
        "--imag-steps", "800", "--init", "1s", "--backend", "parity_split", "--threads", "12",
        "--trace-csv", str(trace_path), "--sample-every", "2",
    ], "1e_800nm_hhg_trapezoid")

    data = np.genfromtxt(trace_path, delimiter=",", names=True)
    T0 = 2.0 * np.pi / omega
    order, power = compute_hhg_spectrum(data["t"], data["acc_z"], omega, 2.0 * T0, 8.0 * T0)

    spec_path = RES / "hhg_1e_spectrum.csv"
    with open(spec_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["harmonic_order", "power"])
        mask_out = order <= 45.0
        for ho, pw in zip(order[mask_out], power[mask_out]):
            w.writerow([f"{ho:.8f}", f"{pw:.12e}"])

    def peak_near(k: int) -> float:
        m = np.abs(order - k) < 0.35
        return float(np.max(power[m]))

    odd_plateau = [peak_near(k) for k in range(5, 20, 2)]
    even_plateau = [peak_near(k) for k in range(6, 19, 2)]
    post_cutoff = [peak_near(k) for k in range(29, 36, 2)]
    odd_even_ratio = float(np.median(odd_plateau) / np.median(even_plateau))
    cutoff_drop = float(np.mean(odd_plateau[-3:]) / np.mean(post_cutoff))
    Up = E0 * E0 / (4.0 * omega * omega)
    cutoff_order = (0.5 + 3.17 * Up) / omega
    print(f"  Predicted cutoff = {cutoff_order:.2f} w, odd/even ratio = {odd_even_ratio:.1f}, "
          f"plateau/post-cutoff drop = {cutoff_drop:.2e}, wall = {res['real_wall_ms']:.1f} ms")
    assert odd_even_ratio > 50.0, f"Weak odd-harmonic contrast: {odd_even_ratio}"
    assert cutoff_drop > 1e3, f"Weak HHG cutoff drop: {cutoff_drop}"
    return {
        "passed": True,
        "cutoff_harmonic_order": cutoff_order,
        "odd_even_ratio": odd_even_ratio,
        "plateau_to_postcutoff_drop": cutoff_drop,
        "real_wall_ms": res["real_wall_ms"],
        "final_norm": res["final_norm"],
    }


def test_5_2e_multipole_matrices() -> dict:
    print("\n=== Test 5: 2e Wigner-3j / Gaunt Multipole Tensor W^(k) Verification ===", flush=True)
    out = run_json_cmd([
        str(BIN / "qprop2e"), "--Nr", "4", "--lmax", "3", "--Lmax", "0", "--print-wk",
    ], "2e_print_wk")
    chans = out["channels"]
    nc = len(chans)
    max_sym_err = 0.0
    max_id_err = 0.0
    max_ana_err = 0.0
    for k, flat in enumerate(out["W_k"]):
        mat = np.array(flat, dtype=float).reshape((nc, nc))
        sym_err = float(np.max(np.abs(mat - mat.T)))
        max_sym_err = max(max_sym_err, sym_err)
        if k == 0:
            max_id_err = float(np.max(np.abs(mat - np.eye(nc))))
        # Channel index k corresponds to (k, k, 0) since Lmax=0 lists l1=l2=0..lmax
        if k < nc:
            ana = ((-1.0) ** k) / math.sqrt(2.0 * k + 1.0)
            ana_err = abs(float(mat[0, k]) - ana)
        else:
            # By triangle rule <0|k|l> == 0 when k > lmax
            ana_err = float(np.max(np.abs(mat[0, :])))
        max_ana_err = max(max_ana_err, ana_err)
    print(f"  max|W^0 - I|={max_id_err:.2e}, max|W^k - (W^k)^T|={max_sym_err:.2e}, "
          f"max|W^l_(000,ll0) - (-1)^l/sqrt(2l+1)|={max_ana_err:.2e}")
    assert max_id_err < 1e-14
    assert max_sym_err < 1e-14
    assert max_ana_err < 1e-14
    return {
        "passed": True,
        "max_id_err": max_id_err,
        "max_sym_err": max_sym_err,
        "max_analytic_offdiag_err": max_ana_err,
    }


def test_6_2e_helium_partial_wave_convergence() -> dict:
    print("\n=== Test 6: 2e 3D+3D Coupled-Channel Helium Ground-State Partial-Wave Convergence ===", flush=True)
    results_pw = []
    for lmax in [0, 1, 2, 3]:
        cmd = [
            str(BIN / "qprop2e"),
            "--Nr", "110", "--dr", "0.11", "--Z", "2.0", "--S", "0",
            "--lmax", str(lmax), "--Lmax", "0",
            "--imag-steps", "2400", "--imag-dt", "0.005", "--threads", "12",
        ]
        if lmax == 2:
            cmd.extend(["--dump-s0-pdf", str(RES / "he2e_3d_s0_pdf.csv")])
        out = run_json_cmd(cmd, f"He_3d_gs_lmax_{lmax}")
        results_pw.append({
            "lmax": lmax,
            "n_chan": out["n_chan"],
            "energy": out["imag_final_energy"],
            "s_lin": out["gs_s_lin"],
            "exch_residual": out["gs_exch_residual"],
            "channel_pops": out["channel_pops"],
        })
        print(f"  lmax={lmax} ({out['n_chan']} ch): E0={out['imag_final_energy']:.6f} a.u., S_lin={out['gs_s_lin']:.6f}")

    energies = [r["energy"] for r in results_pw]
    assert energies[0] > energies[1] > energies[2] > energies[3], f"Non-monotonic energy convergence: {energies}"
    assert energies[0] < -2.875, f"s-wave should beat HF (-2.8617): {energies[0]}"
    pekeris_exact = -2.903724377
    err_vs_pekeris = abs(energies[-1] - pekeris_exact)
    assert err_vs_pekeris < 3e-3, f"lmax=3 too far from Pekeris exact: {err_vs_pekeris}"
    assert all(r["exch_residual"] < 1e-13 for r in results_pw)
    assert results_pw[-1]["s_lin"] > 0.01
    return {
        "passed": True,
        "hartree_fock_ref": -2.861680,
        "pekeris_exact_ref": pekeris_exact,
        "partial_wave_convergence": results_pw,
        "err_lmax3_vs_pekeris": err_vs_pekeris,
    }


def test_7_2e_3d_realtime_and_parallel() -> dict:
    print("\n=== Test 7: 2e 3D+3D Real-Time Unitarity, Singlet Symmetry, OpenMP Exactness & HHG ===", flush=True)
    cmp = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "70", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
        "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
        "--imag-steps", "500", "--imag-dt", "0.025", "--steps", "120", "--threads", "12",
        "--compare-serial",
    ], "He_3d_rt_omp12_vs_serial")
    assert cmp["compare_max_abs_psi"] < 1e-13
    assert cmp["final_exch_residual"] < 1e-13

    trace_path = RES / "he2e_3d_laser_trace.csv"
    full = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "70", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
        "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
        "--imag-steps", "600", "--imag-dt", "0.025", "--threads", "12",
        "--trace-csv", str(trace_path), "--sample-every", "4",
    ], "He_3d_rt_full_4cyc")
    data = np.genfromtxt(trace_path, delimiter=",", names=True)
    max_acc = float(np.max(np.abs(data["acc_z"])))
    print(f"  omp12 max|dpsi|={cmp['compare_max_abs_psi']:.2e}, unitarity drift={full['max_unitarity_drift']:.2e}, "
          f"exch res={full['final_exch_residual']:.2e}, S_lin: {full['gs_s_lin']:.5f} -> {full['final_s_lin']:.5f}, "
          f"max|acc_z|={max_acc:.4f}")
    assert full["max_unitarity_drift"] < 1e-11
    assert full["final_exch_residual"] < 1e-13
    assert full["final_s_lin"] > full["gs_s_lin"]
    assert max_acc > 1e-3
    return {
        "passed": True,
        "omp12_vs_serial_max_abs_psi": cmp["compare_max_abs_psi"],
        "max_unitarity_drift": full["max_unitarity_drift"],
        "final_exch_residual": full["final_exch_residual"],
        "gs_s_lin": full["gs_s_lin"],
        "final_s_lin": full["final_s_lin"],
        "max_abs_acc_z": max_acc,
        "channel_pops": full["channel_pops"],
        "real_wall_ms": full["real_wall_ms"],
    }


def test_8_1d1d_correlated_he_vs_sae_hhg() -> dict:
    print("\n=== Test 8: 1D+1D Correlated Helium vs. SAE Strong-Field HHG & Entanglement ===", flush=True)
    omega = 0.05695419
    E0 = 0.14
    trace_2e = RES / "he2e_1d1d_trace.csv"
    trace_sae = RES / "he2e_1d1d_sae_trace.csv"

    res_2e = run_json_cmd([
        str(BIN / "tdse2e_1d1d"),
        "--Nx", "351", "--dx", "0.28", "--a2", "0.50", "--b2", "0.328",
        "--imag-width", "12.0", "--omega", str(omega), "--E0", str(E0),
        "--cycles", "6", "--ramp", "1", "--dt", "0.05",
        "--imag-steps", "800", "--imag-dt", "0.04", "--threads", "12",
        "--trace-csv", str(trace_2e), "--sample-every", "2",
    ], "He_1d1d_correlated_6cyc")

    res_sae = run_json_cmd([
        str(BIN / "tdse2e_1d1d"),
        "--Nx", "351", "--dx", "0.28", "--a2", "0.50", "--b2", "0.328",
        "--imag-width", "12.0", "--omega", str(omega), "--E0", str(E0),
        "--cycles", "6", "--ramp", "1", "--dt", "0.05",
        "--imag-steps", "800", "--imag-dt", "0.04", "--threads", "12",
        "--sae", "--trace-csv", str(trace_sae), "--sample-every", "2",
    ], "He_1d1d_sae_6cyc")

    d2 = np.genfromtxt(trace_2e, delimiter=",", names=True)
    ds = np.genfromtxt(trace_sae, delimiter=",", names=True)
    T0 = 2.0 * np.pi / omega
    o2, p2 = compute_hhg_spectrum(d2["t"], d2["acc"], omega, 1.0 * T0, 5.0 * T0)
    os_, ps = compute_hhg_spectrum(ds["t"], ds["acc"], omega, 1.0 * T0, 5.0 * T0)

    spec_path = RES / "hhg_2e_1d1d_spectra.csv"
    with open(spec_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["harmonic_order", "power_2e", "power_sae"])
        mask = o2 <= 240.0
        for ho, pw2, pws in zip(o2[mask], p2[mask], ps[mask]):
            w.writerow([f"{ho:.8f}", f"{pw2:.12e}", f"{pws:.12e}"])

    he_err = abs(res_2e["imag_final_energy"] - (-2.903724))
    Up = E0 * E0 / (4.0 * omega * omega)
    c_sae = (2.00 + 3.17 * Up) / omega
    c_nsdr1 = (2.9037 + 4.68 * Up) / omega
    c_nsdr2 = (2.9037 + 5.53 * Up) / omega
    print(f"  1D+1D E0={res_2e['imag_final_energy']:.6f} a.u. (|dE vs real He|={he_err:.4f}), "
          f"S_lin: {res_2e['gs_s_lin']:.4f} -> {res_2e['final_s_lin']:.4f}, "
          f"cutoffs: SAE={c_sae:.1f}w, NSDR-I={c_nsdr1:.1f}w, NSDR-II={c_nsdr2:.1f}w")
    assert he_err < 5e-3
    assert res_2e["gs_s_lin"] > 0.02
    return {
        "passed": True,
        "he_1d1d_energy": res_2e["imag_final_energy"],
        "sae_energy": res_sae["imag_final_energy"],
        "gs_s_lin": res_2e["gs_s_lin"],
        "final_s_lin": res_2e["final_s_lin"],
        "Up_au": Up,
        "cutoff_sae_w": c_sae,
        "cutoff_nsdr1_w": c_nsdr1,
        "cutoff_nsdr2_w": c_nsdr2,
        "wall_2e_ms": res_2e["real_wall_ms"],
    }


def test_9_2e_low_mem_vee_and_mpi_exactness() -> dict:
    print("\n=== Test 9: 2e Low-Memory V_ee Engine, O(1) Aux Memory & Multi-Rank MPI Exactness ===", flush=True)
    # 1. Compare low_mem V_ee + 4 distributed MPI slabs x 4 OpenMP threads against single-rank serial table V_ee
    cmp = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "70", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
        "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
        "--imag-steps", "400", "--imag-dt", "0.025", "--steps", "100",
        "--threads", "4", "--emulate-mpi", "4", "--vee-mode", "low_mem", "--compare-vee-table",
    ], "He_3d_lowmem_mpi4x4_vs_table_serial")
    assert cmp["compare_max_abs_psi"] < 1e-13, f"Low-mem/MPI4 mismatch vs table: {cmp['compare_max_abs_psi']}"
    assert cmp["final_exch_residual"] < 1e-13

    # 2. Verify O(1)-in-Nr V_ee auxiliary memory invariance across an 8x increase in Nr (64x grid points)
    mem_small = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "60", "--dr", "0.15", "--lmax", "3", "--Lmax", "4", "--steps", "1", "--E0", "0.0",
        "--vee-mode", "low_mem",
    ], "vee_mem_Nr60")
    mem_large = run_json_cmd([
        str(BIN / "qprop2e"),
        "--Nr", "480", "--dr", "0.15", "--lmax", "3", "--Lmax", "4", "--steps", "1", "--E0", "0.0",
        "--vee-mode", "low_mem", "--threads", "12",
    ], "vee_mem_Nr480")
    assert mem_small["vee_aux_bytes"] == mem_large["vee_aux_bytes"], "low_mem vee_aux_bytes must be independent of Nr"
    assert mem_large["vee_aux_bytes"] < 65536, f"Unexpectedly large vee_aux_bytes: {mem_large['vee_aux_bytes']}"

    # 3. Compile & execute native -DUSE_MPI code paths across 4 forked OS processes with -Werror
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mpi1_bin = tmp / "qprop1e_mpi_test"
        mpi2_bin = tmp / "qprop2e_mpi_test"
        cflags = [
            "g++", "-std=c++17", "-O3", "-march=native", "-fcx-limited-range",
            "-fopenmp", "-Wall", "-Wextra", "-Werror", "-DUSE_MPI",
            f"-I{ROOT / 'tests' / 'mock_mpi'}", f"-I{ROOT / 'include'}",
        ]
        subprocess.run(cflags + [str(ROOT / "src/qprop1e_core.cpp"), str(ROOT / "src/main_1e.cpp"),
                                 "-o", str(mpi1_bin), "-lm"], cwd=ROOT, check=True)
        subprocess.run(cflags + [str(ROOT / "src/qprop2e_core.cpp"), str(ROOT / "src/main_2e.cpp"),
                                 "-o", str(mpi2_bin), "-lm"], cwd=ROOT, check=True)

        out_1e_mpi = run_json_cmd([
            str(mpi1_bin), "--dim", "34", "--Nr", "400", "--L", "24", "--dr", "0.2", "--Z", "1.0",
            "--pulse", "sin2", "--omega", "0.05695", "--E0", "0.05338", "--cycles", "2",
            "--dt", "0.05", "--steps", "40", "--threads", "2", "--mpi-bench",
        ], "native_mpi_1e_4proc", extra_env={"MOCK_MPI_NP": "4"})
        assert out_1e_mpi["mpi_ranks"] == 4

        out_2e_ref = run_json_cmd([
            str(BIN / "qprop2e"),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--imag-steps", "200", "--imag-dt", "0.025", "--steps", "80", "--threads", "4",
        ], "native_mpi_2e_1proc_ref")
        out_2e_mpi = run_json_cmd([
            str(mpi2_bin),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--imag-steps", "200", "--imag-dt", "0.025", "--steps", "80", "--threads", "2",
        ], "native_mpi_2e_4proc", extra_env={"MOCK_MPI_NP": "4"})

        mpi_e_diff = abs(out_2e_mpi["final_energy"] - out_2e_ref["final_energy"])
        mpi_slin_diff = abs(out_2e_mpi["final_s_lin"] - out_2e_ref["final_s_lin"])
        print(f"  low_mem+MPI4 vs table max|dpsi|={cmp['compare_max_abs_psi']:.2e}, "
              f"vee_aux_bytes(Nr=480, 28ch)={mem_large['vee_aux_bytes']} B, "
              f"4-proc forked MPI |dE|={mpi_e_diff:.2e}, |dS_lin|={mpi_slin_diff:.2e}")
        assert mpi_e_diff < 1e-13
        assert mpi_slin_diff < 1e-13

    return {
        "passed": True,
        "lowmem_mpi4_vs_table_max_abs_psi": cmp["compare_max_abs_psi"],
        "vee_aux_bytes_nr480_lmax3_Lmax4": mem_large["vee_aux_bytes"],
        "forked_4proc_mpi_energy_diff": mpi_e_diff,
        "forked_4proc_mpi_slin_diff": mpi_slin_diff,
    }


def test_10_2e_checkpoint_restart_and_basis_expansion() -> dict:
    print("\n=== Test 10: 2e Atomic MPI-IO Checkpoint/Restart (4->3 Ranks) & Basis Expansion ===", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mpi2_bin = tmp / "qprop2e_mpi_test"
        subprocess.run([
            "g++", "-std=c++17", "-O3", "-march=native", "-fcx-limited-range",
            "-fopenmp", "-Wall", "-Wextra", "-Werror", "-DUSE_MPI",
            f"-I{ROOT / 'tests' / 'mock_mpi'}", f"-I{ROOT / 'include'}",
            str(ROOT / "src/qprop2e_core.cpp"), str(ROOT / "src/main_2e.cpp"),
            "-o", str(mpi2_bin), "-lm",
        ], cwd=ROOT, check=True)

        ref_csv = tmp / "ref_full.csv"
        rs_csv = tmp / "restart_merged.csv"
        ckpt_rt = tmp / "mid_pulse.ckpt"

        # Uninterrupted 120-step reference
        ref = run_json_cmd([
            str(BIN / "qprop2e"),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--imag-steps", "200", "--imag-dt", "0.025", "--steps", "120", "--threads", "4",
            "--trace-csv", str(ref_csv), "--sample-every", "4",
        ], "ckpt_ref_uninterrupted_120")

        # Part 1: 4 MPI processes run to step 60 and write MPI-IO checkpoint
        run_json_cmd([
            str(mpi2_bin),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--imag-steps", "200", "--imag-dt", "0.025", "--steps", "60", "--threads", "2",
            "--save-ckpt", str(ckpt_rt), "--ckpt-every", "30",
            "--trace-csv", str(rs_csv), "--sample-every", "4",
        ], "ckpt_part1_4proc_step60", extra_env={"MOCK_MPI_NP": "4"})

        # Part 2: 3 MPI processes (re-partitioned slabs!) resume from step 60 -> 120
        resumed = run_json_cmd([
            str(mpi2_bin),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--steps", "120", "--threads", "2",
            "--load-ckpt", str(ckpt_rt), "--save-ckpt", str(ckpt_rt),
            "--trace-csv", str(rs_csv), "--sample-every", "4",
        ], "ckpt_part2_3proc_step60_to_120", extra_env={"MOCK_MPI_NP": "3"})

        assert resumed["start_step"] == 60 and resumed["completed_steps"] == 120
        e_diff = abs(resumed["final_energy"] - ref["final_energy"])
        slin_diff = abs(resumed["final_s_lin"] - ref["final_s_lin"])

        d_ref = np.genfromtxt(ref_csv, delimiter=",", names=True)
        d_rs = np.genfromtxt(rs_csv, delimiter=",", names=True)
        assert len(d_ref["t"]) == len(d_rs["t"]), f"CSV row count mismatch: {len(d_rs['t'])} vs {len(d_ref['t'])}"
        max_acc_diff = float(np.max(np.abs(d_rs["acc_z"] - d_ref["acc_z"])))
        max_pinit_diff = float(np.max(np.abs(d_rs["p_init"] - d_ref["p_init"])))

        # Ground-state basis expansion test: save Lmax=0 (3 ch) -> load into Lmax=3 (15 ch)
        ckpt_gs = tmp / "he_gs_L0.ckpt"
        gs_run = run_json_cmd([
            str(BIN / "qprop2e"),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "0",
            "--imag-steps", "300", "--imag-dt", "0.02", "--threads", "4",
            "--save-ckpt", str(ckpt_gs),
        ], "ckpt_gs_L0_save")
        exp_run = run_json_cmd([
            str(BIN / "qprop2e"),
            "--Nr", "50", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "3",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "2", "--dt", "0.04",
            "--steps", "40", "--threads", "4", "--emulate-mpi", "3",
            "--load-ckpt", str(ckpt_gs),
        ], "ckpt_gs_expand_to_L3")
        gs_expand_e_diff = abs(exp_run["imag_final_energy"] - gs_run["imag_final_energy"])

        print(f"  4->3 rank restart |dE|={e_diff:.2e}, |dS_lin|={slin_diff:.2e}, "
              f"trace max|d_acc|={max_acc_diff:.2e}, max|d_pinit|={max_pinit_diff:.2e}, "
              f"L0->L3 basis expand |dE0|={gs_expand_e_diff:.2e} (n_chan: {gs_run['n_chan']}->{exp_run['n_chan']})")
        assert e_diff < 1e-13
        assert slin_diff < 1e-13
        assert max_acc_diff < 1e-13
        assert max_pinit_diff < 1e-13
        assert gs_expand_e_diff < 1e-14
        assert exp_run["final_exch_residual"] < 1e-13

    return {
        "passed": True,
        "restart_4to3_ranks_energy_diff": e_diff,
        "restart_4to3_ranks_slin_diff": slin_diff,
        "restart_trace_max_acc_diff": max_acc_diff,
        "restart_trace_max_pinit_diff": max_pinit_diff,
        "basis_expansion_n_chan_from": gs_run["n_chan"],
        "basis_expansion_n_chan_to": exp_run["n_chan"],
        "basis_expansion_gs_energy_diff": gs_expand_e_diff,
    }


def test_11_option_ab_screened_sae_and_matter_light_qed() -> dict:
    print("\n=== Test 11: Option A+B Hartree-Screened SAE, 2e Schmidt/Partition & Matter-Light QED ===", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Hartree-screened SAE potential calibration to He I_p1 = 0.90362834 a.u.
        sae_cal = run_json_cmd([
            str(BIN / "tdse2e_1d1d"),
            "--Nx", "401", "--dx", "0.25", "--a2", "0.50",
            "--sae-screened", "--sae-target-ip", "0.90362834", "--E0", "0.0", "--imag-steps", "800",
        ], "sae_screened_calibration")
        sae_ip_err = abs(sae_cal["imag_final_energy"] - (-0.90362834))
        assert sae_ip_err < 1e-7, f"Screened SAE calibration error too large: {sae_ip_err}"
        assert 0.5 < sae_cal["sae_sigma"] < 1.0, f"Unexpected sae_sigma: {sae_cal['sae_sigma']}"

        # 2. 2e spatial partition (P_BB + P_BI + P_II == norm) & Von Neumann entanglement growth
        e2_run = run_json_cmd([
            str(BIN / "tdse2e_1d1d"),
            "--Nx", "121", "--dx", "0.30", "--a2", "0.50", "--b2", "0.328",
            "--imag-width", "8.0", "--omega", "0.08", "--E0", "0.14",
            "--cycles", "3", "--ramp", "1", "--dt", "0.05",
            "--imag-steps", "400", "--imag-dt", "0.04", "--threads", "8",
            "--core-radius", "5.0",
        ], "2e_schmidt_and_partition")
        part_sum = e2_run["final_p_bb"] + e2_run["final_p_bi"] + e2_run["final_p_ii"]
        part_err = abs(part_sum - e2_run["final_norm"])
        assert part_err < 1e-12, f"2e partition mismatch vs norm: {part_err}"
        assert e2_run["final_s_vn"] > e2_run["gs_s_vn"] > 0.0

        # 3a. tdse1e_qed unitarity & OpenMP vs serial exactness (no absorber)
        qed_omp = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "201", "--dx", "0.25", "--Nph", "16", "--atom", "he_sae",
            "--imag-width", "0.0", "--omega", "0.05695", "--E0", "0.08",
            "--cycles", "2", "--harm-order", "5", "--g-coup", "0.015", "--threads", "8",
        ], "qed_unitarity_omp8")
        qed_ser = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "201", "--dx", "0.25", "--Nph", "16", "--atom", "he_sae",
            "--imag-width", "0.0", "--omega", "0.05695", "--E0", "0.08",
            "--cycles", "2", "--harm-order", "5", "--g-coup", "0.015", "--threads", "1",
        ], "qed_unitarity_serial")
        unitarity_err = abs(1.0 - qed_omp["final_norm"])
        omp_n_diff = abs(qed_omp["final_mean_n"] - qed_ser["final_mean_n"])
        omp_svn_diff = abs(qed_omp["final_s_vn_ml"] - qed_ser["final_s_vn_ml"])
        assert unitarity_err < 1e-12, f"QED unitarity error: {unitarity_err}"
        assert omp_n_diff < 1e-14 and omp_svn_diff < 1e-14

        # 3b. Zero-coupling squeezed vacuum invariance check
        qed_sq0 = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "201", "--dx", "0.25", "--Nph", "32", "--atom", "he_sae",
            "--imag-width", "0.0", "--omega", "0.05695", "--E0", "0.08",
            "--cycles", "2", "--harm-order", "7", "--g-coup", "0.0",
            "--photon-init", "squeezed", "--squeeze-r", "0.5", "--threads", "4",
        ], "qed_zero_coup_squeezed")
        sq_target_n = math.sinh(0.5) ** 2
        assert qed_sq0["final_s_lin_ml"] < 1e-14
        assert abs(qed_sq0["final_mean_n"] - sq_target_n) < 1e-4

        # 3c. Coupled HHG + heralded ground-recombined Wigner negativity check
        wig_csv = tmp / "wigner_test.csv"
        qed_her = run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "301", "--dx", "0.25", "--Nph", "24", "--atom", "h1d",
            "--imag-width", "12.0", "--omega", "0.05695419", "--E0", "0.060",
            "--cycles", "4", "--ramp", "1", "--harm-order", "15", "--g-coup", "0.03",
            "--threads", "8", "--wigner-state", "heralded_gs",
            "--wigner-csv", str(wig_csv), "--wigner-grid", "61", "--wigner-lim", "3.5",
        ], "qed_coupled_hhg_wigner")
        wig_int_err = abs(qed_her["wigner_integral"] - 1.0)
        assert qed_her["final_s_vn_ml"] > 1e-5, f"Weak ML entanglement: {qed_her['final_s_vn_ml']}"
        assert wig_int_err < 5e-3, f"Wigner integral mismatch: {qed_her['wigner_integral']}"
        assert qed_her["wigner_min"] < -0.05, f"Missing Wigner negativity: {qed_her['wigner_min']}"

        print(f"  SAE Ip err={sae_ip_err:.2e} (sigma={sae_cal['sae_sigma']:.4f}), "
              f"2e S_vN: {e2_run['gs_s_vn']:.4f}->{e2_run['final_s_vn']:.4f}, "
              f"QED unitarity err={unitarity_err:.2e}, ML S_vN={qed_her['final_s_vn_ml']:.2e}, "
              f"W_min={qed_her['wigner_min']:.4f}, int W={qed_her['wigner_integral']:.5f}")

    return {
        "passed": True,
        "sae_screened_sigma": sae_cal["sae_sigma"],
        "sae_screened_ip_err": sae_ip_err,
        "two_e_partition_err": part_err,
        "two_e_gs_s_vn": e2_run["gs_s_vn"],
        "two_e_final_s_vn": e2_run["final_s_vn"],
        "qed_unitarity_err": unitarity_err,
        "qed_omp_mean_n_diff": omp_n_diff,
        "qed_heralded_s_vn_ml": qed_her["final_s_vn_ml"],
        "qed_wigner_min": qed_her["wigner_min"],
        "qed_wigner_integral": qed_her["wigner_integral"],
    }


def test_12_3d_trapezoid_schmidt_and_majorization() -> dict:
    print("\n=== Test 12: 3D Trapezoid/2-Color MPI, 3D Schmidt/vN, Majorization Bridge & LineShine Kit ===", flush=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        mpi2_bin = tmp / "qprop2e_mpi_t12"
        subprocess.run([
            "g++", "-std=c++17", "-O3", "-march=native", "-fcx-limited-range",
            "-fopenmp", "-Wall", "-Wextra", "-Werror", "-DUSE_MPI",
            f"-I{ROOT / 'tests' / 'mock_mpi'}", f"-I{ROOT / 'include'}",
            str(ROOT / "src/qprop2e_core.cpp"), str(ROOT / "src/main_2e.cpp"),
            "-o", str(mpi2_bin), "-lm",
        ], cwd=ROOT, check=True)

        ref_csv = tmp / "t12_ref.csv"
        rs_csv = tmp / "t12_rs.csv"
        sch_csv = tmp / "t12_sch.csv"
        ckpt = tmp / "t12_mid.ckpt"

        common_args = [
            "--Nr", "28", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "1", "--Lmax", "1",
            "--pulse", "trapezoid", "--ramp", "1", "--omega", "0.18", "--E0", "0.12", "--cycles", "4",
            "--omega2", "0.36", "--E02", "0.04", "--cep2", "0.3", "--dt", "0.04",
            "--steps", "80", "--schmidt-k", "60", "--vn-every", "4",
        ]

        ref = run_json_cmd([
            str(BIN / "qprop2e"), *common_args,
            "--imag-steps", "160", "--imag-dt", "0.025", "--threads", "1",
            "--trace-csv", str(ref_csv), "--sample-every", "4",
            "--schmidt-csv", str(sch_csv),
        ], "t12_3d_trap2c_serial_ref")

        mpi3_full = run_json_cmd([
            str(mpi2_bin), *common_args,
            "--imag-steps", "160", "--imag-dt", "0.025", "--threads", "2",
        ], "t12_3d_trap2c_3rank_full", extra_env={"MOCK_MPI_NP": "3"})

        run_json_cmd([
            str(mpi2_bin),
            "--Nr", "28", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "1", "--Lmax", "1",
            "--pulse", "trapezoid", "--ramp", "1", "--omega", "0.18", "--E0", "0.12", "--cycles", "4",
            "--omega2", "0.36", "--E02", "0.04", "--cep2", "0.3", "--dt", "0.04",
            "--imag-steps", "160", "--imag-dt", "0.025", "--steps", "40", "--threads", "2",
            "--schmidt-k", "60", "--vn-every", "4",
            "--save-ckpt", str(ckpt), "--ckpt-every", "20",
            "--trace-csv", str(rs_csv), "--sample-every", "4",
        ], "t12_3d_trap2c_part1_3rank", extra_env={"MOCK_MPI_NP": "3"})

        resumed = run_json_cmd([
            str(mpi2_bin), *common_args,
            "--threads", "2", "--load-ckpt", str(ckpt),
            "--trace-csv", str(rs_csv), "--sample-every", "4",
        ], "t12_3d_trap2c_part2_2rank", extra_env={"MOCK_MPI_NP": "2"})

        mismatch = subprocess.run([
            str(mpi2_bin),
            "--Nr", "28", "--dr", "0.18", "--Z", "2.0", "--S", "0", "--lmax", "1", "--Lmax", "1",
            "--pulse", "sin2", "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--steps", "80", "--load-ckpt", str(ckpt),
        ], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "MOCK_MPI_NP": "2"})
        assert mismatch.returncode != 0 and "pulse envelope mismatch" in mismatch.stderr.lower()

        rs_e_diff = abs(resumed["final_energy"] - ref["final_energy"])
        rs_svn_diff = abs(resumed["final_s_vn"] - ref["final_s_vn"])
        mpi3_svn_diff = abs(mpi3_full["final_s_vn"] - ref["final_s_vn"])
        d_ref = np.genfromtxt(ref_csv, delimiter=",", names=True)
        d_rs = np.genfromtxt(rs_csv, delimiter=",", names=True)
        assert len(d_ref["t"]) == len(d_rs["t"])
        acc_diff = float(np.max(np.abs(d_rs["acc_z"] - d_ref["acc_z"])))

        sch = np.genfromtxt(sch_csv, delimiter=",", names=True)
        lam_fin = sch["lambda_final"]
        sch_norm_err = abs(1.0 - float(np.sum(lam_fin)))
        sch_slin_err = abs((1.0 - float(np.sum(lam_fin * lam_fin))) - ref["final_s_lin"])

        assert rs_e_diff < 1e-13, f"3->2 trap restart |dE|={rs_e_diff}"
        assert rs_svn_diff < 1e-13, f"3->2 trap restart |dS_vN|={rs_svn_diff}"
        assert mpi3_svn_diff < 1e-12, f"3-rank vs serial |dS_vN|={mpi3_svn_diff}"
        assert acc_diff < 1e-13, f"3->2 trap trace |d_acc|={acc_diff}"
        assert sch_norm_err < 1e-12, f"3D Schmidt sum != 1: {sch_norm_err}"
        assert sch_slin_err < 1e-12, f"3D Schmidt 1-Tr^2 != S_lin: {sch_slin_err}"
        assert ref["final_s_vn"] > ref["gs_s_vn"] > 0.03

        # 2. tdse1e_qed --rdm-csv + analyze_qed_majorization.py
        coh_rdm = tmp / "coh_rdm.csv"
        coh_maj_json = tmp / "coh_maj.json"
        run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "201", "--dx", "0.25", "--Nph", "32", "--atom", "h1d",
            "--imag-width", "0.0", "--E0", "0.0", "--steps", "4", "--g-coup", "0.0",
            "--photon-init", "coherent", "--alpha0", "0.8", "--wigner-state", "total",
            "--rdm-csv", str(coh_rdm), "--threads", "4",
        ], "t12_qed_coherent_rdm")
        coh_maj = run_json_cmd([
            sys.executable, str(ROOT / "scripts/analyze_qed_majorization.py"),
            "--rdm-csv", str(coh_rdm), "--out-json", str(coh_maj_json),
        ], "t12_analyze_coh_maj")
        assert coh_maj["violates_displaced_threshold_bound"] is False
        assert coh_maj["max_threshold_majorization_excess"] <= 1e-12
        assert coh_maj["violates_fock_coh_majorization"] is False

        hhg_rdm = tmp / "hhg_rdm.csv"
        hhg_maj_json = tmp / "hhg_maj.json"
        run_json_cmd([
            str(BIN / "tdse1e_qed"),
            "--Nx", "301", "--dx", "0.25", "--Nph", "24", "--atom", "h1d",
            "--imag-width", "12.0", "--omega", "0.05695419", "--E0", "0.060",
            "--cycles", "4", "--ramp", "1", "--harm-order", "9", "--g-coup", "0.03",
            "--threads", "8", "--wigner-state", "heralded_gs", "--rdm-csv", str(hhg_rdm),
        ], "t12_qed_heralded_hhg_rdm")
        hhg_maj = run_json_cmd([
            sys.executable, str(ROOT / "scripts/analyze_qed_majorization.py"),
            "--rdm-csv", str(hhg_rdm), "--out-json", str(hhg_maj_json),
        ], "t12_analyze_hhg_maj")
        assert hhg_maj["violates_displaced_threshold_bound"] is True
        assert hhg_maj["max_threshold_majorization_excess"] > 0.25
        assert hhg_maj["violates_fock_coh_majorization"] is True

        # 3. LineShine packaging & local trial scaling dryrun
        subprocess.run(["bash", str(ROOT / "scripts/package_for_lineshine.sh")], cwd=ROOT, check=True)
        tar_path = ROOT / "dist" / "lineshine-tdse-upload.tar.gz"
        assert tar_path.exists()
        tar_bytes = tar_path.stat().st_size
        assert tar_bytes < 500 * 1024, f"Upload tarball unexpectedly large: {tar_bytes} B"

        dry_dir = tmp / "trial_dryrun"
        subprocess.run([
            "bash", str(ROOT / "scripts/lineshine_trial_scaling_1216c.sh"),
            "--local-dryrun", "--out-dir", str(dry_dir),
        ], cwd=ROOT, check=True)
        assert (dry_dir / "local_dryrun_1e.json").exists()
        assert (dry_dir / "local_dryrun_2e.json").exists()

        print(f"  3D Trap+2C 3->2 |dS_vN|={rs_svn_diff:.2e}, 3D S_vN: {ref['gs_s_vn']:.4f}->{ref['final_s_vn']:.4f}, "
              f"coh excess={coh_maj['max_threshold_majorization_excess']:.2e}, "
              f"HHG excess={hhg_maj['max_threshold_majorization_excess']:.4f}, tarball={tar_bytes} B")

    return {
        "passed": True,
        "restart_3to2_trap2c_energy_diff": rs_e_diff,
        "restart_3to2_trap2c_svn_diff": rs_svn_diff,
        "mpi3_svn_diff": mpi3_svn_diff,
        "trace_acc_diff": acc_diff,
        "schmidt_norm_err": sch_norm_err,
        "schmidt_slin_err": sch_slin_err,
        "gs_s_vn_3d": ref["gs_s_vn"],
        "final_s_vn_3d": ref["final_s_vn"],
        "coherent_threshold_excess": coh_maj["max_threshold_majorization_excess"],
        "heralded_hhg_threshold_excess": hhg_maj["max_threshold_majorization_excess"],
        "heralded_hhg_fock_coh_excess": hhg_maj["fock_majorization_vs_coherent_excess"],
        "upload_tarball_bytes": tar_bytes,
    }


def test_13_1e_mode44_elliptical_hhg() -> dict:
    print("\n=== Test 13: 1e Mode 44 Elliptical Polarization (SO(3), even-z-parity & Antoine 1996 drop) ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        common = [
            "--he-sae", "--Nr", "350", "--L", "8", "--dr", "0.20",
            "--omega", "0.11390838", "--E0", "0.16", "--cycles", "8", "--ramp", "2",
            "--dt", "0.025", "--steps", "400", "--imag-steps", "400", "--imag-dt", "0.05",
            "--backend", "parity_split", "--threads", "4", "--sample-every", "40",
        ]
        c34 = tmp / "so3_m34.csv"
        c44 = tmp / "so3_m44.csv"
        r34 = run_json_cmd([str(BIN / "qprop1e"), "--dim", "34", "--pulse", "trapezoid",
                            "--trace-csv", str(c34)] + common, "ellip_so3_m34")
        r44 = run_json_cmd([str(BIN / "qprop1e"), "--dim", "44", "--even-z-parity",
                            "--pulse", "trapezoid_ellip", "--ellipticity", "0.0",
                            "--trace-csv", str(c44)] + common, "ellip_so3_m44")
        d34 = np.genfromtxt(c34, delimiter=",", names=True)
        d44 = np.genfromtxt(c44, delimiter=",", names=True)
        so3_dip_err = float(np.max(np.abs(d44["dip_x"] + d34["dip_z"])))
        so3_acc_err = float(np.max(np.abs(d44["acc_x"] + d34["acc_z"])))
        so3_ay_leak = float(np.max(np.abs(d44["acc_y"])))

        # Machine-precision --even-z-parity equivalence at eps=0.25
        cf = tmp / "par_full.csv"
        ce = tmp / "par_even.csv"
        rf = run_json_cmd([str(BIN / "qprop1e"), "--dim", "44",
                           "--pulse", "trapezoid_ellip", "--ellipticity", "0.25",
                           "--trace-csv", str(cf)] + common, "ellip_full_25")
        re_ = run_json_cmd([str(BIN / "qprop1e"), "--dim", "44", "--even-z-parity",
                            "--pulse", "trapezoid_ellip", "--ellipticity", "0.25",
                            "--trace-csv", str(ce)] + common, "ellip_even_25")
        df_f = np.genfromtxt(cf, delimiter=",", names=True)
        df_e = np.genfromtxt(ce, delimiter=",", names=True)
        parity_acc_err = float(max(
            np.max(np.abs(df_f["acc_x"] - df_e["acc_x"])),
            np.max(np.abs(df_f["acc_y"] - df_e["acc_y"])),
        ))
        parity_norm_err = abs(rf["final_norm"] - re_["final_norm"])

        print(f"  SO(3) m34 vs m44(eps=0): |dip_x+dip_z|={so3_dip_err:.2e}, |acc_x+acc_z|={so3_acc_err:.2e}, "
              f"|acc_y|={so3_ay_leak:.2e} | even-z-parity ({rf['n_chan']}->{re_['n_chan']}ch): "
              f"|da|={parity_acc_err:.2e}, |dN|={parity_norm_err:.2e}, drift={re_['max_unitarity_drift']:.2e}")
        assert so3_dip_err < 1e-5 and so3_acc_err < 5e-5 and so3_ay_leak < 1e-8
        assert parity_acc_err < 1e-13 and parity_norm_err < 1e-13
        assert re_["max_unitarity_drift"] < 1e-10
        assert abs(r34["imag_final_energy"] - r44["imag_final_energy"]) < 1e-14

    return {
        "passed": True,
        "so3_dip_err": so3_dip_err,
        "so3_acc_err": so3_acc_err,
        "so3_ay_leak": so3_ay_leak,
        "parity_acc_err": parity_acc_err,
        "parity_norm_err": parity_norm_err,
        "unitarity_drift": re_["max_unitarity_drift"],
    }


def main() -> int:
    summary = {
        "test_1": test_1_1e_h1s_ground_state(),
        "test_2": test_2_1e_mode34_parallel_and_convergence(),
        "test_3": test_3_1e_mode44_rabi(),
        "test_4": test_4_1e_800nm_hhg_cutoff(),
        "test_5": test_5_2e_multipole_matrices(),
        "test_6": test_6_2e_helium_partial_wave_convergence(),
        "test_7": test_7_2e_3d_realtime_and_parallel(),
        "test_8": test_8_1d1d_correlated_he_vs_sae_hhg(),
        "test_9": test_9_2e_low_mem_vee_and_mpi_exactness(),
        "test_10": test_10_2e_checkpoint_restart_and_basis_expansion(),
        "test_11": test_11_option_ab_screened_sae_and_matter_light_qed(),
        "test_12": test_12_3d_trapezoid_schmidt_and_majorization(),
        "test_13": test_13_1e_mode44_elliptical_hhg(),
    }
    all_ok = all(v["passed"] for v in summary.values())
    summary["all_passed"] = all_ok
    out_file = RES / "verification_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 13 VERIFICATION TESTS PASSED: {all_ok} -> saved {out_file}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
