#!/usr/bin/env python3
"""Comprehensive Automated Verification Suite (Tests 1-8) for Phase 1 (qprop1e) and Phase 2 (qprop2e, tdse2e_1d1d)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)


def run_json_cmd(cmd: list[str], name: str) -> dict:
    print(f"[RUN] {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)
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
    }
    all_ok = all(v["passed"] for v in summary.values())
    summary["all_passed"] = all_ok
    out_file = RES / "verification_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 8 VERIFICATION TESTS PASSED: {all_ok} -> saved {out_file}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
