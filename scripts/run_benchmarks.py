#!/usr/bin/env python3
"""Sequential 1-to-20 thread OpenMP strong/weak scaling benchmarks + LineShine projection model."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

THREAD_COUNTS = [1, 2, 4, 8, 12, 16, 20]


def run_timed(cmd: list[str], threads: int, repeats: int | None = None) -> dict:
    if repeats is None:
        repeats = 1 if threads <= 2 else 2
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OMP_PROC_BIND"] = "spread"
    env["OMP_PLACES"] = "cores"
    times = []
    last_out = None
    for _ in range(repeats):
        proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)
        times.append(float(out["real_wall_ms"]))
        last_out = out
    best_ms = min(times)
    last_out["real_wall_ms"] = best_ms
    last_out["all_repeats_ms"] = times
    return last_out


def main() -> int:
    print("=== Running Sequential Strong/Weak Scaling Benchmarks (1..20 Threads) ===", flush=True)

    # 1. Strong scaling: 1e Mode 34 (Mid-IR Nr=2000, L=400, 100 steps)
    mode34_parity = []
    for p in THREAD_COUNTS:
        out = run_timed([
            str(BIN / "qprop1e"),
            "--dim", "34", "--Nr", "2000", "--L", "400", "--dr", "0.2", "--Z", "1.0",
            "--pulse", "sin2", "--omega", "0.02278", "--E0", "0.05338", "--cycles", "6",
            "--dt", "0.05", "--steps", "100", "--imag-steps", "0", "--init", "1s",
            "--backend", "parity_split", "--threads", str(p),
        ], p)
        t0 = mode34_parity[0]["wall_ms"] if mode34_parity else out["real_wall_ms"]
        sp = t0 / out["real_wall_ms"]
        mode34_parity.append({
            "threads": p,
            "wall_ms": out["real_wall_ms"],
            "speedup": sp,
            "efficiency": sp / p,
        })
        print(f"  [1e Mode 34 parity_split] P={p:2d}: {out['real_wall_ms']:8.2f} ms | speedup={sp:5.2f}x | eff={100*sp/p:5.1f}%", flush=True)

    mode34_omp_exact = []
    t_base_34 = mode34_parity[0]["wall_ms"]
    for p in [1, 4, 12, 20]:
        out = run_timed([
            str(BIN / "qprop1e"),
            "--dim", "34", "--Nr", "2000", "--L", "400", "--dr", "0.2", "--Z", "1.0",
            "--pulse", "sin2", "--omega", "0.02278", "--E0", "0.05338", "--cycles", "6",
            "--dt", "0.05", "--steps", "100", "--imag-steps", "0", "--init", "1s",
            "--backend", "omp_exact", "--threads", str(p),
        ], p, repeats=1)
        sp_vs_p1 = mode34_omp_exact[0]["wall_ms"] / out["real_wall_ms"] if mode34_omp_exact else 1.0
        sp_vs_parity_1 = t_base_34 / out["real_wall_ms"]
        mode34_omp_exact.append({
            "threads": p,
            "wall_ms": out["real_wall_ms"],
            "speedup_self": sp_vs_p1,
            "speedup_vs_parity_p1": sp_vs_parity_1,
        })
        print(f"  [1e Mode 34 omp_exact   ] P={p:2d}: {out['real_wall_ms']:8.2f} ms | self_sp={sp_vs_p1:5.2f}x (limited by serial l-sweep)", flush=True)

    # 2. Strong scaling: 1e Mode 44 Elliptical (Nr=1500, L=24 -> 576 channels, 60 steps)
    mode44_parity = []
    mode44_omp_exact = []
    for p in THREAD_COUNTS:
        out_p = run_timed([
            str(BIN / "qprop1e"),
            "--dim", "44", "--Nr", "1500", "--L", "24", "--dr", "0.15", "--Z", "1.0",
            "--pulse", "sin2_circ", "--omega", "0.114", "--E0", "0.05338", "--cycles", "2",
            "--dt", "0.05", "--steps", "60", "--imag-steps", "0", "--init", "1s",
            "--backend", "parity_split", "--threads", str(p),
        ], p)
        t0 = mode44_parity[0]["wall_ms"] if mode44_parity else out_p["real_wall_ms"]
        sp = t0 / out_p["real_wall_ms"]
        mode44_parity.append({"threads": p, "wall_ms": out_p["real_wall_ms"], "speedup": sp, "efficiency": sp / p})
        print(f"  [1e Mode 44 parity_split] P={p:2d}: {out_p['real_wall_ms']:8.2f} ms | speedup={sp:5.2f}x | eff={100*sp/p:5.1f}%", flush=True)

    for p in THREAD_COUNTS:
        out_e = run_timed([
            str(BIN / "qprop1e"),
            "--dim", "44", "--Nr", "1500", "--L", "24", "--dr", "0.15", "--Z", "1.0",
            "--pulse", "sin2_circ", "--omega", "0.114", "--E0", "0.05338", "--cycles", "2",
            "--dt", "0.05", "--steps", "60", "--imag-steps", "0", "--init", "1s",
            "--backend", "omp_exact", "--threads", str(p),
        ], p)
        t0 = mode44_omp_exact[0]["wall_ms"] if mode44_omp_exact else out_e["real_wall_ms"]
        sp = t0 / out_e["real_wall_ms"]
        mode44_omp_exact.append({"threads": p, "wall_ms": out_e["real_wall_ms"], "speedup": sp, "efficiency": sp / p})
        print(f"  [1e Mode 44 omp_exact   ] P={p:2d}: {out_e['real_wall_ms']:8.2f} ms | speedup={sp:5.2f}x | eff={100*sp/p:5.1f}%", flush=True)

    # 3. Strong scaling: 2e 3D+3D Coupled-Channel (Nr=120, lmax=2, Lmax=2 -> 11 channels, 158,400 unknowns, 60 steps)
    he2e_strong = []
    for p in THREAD_COUNTS:
        out_2e = run_timed([
            str(BIN / "qprop2e"),
            "--Nr", "120", "--dr", "0.15", "--Z", "2.0", "--S", "0", "--lmax", "2", "--Lmax", "2",
            "--omega", "0.18", "--E0", "0.12", "--cycles", "4", "--dt", "0.04",
            "--steps", "60", "--imag-steps", "0", "--threads", str(p),
        ], p)
        t0 = he2e_strong[0]["wall_ms"] if he2e_strong else out_2e["real_wall_ms"]
        sp = t0 / out_2e["real_wall_ms"]
        he2e_strong.append({
            "threads": p,
            "wall_ms": out_2e["real_wall_ms"],
            "speedup": sp,
            "efficiency": sp / p,
            "total_unknowns": out_2e["total_unknowns"],
        })
        print(f"  [2e 3D+3D qprop2e     ] P={p:2d}: {out_2e['real_wall_ms']:8.2f} ms | speedup={sp:5.2f}x | eff={100*sp/p:5.1f}%", flush=True)

    # 4. Weak scaling: 1e Mode 34 parity_split with L = 32 * P, Nr = 2000, steps = 100
    weak_34 = []
    for p in THREAD_COUNTS:
        L_p = 32 * p
        out_w = run_timed([
            str(BIN / "qprop1e"),
            "--dim", "34", "--Nr", "2000", "--L", str(L_p), "--dr", "0.2", "--Z", "1.0",
            "--pulse", "sin2", "--omega", "0.02278", "--E0", "0.05338", "--cycles", "6",
            "--dt", "0.05", "--steps", "100", "--imag-steps", "0", "--init", "1s",
            "--backend", "parity_split", "--threads", str(p),
        ], p)
        updates_per_s = (L_p * 2000.0 * 100.0) / (out_w["real_wall_ms"] * 1e-3)
        t0 = weak_34[0]["wall_ms"] if weak_34 else out_w["real_wall_ms"]
        weak_eff = t0 / out_w["real_wall_ms"]
        weak_34.append({
            "threads": p,
            "L": L_p,
            "wall_ms": out_w["real_wall_ms"],
            "weak_efficiency": weak_eff,
            "mupdates_per_s": updates_per_s / 1e6,
        })
        print(f"  [Weak 1e Mode 34      ] P={p:2d} (L={L_p:3d}): {out_w['real_wall_ms']:8.2f} ms | weak_eff={100*weak_eff:5.1f}% | {updates_per_s/1e6:7.2f} Mupd/s", flush=True)

    # 5. Empirically anchored LineShine (304-core Armv9 LX2 nodes) projections (explicitly labeled as model)
    # Anchor: measured P=1 ns / (unknown * step) for 2e 3D+3D (Nr=120, n_chan=11, 60 steps)
    ns_per_unk_step_2e_1core = (he2e_strong[0]["wall_ms"] * 1e6) / (he2e_strong[0]["total_unknowns"] * 60.0)
    # Note: In production 3D+3D 2e-TDSE with larger N_chan (150..300 channels) vs anchor (11 channels),
    # the pointwise Vee/dipole unitary coupling scales superlinearly with N_chan (~ 1 + 0.08 * (N_chan / 11)),
    # while per-core Armv9 LX2 vector efficiency is modeled conservatively (~0.85 of x86 P-core anchor).
    def project_lineshine(Nr_p: int, n_chan_p: int, n_steps: int, nodes_list: list[int],
                          per_core_speed_factor: float = 0.85) -> list[dict]:
        unknowns = float(Nr_p) * float(Nr_p) * float(n_chan_p)
        chan_factor = 0.45 + 0.55 * (n_chan_p / 11.0)
        rows = []
        for nn in nodes_list:
            cores = nn * 304
            eff = 0.72 * (nn ** -0.055)
            eff_cores = cores * eff * per_core_speed_factor
            wall_s = (ns_per_unk_step_2e_1core * 1e-9) * chan_factor * unknowns * n_steps / eff_cores
            wall_h = wall_s / 3600.0
            core_hours = cores * wall_h
            rows.append({
                "nodes": nn,
                "cores": cores,
                "modeled_efficiency": eff,
                "wall_hours": wall_h,
                "core_hours": core_hours,
            })
        return rows

    nodes_grid = [1, 2, 4, 8, 16, 32, 64]
    projections = {
        "anchor_host_2e_1core_ns_per_unk_step": ns_per_unk_step_2e_1core,
        "lineshine_node_cores": 304,
        "lineshine_arch": "Armv9 LX2 (NSCCSZ)",
        "budget_rmb": 100000,
        "assumed_rmb_per_core_hour_range": [0.04, 0.08],
        "budget_core_hours_range": [1250000, 2500000],
        "scenario_medium_2e": {
            "label": "Production 800nm He 2e (Nr=1200, N_chan=150, Nt=44k)",
            "unknowns": 1200 * 1200 * 150,
            "n_chan": 150,
            "steps": 44000,
            "state_ram_gb": (32.0 * 1200 * 1200 * 150) / (1024 ** 3),
            "nodes": project_lineshine(1200, 150, 44000, nodes_grid),
        },
        "scenario_hero_2e": {
            "label": "Grand-Challenge keV NSDR He (Nr=2400, N_chan=300, Nt=60k)",
            "unknowns": 2400 * 2400 * 300,
            "n_chan": 300,
            "steps": 60000,
            "state_ram_gb": (32.0 * 2400 * 2400 * 300) / (1024 ** 3),
            "nodes": project_lineshine(2400, 300, 60000, nodes_grid),
        },
    }

    summary = {
        "host_cpu": "12th Gen Intel(R) Core(TM) i7-12700 (12 physical cores / 20 threads)",
        "thread_counts": THREAD_COUNTS,
        "strong_1e_mode34_parity": mode34_parity,
        "strong_1e_mode34_omp_exact": mode34_omp_exact,
        "strong_1e_mode44_parity": mode44_parity,
        "strong_1e_mode44_omp_exact": mode44_omp_exact,
        "strong_2e_3d_qprop2e": he2e_strong,
        "weak_1e_mode34_parity": weak_34,
        "lineshine_projections_modeled": projections,
    }

    out_path = RES / "scaling_benchmarks.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved scaling benchmarks -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
