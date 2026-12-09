#!/usr/bin/env python3
"""Pre-submission wall-time, memory, and core-hour estimator for NSCCSZ LineShine.

Calibrated directly against live 576-compute-core (16 ranks x 36 threads) benchmarks
on LineShine node cn12246 (Jobs 2457737 & 2457788, BiSheng clang++ ARMv8+SVE + HMPI 2.3.0):
  - qprop1e_mpi: 1.62e9 unknown*steps / (s * node)  [Nr=4000, L=1152, 400 steps -> 1.137 s]
  - qprop2e_mpi: 2.01e8 unknown*steps / (s * node)  [Nr=300, 27 ch, 80 steps -> 0.966 s]

Examples:
  python3 scripts/estimate_lineshine_cost.py --solver 1e --Nr 4000 --L 1152 --steps 50000 --nodes 1
  python3 scripts/estimate_lineshine_cost.py --solver 2e --Nr 600 --nchan 27 --steps 20000 --nodes 2
"""

from __future__ import annotations

import argparse
import math

CORES_ALLOC_PER_NODE = 592     # 16 ranks x 37 allocatable compute cores on q_hpcapp
CORES_COMPUTE_PER_NODE = 576   # 16 ranks x 36 OpenMP threads
THROUGHPUT_1E_NODE = 1.62e9    # unknown * steps / (s * node) measured on cn12246
THROUGHPUT_2E_27CH = 2.01e8    # unknown * steps / (s * node) measured on cn12246 (n_chan=27)


def inter_node_efficiency(nodes: int) -> float:
    """Multi-node scaling efficiency anchored to live 1N->2N LineShine 3D 2e measurement (86.8%)."""
    if nodes <= 1:
        return 1.00
    if nodes == 2:
        return 0.87
    if nodes <= 4:
        return 0.84
    if nodes <= 8:
        return 0.79
    if nodes <= 16:
        return 0.74
    return max(0.62, 0.74 - 0.06 * math.log2(nodes / 16.0))


def fmt_duration(sec: float) -> str:
    if sec < 60.0:
        return f"{sec:.1f} s"
    if sec < 3600.0:
        return f"{sec / 60.0:.2f} min ({sec:.0f} s)"
    return f"{sec / 3600.0:.2f} hr ({sec / 60.0:.1f} min)"


def main() -> int:
    ap = argparse.ArgumentParser(description="NSCCSZ LineShine Runtime & Core-Hour Cost Estimator")
    ap.add_argument("--solver", choices=["1e", "2e"], required=True, help="Solver: 1e (qprop1e_mpi) or 2e (qprop2e_mpi)")
    ap.add_argument("--Nr", type=int, required=True, help="Radial grid points Nr")
    ap.add_argument("--L", type=int, default=36, help="Number of angular channels L (for --solver 1e)")
    ap.add_argument("--nchan", type=int, default=27, help="Number of coupled 2e channels (for --solver 2e)")
    ap.add_argument("--steps", type=int, required=True, help="Total real-time propagation steps Nt")
    ap.add_argument("--nodes", type=int, default=1, help="Number of 608-core LineShine nodes (592 alloc cores each)")
    ap.add_argument("--rmb-per-ch", type=float, default=0.06, help="Estimated RMB per core-hour (typical 0.04-0.08)")
    args = ap.parse_args()

    nodes = max(1, args.nodes)
    alloc_cores = nodes * CORES_ALLOC_PER_NODE
    compute_cores = nodes * CORES_COMPUTE_PER_NODE
    eff = inter_node_efficiency(nodes)
    ranks = nodes * 16

    if args.solver == "1e":
        unknowns = args.Nr * args.L
        wall_sec = (unknowns * args.steps) / (THROUGHPUT_1E_NODE * nodes * eff)
        wf_bytes_total = unknowns * 16 * 2  # complex double + static arrays
        label = f"qprop1e_mpi (Nr={args.Nr}, L={args.L}, Nt={args.steps})"
    else:
        unknowns = args.nchan * args.Nr * args.Nr
        chan_factor = 0.45 + 0.55 * (args.nchan / 27.0)
        wall_sec = ((unknowns * args.steps) / (THROUGHPUT_2E_27CH * nodes * eff)) * chan_factor
        wf_bytes_total = unknowns * 16 * 2  # wavefunction + transpose scratch
        label = f"qprop2e_mpi (Nr={args.Nr}, N_chan={args.nchan}, Nt={args.steps}, low_mem)"

    core_hours = (wall_sec / 3600.0) * alloc_cores
    rmb_lo = core_hours * 0.04
    rmb_hi = core_hours * 0.08
    rmb_mid = core_hours * args.rmb_per_ch
    mem_gb_total = wf_bytes_total / (1024.0 ** 3)
    mem_mb_per_rank = (wf_bytes_total / ranks) / (1024.0 ** 2)

    print("================================================================")
    print(f"LineShine Cost Estimate : {label}")
    print(f"Allocation              : {nodes} node(s) = {alloc_cores} billed cores ({ranks} ranks x 36 = {compute_cores} compute cores)")
    print(f"Unknowns                : {unknowns:,} complex doubles (~{mem_gb_total:.3f} GB total, ~{mem_mb_per_rank:.1f} MB/rank)")
    print(f"Assumed Multi-Node Eff. : {eff * 100:.0f}% (calibrated to cn12246 live benchmarks)")
    print(f"Estimated Wall Time     : {fmt_duration(wall_sec)}  (range: +/-20%)")
    print(f"Estimated Core-Hours    : {core_hours:.1f} core-hours  (trial 80k quota share: {core_hours / 80000.0 * 100:.3f}%)")
    print(f"Estimated Funded Cost   : ~{rmb_mid:.2f} RMB (@ {args.rmb_per_ch:.2f}/ch; range {rmb_lo:.2f}–{rmb_hi:.2f} RMB)")
    print("================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
