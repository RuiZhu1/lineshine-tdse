#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-marcelo-1e
#DSUB -nn 1
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/marcelo_1n.%A.out
#DSUB -eo lineshine_logs/marcelo_1n.%A.err
#
# Official Shenzhen NSCCSZ LineShine ("灵晟") FULL-NODE (592-Compute-Core / 608-Core 2xLX2)
# Phase-1 Prof. Marcelo Validation + OpenMP (1..576c) + HMPI (16x36 = 576c) Suite.
#
# Key Donau settings verified on live LineShine q_hpcapp (no_exclusive queue, 592 allocatable CPUs/node):
#   - `#DSUB -rpn 16 -nn 1 -R "cpu=37;mem=16G"` allocates ALL 592 compute cores (16 x 37 = 592) + 256 GB RAM
#     on an empty 608-core node (16 system cores reserved by isolcpu), guaranteeing whole-node isolation!
#   - Uses Official HPCKit 25.2.1 (BiSheng clang++ + HMPI 2.3.0) and Manual p. 39 rankfile
#   - Every step is guarded with `timeout` to guarantee bounded core-hour spend (~2-4 min total).

set -euo pipefail

COMPUTE_CPUS="0-36,38-74,76-112,114-150,152-188,190-226,228-264,266-302,304-340,342-378,380-416,418-454,456-492,494-530,532-568,570-606"

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

CONDA_SH="/work_ssd/software/soft/tool/anaconda3/2025.6/etc/profile.d/conda.sh"
if [[ -f "$CONDA_SH" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate base >/dev/null 2>&1 || export PATH="/work_ssd/software/soft/tool/anaconda3/2025.6/bin:$PATH"
  set -euo pipefail
fi

OUT_DIR="${OUT_DIR:-results/lineshine_donau/marcelo_1n}"
mkdir -p "$OUT_DIR"

echo "================================================================"
echo "[LineShine Exclusive 1N] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine Exclusive 1N] Exclusive=${CCS_JOB_EXCLUSIVE:-unknown} Vcores=${CCS_VCORES_ON_NODE:-unknown} ReqCPU=${CCS_TASK_RUSAGE_REQ_CPU:-unknown} ReqMem=${CCS_TASK_RUSAGE_REQ_MEM:-unknown}"
echo "[LineShine Exclusive 1N] Cpus_allowed_list=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
echo "================================================================"

if [[ ! -x bin/qprop1e ]]; then
  echo "ERROR: bin/qprop1e not found. Run 'bash scripts/lineshine_build.sh' first." >&2
  exit 1
fi

run_omp_pinned() {
  local pin="$1"
  local threads="$2"
  local limit_sec="$3"
  shift 3
  timeout "${limit_sec}" \
    taskset -c "${pin}" \
    env OMP_NUM_THREADS="${threads}" OMP_PROC_BIND=close OMP_PLACES=cores \
    "$@"
}

# ------------------------------------------------------------------
# Step 1: Prof. Marcelo Phase-1 Qprop Exactness, Norm(t) & Clean Odd-Only HHG
# ------------------------------------------------------------------
echo "[Step 1/4] Prof. Marcelo Phase-1 Qprop Verification on Exclusive LX2..."

echo "  [1a] H(1s) ground state (BK2006 ref = -0.5001510772159702 a.u.)..."
run_omp_pinned "0" 1 60 \
  ./bin/qprop1e --dim 34 --Nr 1000 --L 1 --dr 0.2 --Z 1.0 --pulse none --init random \
    --imag-steps 2000 --imag-dt 0.05 --backend serial --threads 1 \
  > "${OUT_DIR}/1a_h1s_bk2006.json"
grep -E '"imag_final_energy"|"final_norm"' "${OUT_DIR}/1a_h1s_bk2006.json"

echo "  [1b] Strict unitary Norm(t) + serial equivalence (400 steps, W_im=0)..."
run_omp_pinned "0-11" 12 90 \
  ./bin/qprop1e --dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend omp_exact --threads 12 --compare-serial \
  > "${OUT_DIR}/1b_unitary_omp_exact_vs_serial.json"
grep -E '"real_wall_ms"|"compare_serial_ms"|"final_norm"|"max_unitarity_drift"|"compare_max_abs_psi"' "${OUT_DIR}/1b_unitary_omp_exact_vs_serial.json"

run_omp_pinned "0-11" 12 90 \
  ./bin/qprop1e --dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend parity_split --threads 12 \
    --trace-csv "${OUT_DIR}/1b_parity_1dom.csv" --sample-every 4 \
  > "${OUT_DIR}/1b_unitary_parity_1dom.json"
grep -E '"real_wall_ms"|"final_norm"|"max_unitarity_drift"' "${OUT_DIR}/1b_unitary_parity_1dom.json"

run_omp_pinned "0-11" 12 90 \
  ./bin/qprop1e --dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend parity_split --threads 12 --emulate-mpi 4 \
    --trace-csv "${OUT_DIR}/1b_parity_4mpi.csv" --sample-every 4 \
  > "${OUT_DIR}/1b_unitary_parity_4mpi.json"

echo "  [1c] Full 24-cycle clean odd-only HHG + Norm(t) (18 NUMA-0 compute cores, parity_split)..."
run_omp_pinned "0-17" 18 300 \
  ./bin/qprop1e --dim 34 --Nr 1800 --L 36 --dr 0.15 --Z 1.0 --imag-width 40.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 24 --ramp 4 --dt 0.05 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend parity_split --threads 18 \
    --trace-csv "${OUT_DIR}/1c_hhg_24cyc_parity.csv" --sample-every 4 \
  > "${OUT_DIR}/1c_hhg_24cyc_parity.json"
grep -E '"real_wall_ms"|"final_norm"|"final_p_init"' "${OUT_DIR}/1c_hhg_24cyc_parity.json"

if python3 -c "import numpy" >/dev/null 2>&1; then
  run_omp_pinned "0-3" 4 60 python3 - "${OUT_DIR}" <<'PYEOF'
import csv, json, math, sys
from pathlib import Path
import numpy as np

out_dir = Path(sys.argv[1])
omega = 0.05695419
t0 = 2.0 * math.pi / omega

def load_csv(p):
    with p.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}

t1 = load_csv(out_dir / "1b_parity_1dom.csv")
t4 = load_csv(out_dir / "1b_parity_4mpi.csv")
mpi4_acc_diff = float(np.max(np.abs(t4["acc_z"] - t1["acc_z"])))
mpi4_norm_diff = float(np.max(np.abs(t4["norm"] - t1["norm"])))

th = load_csv(out_dir / "1c_hhg_24cyc_parity.csv")
mask = (th["t"] >= 4.0 * t0) & (th["t"] <= 20.0 * t0)
tw, aw = th["t"][mask], th["acc_z"][mask] - np.mean(th["acc_z"][mask])
dt = float(tw[1] - tw[0])
xw = aw * np.blackman(len(aw))
p_raw = np.abs(np.fft.rfft(xw)) ** 2
h_raw = (2.0 * math.pi * np.fft.rfftfreq(len(xw), d=dt)) / omega
pk = {q: float(p_raw[int(np.argmin(np.abs(h_raw - q)))]) for q in range(1, 26)}
med_oe = float(np.median([pk[q] for q in range(3, 20, 2)]) / max(np.median([pk[q] for q in range(4, 21, 2)]), 1e-300))
h13_14 = pk[13] / max(pk[14], 1e-300)

summary = {
    "mpi4_vs_1dom_max_acc_diff": mpi4_acc_diff,
    "mpi4_vs_1dom_max_norm_diff": mpi4_norm_diff,
    "hhg_24cyc_norm_min": float(np.min(th["norm"])),
    "hhg_24cyc_norm_max": float(np.max(th["norm"])),
    "median_odd_even_ratio_H3_H19": med_oe,
    "H13_over_H14": h13_14,
}
(out_dir / "1_marcelo_lineshine_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"  [LX2 Phase-1 Audit] 4-MPI vs 1-dom |da_z|={mpi4_acc_diff:.2e} | 24-cyc Norm in [{summary['hhg_24cyc_norm_min']:.5f}, {summary['hhg_24cyc_norm_max']:.5f}] | Median Odd/Even={med_oe:.2e}x | H13/H14={h13_14:.2e}x", flush=True)
PYEOF
fi

# ------------------------------------------------------------------
# Step 2: Exclusive Single-Node OpenMP Strong Scaling (1, 18, 36, 144, 288, 576 cores)
#   Uses L=1152 (576 pairs -> 100% load balance up to 576 cores!)
# ------------------------------------------------------------------
echo ""
echo "[Step 2/4] Exclusive 1-Node OpenMP Strong Scaling (Nr=2000, L=1152, 50 steps)..."
for th in 1 36 144 288 576; do
  PIN="$COMPUTE_CPUS"
  [[ "$th" -eq 1 ]] && PIN="0"
  [[ "$th" -eq 36 ]] && PIN="0-35"
  echo -n "  OpenMP ${th}T -> "
  run_omp_pinned "$PIN" "$th" 180 \
    ./bin/qprop1e --dim 34 --Nr 2000 --L 1152 --dr 0.2 --Z 1.0 \
      --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 50 \
      --imag-steps 0 --init 1s --backend parity_split --threads "$th" \
    > "${OUT_DIR}/2_1n_1e_omp_${th}c.json"
  grep '"real_wall_ms"' "${OUT_DIR}/2_1n_1e_omp_${th}c.json"
done

# ------------------------------------------------------------------
# Step 3 & 4: Exclusive 1-Node Hybrid HMPI+OpenMP (16 ranks x 36 threads = 576 compute cores)
#   First runs a 2-second mpirun hostname check so any launcher/UCX issue is immediately visible.
# ------------------------------------------------------------------
if [[ -x bin/qprop1e_mpi && -n "${CCS_ALLOC_FILE:-}" && -f "${CCS_ALLOC_FILE}" ]]; then
  echo ""
  echo "[Step 3/4] HMPI Launcher Sanity Check (16 ranks x 36 threads = 576 compute cores)..."
  export OMP_NUM_THREADS=36
  RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
  RANK=0
  for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
    for NUMA in {0..15}; do
      echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + 35))"
      RANK=$((RANK + 1))
    done
  done > "$RANKFILE"
  echo "  Rankfile (${RANK} ranks): first=$(head -n 1 "$RANKFILE"), last=$(tail -n 1 "$RANKFILE")"

  HMPI_CMD=(
    mpirun
    -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS
    -x UCX_TLS=sm,rc
    --mca rmaps_rank_file_physical true
    --mca grpcomm_direct_priority 100
    --mca coll_tuned_use_dynamic_rules true
    -x UCX_RNDV_THRESH=512K
    -x OMP_PROC_BIND=close -x OMP_PLACES=cores
    -x BINDPROCNIC_NOSHOW=1
    -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y
    --mca plm_rsh_agent /usr/bin/ssh
    -np "${RANK}" --rankfile "$RANKFILE"
  )

  if timeout 30 "${HMPI_CMD[@]}" hostname | uniq -c; then
    echo "  HMPI launcher check PASSED!"
  else
    echo "  WARN: Official UCX/ssh flags timed out; testing minimal local mpirun..."
    HMPI_CMD=(mpirun -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x OMP_PROC_BIND=close -x OMP_PLACES=cores --mca rmaps_rank_file_physical true -np "${RANK}" --rankfile "$RANKFILE")
    timeout 30 "${HMPI_CMD[@]}" hostname | uniq -c
  fi

  echo ""
  echo "[Step 4/4] Exclusive 1-Node 576-Core HMPI Benchmarks (qprop1e_mpi & qprop2e_mpi)..."
  echo "  [4a] qprop1e_mpi (Nr=4000, L=1152, 400 steps, 16 ranks x 36 threads = 576 cores):"
  timeout 180 "${HMPI_CMD[@]}" \
    ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 1152 --dr 0.2 --Z 1.0 \
      --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 400 \
      --threads 36 --mpi-bench \
    > "${OUT_DIR}/4a_1n_576c_1e_hmpi.json"
  cat "${OUT_DIR}/4a_1n_576c_1e_hmpi.json"

  if [[ -x bin/qprop2e_mpi ]]; then
    echo "  [4b] qprop2e_mpi 3D+3D He (Nr=160, lmax=2, Lmax=2, low_mem, 40 steps, 576 cores):"
    timeout 180 "${HMPI_CMD[@]}" \
      ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
        --pulse trapezoid --ramp 1 --vee-mode low_mem \
        --imag-steps 200 --imag-dt 0.02 --omega 0.056954 --E0 0.14 --cycles 4 --dt 0.04 --steps 40 \
        --threads 36 --schmidt-k 16 \
      > "${OUT_DIR}/4b_1n_576c_2e_hmpi.json"
    grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"max_exch_residual"|"final_s_vn"' "${OUT_DIR}/4b_1n_576c_2e_hmpi.json"
  fi
  rm -f "$RANKFILE"
fi

echo "================================================================"
echo "[LineShine Exclusive 1N] ALL DONE at $(date). Files in ${OUT_DIR}:"
ls -lh "$OUT_DIR"
echo "================================================================"
