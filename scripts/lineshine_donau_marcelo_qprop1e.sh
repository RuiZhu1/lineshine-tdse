#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -n ls-marcelo-1e
#DSUB -rpn 16
#DSUB -nn 1
#DSUB -oo out.%A
#DSUB -eo err.%A
#
# Official Shenzhen NSCCSZ LineShine ("灵晟") Donau Phase-1 Fast Validation & 576-Core Scaling Job
# Hardware: 1 full 2xLX2 compute node = 608 cores (592 compute + 16 isolated system cores)
# Follows Official LineShine User Manual v1.0 Sec. 6.4.3 (p. 39) & Sec. 10.5 (pp. 54-55):
#   - Uses LD_PRELOAD=/work_ssd/system/prehook/libpthread_hook.so for isolcpu pthread/OpenMP binding
#   - Uses explicit taskset compute-core masks excluding 16 system cores (37, 75, ..., 607)
#   - Uses HMPI rankfile with --mca rmaps_rank_file_physical true (16 ranks x 36 threads = 576 cores)
#   - Every step is wrapped in `timeout` so a job can never hang and waste core-hours.
#
# Target total wall time: ~2-4 minutes (~20-40 core-hours).

set -euo pipefail

# 592 compute cores per 608-core 2xLX2 node (excludes 16 system cores 37,75,...,607)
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

PTHREAD_HOOK="/work_ssd/system/prehook/libpthread_hook.so"
HOOK_ENV=()
MPI_HOOK_ARGS=()
if [[ -f "$PTHREAD_HOOK" ]]; then
  HOOK_ENV=("LD_PRELOAD=${PTHREAD_HOOK}")
  MPI_HOOK_ARGS=("-x" "LD_PRELOAD=${PTHREAD_HOOK}")
fi

OUT_DIR="${OUT_DIR:-results/lineshine_marcelo_1n}"
mkdir -p "$OUT_DIR"

echo "================================================================"
echo "[LineShine Phase-1] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine Phase-1] Arch=$(uname -m) Output=${OUT_DIR}"
echo "[LineShine Phase-1] pthread_hook=${PTHREAD_HOOK} (exists=$([[ -f "$PTHREAD_HOOK" ]] && echo yes || echo no))"
echo "[LineShine Phase-1] Default Cpus_allowed_list: $(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
echo "[LineShine Phase-1] Taskset Cpus_allowed_list: $(taskset -c "$COMPUTE_CPUS" grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
lscpu | grep -E "Model name|CPU\(s\)|NUMA node\(s\)" || true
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
    env ${HOOK_ENV[@]+"${HOOK_ENV[@]}"} OMP_NUM_THREADS="${threads}" OMP_PROC_BIND=close OMP_PLACES=cores \
    "$@"
}

# ------------------------------------------------------------------
# Step 1: Fast ARMv8+SVE Phase-1 Qprop Verification for Prof. Marcelo
#   1a. H(1s) ground state exactness vs Bauer & Koval (2006)
#   1b. Unitary Norm(t) + omp_exact vs serial (0.0) + 4-MPI vs 1-dom (0.0)
#   1c. Full 24-cycle clean odd-only HHG + Norm(t) on 18 NUMA-0 compute cores
# ------------------------------------------------------------------
echo "[Step 1/3] Prof. Marcelo Phase-1 Qprop Physics & Exactness Audit on LX2..."

echo "  [1a] H(1s) ground state (BK2006 ref = -0.5001510772159702 a.u.)..."
run_omp_pinned "0" 1 120 \
  ./bin/qprop1e --dim 34 --Nr 1000 --L 1 --dr 0.2 --Z 1.0 --pulse none --init random \
    --imag-steps 2000 --imag-dt 0.05 --backend serial --threads 1 \
  > "${OUT_DIR}/1a_h1s_bk2006.json"
grep -E '"imag_final_energy"|"final_norm"' "${OUT_DIR}/1a_h1s_bk2006.json"

echo "  [1b] Strict unitary Norm(t) + serial equivalence (400 steps, W_im=0)..."
run_omp_pinned "0-11" 12 180 \
  ./bin/qprop1e --dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend omp_exact --threads 12 --compare-serial \
  > "${OUT_DIR}/1b_unitary_omp_exact_vs_serial.json"
grep -E '"real_wall_ms"|"final_norm"|"max_unitarity_drift"|"compare_max_abs_psi"' "${OUT_DIR}/1b_unitary_omp_exact_vs_serial.json"

run_omp_pinned "0-11" 12 180 \
  ./bin/qprop1e --dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 \
    --imag-steps 250 --imag-dt 0.05 --init 1s --backend parity_split --threads 12 \
    --trace-csv "${OUT_DIR}/1b_parity_1dom.csv" --sample-every 4 \
  > "${OUT_DIR}/1b_unitary_parity_1dom.json"

run_omp_pinned "0-11" 12 180 \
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
# Step 2: Single-Node OpenMP Strong Scaling on Compute Cores (isolcpu-safe!)
#   Tests 1, 36 (1 NUMA), 144 (4 NUMA), 288 (1 socket), 576 (full 2xLX2 node)
# ------------------------------------------------------------------
echo "[Step 2/3] 1-Node OpenMP Strong Scaling on Compute Cores (1, 36, 144, 288, 576)..."
for th in 1 36 144 288 576; do
  if [[ "$th" -eq 1 ]]; then
    PIN="0"
  elif [[ "$th" -eq 36 ]]; then
    PIN="0-35"
  else
    PIN="$COMPUTE_CPUS"
  fi
  echo "  -> OpenMP threads=${th}..."
  run_omp_pinned "$PIN" "$th" 180 \
    ./bin/qprop1e --dim 34 --Nr 2000 --L 400 --dr 0.2 --Z 1.0 \
      --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 100 \
      --imag-steps 0 --init 1s --backend parity_split --threads "$th" \
    > "${OUT_DIR}/1n_1e_omp_${th}c.json"
  grep '"real_wall_ms"' "${OUT_DIR}/1n_1e_omp_${th}c.json"
done

# ------------------------------------------------------------------
# Step 3: Single-Node Hybrid HMPI+OpenMP Scaling (16 ranks x 36 threads = 576 compute cores)
#   Follows Official LineShine User Manual v1.0 Sec. 6.4.3 (p. 39) rankfile recipe.
# ------------------------------------------------------------------
if [[ -x bin/qprop1e_mpi && -n "${CCS_ALLOC_FILE:-}" && -f "${CCS_ALLOC_FILE}" ]]; then
  echo "[Step 3/3] 1-Node Hybrid HMPI+OpenMP Benchmark (16 ranks x 36 threads = 576 compute cores)..."
  export OMP_NUM_THREADS=36
  RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
  RANK=0
  for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
    for NUMA in {0..15}; do
      echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + OMP_NUM_THREADS - 1))"
      RANK=$((RANK + 1))
    done
  done > "$RANKFILE"

  echo "  Generated rankfile (${RANK} ranks): $RANKFILE"
  timeout 180 mpirun \
    -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
    ${MPI_HOOK_ARGS[@]+"${MPI_HOOK_ARGS[@]}"} \
    -x UCX_TLS=sm,rc \
    --mca rmaps_rank_file_physical true \
    --mca grpcomm_direct_priority 100 \
    --mca coll_tuned_use_dynamic_rules true \
    -x UCX_RNDV_THRESH=512K \
    -x OMP_PROC_BIND=close -x OMP_PLACES=cores \
    -x BINDPROCNIC_NOSHOW=1 \
    -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y \
    --mca plm_rsh_agent /usr/bin/ssh \
    -np "${RANK}" --rankfile "$RANKFILE" \
    ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
      --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 800 \
      --threads "${OMP_NUM_THREADS}" --mpi-bench \
    > "${OUT_DIR}/1n_576c_1e_hmpi.json"
  cat "${OUT_DIR}/1n_576c_1e_hmpi.json"

  if [[ -x bin/qprop2e_mpi ]]; then
    echo "  [3b] 1-Node 576-core 3D+3D 2-Electron qprop2e_mpi Smoke Benchmark (He, Nr=160, low_mem)..."
    timeout 180 mpirun \
      -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
      ${MPI_HOOK_ARGS[@]+"${MPI_HOOK_ARGS[@]}"} \
      -x UCX_TLS=sm,rc \
      --mca rmaps_rank_file_physical true \
      --mca grpcomm_direct_priority 100 \
      --mca coll_tuned_use_dynamic_rules true \
      -x UCX_RNDV_THRESH=512K \
      -x OMP_PROC_BIND=close -x OMP_PLACES=cores \
      -x BINDPROCNIC_NOSHOW=1 \
      -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y \
      --mca plm_rsh_agent /usr/bin/ssh \
      -np "${RANK}" --rankfile "$RANKFILE" \
      ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
        --pulse trapezoid --ramp 1 --vee-mode low_mem \
        --imag-steps 200 --imag-dt 0.02 --omega 0.056954 --E0 0.14 --cycles 4 --dt 0.04 --steps 40 \
        --threads "${OMP_NUM_THREADS}" --schmidt-k 16 \
      > "${OUT_DIR}/1n_576c_2e_hmpi_smoke.json"
    grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"max_exch_residual"|"final_s_vn"' "${OUT_DIR}/1n_576c_2e_hmpi_smoke.json"
  fi
  rm -f "$RANKFILE"
else
  echo "[Step 3/3] Skipping HMPI benchmark (bin/qprop1e_mpi or CCS_ALLOC_FILE not present)."
fi

echo "================================================================"
echo "[LineShine Phase-1] ALL DONE at $(date). Files in ${OUT_DIR}:"
ls -lh "$OUT_DIR"
echo "================================================================"
