#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -n ls-marcelo-1e
#DSUB -rpn 16
#DSUB -nn 1
#DSUB -oo out.%A
#DSUB -eo err.%A
#
# Official Shenzhen NSCCSZ LineShine ("灵晟") Donau Phase-1 Validation Job
# Hardware: 1 full 2xLX2 compute node = 608 cores (592 compute + 16 isolated system cores)
#
# Submit after `dlogin` and `dqueue`:
#   dsub -q <YOUR_QUEUE> -s scripts/lineshine_donau_marcelo_qprop1e.sh
# Or via the launcher:
#   bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <YOUR_QUEUE>

set -euo pipefail

# 592 compute cores per 608-core 2xLX2 node (explicitly excludes 16 isolated system cores:
# 37, 75, 113, 151, 189, 227, 265, 303, 341, 379, 417, 455, 493, 531, 569, 607)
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

OUT_DIR="${OUT_DIR:-results/lineshine_marcelo_1n}"
FIG_DIR="${FIG_DIR:-figures/lineshine_marcelo_1n}"
mkdir -p "$OUT_DIR" "$FIG_DIR"

echo "================================================================"
echo "[LineShine Phase-1] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine Phase-1] Arch=$(uname -m) Output=${OUT_DIR}"
echo "================================================================"

if [[ ! -x bin/qprop1e ]]; then
  echo "ERROR: bin/qprop1e not found. Run 'bash scripts/lineshine_build.sh' first." >&2
  exit 1
fi

# ------------------------------------------------------------------
# Step 1: Prof. Marcelo Strict Qprop 1e Validation Suite
#   - Ground state E_1s vs BK2006 (< 1e-11)
#   - 1-cycle full-wavefunction omp_exact vs serial (< 1e-13)
#   - 10-cycle strictly unitary Norm(t) monitor (max |1 - Norm| < 1e-11)
#   - 24-cycle clean odd-only HHG + Norm(t) across omp_exact, parity_split, 4-MPI
# Pinned to compute cores 0-35 (NUMA 0 HBM, avoiding all 16 isolated system cores).
# ------------------------------------------------------------------
echo "[Step 1/3] Running Prof. Marcelo Phase-1 Qprop 1e Validation on NUMA-0 compute cores (0-35)..."
if python3 -c "import numpy" >/dev/null 2>&1; then
  PLOT_FLAG=""
  if ! python3 -c "import matplotlib" >/dev/null 2>&1; then
    PLOT_FLAG="--no-plot"
  fi
  taskset -c 0-35 python3 scripts/run_marcelo_qprop1e_validation.py \
    --threads 36 --out-dir "$OUT_DIR" --fig-dir "$FIG_DIR" $PLOT_FLAG
else
  echo "[Step 1/3] WARN: numpy not found; running raw C++ qprop1e validation checks directly..."
  taskset -c 0-35 env OMP_NUM_THREADS=36 OMP_PROC_BIND=close OMP_PLACES=cores \
    ./bin/qprop1e --dim 34 --Nr 1800 --L 36 --dr 0.15 --Z 1.0 --imag-width 0.0 \
      --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 1 --ramp 0.25 --dt 0.05 \
      --imag-steps 1200 --imag-dt 0.05 --init 1s --backend omp_exact --threads 36 --compare-serial \
      > "${OUT_DIR}/marcelo_raw_omp_exact_vs_serial.json"
  taskset -c 0-35 env OMP_NUM_THREADS=36 OMP_PROC_BIND=close OMP_PLACES=cores \
    ./bin/qprop1e --dim 34 --Nr 1800 --L 36 --dr 0.15 --Z 1.0 --imag-width 40.0 \
      --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 24 --ramp 4 --dt 0.05 \
      --imag-steps 1200 --imag-dt 0.05 --init 1s --backend omp_exact --threads 36 \
      --trace-csv "${OUT_DIR}/marcelo_hhg_omp_exact.csv" --sample-every 4 \
      > "${OUT_DIR}/marcelo_raw_hhg_omp_exact.json"
fi

# ------------------------------------------------------------------
# Step 2: Single-Node OpenMP Strong Scaling on Compute Cores (isolcpu-safe)
#   Tests 1, 36 (1 NUMA), 144 (4 NUMA), 288 (1 socket), 576 (full 2xLX2 node)
# ------------------------------------------------------------------
echo "[Step 2/3] Running 1-node OpenMP strong scaling on compute cores (1, 36, 144, 288, 576)..."
for th in 1 36 144 288 576; do
  if [[ "$th" -eq 1 ]]; then
    PIN="0"
  elif [[ "$th" -eq 36 ]]; then
    PIN="0-35"
  else
    PIN="$COMPUTE_CPUS"
  fi
  echo "  -> OpenMP threads=${th} (pin=${PIN:0:18}...)"
  taskset -c "$PIN" env OMP_NUM_THREADS="$th" OMP_PROC_BIND=spread OMP_PLACES=cores \
    ./bin/qprop1e --dim 34 --Nr 2000 --L 400 --dr 0.2 --Z 1.0 \
      --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 100 \
      --imag-steps 0 --init 1s --backend parity_split --threads "$th" \
      > "${OUT_DIR}/1n_1e_omp_${th}c.json"
done

# ------------------------------------------------------------------
# Step 3: Single-Node Hybrid HMPI+OpenMP Scaling (16 ranks x 36 threads = 576 compute cores)
#   Follows Official LineShine User Manual v1.0 Sec. 6.4.3 (p. 39) rankfile recipe.
# ------------------------------------------------------------------
if [[ -x bin/qprop1e_mpi && -n "${CCS_ALLOC_FILE:-}" && -f "${CCS_ALLOC_FILE}" ]]; then
  echo "[Step 3/3] Running 1-node Hybrid HMPI+OpenMP benchmark (16 ranks x 36 threads = 576 compute cores)..."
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
  mpirun \
    -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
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
  rm -f "$RANKFILE"
else
  echo "[Step 3/3] Skipping HMPI benchmark (bin/qprop1e_mpi or CCS_ALLOC_FILE not present)."
fi

echo "================================================================"
echo "[LineShine Phase-1] DONE at $(date). Key results in ${OUT_DIR}:"
ls -lh "$OUT_DIR"
echo "================================================================"
