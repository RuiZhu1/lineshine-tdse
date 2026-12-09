#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-bonus-1n
#DSUB -nn 1
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/bonus_1n.%A.out
#DSUB -eo lineshine_logs/bonus_1n.%A.err
#
# Bonus 1N Job (~90 sec, ~15 core-hours):
#   A. Mode 44 (circularly polarized Qprop) exactness & LX2 scaling (1, 36, 144 cores)
#   B. Real /home/share MPI-IO Checkpoint Part 1 (16 ranks on 1 node -> saves mid.ckpt
#      to be resumed on 32 ranks across 2 nodes in lineshine_donau_bonus_2n.sh!)

set -euo pipefail

COMPUTE_CPUS="0-36,38-74,76-112,114-150,152-188,190-226,228-264,266-302,304-340,342-378,380-416,418-454,456-492,494-530,532-568,570-606"

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/bonus"
mkdir -p "$OUT_DIR" checkpoints lineshine_logs

echo "================================================================"
echo "[LineShine Bonus 1N] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine Bonus 1N] Vcores=${CCS_VCORES_ON_NODE:-unknown} ReqCPU=${CCS_TASK_RUSAGE_REQ_CPU:-unknown}"
echo "================================================================"

run_omp_pinned() {
  local pin="$1"
  local threads="$2"
  local limit_sec="$3"
  shift 3
  timeout "${limit_sec}" taskset -c "${pin}" \
    env OMP_NUM_THREADS="${threads}" OMP_PROC_BIND=close OMP_PLACES=cores "$@"
}

# ------------------------------------------------------------------
# Part A: Mode 44 (Circularly Polarized Qprop) Exactness & Scaling
# ------------------------------------------------------------------
echo "[Part A1] Mode 44 Circular Rabi Exactness vs Serial BK2006 (400 steps)..."
run_omp_pinned "0-11" 12 120 \
  ./bin/qprop1e --dim 44 --Nr 800 --L 4 --dr 0.15 --Z 1.0 --imag-width 0.0 \
    --pulse cw_circ --omega 0.375 --E0 0.003774 --steps 400 --dt 0.05 \
    --imag-steps 400 --imag-dt 0.05 --init 1s --backend omp_exact --threads 12 --compare-serial \
  > "${OUT_DIR}/mode44_rabi_exact.json"
grep -E '"imag_final_energy"|"final_norm"|"max_unitarity_drift"|"compare_max_abs_psi"|"real_wall_ms"' "${OUT_DIR}/mode44_rabi_exact.json"

echo "[Part A2] Mode 44 Large-Channel Scaling (Nr=1500, L=24 -> 576 (l,m) channels, 60 steps)..."
for backend in omp_exact parity_split; do
  for th in 1 36 144; do
    PIN="$COMPUTE_CPUS"
    [[ "$th" -eq 1 ]] && PIN="0"
    [[ "$th" -eq 36 ]] && PIN="0-35"
    echo -n "  Mode44 ${backend} ${th}T -> "
    run_omp_pinned "$PIN" "$th" 180 \
      ./bin/qprop1e --dim 44 --Nr 1500 --L 24 --dr 0.2 --Z 1.0 --imag-width 0.0 \
        --pulse sin2_circ --omega 0.056954 --E0 0.05338 --cycles 4 --dt 0.05 --steps 60 \
        --imag-steps 0 --init 1s --backend "${backend}" --threads "${th}" \
      > "${OUT_DIR}/mode44_${backend}_${th}c.json"
    grep '"real_wall_ms"' "${OUT_DIR}/mode44_${backend}_${th}c.json"
  done
done

# ------------------------------------------------------------------
# Part B: Real /home/share Cross-Topology MPI-IO Checkpoint (Part 1: 16 ranks on 1 node)
# ------------------------------------------------------------------
echo "[Part B] Real MPI-IO Checkpoint Part 1 (16 ranks on 1 node = 576 cores)..."
export OMP_NUM_THREADS=36
RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
RANK=0
for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
  for NUMA in {0..15}; do
    echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + 35))"
    RANK=$((RANK + 1))
  done
done > "$RANKFILE"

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

rm -f checkpoints/ls_he_mid.ckpt "${OUT_DIR}/ckpt_ref_1n.csv" "${OUT_DIR}/ckpt_resumed.csv"

echo "  [B1] Uninterrupted 16-rank reference (0 -> 40 steps)..."
timeout 120 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
    --pulse trapezoid --ramp 1 --vee-mode low_mem \
    --imag-steps 200 --imag-dt 0.02 --omega 0.1139 --E0 0.12 --cycles 4 --dt 0.04 --steps 40 \
    --threads 36 --schmidt-k 16 --vn-every 4 \
    --trace-csv "${OUT_DIR}/ckpt_ref_1n.csv" --sample-every 2 \
  > "${OUT_DIR}/ckpt_ref_1n.json"
grep -E '"final_energy"|"final_norm"|"final_s_vn"|"real_wall_ms"' "${OUT_DIR}/ckpt_ref_1n.json"

echo "  [B2] Interrupted 16-rank Part 1 (0 -> 20 steps, saving checkpoints/ls_he_mid.ckpt)..."
timeout 120 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
    --pulse trapezoid --ramp 1 --vee-mode low_mem \
    --imag-steps 200 --imag-dt 0.02 --omega 0.1139 --E0 0.12 --cycles 4 --dt 0.04 --steps 20 \
    --threads 36 --schmidt-k 16 --vn-every 4 \
    --save-ckpt checkpoints/ls_he_mid.ckpt --ckpt-every 10 \
    --trace-csv "${OUT_DIR}/ckpt_resumed.csv" --sample-every 2 \
  > "${OUT_DIR}/ckpt_part1_1n.json"
ls -lh checkpoints/ls_he_mid.ckpt

rm -f "$RANKFILE"
echo "================================================================"
echo "[LineShine Bonus 1N] DONE at $(date). Ready to submit lineshine_donau_bonus_2n.sh!"
echo "================================================================"
