#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-step3-prof
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/step3_prof.%A.out
#DSUB -eo lineshine_logs/step3_prof.%A.err
#
# Step 3 Profiling & Large-Channel Sparse-Dipole Scaling Job (1, 2, or 4 nodes via `dsub -nn N`):
#   1. Live LX2 speedup comparison: new O(N_chan) sparse_cheb vs legacy O(N_chan^3) dense_cn
#      at 63 coupled 3D channels (lmax=4, Lmax=6, Nr=240).
#   2. Full phase-profiling breakdown (V_ee / dipole / r1 / r2 / MPI_Alltoallv transpose)
#      on high-resolution 3D+3D He (Nr=480, 63 channels = 14.5M unknowns, 40 steps).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/step3"
mkdir -p "$OUT_DIR" lineshine_logs

export OMP_NUM_THREADS=36
RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
RANK=0
NNODES=0
for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
  NNODES=$((NNODES + 1))
  for NUMA in {0..15}; do
    echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + 35))"
    RANK=$((RANK + 1))
  done
done > "$RANKFILE"
CORES=$((RANK * 36))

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

echo "================================================================"
echo "[LineShine Step 3 Prof] Nodes=${NNODES} Ranks=${RANK} x 36T = ${CORES} cores | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

echo "[1/3] 63-channel sparse_cheb vs dense_cn live LX2 check (Nr=240, lmax=4, Lmax=6, 20 steps)..."
timeout 240 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 240 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
    --vee-mode low_mem --dipole-mode sparse_cheb --pulse sin2 \
    --omega 0.11390838 --E0 0.18 --cycles 4 --dt 0.02 --steps 20 \
    --imag-steps 20 --imag-dt 0.02 --sample-every 1000 --threads 36 \
  > "${OUT_DIR}/prof_${NNODES}n_${CORES}c_63ch_sparse.json"
grep -E '"n_chan"|"real_wall_ms"|"wall_vee_ms"|"wall_dipole_ms"|"wall_r1_ms"|"wall_r2_ms"|"wall_transpose_ms"' \
  "${OUT_DIR}/prof_${NNODES}n_${CORES}c_63ch_sparse.json"

if [[ "$NNODES" -eq 2 ]]; then
  timeout 300 "${HMPI_CMD[@]}" \
    ./bin/qprop2e_mpi --Nr 240 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
      --vee-mode low_mem --dipole-mode dense_cn --pulse sin2 \
      --omega 0.11390838 --E0 0.18 --cycles 4 --dt 0.02 --steps 20 \
      --imag-steps 20 --imag-dt 0.02 --sample-every 1000 --threads 36 \
    > "${OUT_DIR}/prof_${NNODES}n_${CORES}c_63ch_dense.json"
  echo "  [dense_cn ref]:"
  grep -E '"real_wall_ms"|"wall_dipole_ms"' "${OUT_DIR}/prof_${NNODES}n_${CORES}c_63ch_dense.json"
fi

echo "[2/3] Large-scale 3D+3D He strong scaling & phase profile (Nr=480, 52ch = 12M unk, 40 steps: sym_1trans vs two_trans)..."
timeout 300 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 480 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
    --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans --pulse sin2 \
    --omega 0.11390838 --E0 0.18 --cycles 6 --dt 0.02 --steps 40 \
    --imag-steps 40 --imag-dt 0.02 --sample-every 1000 --threads 36 \
  > "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr480_52ch_1trans.json"
echo "  [sym_1trans (1 MPI_Alltoallv/step)]:"
grep -E '"total_unknowns"|"radial_mode"|"real_wall_ms"|"wall_vee_ms"|"wall_dipole_ms"|"wall_r1_ms"|"wall_r2_ms"|"wall_transpose_ms"|"final_norm"|"final_exch_residual"' \
  "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr480_52ch_1trans.json"

timeout 300 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 480 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
    --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode two_trans --pulse sin2 \
    --omega 0.11390838 --E0 0.18 --cycles 6 --dt 0.02 --steps 40 \
    --imag-steps 40 --imag-dt 0.02 --sample-every 1000 --threads 36 \
  > "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr480_52ch_2trans.json"
echo "  [two_trans  (2 MPI_Alltoallv/step)]:"
grep -E '"radial_mode"|"real_wall_ms"|"wall_transpose_ms"' \
  "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr480_52ch_2trans.json"

echo "[3/3] 88-channel extreme angular basis probe (Nr=320, lmax=5, Lmax=8, 20 steps: sym_1trans vs two_trans)..."
timeout 300 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 320 --dr 0.16 --Z 2.0 --S 0 --lmax 5 --Lmax 8 \
    --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans --pulse sin2 \
    --omega 0.11390838 --E0 0.18 --cycles 6 --dt 0.02 --steps 20 \
    --imag-steps 20 --imag-dt 0.02 --sample-every 1000 --threads 36 \
  > "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr320_l5L8_1trans.json"
echo "  [88ch sym_1trans]:"
grep -E '"n_chan"|"total_unknowns"|"radial_mode"|"vee_aux_bytes"|"real_wall_ms"|"wall_vee_ms"|"wall_dipole_ms"|"wall_transpose_ms"' \
  "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr320_l5L8_1trans.json"

timeout 300 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 320 --dr 0.16 --Z 2.0 --S 0 --lmax 5 --Lmax 8 \
    --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode two_trans --pulse sin2 \
    --omega 0.11390838 --E0 0.18 --cycles 6 --dt 0.02 --steps 20 \
    --imag-steps 20 --imag-dt 0.02 --sample-every 1000 --threads 36 \
  > "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr320_l5L8_2trans.json"
echo "  [88ch two_trans]:"
grep -E '"radial_mode"|"real_wall_ms"|"wall_transpose_ms"' \
  "${OUT_DIR}/scale_${NNODES}n_${CORES}c_Nr320_l5L8_2trans.json"

rm -f "$RANKFILE"
echo "[LineShine Step 3 Prof] Complete at $(date)."
