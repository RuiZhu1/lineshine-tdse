#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-3dhe-conv
#DSUB -nn 4
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/3dhe_conv.%A.out
#DSUB -eo lineshine_logs/3dhe_conv.%A.err
#
# Day 2-3 Full 3D+3D Helium Partial-Wave & Radial Convergence Campaign (4 nodes = 2,304 cores):
#   Directly answers Prof. Marcelo's convergence requirement on 3D+3D He DER:
#     1. Angular basis convergence at I = 9.0e14 W/cm^2 (E0=0.16, Nr=512, dr=0.16, dt=0.010):
#          88 channels (lmax=5, Lmax=8, 23.1M unknowns!) vs 52ch (Job 2480699)
#     2. Angular basis convergence at I = 1.50e15 W/cm^2 (E0=0.206741, Nr=576, dr=0.16, dt=0.010):
#          88 channels (lmax=5, Lmax=8, 29.2M unknowns!) vs 52ch (Job 2480700)
#   Uses sym_1trans + sparse_cheb + --ent-every 160 (~14-18 min/run on 2,304 cores).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/step3_3dhe_conv"
mkdir -p "$OUT_DIR" lineshine_logs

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

echo "================================================================"
echo "[4N 3D+3D He 88ch Convergence] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

echo "[1/2] 88-channel convergence run at I=9.0e14 W/cm^2 (lmax=5, Lmax=8, Nr=512, 23.1M unk)..."
if [[ -s "${OUT_DIR}/he3d_88ch_I090_full.json" && -s "${OUT_DIR}/he3d_88ch_I090_full.csv" ]]; then
  echo "  [1/2] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" \
    ./bin/qprop2e_mpi --Nr 512 --dr 0.16 --Z 2.0 --S 0 --lmax 5 --Lmax 8 --Kmax 10 \
      --imag-width 36.0 --imag-vmax 4.5 --imag-order 4 \
      --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.010 \
      --imag-steps 1200 --imag-dt 0.005 \
      --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans --vee-scale 1.0 \
      --core-radius 10.0 --schmidt-k 16 \
      --sample-every 4 --ent-every 160 --vn-every 320 --threads 36 \
      --trace-csv "${OUT_DIR}/he3d_88ch_I090_full.csv" \
    > "${OUT_DIR}/he3d_88ch_I090_full.json"
fi
grep -E '"n_chan"|"total_unknowns"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_DIR}/he3d_88ch_I090_full.json"

echo "[2/2] 88-channel convergence run at I=1.50e15 W/cm^2 (lmax=5, Lmax=8, Nr=576, 29.2M unk)..."
if [[ -s "${OUT_DIR}/he3d_88ch_I150_full.json" && -s "${OUT_DIR}/he3d_88ch_I150_full.csv" ]]; then
  echo "  [2/2] Already completed; skipping."
else
  timeout 3000 "${HMPI_CMD[@]}" \
    ./bin/qprop2e_mpi --Nr 576 --dr 0.16 --Z 2.0 --S 0 --lmax 5 --Lmax 8 --Kmax 10 \
      --imag-width 40.0 --imag-vmax 5.5 --imag-order 4 \
      --pulse sin2 --omega 0.11390838 --E0 0.206741 --cycles 8 --dt 0.010 \
      --imag-steps 1200 --imag-dt 0.005 \
      --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans --vee-scale 1.0 \
      --core-radius 10.0 --schmidt-k 16 \
      --sample-every 4 --ent-every 160 --vn-every 320 --threads 36 \
      --trace-csv "${OUT_DIR}/he3d_88ch_I150_full.csv" \
    > "${OUT_DIR}/he3d_88ch_I150_full.json"
fi
grep -E '"n_chan"|"total_unknowns"|"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_DIR}/he3d_88ch_I150_full.json"

rm -f "$RANKFILE"
echo "[4N 3D+3D He 88ch Convergence] Complete at $(date)."
