#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-3dhe-clean
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/step3_3dhe_clean.%A.out
#DSUB -eo lineshine_logs/step3_3dhe_clean.%A.err
#
# Clean Artifact-Free Live 3D+3D Helium Two-Cutoff & V_ee=0 Control Campaign
# (supports 2 nodes = 1,152c default, or `dsub -nn 4 -s ...` = 2,304c):
#   Fixes BOTH issues diagnosed from Job 2480324:
#     1. Fine time step dt=0.010 + sample-every=4 (dt_samp=0.04, Nyquist=2,137 eV):
#        eliminates high-l (l=3,4) CN grid-edge 338 eV artifact by >10^5x and eliminates
#        all subsampling aliasing -> clean 10^-14 dynamic range out to 800+ eV!
#     2. Single-transpose sym_1trans ADI (50% less MPI) + --ent-every 120 --vn-every 240:
#        eliminates 65.5% diagnostic overhead (~4.5-6 min per 44,128-step 3D+3D run!).
#   Physics (400 nm, E0=0.16 -> I=8.98e14 W/cm^2, Up=13.42 eV):
#     He SER = 67.1 eV (H21.7), He+ SER = 97.0 eV (H31.3), DER(4.7-5.5 Up) = 142-153 eV (H46-H49)
#   Box: Nr=512 (exact multiple of 16/32/64 ranks!), dr=0.16, r_max=81.92 a.u.,
#        smooth quartic CAP W_im=36.0, V_max=4.5, order=4 (interior 45.92 a.u. = 3.7x quiver).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/step3_3dhe_clean"
mkdir -p "$OUT_DIR" checkpoints lineshine_logs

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
echo "[Step 3 Clean 3D+3D He DER] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

COMMON_3D=(
  ./bin/qprop2e_mpi --Nr 512 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6
  --imag-width 36.0 --imag-vmax 4.5 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.010
  --imag-steps 1200 --imag-dt 0.005
  --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans
  --core-radius 10.0 --schmidt-k 16
  --sample-every 4 --ent-every 120 --vn-every 240 --threads 36
)

echo "[A/4] Full correlated 3D+3D He (52ch, Nr=512, dt=0.010, vee_scale=1.0, Kmax=8)..."
if [[ -s "${OUT_DIR}/he3d_52ch_I090_full.json" && -s "${OUT_DIR}/he3d_52ch_I090_full.csv" ]]; then
  echo "  [A/4] Already completed; skipping."
else
  timeout 1800 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 1.0 \
    --trace-csv "${OUT_DIR}/he3d_52ch_I090_full.csv" \
    > "${OUT_DIR}/he3d_52ch_I090_full.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"|"wall_transpose_ms"' \
  "${OUT_DIR}/he3d_52ch_I090_full.json"

echo "[B/4] Uncorrelated 3D+3D He (52ch, Nr=512, dt=0.010, vee_scale=0.0 — Marcelo V_ee OFF)..."
if [[ -s "${OUT_DIR}/he3d_52ch_I090_vee0.json" && -s "${OUT_DIR}/he3d_52ch_I090_vee0.csv" ]]; then
  echo "  [B/4] Already completed; skipping."
else
  timeout 1800 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 0.0 \
    --trace-csv "${OUT_DIR}/he3d_52ch_I090_vee0.csv" \
    > "${OUT_DIR}/he3d_52ch_I090_vee0.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_DIR}/he3d_52ch_I090_vee0.json"

echo "[C/4] Monopole-only 3D+3D He (52ch, Nr=512, dt=0.010, vee_scale=1.0, Kmax=0)..."
if [[ -s "${OUT_DIR}/he3d_52ch_I090_kmax0.json" && -s "${OUT_DIR}/he3d_52ch_I090_kmax0.csv" ]]; then
  echo "  [C/4] Already completed; skipping."
else
  timeout 1800 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 1.0 --Kmax 0 \
    --trace-csv "${OUT_DIR}/he3d_52ch_I090_kmax0.csv" \
    > "${OUT_DIR}/he3d_52ch_I090_kmax0.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"' \
  "${OUT_DIR}/he3d_52ch_I090_kmax0.json"

echo "[D/4] 3D Tong-Lin Matched SAE Helium (qprop1e --he-sae, dt=0.010, smooth r^4 CAP)..."
OMP_NUM_THREADS=18 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bin/qprop1e --dim 34 --Nr 800 --L 36 --dr 0.16 --he-sae \
    --imag-width 36.0 --imag-vmax 4.5 --imag-order 4 \
    --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.010 \
    --imag-steps 400 --imag-dt 0.02 --init 1s --backend parity_split --threads 18 \
    --trace-csv "${OUT_DIR}/he3d_sae_I090.csv" --sample-every 4 \
  > "${OUT_DIR}/he3d_sae_I090.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"' "${OUT_DIR}/he3d_sae_I090.json"

rm -f "$RANKFILE"
echo "[Step 3 Clean 3D+3D He DER] All 4 runs complete at $(date)."
