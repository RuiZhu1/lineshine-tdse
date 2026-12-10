#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-3dhe-I200
#DSUB -nn 4
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/3dhe_I200.%A.out
#DSUB -eo lineshine_logs/3dhe_I200.%A.err
#
# Day 2-3 Companion 4-Node (2,304 Cores) Campaign:
#   1. 3rd 3D+3D Helium Intensity Point: I = 2.00e15 W/cm^2 (E0=0.238724, 400 nm)
#      - Directly at Wang et al. (Nat. Photon. 2026) I > 2e15 W/cm^2 experimental threshold!
#      - Up = 29.88 eV, He SER = 119.3 eV, He+ = 149.1 eV, DER(4.7-5.5 Up) = 219.4 - 243.3 eV
#      - Box: Nr=640 (640/64=10 exact!), dr=0.16, r_max=102.4 a.u., W_im=44.0, V_max=6.0, order=4
#      - 52 channels -> 21,299,200 complex unknowns! Full + V_ee=0 + 3D Tong-Lin SAE.
#   2. Radial & Temporal Grid Convergence Check at I = 9.0e14 W/cm^2:
#      - Nr=640, dr=0.128 (identical r_max = 81.92 a.u. to Nr=512, dr=0.16!), dt=0.008 (55,160 steps)
#      - Direct comparison against Job 2480699 (Nr=512, dr=0.16, dt=0.010).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_I200="results/lineshine_donau/step3_3dhe_I200"
OUT_CONV="results/lineshine_donau/step3_3dhe_conv"
mkdir -p "$OUT_I200" "$OUT_CONV" lineshine_logs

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
echo "[4N I=2.0e15 + Radial Conv] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

COMMON_I200=(
  ./bin/qprop2e_mpi --Nr 640 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6
  --imag-width 44.0 --imag-vmax 6.0 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.238724 --cycles 8 --dt 0.010
  --imag-steps 1200 --imag-dt 0.005
  --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans
  --core-radius 10.0 --schmidt-k 16
  --sample-every 4 --ent-every 160 --vn-every 320 --threads 36
)

echo "[1/4] Full correlated 3D+3D He at I=2.00e15 W/cm^2 (52ch, Nr=640, 21.3M unk)..."
if [[ -s "${OUT_I200}/he3d_52ch_I200_full.json" && -s "${OUT_I200}/he3d_52ch_I200_full.csv" ]]; then
  echo "  [1/4] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" "${COMMON_I200[@]}" --vee-scale 1.0 \
    --trace-csv "${OUT_I200}/he3d_52ch_I200_full.csv" \
    > "${OUT_I200}/he3d_52ch_I200_full.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_I200}/he3d_52ch_I200_full.json"

echo "[2/4] Uncorrelated V_ee=0 control at I=2.00e15 W/cm^2 (52ch, Nr=640)..."
if [[ -s "${OUT_I200}/he3d_52ch_I200_vee0.json" && -s "${OUT_I200}/he3d_52ch_I200_vee0.csv" ]]; then
  echo "  [2/4] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" "${COMMON_I200[@]}" --vee-scale 0.0 \
    --trace-csv "${OUT_I200}/he3d_52ch_I200_vee0.csv" \
    > "${OUT_I200}/he3d_52ch_I200_vee0.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"' \
  "${OUT_I200}/he3d_52ch_I200_vee0.json"

echo "[3/4] 3D Tong-Lin SAE Helium at I=2.00e15 W/cm^2 (qprop1e --he-sae)..."
OMP_NUM_THREADS=18 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bin/qprop1e --dim 34 --Nr 1000 --L 52 --dr 0.16 --he-sae \
    --imag-width 46.0 --imag-vmax 6.0 --imag-order 4 \
    --pulse sin2 --omega 0.11390838 --E0 0.238724 --cycles 8 --dt 0.010 \
    --imag-steps 400 --imag-dt 0.02 --init 1s --backend parity_split --threads 18 \
    --trace-csv "${OUT_I200}/he3d_sae_I200.csv" --sample-every 4 \
  > "${OUT_I200}/he3d_sae_I200.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"' "${OUT_I200}/he3d_sae_I200.json"

echo "[4/4] Radial+Temporal Convergence Check at I=9.0e14 W/cm^2 (Nr=640, dr=0.128, dt=0.008, r_max=81.92 a.u.)..."
if [[ -s "${OUT_CONV}/he3d_52ch_I090_dr128.json" && -s "${OUT_CONV}/he3d_52ch_I090_dr128.csv" ]]; then
  echo "  [4/4] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" \
    ./bin/qprop2e_mpi --Nr 640 --dr 0.128 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
      --imag-width 36.0 --imag-vmax 4.5 --imag-order 4 \
      --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.008 \
      --imag-steps 1500 --imag-dt 0.004 \
      --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans --vee-scale 1.0 \
      --core-radius 10.0 --schmidt-k 16 \
      --sample-every 5 --ent-every 160 --vn-every 320 --threads 36 \
      --trace-csv "${OUT_CONV}/he3d_52ch_I090_dr128.csv" \
    > "${OUT_CONV}/he3d_52ch_I090_dr128.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_CONV}/he3d_52ch_I090_dr128.json"

rm -f "$RANKFILE"
echo "[4N I=2.0e15 + Radial Conv] All 4 runs complete at $(date)."
