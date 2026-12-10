#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-3dhe-highI
#DSUB -nn 4
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/3dhe_highI.%A.out
#DSUB -eo lineshine_logs/3dhe_highI.%A.err
#
# Flagship 4-Node (2,304 Compute Cores) 3D+3D Helium High-Intensity DER Run
# Directly inside Wang et al. (Nature Photonics 2026) 400 nm experimental window!
#   Laser: 400 nm (omega=0.11390838), I = 1.50e15 W/cm^2 (E0=0.206741 a.u.), 8-cycle sin^2
#     Up = 22.41 eV, quiver alpha0 = 15.93 a.u.
#     He SER cutoff  = Ip1 + 3.17 Up =  95.6 eV (H30.9)
#     He+ SER cutoff = Ip2 + 3.17 Up = 125.5 eV (H40.5)
#     He DER cutoff  = I0 + 4.7-5.5 Up = 183.9 - 202.9 eV (H59.3 - H65.5)
#   Box: Nr=576 (576 / 64 ranks = 9 exact!), dr=0.16, r_max=92.16 a.u.,
#        smooth quartic CAP W_im=40.0, V_max=5.5, order=4 (interior 52.16 a.u. = 3.27x alpha0).
#   Basis: lmax=4, Lmax=6 -> 52 coupled 3D channels -> 17,253,888 complex unknowns!
#   dt=0.010 (44,128 steps), sample-every=4 (Nyquist 2,137 eV), sym_1trans (~8 min/run on 4N).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/step3_3dhe_highI"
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
echo "[4N High-I 3D+3D He DER] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

COMMON_HI=(
  ./bin/qprop2e_mpi --Nr 576 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6
  --imag-width 40.0 --imag-vmax 5.5 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.206741 --cycles 8 --dt 0.010
  --imag-steps 1200 --imag-dt 0.005
  --vee-mode low_mem --dipole-mode sparse_cheb --radial-mode sym_1trans
  --core-radius 10.0 --schmidt-k 16
  --sample-every 4 --ent-every 120 --vn-every 240 --threads 36
)

echo "[1/3] Full correlated 3D+3D He at I=1.50e15 W/cm^2 (52ch, Nr=576, 17.25M unk)..."
if [[ -s "${OUT_DIR}/he3d_52ch_I150_full.json" && -s "${OUT_DIR}/he3d_52ch_I150_full.csv" ]]; then
  echo "  [1/3] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" "${COMMON_HI[@]}" --vee-scale 1.0 \
    --trace-csv "${OUT_DIR}/he3d_52ch_I150_full.csv" \
    > "${OUT_DIR}/he3d_52ch_I150_full.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"|"wall_transpose_ms"' \
  "${OUT_DIR}/he3d_52ch_I150_full.json"

echo "[2/3] Uncorrelated V_ee=0 control at I=1.50e15 W/cm^2 (52ch, Nr=576)..."
if [[ -s "${OUT_DIR}/he3d_52ch_I150_vee0.json" && -s "${OUT_DIR}/he3d_52ch_I150_vee0.csv" ]]; then
  echo "  [2/3] Already completed; skipping."
else
  timeout 2400 "${HMPI_CMD[@]}" "${COMMON_HI[@]}" --vee-scale 0.0 \
    --trace-csv "${OUT_DIR}/he3d_52ch_I150_vee0.csv" \
    > "${OUT_DIR}/he3d_52ch_I150_vee0.json"
fi
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_DIR}/he3d_52ch_I150_vee0.json"

echo "[3/3] 3D Tong-Lin SAE Helium at I=1.50e15 W/cm^2 (qprop1e --he-sae, smooth r^4 CAP)..."
OMP_NUM_THREADS=18 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bin/qprop1e --dim 34 --Nr 900 --L 44 --dr 0.16 --he-sae \
    --imag-width 42.0 --imag-vmax 5.5 --imag-order 4 \
    --pulse sin2 --omega 0.11390838 --E0 0.206741 --cycles 8 --dt 0.010 \
    --imag-steps 400 --imag-dt 0.02 --init 1s --backend parity_split --threads 18 \
    --trace-csv "${OUT_DIR}/he3d_sae_I150.csv" --sample-every 4 \
  > "${OUT_DIR}/he3d_sae_I150.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"' "${OUT_DIR}/he3d_sae_I150.json"

rm -f "$RANKFILE"
echo "[4N High-I 3D+3D He DER] All 3 runs complete at $(date)."
