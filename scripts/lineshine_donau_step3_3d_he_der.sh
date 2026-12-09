#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-step3-3dhe
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/step3_3dhe.%A.out
#DSUB -eo lineshine_logs/step3_3dhe.%A.err
#
# Step 3 Live 3D+3D Helium Smooth-CAP Two-Cutoff & V_ee=0 Control Campaign (2 nodes = 1,152 cores):
#   Directly answers Prof. Marcelo's Nature Photonics (2026) request on FULL 3D+3D Helium:
#     - Smooth reflection-free quartic CAP (--imag-order 4 --imag-vmax 0.8 --imag-width 28.0)
#     - High-res box: Nr=440, dr=0.16 (r_max=70.4 a.u., interior 42.4 a.u. = 3.9x quiver)
#     - Upgraded sparse CSR Chebyshev dipole (--dipole-mode sparse_cheb)
#     - 400 nm (omega=0.11390838), E0=0.16 (I=9.0e14 W/cm^2, Up=0.493 a.u.=13.4 eV):
#       He SER cutoff = 21.7 w0 (67.2 eV), He+ SER = 31.3 w0 (97.0 eV), DER(5.5 Up) = 49.3 w0 (153 eV)
#     - 10-cycle sin^2 pulse (or 12-cyc 2-8-2 trapezoid), dt=0.025 (22,064 steps -> ~6-8 min each!)
#   Runs 4 directly comparable 3D spectra out to Harmonic 60+:
#     A. Full correlated 3D+3D He (lmax=4, Lmax=6 -> 63 channels, vee_scale=1.0)
#     B. Uncorrelated 3D+3D He    (lmax=4, Lmax=6 -> 63 channels, vee_scale=0.0, Marcelo's test!)
#     C. Monopole-only 3D+3D He   (lmax=4, Lmax=6 -> 63 channels, vee_scale=1.0, Kmax=0)
#     D. 3D Tong-Lin SAE Helium   (qprop1e --he-sae, identical laser + smooth r^4 CAP)

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/step3_3dhe"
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
echo "[Step 3 3D+3D He DER] Host=$(hostname) Ranks=${RANK} x 36T = $((RANK * 36))c | JobID=${CCS_JOB_ID:-local}"
echo "================================================================"

COMMON_3D=(
  ./bin/qprop2e_mpi --Nr 480 --dr 0.16 --Z 2.0 --S 0 --lmax 4 --Lmax 6
  --imag-width 34.0 --imag-vmax 4.5 --imag-order 4
  --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.025
  --imag-steps 1000 --imag-dt 0.008 --vee-mode low_mem --dipole-mode sparse_cheb
  --core-radius 10.0 --schmidt-k 16 --vn-every 25 --sample-every 8 --threads 36
)

echo "[A/4] Full correlated 3D+3D He (63ch, vee_scale=1.0, Kmax=8)..."
timeout 1200 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 1.0 \
  --save-ckpt checkpoints/step3_3dhe_full.ckpt --ckpt-every 4000 \
  --trace-csv "${OUT_DIR}/he3d_63ch_full.csv" \
  > "${OUT_DIR}/he3d_63ch_full.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"|"wall_dipole_ms"|"wall_transpose_ms"' \
  "${OUT_DIR}/he3d_63ch_full.json"

echo "[B/4] Uncorrelated 3D+3D He (63ch, vee_scale=0.0 — Marcelo's V_ee OFF control)..."
timeout 900 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 0.0 \
  --trace-csv "${OUT_DIR}/he3d_63ch_vee0.csv" \
  > "${OUT_DIR}/he3d_63ch_vee0.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"|"final_exch_residual"' \
  "${OUT_DIR}/he3d_63ch_vee0.json"

echo "[C/4] Monopole-only 3D+3D He (63ch, vee_scale=1.0, Kmax=0 — angular correlation OFF)..."
timeout 900 "${HMPI_CMD[@]}" "${COMMON_3D[@]}" --vee-scale 1.0 --Kmax 0 \
  --trace-csv "${OUT_DIR}/he3d_63ch_kmax0.csv" \
  > "${OUT_DIR}/he3d_63ch_kmax0.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"final_s_vn"' \
  "${OUT_DIR}/he3d_63ch_kmax0.json"

echo "[D/4] 3D Tong-Lin Matched SAE Helium (qprop1e --he-sae, identical pulse + smooth r^4 CAP)..."
OMP_NUM_THREADS=18 OMP_PROC_BIND=close OMP_PLACES=cores \
  ./bin/qprop1e --dim 34 --Nr 800 --L 36 --dr 0.16 --he-sae \
    --imag-width 36.0 --imag-vmax 4.5 --imag-order 4 \
    --pulse sin2 --omega 0.11390838 --E0 0.16 --cycles 8 --dt 0.025 \
    --imag-steps 400 --imag-dt 0.02 --init 1s --backend parity_split --threads 18 \
    --trace-csv "${OUT_DIR}/he3d_sae_1e.csv" --sample-every 8 \
  > "${OUT_DIR}/he3d_sae_1e.json"
grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"' "${OUT_DIR}/he3d_sae_1e.json"

rm -f "$RANKFILE"
echo "[Step 3 3D+3D He DER] All 4 runs complete at $(date)."
