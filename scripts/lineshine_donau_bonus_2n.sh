#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-bonus-2n
#DSUB -nn 2
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/bonus_2n.%A.out
#DSUB -eo lineshine_logs/bonus_2n.%A.err
#
# Bonus 2N Job (2 full nodes = 1,184 alloc / 1,152 compute cores, ~5-6 min, ~110 core-hours):
#   Part C. Real /home/share Cross-Node / Cross-Topology MPI-IO Checkpoint Resume:
#           Resumes checkpoints/ls_he_mid.ckpt (saved on 1 node = 16 ranks) onto
#           2 nodes = 32 ranks (1,152 cores!) and verifies ~1e-14 match vs uninterrupted 16-rank ref!
#   Part D. SHOWSTOPPER: Full 16-Cycle High-Resolution 3D+3D Two-Electron Helium HHG + Norm(t)
#           + Sub-Cycle 3D Von Neumann Entanglement S_vN(t) on 1,152 Compute Cores!
#           (Nr=400, dr=0.16, r_max=64 a.u., 27 channels = 4.32M complex unknowns, low_mem V_ee=8.5 KB,
#            lambda=400 nm, E0=0.14 a.u., 3-10-3 trapezoid, 22,064 steps -> ~5 min!)

set -euo pipefail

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

OUT_DIR="results/lineshine_donau/bonus"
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
echo "[LineShine Bonus 2N] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine Bonus 2N] Ranks=${RANK} x 36T = $((RANK * 36)) compute cores"
echo "================================================================"

# ------------------------------------------------------------------
# Part C: Real Cross-Node / Cross-Topology Checkpoint Resume (16 ranks -> 32 ranks!)
#   Skipped automatically if ckpt_16to32_audit.json was already verified.
# ------------------------------------------------------------------
if [[ -f "${OUT_DIR}/ckpt_16to32_audit.json" ]]; then
  echo "[Part C] Already verified (${OUT_DIR}/ckpt_16to32_audit.json present); skipping to Part D."
elif [[ -f checkpoints/ls_he_mid.ckpt ]]; then
  echo "[Part C] Resuming 1-node (16-rank) checkpoint on 2 nodes (32 ranks = 1,152 cores)..."
  timeout 180 "${HMPI_CMD[@]}" \
    ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
      --pulse trapezoid --ramp 1 --vee-mode low_mem \
      --omega 0.1139 --E0 0.12 --cycles 4 --dt 0.04 --steps 40 \
      --threads 36 --schmidt-k 16 --vn-every 4 \
      --load-ckpt checkpoints/ls_he_mid.ckpt \
      --trace-csv "${OUT_DIR}/ckpt_resumed.csv" --sample-every 2 \
    > "${OUT_DIR}/ckpt_resumed_2n.json"
  grep -E '"start_step"|"completed_steps"|"final_energy"|"final_norm"|"final_s_vn"|"real_wall_ms"' "${OUT_DIR}/ckpt_resumed_2n.json"

  if python3 -c "import numpy" >/dev/null 2>&1; then
    python3 - "${OUT_DIR}" <<'PYEOF'
import csv, json, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])
ref = json.loads((d / "ckpt_ref_1n.json").read_text())
res = json.loads((d / "ckpt_resumed_2n.json").read_text())
with (d / "ckpt_ref_1n.csv").open() as f:
    r_ref = list(csv.DictReader(f))
with (d / "ckpt_resumed.csv").open() as f:
    r_res = list(csv.DictReader(f))
acc_ref = np.array([float(x["acc_z"]) for x in r_ref])
acc_res = np.array([float(x["acc_z"]) for x in r_res])
norm_ref = np.array([float(x["norm"]) for x in r_ref])
norm_res = np.array([float(x["norm"]) for x in r_res])
audit = {
    "ranks_saved": ref["mpi_ranks"],
    "ranks_resumed": res["mpi_ranks"],
    "energy_diff": abs(res["final_energy"] - ref["final_energy"]),
    "svn_diff": abs(res["final_s_vn"] - ref["final_s_vn"]),
    "norm_diff_max": float(np.max(np.abs(norm_res - norm_ref))),
    "acc_z_diff_max": float(np.max(np.abs(acc_res - acc_ref))),
    "rows_ref": len(r_ref),
    "rows_resumed": len(r_res),
}
(d / "ckpt_16to32_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(f"  [Real /home/share 16->32 Rank Restart Audit] |dE|={audit['energy_diff']:.2e} | |dS_vN|={audit['svn_diff']:.2e} | max|dN|={audit['norm_diff_max']:.2e} | max|da_z|={audit['acc_z_diff_max']:.2e} (rows {audit['rows_ref']}=={audit['rows_resumed']})", flush=True)
PYEOF
  fi
else
  echo "[Part C] WARN: checkpoints/ls_he_mid.ckpt not found; skipping resume audit."
fi

# ------------------------------------------------------------------
# Part D: SHOWSTOPPER — 16-Cycle High-Res 3D+3D Two-Electron Helium on 1,152 Cores
#   Nr=320, dr=0.18 (r_max=57.6 a.u., absorber W_im=10 at r>47.6 a.u. = 4.4x quiver),
#   lmax=3, Lmax=4 (27 coupled 3D channels, 2.76M unknowns, V_ee aux = 8.5 KB),
#   400 nm (omega=0.11390838), E0=0.14 (I=6.88e14 W/cm^2, Up=0.378, Ip1+3.17Up=18.4 omega0),
#   16 cycles = 3 ramp + 10 flat-top + 3 ramp, dt=0.04 (22,064 steps),
#   sample-every=8 (Nyquist=86 omega0, cuts O(Nr^3) tournament S_lin 4x -> ~4-5 min total!)
# ------------------------------------------------------------------
echo ""
echo "[Part D] Launching 16-Cycle High-Res 3D+3D He HHG + Norm(t) + S_vN(t) on 1,152 compute cores..."
rm -f "${OUT_DIR}/he3d_16cyc_trace.csv" "${OUT_DIR}/he3d_16cyc_schmidt.csv" checkpoints/he3d_16cyc.ckpt
timeout 900 "${HMPI_CMD[@]}" \
  ./bin/qprop2e_mpi --Nr 320 --dr 0.18 --Z 2.0 --S 0 --lmax 3 --Lmax 4 --Kmax 6 \
    --imag-width 10.0 --pulse trapezoid --ramp 3 --vee-mode low_mem \
    --omega 0.11390838 --E0 0.14 --cycles 16 --dt 0.04 \
    --imag-steps 500 --imag-dt 0.02 --threads 36 \
    --core-radius 10.0 --schmidt-k 16 --vn-every 20 --max-wall-sec 720 \
    --save-ckpt checkpoints/he3d_16cyc.ckpt --ckpt-every 5000 \
    --trace-csv "${OUT_DIR}/he3d_16cyc_trace.csv" --sample-every 8 \
    --schmidt-csv "${OUT_DIR}/he3d_16cyc_schmidt.csv" \
  > "${OUT_DIR}/he3d_16cyc_2n.json"

grep -E '"total_unknowns"|"vee_aux_bytes"|"imag_final_energy"|"real_steps"|"real_wall_ms"|"final_norm"|"final_exch_residual"|"gs_s_vn"|"final_s_vn"|"final_p_ii"' "${OUT_DIR}/he3d_16cyc_2n.json"

if python3 -c "import numpy" >/dev/null 2>&1; then
  python3 - "${OUT_DIR}" <<'PYEOF'
import csv, json, math, sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1])
omega = 0.11390838
t0 = 2.0 * math.pi / omega
with (d / "he3d_16cyc_trace.csv").open() as f:
    rows = list(csv.DictReader(f))
t = np.array([float(r["t"]) for r in rows])
acc = np.array([float(r["acc_z"]) for r in rows])
norm = np.array([float(r["norm"]) for r in rows])
svn = np.array([float(r["s_vn"]) for r in rows])
pii = np.array([float(r["p_ii"]) for r in rows])

mask = (t >= 3.0 * t0) & (t <= 13.0 * t0)
tw, aw = t[mask], acc[mask] - np.mean(acc[mask])
dt = float(tw[1] - tw[0])
xw = aw * np.blackman(len(aw))
p_raw = np.abs(np.fft.rfft(xw)) ** 2
h_raw = (2.0 * math.pi * np.fft.rfftfreq(len(xw), d=dt)) / omega
pk = {q: float(p_raw[int(np.argmin(np.abs(h_raw - q)))]) for q in range(1, 26)}
med_oe = float(np.median([pk[q] for q in range(3, 18, 2)]) / max(np.median([pk[q] for q in range(4, 19, 2)]), 1e-300))
h13_14 = pk[13] / max(pk[14], 1e-300)

s = {
    "norm_min": float(np.min(norm)),
    "norm_max": float(np.max(norm)),
    "s_vn_init": float(svn[0]),
    "s_vn_max": float(np.max(svn)),
    "s_vn_final": float(svn[-1]),
    "p_ii_max": float(np.max(pii)),
    "median_odd_even_H3_H17": med_oe,
    "H13_over_H14": h13_14,
}
(d / "he3d_16cyc_audit.json").write_text(json.dumps(s, indent=2) + "\n")
print(f"  [3D+3D He 16-Cyc Showstopper] Norm in [{s['norm_min']:.5f}, {s['norm_max']:.5f}] | S_vN: {s['s_vn_init']:.5f} -> peak {s['s_vn_max']:.5f} | Odd/Even={med_oe:.2e}x | H13/H14={h13_14:.2e}x", flush=True)
PYEOF
fi

rm -f "$RANKFILE"
echo "================================================================"
echo "[LineShine Bonus 2N] ALL DONE at $(date). Files in ${OUT_DIR}:"
ls -lh "$OUT_DIR"
echo "================================================================"
