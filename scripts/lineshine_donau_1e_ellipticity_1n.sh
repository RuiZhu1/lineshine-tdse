#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-1e-ellip
#DSUB -nn 1
#DSUB -rpn 16
#DSUB -R "cpu=37;mem=16G"
#DSUB -oo lineshine_logs/ellip_1e.%A.out
#DSUB -eo lineshine_logs/ellip_1e.%A.err
#
# LineShine 1-Node (16 NUMA domains x 36 compute cores = 576 cores) 1e Elliptical HHG Sweep:
#   Reproduces Antoine, L'Huillier, Lewenstein et al., Phys. Rev. A 53, 1725 (1996) Figs. 3, 5, 6, 8
#   AND provides the direct 400 nm 3D He SAE ellipticity baseline for upcoming 2e DER PRL runs.
#
#   Step 0: Live LX2 BiSheng clang++ SO(3) invariance audit (Mode 34 vs Mode 44 eps=0.0).
#   Batch 1 (parallel across all 16 NUMA domains, ~5-6 min):
#     - NUMA 0..10:  Campaign A (800 nm, 3D He SAE, I=4.0e14 W/cm^2, 11 ellipticities 0.00..0.50)
#     - NUMA 11..15: Extra intensity check (800 nm, I=2.5e14 W/cm^2, 5 ellipticities 0.00..0.40)
#   Batch 2 (parallel across NUMA 0..10, ~1.5 min):
#     - NUMA 0..10:  Campaign B (400 nm, 3D He SAE, I=9.0e14 W/cm^2, 11 ellipticities 0.00..0.50)
# Total wall time: ~7-8 min (~75 core-hours = ~0.75 RMB).

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/ellip_1e"
mkdir -p "$OUT_DIR" lineshine_logs

echo "================================================================"
echo "[LineShine 1e Ellipticity 1N] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LineShine 1e Ellipticity 1N] 16 NUMA domains x 36 compute cores = 576 cores"
echo "================================================================"

run_on_numa() {
  local numa="$1"
  local limit_sec="$2"
  shift 2
  local c0=$((numa * 38))
  local c1=$((numa * 38 + 35))
  timeout "${limit_sec}" taskset -c "${c0}-${c1}" \
    env OMP_NUM_THREADS=36 OMP_PROC_BIND=close OMP_PLACES=cores "$@"
}

# ------------------------------------------------------------------
# Step 0: Live ARMv8+SVE BiSheng clang++ SO(3) Sanity Audit (Mode 34 vs Mode 44 eps=0)
# ------------------------------------------------------------------
echo "[Step 0] Live LX2 SO(3) invariance check (Mode 34 vs Mode 44 eps=0, even-z-parity)..."
run_on_numa 0 120 ./bin/qprop1e --dim 34 --he-sae --Nr 350 --L 12 --dr 0.2 \
  --pulse trapezoid --omega 0.11390838 --E0 0.16 --cycles 8 --ramp 2 --dt 0.025 --steps 400 \
  --imag-steps 400 --imag-dt 0.05 --backend parity_split --threads 36 \
  --trace-csv "${OUT_DIR}/audit_so3_m34.csv" --sample-every 40 > "${OUT_DIR}/audit_so3_m34.json" &
run_on_numa 1 120 ./bin/qprop1e --dim 44 --even-z-parity --he-sae --Nr 350 --L 12 --dr 0.2 \
  --pulse trapezoid_ellip --omega 0.11390838 --E0 0.16 --ellipticity 0.0 --cycles 8 --ramp 2 \
  --dt 0.025 --steps 400 --imag-steps 400 --imag-dt 0.05 --backend parity_split --threads 36 \
  --trace-csv "${OUT_DIR}/audit_so3_m44.csv" --sample-every 40 > "${OUT_DIR}/audit_so3_m44.json" &
wait
python3 - <<'PY'
import csv
def ld(p):
    with open(p) as f:
        return list(csv.DictReader(f))
a = ld("results/lineshine_donau/ellip_1e/audit_so3_m34.csv")
b = ld("results/lineshine_donau/ellip_1e/audit_so3_m44.csv")
mdip = max(abs(float(rb['dip_x']) + float(ra['dip_z'])) for ra, rb in zip(a, b))
macc = max(abs(float(rb['acc_x']) + float(ra['acc_z'])) for ra, rb in zip(a, b))
mdy  = max(abs(float(rb['dip_y'])) for rb in b)
may  = max(abs(float(rb['acc_y'])) for rb in b)
print(f"  [LX2 SO(3) Audit] max|dip_x+dip_z|={mdip:.2e} | max|acc_x+acc_z|={macc:.2e} | max|dip_y|={mdy:.2e} | max|acc_y|={may:.2e}")
PY

# ------------------------------------------------------------------
# Batch 1: Campaign A (800 nm, 3D He SAE, I=4.0e14 W/cm^2, 11 ellipticities)
#          + Bonus I=2.5e14 W/cm^2 (5 ellipticities) on NUMA 11..15 simultaneously!
# ------------------------------------------------------------------
EPS11=(0.00 0.05 0.10 0.15 0.20 0.25 0.30 0.35 0.40 0.45 0.50)
EPS5=(0.00 0.10 0.20 0.30 0.40)

echo "[Batch 1] Launching 11x 800nm (I=4.0e14, L=56, 1596ch) + 5x 800nm (I=2.5e14, L=48) across 16 NUMA domains..."
PIDS=()
for i in "${!EPS11[@]}"; do
  eps="${EPS11[$i]}"
  tag="$(echo "$eps" | tr -d '.')"
  run_on_numa "$i" 1200 ./bin/qprop1e --dim 44 --even-z-parity --he-sae \
    --Nr 700 --L 56 --dr 0.20 \
    --imag-width 40.0 --imag-vmax 5.0 --imag-order 4 \
    --pulse trapezoid_ellip --omega 0.05695419 --E0 0.106760 --ellipticity "${eps}" \
    --cycles 8 --ramp 2 --dt 0.04 \
    --imag-steps 600 --imag-dt 0.05 --init 1s \
    --backend parity_split --threads 36 \
    --trace-csv "${OUT_DIR}/he800_eps${tag}.csv" --sample-every 4 \
    > "${OUT_DIR}/he800_eps${tag}.json" &
  PIDS+=($!)
done

for j in "${!EPS5[@]}"; do
  eps="${EPS5[$j]}"
  tag="$(echo "$eps" | tr -d '.')"
  numa=$((11 + j))
  run_on_numa "$numa" 1200 ./bin/qprop1e --dim 44 --even-z-parity --he-sae \
    --Nr 640 --L 48 --dr 0.20 \
    --imag-width 36.0 --imag-vmax 5.0 --imag-order 4 \
    --pulse trapezoid_ellip --omega 0.05695419 --E0 0.084401 --ellipticity "${eps}" \
    --cycles 8 --ramp 2 --dt 0.04 \
    --imag-steps 600 --imag-dt 0.05 --init 1s \
    --backend parity_split --threads 36 \
    --trace-csv "${OUT_DIR}/he800_I25_eps${tag}.csv" --sample-every 4 \
    > "${OUT_DIR}/he800_I25_eps${tag}.json" &
  PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done
echo "[Batch 1] 800 nm campaigns COMPLETE at $(date)!"
grep -hE '"ellipticity"|"final_norm"|"real_wall_ms"' "${OUT_DIR}"/he800_eps*.json | paste - - -

# ------------------------------------------------------------------
# Batch 2: Campaign B (400 nm, 3D He SAE, I=9.0e14 W/cm^2, 11 ellipticities)
#          Direct 1e reference on identical radial grid (Nr=512, dr=0.16) as 2e 3D+3D He!
# ------------------------------------------------------------------
echo "[Batch 2] Launching 11x 400nm (I=9.0e14, Nr=512, dr=0.16, L=32, 528ch) across NUMA 0..10..."
PIDS=()
for i in "${!EPS11[@]}"; do
  eps="${EPS11[$i]}"
  tag="$(echo "$eps" | tr -d '.')"
  run_on_numa "$i" 600 ./bin/qprop1e --dim 44 --even-z-parity --he-sae \
    --Nr 512 --L 32 --dr 0.16 \
    --imag-width 32.0 --imag-vmax 5.0 --imag-order 4 \
    --pulse trapezoid_ellip --omega 0.11390838 --E0 0.160000 --ellipticity "${eps}" \
    --cycles 10 --ramp 2 --dt 0.025 \
    --imag-steps 600 --imag-dt 0.05 --init 1s \
    --backend parity_split --threads 36 \
    --trace-csv "${OUT_DIR}/he400_eps${tag}.csv" --sample-every 4 \
    > "${OUT_DIR}/he400_eps${tag}.json" &
  PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
  wait "$pid"
done
echo "[Batch 2] 400 nm campaign COMPLETE at $(date)!"
grep -hE '"ellipticity"|"final_norm"|"real_wall_ms"' "${OUT_DIR}"/he400_eps*.json | paste - - -
echo "================================================================"
echo "[LineShine 1e Ellipticity 1N] ALL 27 RUNS DONE at $(date)."
echo "================================================================"
