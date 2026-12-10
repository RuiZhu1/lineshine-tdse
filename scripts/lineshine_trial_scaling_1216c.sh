#!/usr/bin/env bash
set -euo pipefail

# Trial-allocation strong/hybrid scaling launcher for NSCCSZ LineShine ("灵晟", 80k core-hours, up to 1,216 cores = 4 x 304).
# Usage:
#   bash scripts/lineshine_trial_scaling_1216c.sh --local-dryrun
#   bash scripts/lineshine_trial_scaling_1216c.sh --submit <SLURM_PARTITION> [--ranks-per-node 8] [--threads-per-rank 38]

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage:
  lineshine_trial_scaling_1216c.sh --local-dryrun [--out-dir DIR]
  lineshine_trial_scaling_1216c.sh --submit <PARTITION> [--ranks-per-node 8] [--threads-per-rank 38] [--out-dir DIR] [--dry-submit]
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

MODE=""
PARTITION=""
RANKS_PER_NODE=8
THREADS_PER_RANK=38
OUT_DIR="results/lineshine_trial"
DRY_SUBMIT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-dryrun) MODE="local"; shift ;;
    --submit) MODE="submit"; PARTITION="${2:-}"; shift 2 ;;
    --ranks-per-node) RANKS_PER_NODE="${2:-8}"; shift 2 ;;
    --threads-per-rank) THREADS_PER_RANK="${2:-38}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:-results/lineshine_trial}"; shift 2 ;;
    --dry-submit) DRY_SUBMIT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$MODE" == "local" ]]; then
  mkdir -p "$OUT_DIR"
  [[ -x bin/qprop1e && -x bin/qprop2e ]] || make all
  echo "[dryrun] 1e parity_split quick check..."
  OMP_PROC_BIND=spread OMP_PLACES=cores \
    ./bin/qprop1e --dim 34 --Nr 300 --L 24 --dr 0.2 --Z 1.0 \
      --pulse trapezoid --omega 0.056954 --E0 0.08 --cycles 4 --dt 0.05 --steps 40 \
      --imag-steps 0 --init 1s --backend parity_split --threads 4 \
      > "${OUT_DIR}/local_dryrun_1e.json"
  echo "[dryrun] 2e trapezoid + emulated 2-rank MPI + 3D Schmidt quick check..."
  OMP_PROC_BIND=spread OMP_PLACES=cores \
    ./bin/qprop2e --Nr 36 --dr 0.18 --Z 2.0 --S 0 --lmax 1 --Lmax 1 \
      --pulse trapezoid --ramp 1 --omega 0.18 --E0 0.12 --cycles 4 --dt 0.04 \
      --imag-steps 120 --imag-dt 0.025 --steps 30 --threads 2 --emulate-mpi 2 \
      --schmidt-k 24 --vn-every 2 \
      > "${OUT_DIR}/local_dryrun_2e.json"
  grep -E '"real_wall_ms"|"final_s_vn"|"pulse"' "${OUT_DIR}/local_dryrun_2e.json"
  echo "[dryrun] OK -> ${OUT_DIR}/local_dryrun_{1e,2e}.json"
  exit 0
fi

if [[ -z "$PARTITION" ]]; then
  echo "ERROR: --submit requires <PARTITION>." >&2
  exit 2
fi

if [[ ! -x bin/qprop1e_mpi || ! -x bin/qprop2e_mpi ]]; then
  echo "ERROR: bin/qprop1e_mpi or bin/qprop2e_mpi missing. Run 'bash scripts/lineshine_build.sh' first." >&2
  exit 1
fi

mkdir -p lineshine_logs "${OUT_DIR}"

submit_nodes_job() {
  local nodes="$1"
  local total_ranks=$(( nodes * RANKS_PER_NODE ))
  local total_cores=$(( total_ranks * THREADS_PER_RANK ))
  local sbatch_file="lineshine_logs/trial_${nodes}n_${total_cores}c.sbatch"

  cat > "$sbatch_file" <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=ls-trial-${nodes}n
#SBATCH --partition=${PARTITION}
#SBATCH --nodes=${nodes}
#SBATCH --ntasks-per-node=${RANKS_PER_NODE}
#SBATCH --cpus-per-task=${THREADS_PER_RANK}
#SBATCH --time=00:25:00
#SBATCH --output=lineshine_logs/trial_${nodes}n_%j.out
#SBATCH --error=lineshine_logs/trial_${nodes}n_%j.err

set -euo pipefail
export OMP_NUM_THREADS=${THREADS_PER_RANK}
export OMP_PROC_BIND=close
export OMP_PLACES=cores

run_mpi() {
  if command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qi "Open MPI"; then
    mpirun -np ${total_ranks} --bind-to numa "\$@"
  elif command -v srun >/dev/null 2>&1 && [[ -n "\${SLURM_JOB_ID:-}" ]]; then
    srun --ntasks=${total_ranks} --cpus-per-task=${THREADS_PER_RANK} --cpu-bind=cores "\$@"
  else
    mpirun -np ${total_ranks} "\$@"
  fi
}

echo "[Trial \${SLURM_JOB_ID:-0}] Nodes=${nodes}, Ranks=${total_ranks}, Threads/Rank=${THREADS_PER_RANK} (Total=${total_cores} cores)"

if [[ "${nodes}" -eq 1 ]]; then
  for th in 1 38 152 ${total_cores}; do
    if [[ "\$th" -le "${total_cores}" ]]; then
      OMP_NUM_THREADS=\$th OMP_PROC_BIND=spread ./bin/qprop1e \
        --dim 34 --Nr 2000 --L 400 --dr 0.2 --Z 1.0 \
        --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 100 \
        --imag-steps 0 --init 1s --backend parity_split --threads \$th \
        > "${OUT_DIR}/1n_1e_omp_\${th}c.json"
    fi
  done
fi

run_mpi ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
  --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 800 \
  --threads ${THREADS_PER_RANK} --mpi-bench \
  > "${OUT_DIR}/${nodes}n_${total_cores}c_1e_mpi.json"

run_mpi ./bin/qprop2e_mpi --Nr 300 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 4 \
  --pulse trapezoid --ramp 1 --vee-mode low_mem \
  --imag-steps 400 --imag-dt 0.02 --omega 0.056954 --E0 0.14 --cycles 6 --dt 0.04 --steps 80 \
  --threads ${THREADS_PER_RANK} --schmidt-k 24 \
  > "${OUT_DIR}/${nodes}n_${total_cores}c_2e_mpi.json"
EOF

  chmod +x "$sbatch_file"
  if [[ "$DRY_SUBMIT" -eq 1 ]]; then
    echo "[dry-submit] Generated $sbatch_file (${total_cores} cores)"
  else
    echo "Submitting $sbatch_file (${nodes} nodes, ${total_cores} cores)..."
    sbatch "$sbatch_file"
  fi
}

for n in 1 2 4; do
  submit_nodes_job "$n"
done
