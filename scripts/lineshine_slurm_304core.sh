#!/usr/bin/env bash
#SBATCH --job-name=lineshine-2e-tdse
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=38
#SBATCH --time=02:00:00
#SBATCH --output=lineshine_logs/%x_%j.out
#SBATCH --error=lineshine_logs/%x_%j.err

# ==============================================================================
# Shenzhen NSCCSZ LineShine (304-Core Armv9 LX2 Node) Execution Script
# ==============================================================================
# Override partition on sbatch CLI after checking `scripts/lineshine_preflight.sh`:
#   sbatch --partition=<YOUR_PARTITION> --nodes=4 --ntasks-per-node=8 --cpus-per-task=38 scripts/lineshine_slurm_304core.sh
# Multi-node resume from atomic MPI-IO checkpoint:
#   RESUME_CKPT=checkpoints/he2e_prev.ckpt sbatch --partition=<YOUR_PARTITION> --nodes=4 scripts/lineshine_slurm_304core.sh
# Optional env vars: PULSE=trapezoid|sin2, RAMP=1, MPI_LAUNCHER="..."
# ==============================================================================

set -euo pipefail
mkdir -p lineshine_logs results checkpoints

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-38}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

RANKS="${SLURM_NTASKS:-1}"
PULSE_MODE="${PULSE:-trapezoid}"
RAMP_CYC="${RAMP:-1}"

run_mpi() {
  local np="$1"
  shift
  if [[ -n "${MPI_LAUNCHER:-}" ]]; then
    ${MPI_LAUNCHER} "$@"
  elif command -v mpirun >/dev/null 2>&1 && mpirun --version 2>&1 | grep -qi "Open MPI"; then
    mpirun -np "$np" --bind-to numa "$@"
  elif command -v srun >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
    srun --ntasks="$np" --cpus-per-task="${OMP_NUM_THREADS}" --cpu-bind=cores "$@"
  elif command -v mpirun >/dev/null 2>&1; then
    mpirun -np "$np" "$@"
  else
    "$@"
  fi
}

echo "Job ID: ${SLURM_JOB_ID:-local} | Partition: ${SLURM_JOB_PARTITION:-unknown} | Nodes: ${SLURM_NNODES:-1} | Ranks: ${RANKS} | OMP threads/rank: ${OMP_NUM_THREADS}"

if [[ -x bin/qprop1e_mpi ]] && [[ "${RANKS}" -gt 1 ]]; then
  echo "[Run 1] Hybrid MPI+OpenMP 1e-Qprop 2000 nm Mid-IR Benchmark (Nr=4000, L=640)"
  run_mpi "${RANKS}" \
    ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
    --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 2000 \
    --threads "${OMP_NUM_THREADS}" --mpi-bench | tee "results/lineshine_1e_mpi_${SLURM_JOB_ID:-local}.json"
else
  echo "[Run 1] Single-Node OpenMP 1e-Qprop Parity-Split Scaling"
  ./bin/qprop1e --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
    --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 2000 \
    --backend parity_split --threads "${OMP_NUM_THREADS}" | tee "results/lineshine_1e_omp_${SLURM_JOB_ID:-local}.json"
fi

CKPT_FILE="checkpoints/he2e_${SLURM_JOB_ID:-local}.ckpt"
LOAD_ARGS=()
if [[ -n "${RESUME_CKPT:-}" && -f "${RESUME_CKPT}" ]]; then
  LOAD_ARGS=(--load-ckpt "${RESUME_CKPT}")
fi

if [[ -x bin/qprop2e_mpi ]] && [[ "${RANKS}" -gt 1 ]]; then
  echo "[Run 2] Hybrid MPI+OpenMP Coupled-Channel 3D+3D Two-Electron Helium TDSE (Low-Mem V_ee + Trapezoid + Checkpoint)"
  run_mpi "${RANKS}" \
    ./bin/qprop2e_mpi --Nr 600 --dr 0.15 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
    --pulse "${PULSE_MODE}" --ramp "${RAMP_CYC}" \
    --vee-mode low_mem --imag-steps 1000 --imag-dt 0.025 \
    --omega 0.056954 --E0 0.16 --cycles 6 --dt 0.05 --steps 200 \
    --threads "${OMP_NUM_THREADS}" --schmidt-k 24 \
    --save-ckpt "${CKPT_FILE}" --ckpt-every 100 --max-wall-sec 6600 \
    "${LOAD_ARGS[@]}" | tee "results/lineshine_2e_mpi_${SLURM_JOB_ID:-local}.json"
else
  echo "[Run 2] Single-Node OpenMP Coupled-Channel 3D+3D Two-Electron Helium TDSE (Low-Mem V_ee + Checkpoint)"
  ./bin/qprop2e --Nr 300 --dr 0.15 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
    --pulse "${PULSE_MODE}" --ramp "${RAMP_CYC}" \
    --vee-mode low_mem --imag-steps 1000 --imag-dt 0.025 \
    --omega 0.056954 --E0 0.16 --cycles 6 --dt 0.05 --steps 200 \
    --threads "${OMP_NUM_THREADS}" --schmidt-k 24 \
    --save-ckpt "${CKPT_FILE}" --ckpt-every 100 \
    "${LOAD_ARGS[@]}" | tee "results/lineshine_2e_omp_${SLURM_JOB_ID:-local}.json"
fi
