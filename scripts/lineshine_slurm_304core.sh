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
# Node Topology:
#   304 hardware cores / node (Armv9 LX2).
#   Mode A (Hybrid MPI + OpenMP, recommended for multi-node 1e long-wavelength):
#     8 MPI ranks/node x 38 OpenMP threads/rank = 304 cores/node
#   Mode B (Single-Node 304-Thread OpenMP for 2e Coupled-Channel TDSE):
#     sbatch --ntasks-per-node=1 --cpus-per-task=304 ...
# ==============================================================================

set -euo pipefail
mkdir -p lineshine_logs results

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-38}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

echo "Job ID: ${SLURM_JOB_ID:-local} | Nodes: ${SLURM_NNODES:-1} | Ranks/node: ${SLURM_NTASKS_PER_NODE:-1} | OMP threads: ${OMP_NUM_THREADS}"

if [[ -x bin/qprop1e_mpi ]] && [[ "${SLURM_NTASKS:-1}" -gt 1 ]]; then
  echo "[Run 1] Hybrid MPI+OpenMP 1e-Qprop 2000 nm Mid-IR Benchmark (Nr=4000, L=640)"
  mpirun -np "${SLURM_NTASKS}" --bind-to numa \
    ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
    --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 2000 \
    --threads "${OMP_NUM_THREADS}" --mpi-bench | tee "results/lineshine_1e_mpi_${SLURM_JOB_ID:-local}.json"
else
  echo "[Run 1] Single-Node 304-Core OpenMP 1e-Qprop Parity-Split Scaling"
  ./bin/qprop1e --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
    --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 2000 \
    --backend parity_split --threads "${OMP_NUM_THREADS}" | tee "results/lineshine_1e_omp_${SLURM_JOB_ID:-local}.json"
fi

echo "[Run 2] Coupled-Channel 3D+3D Two-Electron Helium TDSE (Nr=300, lmax=4, Lmax=6)"
./bin/qprop2e --Nr 300 --dr 0.15 --Z 2.0 --S 0 --lmax 4 --Lmax 6 \
  --imag-steps 1000 --imag-dt 0.025 --omega 0.056954 --E0 0.16 --cycles 6 \
  --dt 0.05 --steps 200 --threads "${OMP_NUM_THREADS}" | tee "results/lineshine_2e_3d_${SLURM_JOB_ID:-local}.json"
