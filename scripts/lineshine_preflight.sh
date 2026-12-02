#!/usr/bin/env bash
set -euo pipefail

# Read-only login-node preflight diagnostic for NSCCSZ LineShine ("灵晟").

echo "================ NSCCSZ LineShine Preflight Check ================"
echo "Timestamp : $(date -Iseconds)"
echo "Hostname  : $(hostname)"
echo "Arch / OS : $(uname -m) / $(uname -s)"
echo ""

echo "--- CPU & NUMA Topology ---"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "Architecture|Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA" || true
else
  echo "Cores visible via nproc: $(nproc 2>/dev/null || echo unknown)"
fi
echo ""

echo "--- Memory & Disk Quota ---"
free -h || true
echo ""
df -h . || true
echo ""

echo "--- Environment Modules & Compilers ---"
if command -v module >/dev/null 2>&1; then
  echo "Loaded modules:"
  module list 2>&1 || true
  echo ""
  echo "Available GCC / Bisheng / MPI modules (filtered):"
  (module avail 2>&1 || true) | grep -Ei "gcc|bisheng|clang|mpi|hmpi|openmpi|mpich" | head -n 40 || true
else
  echo "Environment Modules command ('module') not active in shell."
fi
echo ""

for tool in g++ clang++ mpicxx mpirun srun sbatch sinfo; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "Found $tool -> $(command -v "$tool")"
  else
    echo "Missing $tool"
  fi
done
if command -v mpicxx >/dev/null 2>&1; then
  echo "mpicxx -show: $(mpicxx -show 2>&1 | head -n 1 || true)"
fi
echo ""

echo "--- SLURM Partitions & Node Resources ---"
if command -v sinfo >/dev/null 2>&1; then
  sinfo -o "%-16P %-6a %-12l %-6D %-6c %-10m %N" 2>/dev/null | head -n 30 || sinfo || true
else
  echo "sinfo unavailable (not a SLURM login node)."
fi
echo ""

echo "--- Recommended Next Command ---"
CORES="$(nproc 2>/dev/null || echo 304)"
echo "1. Build binaries:  bash scripts/lineshine_build.sh"
echo "2. Submit 1-to-4 node (up to 1216-core) trial scaling suite (replace <PARTITION> from sinfo above):"
echo "   bash scripts/lineshine_trial_scaling_1216c.sh --submit <PARTITION>"
echo "   (Note: local/login CPU count=$CORES; on 304-core LineShine compute nodes default is 8 ranks/node x 38 OMP threads)"
