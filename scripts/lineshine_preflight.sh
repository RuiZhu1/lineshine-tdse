#!/usr/bin/env bash
set -euo pipefail

# Read-only login-node preflight diagnostic for NSCCSZ LineShine ("灵晟", Donau Scheduler + HPCKit 25.2.1).

echo "================ NSCCSZ LineShine (Donau) Preflight Check ================"
echo "Timestamp : $(date -Iseconds)"
echo "Hostname  : $(hostname)"
echo "Arch / OS : $(uname -m) / $(uname -s)"
echo "Workdir   : $(pwd)"
echo ""

echo "--- Login Node CPU (Note: Compute nodes are 2xLX2 = 608 cores: 592 compute + 16 isolated system cores) ---"
if command -v lscpu >/dev/null 2>&1; then
  lscpu | grep -E "Architecture|Model name|CPU\(s\)|NUMA" || true
fi
echo ""

echo "--- Memory & Disk Quota ---"
free -h || true
echo ""
df -h . || true
echo ""

echo "--- Official HPCKit & Conda Paths (Manual Sec. 8.2 & 8.3) ---"
HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
CONDA_ENV="/work_ssd/software/soft/tool/anaconda3/2025.6/etc/profile.d/conda.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  echo "FOUND HPCKit 25.2.1 -> $HPCKIT_ENV"
  # Vendor setvars.sh may reference unset env vars (e.g. LD_LIBRARY_PATH); disable -euo pipefail while sourcing
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || true
  set -euo pipefail
else
  echo "HPCKit 25.2.1 not found at $HPCKIT_ENV (local machine or alternate path)"
fi
if [[ -f "$CONDA_ENV" ]]; then
  echo "FOUND Anaconda3 2025.6 -> $CONDA_ENV"
else
  echo "Anaconda3 2025.6 not found at $CONDA_ENV"
fi
echo ""

for tool in clang++ g++ mpicxx mpirun dlogin dqueue dsub djob dinfo sinfo; do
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

echo "--- Donau Scheduler Queues (Requires 'dlogin' first!) ---"
if command -v dqueue >/dev/null 2>&1; then
  if ! dqueue 2>&1; then
    echo "HINT: Run 'dlogin' and enter your HPC password to obtain a Donau token, then re-run 'dqueue'."
  fi
elif command -v sinfo >/dev/null 2>&1; then
  sinfo -o "%-16P %-6a %-12l %-6D %-6c %-10m %N" 2>/dev/null | head -n 25 || true
else
  echo "Neither Donau (dqueue) nor SLURM (sinfo) found (local desktop environment)."
fi
echo ""

echo "--- Recommended Next Steps on LineShine ---"
echo "1. Obtain Donau CLI token (once per login):   dlogin && dqueue"
echo "2. Compile binaries for LX2 ARMv8+SVE:        bash scripts/lineshine_build.sh"
echo "3. Run Prof. Marcelo's Phase-1 Qprop validation on 1 full 608-core compute node (16 ranks x 36 threads):"
echo "   bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <YOUR_QUEUE>"
echo "4. Run 1-node (608c) & 2-node (1216c) hybrid HMPI+OpenMP scaling suite:"
echo "   bash scripts/lineshine_donau_trial_1216c.sh --submit-scaling <YOUR_QUEUE>"
