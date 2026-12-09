#!/usr/bin/env bash
set -euo pipefail

# Official Donau ("多瑙") Trial Launcher for Shenzhen NSCCSZ LineShine ("灵晟")
# Trial allocation: 80,000 core-hours, up to 1,216 cores = 2 x 608-core (2xLX2) nodes.
# Each 608-core node = 16 NUMA domains x (37 compute cores + 1 isolated system core).
# Uses HPCKit 25.2.1 (BiSheng clang++ + HMPI 2.3.0) and Official Manual v1.0 Sec. 6.4.3 / 10.5.
#
# Usage:
#   bash scripts/lineshine_donau_trial_1216c.sh --local-dryrun [--out-dir DIR]
#   bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <QUEUE> [--out-dir DIR] [--dry-submit]
#   bash scripts/lineshine_donau_trial_1216c.sh --submit-scaling <QUEUE> [--threads-per-rank 36] [--out-dir DIR] [--dry-submit]

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  cat <<'EOF'
Usage:
  lineshine_donau_trial_1216c.sh --local-dryrun [--out-dir DIR]
  lineshine_donau_trial_1216c.sh --submit-marcelo <QUEUE> [--out-dir DIR] [--dry-submit]
  lineshine_donau_trial_1216c.sh --submit-scaling <QUEUE> [--threads-per-rank 36] [--out-dir DIR] [--dry-submit]

Notes:
  1. On LineShine login node, run `dlogin` and `dqueue` first to obtain your <QUEUE> name.
  2. Always build binaries first via `bash scripts/lineshine_build.sh`.
  3. Default threads-per-rank is 36 (16 ranks/node x 36 = 576 compute cores/node,
     skipping all 16 isolcpu system cores 37, 75, ..., 607; max allowed is 37).
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

MODE=""
QUEUE=""
RANKS_PER_NODE=16
THREADS_PER_RANK=36
OUT_DIR="results/lineshine_donau"
DRY_SUBMIT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-dryrun) MODE="local"; shift ;;
    --submit-marcelo) MODE="marcelo"; QUEUE="${2:-}"; shift 2 ;;
    --submit-scaling) MODE="scaling"; QUEUE="${2:-}"; shift 2 ;;
    --threads-per-rank) THREADS_PER_RANK="${2:-36}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:-results/lineshine_donau}"; shift 2 ;;
    --dry-submit) DRY_SUBMIT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
  esac
done

if [[ "$THREADS_PER_RANK" -lt 1 || "$THREADS_PER_RANK" -gt 37 ]]; then
  echo "ERROR: --threads-per-rank must be in 1..37 (core 37 in each 38-core NUMA is isolcpu system core)." >&2
  exit 2
fi

if [[ "$MODE" == "local" ]]; then
  mkdir -p "$OUT_DIR"
  [[ -x bin/qprop1e && -x bin/qprop2e ]] || make all
  echo "[donau-dryrun] 1/3 Testing rankfile generator logic (mock 2-node = 1,216c allocation)..."
  MOCK_ALLOC="${OUT_DIR}/mock_ccs_alloc.txt"
  MOCK_RF="${OUT_DIR}/mock_2n_rankfile"
  printf "cn10865 16\ncn10866 16\n" > "$MOCK_ALLOC"
  RANK=0
  for NODE in $(awk '{print $1}' "$MOCK_ALLOC" | sort -u); do
    for NUMA in {0..15}; do
      echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + THREADS_PER_RANK - 1))"
      RANK=$((RANK + 1))
    done
  done > "$MOCK_RF"
  echo "  Generated ${RANK} ranks ($(wc -l < "$MOCK_RF") lines); first & last:"
  head -n 2 "$MOCK_RF"
  tail -n 2 "$MOCK_RF"

  echo "[donau-dryrun] 2/3 Testing 1e qprop1e quick run..."
  OMP_PROC_BIND=spread OMP_PLACES=cores \
    ./bin/qprop1e --dim 34 --Nr 300 --L 24 --dr 0.2 --Z 1.0 \
      --pulse trapezoid --omega 0.056954 --E0 0.045 --cycles 4 --ramp 1 --dt 0.05 --steps 40 \
      --imag-steps 0 --init 1s --backend omp_exact --threads 4 \
      > "${OUT_DIR}/donau_dryrun_1e.json"

  echo "[donau-dryrun] 3/3 Testing 2e qprop2e quick run..."
  OMP_PROC_BIND=spread OMP_PLACES=cores \
    ./bin/qprop2e --Nr 36 --dr 0.18 --Z 2.0 --S 0 --lmax 1 --Lmax 1 \
      --pulse trapezoid --ramp 1 --omega 0.18 --E0 0.12 --cycles 4 --dt 0.04 \
      --imag-steps 120 --imag-dt 0.025 --steps 30 --threads 2 --emulate-mpi 2 \
      --schmidt-k 24 --vn-every 2 \
      > "${OUT_DIR}/donau_dryrun_2e.json"
  echo "[donau-dryrun] OK -> ${OUT_DIR}/donau_dryrun_{1e,2e}.json & ${MOCK_RF}"
  exit 0
fi

if [[ -z "$QUEUE" ]]; then
  echo "ERROR: --submit-marcelo / --submit-scaling requires <QUEUE> (run 'dqueue' on LineShine)." >&2
  exit 2
fi

mkdir -p lineshine_logs "${OUT_DIR}"

if [[ "$MODE" == "marcelo" ]]; then
  if [[ "$DRY_SUBMIT" -eq 0 && ! -x bin/qprop1e ]]; then
    echo "ERROR: bin/qprop1e missing. Run 'bash scripts/lineshine_build.sh' first." >&2
    exit 1
  fi
  JOB_FILE="lineshine_logs/donau_marcelo_1n_608c.sh"
  cat > "$JOB_FILE" <<EOF
#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q ${QUEUE}
#DSUB -n ls-marcelo-1e
#DSUB -rpn ${RANKS_PER_NODE}
#DSUB -nn 1
#DSUB -oo lineshine_logs/marcelo_1n.%A.out
#DSUB -eo lineshine_logs/marcelo_1n.%A.err

set -euo pipefail
export OUT_DIR="${OUT_DIR}/marcelo_1n"
export FIG_DIR="figures/lineshine_marcelo_1n"
bash scripts/lineshine_donau_marcelo_qprop1e.sh
EOF
  chmod +x "$JOB_FILE"
  if [[ "$DRY_SUBMIT" -eq 1 ]]; then
    echo "[dry-submit] Generated Donau Phase-1 Marcelo job script: $JOB_FILE (queue=${QUEUE}, 1 node = 608 cores)"
  else
    echo "Submitting Donau Phase-1 Marcelo validation job (${QUEUE}, 1 node = 608 cores)..."
    dsub -s "$JOB_FILE"
  fi
  exit 0
fi

if [[ "$MODE" == "scaling" ]]; then
  if [[ "$DRY_SUBMIT" -eq 0 && ( ! -x bin/qprop1e_mpi || ! -x bin/qprop2e_mpi ) ]]; then
    echo "ERROR: bin/qprop1e_mpi or bin/qprop2e_mpi missing. Run 'bash scripts/lineshine_build.sh' first." >&2
    exit 1
  fi

  submit_donau_scaling_job() {
    local nodes="$1"
    local total_ranks=$(( nodes * RANKS_PER_NODE ))
    local compute_cores=$(( total_ranks * THREADS_PER_RANK ))
    local alloc_cores=$(( nodes * 608 ))
    local job_file="lineshine_logs/donau_scaling_${nodes}n_${alloc_cores}c.sh"

    cat > "$job_file" <<EOF
#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q ${QUEUE}
#DSUB -n ls-scale-${nodes}n
#DSUB -rpn ${RANKS_PER_NODE}
#DSUB -nn ${nodes}
#DSUB -oo lineshine_logs/scale_${nodes}n.%A.out
#DSUB -eo lineshine_logs/scale_${nodes}n.%A.err

set -euo pipefail

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "\$HPCKIT_ENV" ]]; then
  set +euo pipefail
  source "\$HPCKIT_ENV" >/dev/null 2>&1 || source "\$HPCKIT_ENV"
  set -euo pipefail
fi

export OMP_NUM_THREADS=${THREADS_PER_RANK}
mkdir -p "${OUT_DIR}"

PTHREAD_HOOK="/work_ssd/system/prehook/libpthread_hook.so"
MPI_HOOK_ARGS=()
if [[ -f "\$PTHREAD_HOOK" ]]; then
  MPI_HOOK_ARGS=("-x" "LD_PRELOAD=\${PTHREAD_HOOK}")
fi

RANKFILE="\$PWD/\${CCS_JOB_ID:-manual}-rankfile"
RANK=0
for NODE in \$(awk '{print \$1}' "\${CCS_ALLOC_FILE}" | sort -u); do
  for NUMA in {0..15}; do
    echo "rank \${RANK}=\${NODE} slot=\$((NUMA * 38))-\$((NUMA * 38 + ${THREADS_PER_RANK} - 1))"
    RANK=\$((RANK + 1))
  done
done > "\$RANKFILE"

echo "[Donau Scaling \${CCS_JOB_ID:-0}] Nodes=${nodes} (${alloc_cores} alloc cores), Ranks=\${RANK}, Threads/Rank=${THREADS_PER_RANK} (${compute_cores} compute cores)"
echo "[Donau Scaling] Rankfile generated at \$RANKFILE"

run_hmpi() {
  timeout 600 mpirun \\
    -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \\
    \${MPI_HOOK_ARGS[@]+"\"\${MPI_HOOK_ARGS[@]}\""} \\
    -x UCX_TLS=sm,rc \\
    --mca rmaps_rank_file_physical true \\
    --mca grpcomm_direct_priority 100 \\
    --mca coll_tuned_use_dynamic_rules true \\
    -x UCX_RNDV_THRESH=512K \\
    -x OMP_PROC_BIND=close -x OMP_PLACES=cores \\
    -x BINDPROCNIC_NOSHOW=1 \\
    -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y \\
    --mca plm_rsh_agent /usr/bin/ssh \\
    -np "\${RANK}" --rankfile "\$RANKFILE" "\$@"
}

echo "[1/2] 1e qprop1e_mpi hybrid benchmark (Nr=4000, L=640, 800 steps)..."
run_hmpi ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \\
  --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 800 \\
  --threads ${THREADS_PER_RANK} --mpi-bench \\
  > "${OUT_DIR}/${nodes}n_${compute_cores}c_1e_hmpi.json"

echo "[2/2] 2e qprop2e_mpi hybrid benchmark (He Nr=300, lmax=3, Lmax=4, low_mem, 80 steps)..."
run_hmpi ./bin/qprop2e_mpi --Nr 300 --dr 0.16 --Z 2.0 --S 0 --lmax 3 --Lmax 4 \\
  --pulse trapezoid --ramp 1 --vee-mode low_mem \\
  --imag-steps 400 --imag-dt 0.02 --omega 0.056954 --E0 0.14 --cycles 6 --dt 0.04 --steps 80 \\
  --threads ${THREADS_PER_RANK} --schmidt-k 24 \\
  > "${OUT_DIR}/${nodes}n_${compute_cores}c_2e_hmpi.json"

rm -f "\$RANKFILE"
echo "[Donau Scaling \${CCS_JOB_ID:-0}] Complete at \$(date)."
EOF

    chmod +x "$job_file"
    if [[ "$DRY_SUBMIT" -eq 1 ]]; then
      echo "[dry-submit] Generated $job_file (${nodes} node(s) = ${alloc_cores} alloc / ${compute_cores} compute cores)"
    else
      echo "Submitting $job_file (${nodes} node(s) = ${alloc_cores} alloc / ${compute_cores} compute cores)..."
      dsub -s "$job_file"
    fi
  }

  # Trial quota = 1,216 cores = 1 full 608c node and 2 full 608c nodes
  for n in 1 2; do
    submit_donau_scaling_job "$n"
  done
  exit 0
fi

usage
exit 2
