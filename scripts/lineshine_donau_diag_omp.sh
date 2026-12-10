#!/usr/bin/env bash
#DSUB --mpi hmpi
#DSUB -q q_hpcapp
#DSUB -n ls-diag-omp
#DSUB -rpn 16
#DSUB -nn 1
#DSUB -oo lineshine_logs/diag_omp.%A.out
#DSUB -eo lineshine_logs/diag_omp.%A.err
#
# Fast (< 90 sec, ~15 core-hours) LX2 OpenMP Affinity & HMPI 576-Core Diagnostic.
# Pinpoints why 12-thread OpenMP had ~6.5 ms/barrier overhead on cn12039 and
# benchmarks 1..576 compute cores + 16-rank x 36-thread HMPI immediately.

set -euo pipefail

COMPUTE_CPUS="0-36,38-74,76-112,114-150,152-188,190-226,228-264,266-302,304-340,342-378,380-416,418-454,456-492,494-530,532-568,570-606"

HPCKIT_ENV="/work_ssd/software/HPCKit/25.2.1/setvars.sh"
if [[ -f "$HPCKIT_ENV" ]]; then
  set +euo pipefail
  # shellcheck disable=SC1090
  source "$HPCKIT_ENV" >/dev/null 2>&1 || source "$HPCKIT_ENV"
  set -euo pipefail
fi

OUT_DIR="results/lineshine_donau/diag_omp"
mkdir -p "$OUT_DIR"

echo "================================================================"
echo "[LX2 Diag] Host=$(hostname) JobID=${CCS_JOB_ID:-local} Date=$(date)"
echo "[LX2 Diag] Cpus_allowed_list=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
echo "[LX2 Diag] Env OMP/KMP/GOMP:"
env | grep -iE "OMP|KMP|GOMP|LD_PRELOAD|CCS_" || true
echo "================================================================"

# ------------------------------------------------------------------
# 1. Tiny C++ OpenMP affinity probe: prints exact sched_getcpu() per thread
#    and barrier latency for 1000 barriers!
# ------------------------------------------------------------------
cat > "${OUT_DIR}/omp_probe.cpp" <<'CPPEOF'
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <omp.h>
#include <sched.h>
int main(int argc, char** argv) {
  int nt = (argc > 1) ? std::atoi(argv[1]) : 12;
  std::vector<int> cpus(nt, -1);
  auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel num_threads(nt)
  {
    int tid = omp_get_thread_num();
    cpus[tid] = sched_getcpu();
    for (int k = 0; k < 2000; ++k) {
#pragma omp barrier
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("nt=%d | 2000 barriers=%.3f ms (%.2f us/barrier) | cpus:", nt, ms, ms * 1000.0 / 2000.0);
  for (int i = 0; i < nt && i < 16; ++i) std::printf(" %d", cpus[i]);
  if (nt > 16) std::printf(" ... %d", cpus[nt - 1]);
  std::printf("\n");
  return 0;
}
CPPEOF

clang++ -O3 -march=armv8-a+sve -fopenmp "${OUT_DIR}/omp_probe.cpp" -o "${OUT_DIR}/probe_clang"
HAS_GCC=0
if command -v g++ >/dev/null 2>&1; then
  if g++ -O3 -march=armv8-a+sve -fopenmp "${OUT_DIR}/omp_probe.cpp" -o "${OUT_DIR}/probe_gcc" 2>/dev/null || \
     g++ -O3 -fopenmp "${OUT_DIR}/omp_probe.cpp" -o "${OUT_DIR}/probe_gcc" 2>/dev/null; then
    HAS_GCC=1
  fi
fi

echo "--- [1] OpenMP CPU Placement & 2000-Barrier Latency Probe ---"
echo -n "clang++ default (no bind)     : "; timeout 30 taskset -c 0-35 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=12 "${OUT_DIR}/probe_clang" 12 || echo "TIMEOUT"
echo -n "clang++ PROC_BIND=close       : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=12 "${OUT_DIR}/probe_clang" 12 || echo "TIMEOUT"
echo -n "clang++ PROC_BIND=spread      : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=12 "${OUT_DIR}/probe_clang" 12 || echo "TIMEOUT"
echo -n "clang++ KMP_BLOCKTIME=0       : "; timeout 30 taskset -c 0-35 env -u OMP_PROC_BIND -u OMP_PLACES KMP_BLOCKTIME=0 OMP_NUM_THREADS=12 "${OUT_DIR}/probe_clang" 12 || echo "TIMEOUT"
echo -n "clang++ 36T no bind           : "; timeout 30 taskset -c 0-35 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=36 "${OUT_DIR}/probe_clang" 36 || echo "TIMEOUT"
echo -n "clang++ 576T no bind          : "; timeout 30 taskset -c "$COMPUTE_CPUS" env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=576 "${OUT_DIR}/probe_clang" 576 || echo "TIMEOUT"
if [[ "$HAS_GCC" -eq 1 ]]; then
  echo -n "g++     default (no bind)     : "; timeout 30 taskset -c 0-35 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=12 "${OUT_DIR}/probe_gcc" 12 || echo "TIMEOUT"
  echo -n "g++     PROC_BIND=close       : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=12 "${OUT_DIR}/probe_gcc" 12 || echo "TIMEOUT"
  echo -n "g++     36T PROC_BIND=close   : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=36 "${OUT_DIR}/probe_gcc" 36 || echo "TIMEOUT"
  echo -n "g++     576T PROC_BIND=spread : "; timeout 30 taskset -c "$COMPUTE_CPUS" env OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=576 "${OUT_DIR}/probe_gcc" 576 || echo "TIMEOUT"
fi

# ------------------------------------------------------------------
# 2. Quick qprop1e A/B timing (Nr=1200, L=24, 400 steps AND Nr=2000, L=400, 50 steps)
# ------------------------------------------------------------------
echo ""
echo "--- [2] qprop1e (clang++ vs g++) Timing Check ---"
if [[ "$HAS_GCC" -eq 1 ]]; then
  g++ -std=c++17 -O3 -march=armv8-a+sve -fcx-limited-range -fopenmp -Iinclude \
    src/qprop1e_core.cpp src/main_1e.cpp -o "${OUT_DIR}/qprop1e_gcc" -lm 2>/dev/null || \
    g++ -std=c++17 -O3 -fcx-limited-range -fopenmp -Iinclude \
    src/qprop1e_core.cpp src/main_1e.cpp -o "${OUT_DIR}/qprop1e_gcc" -lm || HAS_GCC=0
fi

QARGS="--dim 34 --Nr 1200 --L 24 --dr 0.15 --Z 1.0 --imag-width 0.0 --pulse trapezoid --omega 0.05695419 --E0 0.045 --cycles 6 --ramp 2 --dt 0.05 --steps 400 --imag-steps 0 --init 1s --backend parity_split"

echo -n "clang++ 1T  (Nr=1200,L=24,400s): "; timeout 30 taskset -c 0 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=1 ./bin/qprop1e $QARGS --threads 1 | grep '"real_wall_ms"' || echo "TIMEOUT"
echo -n "clang++ 12T no-bind            : "; timeout 30 taskset -c 0-35 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=12 ./bin/qprop1e $QARGS --threads 12 | grep '"real_wall_ms"' || echo "TIMEOUT"
echo -n "clang++ 12T close              : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=12 ./bin/qprop1e $QARGS --threads 12 | grep '"real_wall_ms"' || echo "TIMEOUT"
if [[ "$HAS_GCC" -eq 1 ]]; then
  echo -n "g++     1T  (Nr=1200,L=24,400s): "; timeout 30 taskset -c 0 env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS=1 "${OUT_DIR}/qprop1e_gcc" $QARGS --threads 1 | grep '"real_wall_ms"' || echo "TIMEOUT"
  echo -n "g++     12T close              : "; timeout 30 taskset -c 0-35 env OMP_PROC_BIND=close OMP_PLACES=cores OMP_NUM_THREADS=12 "${OUT_DIR}/qprop1e_gcc" $QARGS --threads 12 | grep '"real_wall_ms"' || echo "TIMEOUT"
fi

BIGARGS="--dim 34 --Nr 2000 --L 400 --dr 0.2 --Z 1.0 --pulse sin2 --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 50 --imag-steps 0 --init 1s --backend parity_split"
echo ""
echo "--- [3] Large-L Strong Scaling (Nr=2000, L=400, 50 steps) ---"
for th in 1 36 144 288 576; do
  PIN="$COMPUTE_CPUS"
  [[ "$th" -eq 1 ]] && PIN="0"
  [[ "$th" -eq 36 ]] && PIN="0-35"
  echo -n "clang++ ${th}T : "; timeout 60 taskset -c "$PIN" env -u OMP_PROC_BIND -u OMP_PLACES OMP_NUM_THREADS="$th" ./bin/qprop1e $BIGARGS --threads "$th" | grep '"real_wall_ms"' || echo "TIMEOUT"
  if [[ "$HAS_GCC" -eq 1 ]]; then
    echo -n "g++     ${th}T : "; timeout 60 taskset -c "$PIN" env OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS="$th" "${OUT_DIR}/qprop1e_gcc" $BIGARGS --threads "$th" | grep '"real_wall_ms"' || echo "TIMEOUT"
  fi
done

# ------------------------------------------------------------------
# 4. 1-Node 16-rank x 36-thread = 576-core HMPI Benchmark (Official Manual p. 39)
# ------------------------------------------------------------------
if [[ -x bin/qprop1e_mpi && -n "${CCS_ALLOC_FILE:-}" && -f "${CCS_ALLOC_FILE}" ]]; then
  echo ""
  echo "--- [4] 1-Node Hybrid HMPI+OpenMP (16 ranks x 36 threads = 576 compute cores) ---"
  export OMP_NUM_THREADS=36
  RANKFILE="$PWD/${CCS_JOB_ID:-local}-rankfile"
  RANK=0
  for NODE in $(awk '{print $1}' "${CCS_ALLOC_FILE}" | sort -u); do
    for NUMA in {0..15}; do
      echo "rank ${RANK}=${NODE} slot=$((NUMA * 38))-$((NUMA * 38 + 35))"
      RANK=$((RANK + 1))
    done
  done > "$RANKFILE"

  echo "[4a] qprop1e_mpi (Nr=4000, L=640, 400 steps, 576 compute cores):"
  timeout 120 mpirun \
    -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
    -x UCX_TLS=sm,rc \
    --mca rmaps_rank_file_physical true \
    --mca grpcomm_direct_priority 100 \
    --mca coll_tuned_use_dynamic_rules true \
    -x UCX_RNDV_THRESH=512K \
    -x OMP_PROC_BIND=close -x OMP_PLACES=cores \
    -x BINDPROCNIC_NOSHOW=1 \
    -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y \
    --mca plm_rsh_agent /usr/bin/ssh \
    -np "${RANK}" --rankfile "$RANKFILE" \
    ./bin/qprop1e_mpi --dim 34 --Nr 4000 --L 640 --dr 0.2 --Z 1.0 \
      --omega 0.02278 --E0 0.05338 --cycles 6 --dt 0.05 --steps 400 \
      --threads 36 --mpi-bench || echo "TIMEOUT/ERROR"

  if [[ -x bin/qprop2e_mpi ]]; then
    echo "[4b] qprop2e_mpi 3D+3D He smoke test (Nr=160, lmax=2, Lmax=2, 40 steps, 576 cores):"
    timeout 120 mpirun \
      -x PATH -x LD_LIBRARY_PATH -x OMP_NUM_THREADS \
      -x UCX_TLS=sm,rc \
      --mca rmaps_rank_file_physical true \
      --mca grpcomm_direct_priority 100 \
      --mca coll_tuned_use_dynamic_rules true \
      -x UCX_RNDV_THRESH=512K \
      -x OMP_PROC_BIND=close -x OMP_PLACES=cores \
      -x BINDPROCNIC_NOSHOW=1 \
      -x UCX_RC_VERBS_ROCE_LOCAL_SUBNET=y -x UCX_UD_VERBS_ROCE_LOCAL_SUBNET=y \
      --mca plm_rsh_agent /usr/bin/ssh \
      -np "${RANK}" --rankfile "$RANKFILE" \
      ./bin/qprop2e_mpi --Nr 160 --dr 0.16 --Z 2.0 --S 0 --lmax 2 --Lmax 2 \
        --pulse trapezoid --ramp 1 --vee-mode low_mem \
        --imag-steps 200 --imag-dt 0.02 --omega 0.056954 --E0 0.14 --cycles 4 --dt 0.04 --steps 40 \
        --threads 36 --schmidt-k 16 \
      | grep -E '"imag_final_energy"|"real_wall_ms"|"final_norm"|"max_exch_residual"|"final_s_vn"' || echo "TIMEOUT/ERROR"
  fi
  rm -f "$RANKFILE"
fi

echo "================================================================"
echo "[LX2 Diag] DONE at $(date)"
echo "================================================================"
