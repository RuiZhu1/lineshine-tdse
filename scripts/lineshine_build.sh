#!/usr/bin/env bash
set -euo pipefail

# Build script for Shenzhen NSCCSZ LineShine ("灵晟", 304-core Armv9 LX2 nodes)
# Safely preserves pre-loaded Huawei HMPI/Bisheng or GNU/OpenMPI modules without module purge.

if ! command -v mpicxx >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
  for mod in gcc bisheng hmpi openmpi mpich mpi; do
    module load "$mod" >/dev/null 2>&1 || true
  done
fi

CXX_BIN="${CXX:-}"
if [[ -z "$CXX_BIN" ]]; then
  if command -v g++ >/dev/null 2>&1; then
    CXX_BIN="g++"
  elif command -v clang++ >/dev/null 2>&1; then
    CXX_BIN="clang++"
  else
    echo "[lineshine_build] ERROR: Neither g++ nor clang++ found in PATH." >&2
    exit 1
  fi
fi
MPICXX_BIN="${MPICXX:-mpicxx}"

pick_arch_flag() {
  local compiler="$1"
  for flag in "-mcpu=native" "-march=armv9-a" "-march=armv8.2-a" "-march=native"; do
    if echo 'int main(){return 0;}' | "$compiler" -x c++ -O3 "$flag" -fopenmp -o /dev/null - >/dev/null 2>&1; then
      echo "$flag"
      return 0
    fi
  done
  echo ""
}

pick_cx_flag() {
  local compiler="$1"
  if echo 'int main(){return 0;}' | "$compiler" -x c++ -O3 -Werror -fcx-limited-range -o /dev/null - >/dev/null 2>&1; then
    echo "-fcx-limited-range"
  else
    echo ""
  fi
}

ARCH_FLAGS="$(pick_arch_flag "$CXX_BIN")"
CX_FLAGS="$(pick_cx_flag "$CXX_BIN")"
CXXFLAGS="-std=c++17 -O3 ${ARCH_FLAGS} ${CX_FLAGS} -fopenmp -Wall -Wextra -Iinclude"
echo "[lineshine_build] CXX=$CXX_BIN FLAGS='$CXXFLAGS'"
mkdir -p bin

"$CXX_BIN" $CXXFLAGS src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e -lm
"$CXX_BIN" $CXXFLAGS src/qprop2e_core.cpp src/main_2e.cpp -o bin/qprop2e -lm
"$CXX_BIN" $CXXFLAGS src/tdse2e_1d1d.cpp -o bin/tdse2e_1d1d -lm
"$CXX_BIN" $CXXFLAGS src/tdse1e_qed.cpp -o bin/tdse1e_qed -lm

if command -v "$MPICXX_BIN" >/dev/null 2>&1; then
  MPI_ARCH_FLAGS="$(pick_arch_flag "$MPICXX_BIN")"
  MPI_CX_FLAGS="$(pick_cx_flag "$MPICXX_BIN")"
  MPICXXFLAGS="-std=c++17 -O3 ${MPI_ARCH_FLAGS} ${MPI_CX_FLAGS} -fopenmp -Wall -Wextra -Iinclude"
  echo "[lineshine_build] Building hybrid MPI+OpenMP targets with $MPICXX_BIN FLAGS='$MPICXXFLAGS'"
  "$MPICXX_BIN" $MPICXXFLAGS -DUSE_MPI src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e_mpi -lm
  "$MPICXX_BIN" $MPICXXFLAGS -DUSE_MPI src/qprop2e_core.cpp src/main_2e.cpp -o bin/qprop2e_mpi -lm
else
  echo "[lineshine_build] mpicxx not found; skipping MPI targets (OpenMP binaries built cleanly)"
fi

echo "[lineshine_build] Build complete:"
ls -lh bin/
