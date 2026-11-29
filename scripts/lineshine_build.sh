#!/usr/bin/env bash
set -euo pipefail

# Build script for Shenzhen NSCCSZ LineShine (304-core Armv9 LX2 nodes)
# Loads typical GCC/OpenMPI modules if 'module' exists; falls back cleanly to system compilers.

if command -v module >/dev/null 2>&1; then
  module purge || true
  module load gcc openmpi 2>/dev/null || true
fi

CXX_BIN="${CXX:-g++}"
MPICXX_BIN="${MPICXX:-mpicxx}"
ARCH_FLAGS="-mcpu=native"

# Check if -mcpu=native is supported; otherwise fallback to -march=armv9-a or -O3
if ! echo 'int main(){return 0;}' | "$CXX_BIN" -x c++ -O3 -mcpu=native -fopenmp -o /dev/null - 2>/dev/null; then
  if echo 'int main(){return 0;}' | "$CXX_BIN" -x c++ -O3 -march=armv9-a -fopenmp -o /dev/null - 2>/dev/null; then
    ARCH_FLAGS="-march=armv9-a"
  else
    ARCH_FLAGS="-march=native"
  fi
fi

CXXFLAGS="-std=c++17 -O3 ${ARCH_FLAGS} -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude"
echo "[lineshine_build] CXX=$CXX_BIN FLAGS='$CXXFLAGS'"
mkdir -p bin

"$CXX_BIN" $CXXFLAGS src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e -lm
"$CXX_BIN" $CXXFLAGS src/qprop2e_core.cpp src/main_2e.cpp -o bin/qprop2e -lm
"$CXX_BIN" $CXXFLAGS src/tdse2e_1d1d.cpp -o bin/tdse2e_1d1d -lm
"$CXX_BIN" $CXXFLAGS src/tdse1e_qed.cpp -o bin/tdse1e_qed -lm

if command -v "$MPICXX_BIN" >/dev/null 2>&1; then
  echo "[lineshine_build] Building hybrid MPI+OpenMP targets (qprop1e_mpi, qprop2e_mpi) with $MPICXX_BIN"
  "$MPICXX_BIN" $CXXFLAGS -DUSE_MPI src/qprop1e_core.cpp src/main_1e.cpp -o bin/qprop1e_mpi -lm
  "$MPICXX_BIN" $CXXFLAGS -DUSE_MPI src/qprop2e_core.cpp src/main_2e.cpp -o bin/qprop2e_mpi -lm
else
  echo "[lineshine_build] mpicxx not found; skipping MPI targets (OpenMP binaries built cleanly)"
fi

echo "[lineshine_build] Build complete:"
ls -lh bin/
