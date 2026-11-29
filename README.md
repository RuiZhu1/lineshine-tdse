# lineshine-tdse

Parallel strong-field Time-Dependent Schrödinger Equation (TDSE) solvers tailored for **Shenzhen NSCCSZ LineShine** (304-core Armv9 LX2 CPU nodes), covering **Phase 1** (parallel 1-electron `Qprop` time-evolution) and **Phase 2** (*ab-initio* 2-electron TDSE prototypes: 3D+3D coupled-channel `qprop2e` and correlated 1D+1D `tdse2e_1d1d`).

> **Knowledge Transfer & Project Master Plan (Chinese)**
> For full background, supervision split, hardware architecture rationale (CPU vs. GPU), mathematical derivations, verified benchmark results, and the 3 candidate two-electron physics topics for Prof. Marcelo F. Ciappina, see **[`PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md`](PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md)**.

---

## Scope & Repository Isolation

- **TDSE Time-Evolution Focus**: Implements imaginary-time relaxation, velocity-gauge real-time propagation, Ehrenfest dipole acceleration, and two-electron correlation/HHG observables without `t-SURFF` / `i-SURFV` photoelectron spectrum post-processing.
- **Standalone Git Repository**: Initialized independently inside `lineshine-tdse/` and excluded from the parent manuscript repository (`../.git/info/exclude`) so Overleaf synchronization remains clean.

---

## Directory Layout

```text
lineshine-tdse/
├── Makefile                                  # Local g++/mpicxx OpenMP/MPI build rules
├── README.md                                 # This quick-start guide
├── PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md    # Full Chinese master plan & KT document
├── include/
│   ├── numerov_linalg.hpp                    # 4th-order Numerov/Simpson operators, Thomas solver,
│   │                                         #   Racah Wigner-3j/CG, Jacobi diag, FTZ/DAZ
│   ├── qprop1e.hpp                           # Phase 1 solver interfaces & parameters
│   └── qprop2e.hpp                           # Phase 2 coupled-channel 2e solver interface
├── src/
│   ├── qprop1e_core.cpp                      # 1e serial / omp_exact / parity_split / MPI engine
│   ├── main_1e.cpp                           # CLI driver for bin/qprop1e & bin/qprop1e_mpi
│   ├── qprop2e_core.cpp                      # 3D+3D coupled-channel 2e-TDSE (symmetric ADI + V_ee)
│   ├── main_2e.cpp                           # CLI driver for bin/qprop2e
│   └── tdse2e_1d1d.cpp                       # 1D+1D soft-core He TDSE vs. SAE driver
├── tests/
│   └── run_verification_suite.py             # 8-test physical & parallel correctness suite
├── scripts/
│   ├── lineshine_build.sh                    # Armv9 LX2 module/compiler build helper
│   ├── lineshine_slurm_304core.sh            # SLURM job script (hybrid MPI+OpenMP / 304T)
│   ├── run_benchmarks.py                     # Strong/weak scaling & LineShine projection script
│   └── generate_figures.py                   # Publication-quality validation & scaling figures
├── results/                                  # Verification JSON, scaling JSON, CSV time traces
└── figures/                                  # Generated PDF & PNG figures
```

---

## Quick Start

### 1. Build Locally (OpenMP / Optional MPI)

```bash
make all          # builds bin/qprop1e, bin/qprop2e, bin/tdse2e_1d1d
make mpi          # optional: builds bin/qprop1e_mpi if mpicxx is available
```

Default compiler flags in [`Makefile`](Makefile): `-std=c++17 -O3 -march=native -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude`.

### 2. Run Verification Suite (Phase 1 & Phase 2, 8 Tests)

```bash
python3 tests/run_verification_suite.py
```

Writes structured pass/fail metrics to `results/verification_summary.json` and physical trace CSVs under `results/`.

### 3. Run Parallel Scaling Benchmarks & Regenerate Figures

```bash
OMP_PROC_BIND=spread OMP_PLACES=cores python3 scripts/run_benchmarks.py
python3 scripts/generate_figures.py
```

Outputs `results/scaling_benchmarks.json` and figures under `figures/`.

---

## Deploying on NSCCSZ LineShine (304-Core Armv9 LX2)

1. Build binaries targeting Armv9:
   ```bash
   bash scripts/lineshine_build.sh
   ```
2. Submit hybrid MPI+OpenMP job (`8 ranks/node × 38 threads/rank = 304 cores/node` default in [`scripts/lineshine_slurm_304core.sh`](scripts/lineshine_slurm_304core.sh)):
   ```bash
   sbatch scripts/lineshine_slurm_304core.sh
   ```
   For single-node 304-thread 2-electron coupled-channel runs:
   ```bash
   sbatch --ntasks-per-node=1 --cpus-per-task=304 scripts/lineshine_slurm_304core.sh
   ```
