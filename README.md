# lineshine-tdse

Parallel strong-field Time-Dependent Schrödinger Equation (TDSE) solvers tailored for **Shenzhen NSCCSZ LineShine** (304-core Armv9 LX2 CPU nodes), covering **Phase 1** (parallel 1-electron `Qprop` time-evolution) and **Phase 2** (*ab-initio* 2-electron TDSE solvers: production multi-node MPI+OpenMP 3D+3D coupled-channel `qprop2e` / `qprop2e_mpi` and correlated 1D+1D `tdse2e_1d1d`).

> **Knowledge Transfer & Project Master Plan (Chinese)**
> For full background, supervision split, hardware architecture rationale (CPU vs. GPU), mathematical derivations, verified benchmark results, and the 3 candidate two-electron physics topics for Prof. Marcelo F. Ciappina, see **[`PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md`](PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md)**.

---

## Scope & Repository Isolation

- **TDSE Time-Evolution Focus**: Implements imaginary-time relaxation, velocity/length-gauge real-time propagation, Ehrenfest dipole acceleration, and two-electron correlation/entanglement/HHG observables without `t-SURFF` / `i-SURFV` photoelectron spectrum post-processing.
- **Production HPC Ready (`qprop2e` / `qprop2e_mpi`)**:
  - **$\mathcal{O}(1)$-in-$N_r$ Low-Memory $V_{ee}$ Engine (`--vee-mode low_mem`)**: Block-diagonal $L$-sector Horner multipole evaluation + adaptive Gershgorin–Chebyshev / local Jacobi propagation reduces auxiliary $V_{ee}$ memory from tens/hundreds of GB down to `< 64 KB` at arbitrary $N_r$ while preserving machine precision (`~10^-14`).
  - **Multi-Node Hybrid MPI + OpenMP (`-DUSE_MPI` & `--emulate-mpi R`)**: 1D radial slab decomposition with zero-allocation `MPI_Alltoallv` transposes and load-balanced tournament RDM entanglement reduction.
  - **Atomic MPI-IO Checkpoint & Restart (`--save-ckpt`, `--load-ckpt`, `--ckpt-every`, `--max-wall-sec`)**: Crash-safe `.tmp` rename, arbitrary rank count changes on restart ($P_1 \to P_2$), seamless CSV trace continuation, and ground-state subspace basis expansion ($L_{\max}=0 \to L_{\max}>0$).

---

## Directory Layout

```text
lineshine-tdse/
├── Makefile                                  # Local g++/mpicxx OpenMP/MPI build rules
├── README.md                                 # This quick-start guide
├── PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md    # Full Chinese master plan & KT document
├── include/
│   ├── numerov_linalg.hpp                    # 4th-order Numerov/Simpson operators, Thomas solver,
│   │                                         #   Racah Wigner-3j/CG, Jacobi, Bessel J/I, FTZ/DAZ
│   ├── qprop1e.hpp                           # Phase 1 solver interfaces & parameters
│   └── qprop2e.hpp                           # Phase 2 3D+3D solver, Comm2e MPI & Checkpoint API
├── src/
│   ├── qprop1e_core.cpp                      # 1e serial / omp_exact / parity_split / MPI engine
│   ├── main_1e.cpp                           # CLI driver for bin/qprop1e & bin/qprop1e_mpi
│   ├── qprop2e_core.cpp                      # 3D+3D coupled-channel 2e-TDSE (low-mem V_ee + MPI + ckpt)
│   ├── main_2e.cpp                           # CLI driver for bin/qprop2e & bin/qprop2e_mpi
│   └── tdse2e_1d1d.cpp                       # 1D+1D soft-core He TDSE vs. SAE driver
├── tests/
│   ├── run_verification_suite.py             # 10-test physical, MPI & checkpoint correctness suite
│   └── mock_mpi/mpi.h                        # Fork+mmap multi-process MPI-3 harness for local -DUSE_MPI CI
├── scripts/
│   ├── lineshine_build.sh                    # Armv9 LX2 module/compiler build helper
│   ├── lineshine_slurm_304core.sh            # SLURM job script (hybrid MPI+OpenMP + checkpointing)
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
make mpi          # optional: builds bin/qprop1e_mpi and bin/qprop2e_mpi if mpicxx is available
```

Default compiler flags in [`Makefile`](Makefile): `-std=c++17 -O3 -march=native -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude`.

### 2. Run Verification Suite (Phase 1 & Phase 2, 10 Tests)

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

1. Build binaries targeting Armv9 (`bin/qprop1e_mpi`, `bin/qprop2e_mpi`, plus OpenMP binaries):
   ```bash
   bash scripts/lineshine_build.sh
   ```
2. Submit hybrid MPI+OpenMP job (`8 ranks/node × 38 threads/rank = 304 cores/node` default in [`scripts/lineshine_slurm_304core.sh`](scripts/lineshine_slurm_304core.sh)):
   ```bash
   sbatch scripts/lineshine_slurm_304core.sh
   ```
   For multi-node 3D+3D two-electron production runs with automatic periodic checkpointing (e.g. 16 nodes = 4,864 cores), or resuming from a saved checkpoint:
   ```bash
   sbatch --nodes=16 --ntasks-per-node=8 --cpus-per-task=38 scripts/lineshine_slurm_304core.sh
   RESUME_CKPT=checkpoints/he2e_prev.ckpt sbatch --nodes=16 --ntasks-per-node=8 --cpus-per-task=38 scripts/lineshine_slurm_304core.sh
   ```
