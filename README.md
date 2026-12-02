# lineshine-tdse

Parallel strong-field Time-Dependent Schrödinger Equation (TDSE) solvers tailored for **Shenzhen NSCCSZ LineShine** (304-core Armv9 LX2 CPU nodes), covering **Phase 1** (parallel 1-electron `Qprop` time-evolution), **Phase 2** (*ab-initio* 2-electron TDSE solvers: production multi-node MPI+OpenMP 3D+3D coupled-channel `qprop2e` / `qprop2e_mpi` and correlated 1D+1D `tdse2e_1d1d`), and **Option A + Option B Pilot Campaigns** (NSDR HHG cutoff scaling vs. Hartree-screened SAE, sub-cycle two-electron Von Neumann entanglement, and *ab-initio* electron–photon QED dynamics in `tdse1e_qed`).

> **Knowledge Transfer, Study Report & Project Master Plan**
> - Full Chinese/English architecture, math derivations, benchmarks, and roadmap: **[`PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md`](PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md)**
> - **Option A + Option B Report** (Part 1: zero-jargon Chinese visual guide for Rui Zhu; Part 2: English executive summary & LineShine production plan for Prof. Marcelo F. Ciappina): **[`OPTION_A_AND_B_STUDY_REPORT.md`](OPTION_A_AND_B_STUDY_REPORT.md)**

---

## Scope & Repository Isolation

- **TDSE Time-Evolution Focus**: Implements imaginary-time relaxation, velocity/length-gauge real-time propagation, Ehrenfest dipole acceleration, and two-electron correlation/entanglement/HHG observables without `t-SURFF` / `i-SURFV` photoelectron spectrum post-processing.
- **Production HPC Ready (`qprop2e` / `qprop2e_mpi`)**:
  - **$\mathcal{O}(1)$-in-$N_r$ Low-Memory $V_{ee}$ Engine (`--vee-mode low_mem`)**: Block-diagonal $L$-sector Horner multipole evaluation + adaptive Gershgorin–Chebyshev / local Jacobi propagation reduces auxiliary $V_{ee}$ memory from tens/hundreds of GB down to `< 64 KB` at arbitrary $N_r$ while preserving machine precision (`~10^-14`).
  - **Multi-Node Hybrid MPI + OpenMP (`-DUSE_MPI` & `--emulate-mpi R`)**: 1D radial slab decomposition with zero-allocation `MPI_Alltoallv` transposes, load-balanced tournament RDM purity ($S_{\mathrm{lin}}$), and distributed subspace-iteration Schmidt spectrum & Von Neumann entropy ($S_{\mathrm{vN}}$, `--schmidt-k`, `--vn-every`, `--schmidt-csv`).
  - **Flat-Top & Two-Color Driving (`--pulse trapezoid --ramp 1 --omega2 ... --E02 ...`)**: Supports smooth $\sin^2$ and flat-top trapezoidal envelopes plus second-harmonic control, validated across MPI checkpoint/restart.
  - **Atomic MPI-IO Checkpoint & Restart (`--save-ckpt`, `--load-ckpt`, `--ckpt-every`, `--max-wall-sec`)**: Crash-safe `.tmp` rename, arbitrary rank count changes on restart ($P_1 \to P_2$), pulse-envelope mismatch guard, seamless CSV trace continuation, and ground-state subspace basis expansion ($L_{\max}=0 \to L_{\max}>0$).
- **Option A + Option B Extensions**:
  - **Matched Hartree-Screened SAE & 2e Entanglement (`src/tdse2e_1d1d.cpp`)**: Single-well Hartree-screened SAE calibration (`--sae-screened`), subspace-iteration Schmidt mode decomposition & Von Neumann entropy (`--vn-every`, `--schmidt-csv`), and spatial core/continuum partitions ($P_{BB}, P_{BI}, P_{II}$; also available in `qprop2e` via `--core-radius`).
  - ***Ab-Initio* Matter–Light QED Solver & Majorization Bridge (`src/tdse1e_qed.cpp`, `scripts/analyze_qed_majorization.py`)**: 2D electron $\otimes$ Fock-photon Pauli–Fierz TDSE solver (`vacuum|coherent|squeezed|fock`), photonic RDM export (`--rdm-csv`), entanglement $S_{\mathrm{vN}}^{\mathrm{ML}}$, Mandel $Q_M$, $g^{(2)}(0)$, OpenMP Laguerre 2D Wigner tomography (`--wigner-state`, `--wigner-csv`), and energy-constrained Fock & displaced threshold-detector majorization witnesses.

---

## Directory Layout

```text
lineshine-tdse/
├── Makefile                                  # Local g++/mpicxx OpenMP/MPI build rules
├── README.md                                 # This quick-start guide
├── PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md    # Full Chinese master plan & KT document
├── OPTION_A_AND_B_STUDY_REPORT.md            # Option A + B beginner visual guide (CN) & advisor brief (EN)
├── include/
│   ├── numerov_linalg.hpp                    # 4th-order Numerov/Simpson operators, Thomas solver,
│   │                                         #   Racah Wigner-3j/CG, Jacobi, Hermitian evals, Bessel J/I, FTZ/DAZ
│   ├── qprop1e.hpp                           # Phase 1 solver interfaces & parameters
│   └── qprop2e.hpp                           # Phase 2 3D+3D solver, Comm2e MPI & Checkpoint API
├── src/
│   ├── qprop1e_core.cpp                      # 1e serial / omp_exact / parity_split / MPI engine
│   ├── main_1e.cpp                           # CLI driver for bin/qprop1e & bin/qprop1e_mpi
│   ├── qprop2e_core.cpp                      # 3D+3D coupled-channel 2e-TDSE (low-mem V_ee + MPI + ckpt)
│   ├── main_2e.cpp                           # CLI driver for bin/qprop2e & bin/qprop2e_mpi
│   ├── tdse2e_1d1d.cpp                       # 1D+1D soft-core He TDSE, screened SAE & Schmidt/vN driver
│   └── tdse1e_qed.cpp                        # 2D electron + Fock-photon Pauli-Fierz QED & Wigner solver
├── tests/
│   ├── run_verification_suite.py             # 12-test physical, MPI, checkpoint, QED & majorization suite
│   └── mock_mpi/mpi.h                        # Fork+mmap multi-process MPI-3 harness for local -DUSE_MPI CI
├── scripts/
│   ├── package_for_lineshine.sh              # Offline tarball packager for scp upload to LineShine
│   ├── lineshine_preflight.sh                # Login-node CPU/NUMA/compiler/SLURM partition inspector
│   ├── lineshine_build.sh                    # Module-safe Armv9 LX2 (GCC/Bisheng + HMPI/OpenMPI) builder
│   ├── lineshine_slurm_304core.sh            # SLURM job script (hybrid MPI+OpenMP + trapezoid + checkpoint)
│   ├── lineshine_trial_scaling_1216c.sh      # 1-to-4 node (up to 1,216-core) trial scaling suite launcher
│   ├── analyze_qed_majorization.py           # Energy-constrained Fock & displaced-threshold majorization analyzer
│   ├── run_benchmarks.py                     # Strong/weak scaling & LineShine projection script
│   ├── generate_figures.py                   # Validation & scaling figures (fig1–fig3)
│   ├── run_option_ab_study.py                # Option A (NSDR + 27ch 3D Anchor) + Option B (2e & QED) campaigns
│   └── generate_option_ab_figures.py         # Publication-quality Option A & B figures (fig4–fig5)
├── results/                                  # Verification JSON, Option A+B/majorization JSON, scaling JSON, CSVs
└── figures/                                  # Generated PDF & PNG figures (fig1–fig5)
```

---

## Quick Start

### 1. Build Locally (OpenMP / Optional MPI)

```bash
make all          # builds bin/qprop1e, bin/qprop2e, bin/tdse2e_1d1d, bin/tdse1e_qed
make mpi          # optional: builds bin/qprop1e_mpi and bin/qprop2e_mpi if mpicxx is available
```

Default compiler flags in [`Makefile`](Makefile): `-std=c++17 -O3 -march=native -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude`.

### 2. Run Verification Suite (Phase 1, Phase 2, QED & Majorization, 12 Tests)

```bash
python3 tests/run_verification_suite.py
```

Writes structured pass/fail metrics to `results/verification_summary.json` and physical trace CSVs under `results/`.

### 3. Run Parallel Scaling Benchmarks & Regenerate Core Figures

```bash
OMP_PROC_BIND=spread OMP_PLACES=cores python3 scripts/run_benchmarks.py
python3 scripts/generate_figures.py
```

Outputs `results/scaling_benchmarks.json` and `figures/fig1–fig3`.

### 4. Reproduce Option A & Option B Physics Campaigns & Figures (`fig4–fig5`)

```bash
python3 scripts/run_option_ab_study.py
python3 scripts/generate_option_ab_figures.py
```

Outputs `results/option_ab_summary.json`, campaign CSVs under `results/optionA_*` & `results/optionB_*`, and `figures/fig4_optionA_nsdr_scaling_and_sae.*` + `figures/fig5_optionB_entanglement_and_quantum_light.*`.

---

## Deploying on NSCCSZ LineShine (304-Core Armv9 LX2)

1. Locally create a clean ~96 KB upload tarball and inspect the login node after connecting VPN:
   ```bash
   bash scripts/package_for_lineshine.sh
   scp dist/lineshine-tdse-upload.tar.gz <USER>@<LINESHINE_HOST>:~/
   ```
2. On the LineShine login node, unpack, inspect partitions/compilers, and build binaries (`bin/qprop1e_mpi`, `bin/qprop2e_mpi`, plus OpenMP binaries including `bin/tdse1e_qed`):
   ```bash
   tar -xzf lineshine-tdse-upload.tar.gz && cd lineshine-tdse
   bash scripts/lineshine_preflight.sh
   bash scripts/lineshine_build.sh
   ```
3. Launch the 1-to-4 node (up to 1,216 cores) trial scaling suite, or submit custom production jobs (`8 ranks/node × 38 threads/rank = 304 cores/node`):
   ```bash
   bash scripts/lineshine_trial_scaling_1216c.sh --submit <PARTITION>
   sbatch --partition=<PARTITION> --nodes=4 --ntasks-per-node=8 --cpus-per-task=38 scripts/lineshine_slurm_304core.sh
   RESUME_CKPT=checkpoints/he2e_prev.ckpt sbatch --partition=<PARTITION> --nodes=4 --ntasks-per-node=8 --cpus-per-task=38 scripts/lineshine_slurm_304core.sh
   ```
