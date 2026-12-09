# lineshine-tdse

Parallel strong-field Time-Dependent Schrödinger Equation (TDSE) solvers tailored for **Shenzhen NSCCSZ LineShine ("灵晟")** (`2 × LX2 = 608`-core ARMv8+SVE CPU compute nodes with `isolcpu` `592` compute + `16` system cores, Donau scheduler, `HPCKit 25.2.1` + `HMPI 2.3.0`), covering **Phase 1** (parallel 1-electron `Qprop` time-evolution), **Phase 2** (*ab-initio* 2-electron TDSE solvers: production multi-node MPI+OpenMP 3D+3D coupled-channel `qprop2e` / `qprop2e_mpi` and correlated 1D+1D `tdse2e_1d1d`), and **Option A + Option B Pilot Campaigns** (NSDR HHG cutoff scaling vs. Hartree-screened SAE, sub-cycle two-electron Von Neumann entanglement, and *ab-initio* electron–photon QED dynamics in `tdse1e_qed`).

> **Knowledge Transfer, Study Report & Project Master Plan**
> - Full Chinese/English architecture, math derivations, benchmarks, and roadmap: **[`PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md`](PROJECT_PLAN_AND_KNOWLEDGE_TRANSFER.md)**
> - **Option A + Option B Report** (Part 1: zero-jargon Chinese visual guide for Rui Zhu; Part 2: English executive summary & LineShine production plan for Prof. Marcelo F. Ciappina): **[`OPTION_A_AND_B_STUDY_REPORT.md`](OPTION_A_AND_B_STUDY_REPORT.md)**
> - **NSCCSZ LineShine Operations, Queue Model & Real-Silicon Cost Guide (EN)**: **[`LINESHINE_OPERATIONS_AND_COST_GUIDE.md`](LINESHINE_OPERATIONS_AND_COST_GUIDE.md)**

---

## Scope & Repository Isolation

- **TDSE Time-Evolution Focus**: Implements imaginary-time relaxation, velocity/length-gauge real-time propagation, Ehrenfest dipole acceleration, and two-electron correlation/entanglement/HHG observables without `t-SURFF` / `i-SURFV` photoelectron spectrum post-processing.
- **Production HPC Ready (`qprop2e` / `qprop2e_mpi`)**:
  - **$\mathcal{O}(1)$-in-$N_r$ Low-Memory $V_{ee}$ & $\mathcal{O}(N_{\mathrm{chan}})$ Sparse CSR Dipole Engine (`--vee-mode low_mem --dipole-mode sparse_cheb`)**: Block-diagonal $L$-sector Horner multipole evaluation + adaptive Gershgorin–Chebyshev / local Jacobi propagation reduces auxiliary $V_{ee}$ memory from tens/hundreds of GB down to `< 64 KB`, while our merged sparse-CSR Chebyshev dipole propagator accelerates large-basis 3D+3D runs by `>30x` in dipole time (`5.2x` total step at 106 channels) with `< 10^-14` unitarity. Includes `--vee-scale` correlation switch (`1.0` full vs `0.0` uncorrelated) and WKB-calibrated smooth polynomial CAP (`--imag-order 4`).
  - **Multi-Node Hybrid MPI + OpenMP with Exact Exchange-Symmetry Single-Transpose ADI (`-DUSE_MPI`, `--radial-mode sym_1trans`)**: 1D radial slab decomposition exploiting exact two-electron exchange symmetry $\Phi_\alpha(r_1, r_2) = (-1)^{l_1+l_2-L+S}\Phi_{\bar{\alpha}}(r_2, r_1)$ to eliminate the second `MPI_Alltoallv` transpose per step (**cutting MPI communication strictly by 50%** to machine precision `~10^-16`!), plus load-balanced tournament RDM purity ($S_{\mathrm{lin}}$) and distributed subspace-iteration Schmidt spectrum & Von Neumann entropy ($S_{\mathrm{vN}}$).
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
├── LINESHINE_OPERATIONS_AND_COST_GUIDE.md    # LineShine Donau queue model, cn12246 calibration & cost guide (EN)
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
│   ├── package_for_lineshine.sh              # Offline tarball packager (excludes .env* / keys / binaries)
│   ├── lineshine_preflight.sh                # Login-node Donau/HPCKit/Anaconda/CPU inspector
│   ├── lineshine_build.sh                    # HPCKit 25.2.1 (clang++ + HMPI 2.3.0, -march=armv8-a+sve) builder
│   ├── lineshine_donau_marcelo_qprop1e.sh    # Official Donau (#DSUB) 1-node 608c Phase-1 validation + scaling job
│   ├── lineshine_donau_trial_1216c.sh        # Official Donau launcher (1n 592c & 2n 1,184c, isolcpu rankfile)
│   ├── lineshine_donau_diag_omp.sh           # Fast 90s LX2 OpenMP placement/barrier & HMPI diagnostic
│   ├── lineshine_donau_bonus_1n.sh           # Mode 44 (>100x) & 1N 16-rank MPI-IO checkpoint save job
│   ├── lineshine_donau_bonus_2n.sh           # 16->32 rank checkpoint resume & 1,152c 16-cyc 3D+3D He HHG
│   ├── lineshine_donau_step3_scaling_profile.sh # Step 3: 63-112ch sparse-dipole profile & multi-node scaling
│   ├── lineshine_donau_step3_3d_he_der.sh    # Step 3: 1,152c smooth-CAP 3D+3D He DER + V_ee=0 + Kmax=0 + 3D SAE
│   ├── estimate_lineshine_cost.py            # Live-calibrated LineShine runtime & core-hour estimator CLI
│   ├── lineshine_slurm_304core.sh            # Legacy SLURM template (fallback reference)
│   ├── lineshine_trial_scaling_1216c.sh      # Legacy SLURM 1-to-4 node scaling launcher (fallback reference)
│   ├── run_marcelo_qprop1e_validation.py     # Strict Phase-1 Qprop suite: pure odd HHG, Norm(t), serial/MPI check
│   ├── analyze_qed_majorization.py           # Energy-constrained Fock & displaced-threshold majorization analyzer
│   ├── run_benchmarks.py                     # Strong/weak scaling & LineShine projection script
│   ├── generate_figures.py                   # Validation & scaling figures (fig1–fig3)
│   ├── run_option_ab_study.py                # Option A (NSDR + 27ch 3D Anchor) + Option B (2e & QED) campaigns
│   ├── generate_option_ab_figures.py         # Publication-quality Option A & B figures (fig4–fig5)
│   ├── generate_lineshine_real_figure.py     # Real Shenzhen LineShine 1-to-1,152c silicon figure (fig7)
│   ├── generate_lineshine_bonus_figure.py    # 1,152c 16-cyc 3D+3D He, Mode 44 & 16->32 ckpt figure (fig8)
│   └── run_natphot2026_der_study.py          # Nat. Photon. 2026 DER + V_ee=0 + 3D GS + sparse dipole (fig9)
├── results/                                  # Verification JSON, Marcelo validation, LineShine real benchmarks
└── figures/                                  # Generated PDF & PNG figures (fig1–fig9)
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

### 5. Run Strict Phase-1 Qprop Validation (Pure Odd HHG, `Norm(t)`, Serial/MPI Equivalence -> `fig6`)

```bash
python3 scripts/run_marcelo_qprop1e_validation.py --threads 12
```

Outputs `results/marcelo_qprop1e_validation.json` and `figures/fig6_marcelo_qprop1e_strict_validation.{png,pdf}` (24-cycle flat-top 800 nm HHG with $> 10^4\times$ odd/even suppression, unitary & absorbing `Norm(t)` monitoring, and exact `omp_exact` / `parity_split` / 4-MPI equivalence checks).

---

## Deploying on NSCCSZ LineShine ("灵晟", 2 × LX2 = 608-Core Nodes, Donau Scheduler)

> **Security note**: Never place credentials inside this repository (`.gitignore` and `package_for_lineshine.sh` both exclude `.env*`, `*.pem`, `*.key`, `*.ovpn`). Keep login coordinates in `~/.config/lineshine/.env` (`chmod 600`) outside the repo.

1. Locally create a clean ~100 KB upload tarball and upload over Topsec VPN (`gmvpn.nsccsz.cn:44443`):
   ```bash
   bash scripts/package_for_lineshine.sh
   source ~/.config/lineshine/.env
   scp -P "${LS_PORT:-22}" dist/lineshine-tdse-upload.tar.gz "${LS_USER}@${LS_HOST}:~/"
   ```
2. On the LineShine login node (`10.39.0.1`–`10.39.0.8`, Kunpeng-920), authenticate Donau, inspect queues, and cross-build for LX2 compute nodes (`HPCKit 25.2.1` + `-march=armv8-a+sve`):
   ```bash
   dlogin && dqueue
   tar -xzf lineshine-tdse-upload.tar.gz && cd lineshine-tdse
   bash scripts/lineshine_preflight.sh
   bash scripts/lineshine_build.sh
   ```
3. Submit Phase-1 validation (`1` node = `608` cores) and 1-to-2 node hybrid HMPI+OpenMP scaling (`16 ranks/node × 36 threads = 576` compute cores/node, up to `2` nodes = `1,216` allocated / `1,152` compute cores; automatically skips all 16 `isolcpu` system cores `37, 75, ..., 607`):
   ```bash
   bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <YOUR_QUEUE>
   bash scripts/lineshine_donau_trial_1216c.sh --submit-scaling <YOUR_QUEUE>
   djob                                  # check status
   dpeek <JOB_ID>                        # inspect live stdout
   ```
