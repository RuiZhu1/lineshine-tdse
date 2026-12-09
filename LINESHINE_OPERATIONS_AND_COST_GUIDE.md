# NSCCSZ LineShine ("灵晟") Operations, Queue Model & Real-Silicon Cost Estimation Guide

This document records live operational findings, Donau queue/scheduling mechanics, and **hardware-calibrated wall-time and core-hour estimation formulas** measured directly on **Shenzhen NSCCSZ LineShine** (`2 × LX2 = 608`-core ARMv8+SVE compute nodes, `592` compute cores + `16` isolated system cores, `64 GB HBM @ 4 TB/s + 512 GB DDR5`, `HPCKit 25.2.1` + `HMPI 2.3.0`).

---

## 1. Queue Scheduling Model (Trial vs. Funded Production Allocation)

Like all national HPC centers (LineShine, Tianhe, Sunway, Frontier, LUMI), NSCCSZ LineShine operates as a **shared compute pool managed by a batch queue scheduler (Donau / 多瑙)**:

1. **Zero Billing While Queued (`PENDING`)**:
   - Core-hours are billed **strictly for active execution (`RUNNING`)**:
     $$\text{Core-Hours} = N_{\text{alloc\_cores}} \times t_{\text{wall,hours}} = (592 \times N_{\text{nodes}}) \times \frac{t_{\text{wall,sec}}}{3600}.$$
   - Time spent waiting in `PENDING` costs **0 core-hours**.
   - Disconnecting SSH or disconnecting Topsec VPN after `dsub` does **not** affect queued or running jobs.
2. **Trial Queue (`q_hpcapp`) vs. Funded Production Account (100,000 RMB / 2027 H1)**:
   - The 1-month free trial (`80,000` core-hours, up to `1,216` cores = `2` full nodes) runs on the shared application queue `q_hpcapp` (`PRIORITY = 1`, ~59 active nodes, `no_exclusive` host pre-hook).
   - Because `q_hpcapp` enforces `no_exclusive` (rejecting `#DSUB -x job`) and reserves 16 isolated system cores per 608-core node, the **exact whole-node allocation recipe** on `q_hpcapp` is:
     ```bash
     #DSUB --mpi hmpi
     #DSUB -q q_hpcapp
     #DSUB -nn <1_or_2>
     #DSUB -rpn 16
     #DSUB -R "cpu=37;mem=16G"    # 16 x 37 = 592 allocatable compute cores/node (= 100% of node!)
     ```
     Requesting `cpu=38` (`608`) exceeds the `592` allocatable compute-core ceiling on `q_hpcapp` and will remain `PENDING` indefinitely; requesting default `cpu=1` (`16` cores total) places jobs on heavily contended shared nodes with a 128 MB/rank memory default.
   - Under a **funded research contract (~100,000 RMB ≈ 1.25M–2.50M core-hours at ~0.04–0.08 RMB/core-hour)**, the center typically provisions a higher-priority research queue with a larger node pool and exclusive-node access. Even then, the most productive workflow is **batch-submitting parameter sweeps** (5–10+ independent jobs queued overnight) paired with `qprop2e_mpi`'s atomic MPI-IO checkpoint/restart (`--save-ckpt`, `--ckpt-every`, `--max-wall-sec`).
3. **Checking Instant Queue Availability (Zero Cost)**:
   ```bash
   # Count completely idle 592-core nodes inside q_hpcapp right now
   dnode | awk '$1 ~ /^cn12/ && substr($1,3)+0 >= 12039 && substr($1,3)+0 <= 12288 && $2=="OK" && $4==592'
   ```
   When $\ge N_{\text{nodes}}$ idle `592`-core nodes are shown, jobs typically start within seconds; otherwise 1-node jobs typically queue for seconds–minutes and 2-node jobs for ~10–20 minutes.

---

## 2. Live Silicon Calibration on LineShine (`cn12246` & `cn[12121,12125]`, Jobs `2457737`, `2457788`, `2458293`)

Measured directly on full 592-compute-core `2×LX2` nodes (BiSheng `clang++ -O3 -march=armv8-a+sve -fcx-limited-range -fopenmp`, `HMPI 2.3.0`, `16 ranks/node × 36 threads = 576` compute cores/node; visualized in [`figures/fig7_lineshine_real_silicon_scaling.png`](figures/fig7_lineshine_real_silicon_scaling.png)):

| Benchmark (Real LineShine Silicon) | Grid / Workload | Cores / Config | Measured Wall Time | Effective Speedup / Throughput |
| :--- | :--- | :--- | :---: | :--- |
| **`qprop1e` OpenMP** (`parity_split`) | $N_r=2000, L=1152, 50\text{ steps}$ | 1 core (`cn12246`) | `33,379.4 ms` | `1.00x` (baseline) |
| **`qprop1e` OpenMP** (1 NUMA domain) | $N_r=2000, L=1152, 50\text{ steps}$ | 36 cores (`cn12246`) | **`939.2 ms`** | **`35.54x` (`98.7%` efficiency!)** |
| **`qprop1e` OpenMP** (4 NUMA domains) | $N_r=2000, L=1152, 50\text{ steps}$ | 144 cores (`cn12246`) | **`362.0 ms`** | **`92.21x`** (cross-NUMA saturation >144c) |
| **`qprop1e_mpi` Hybrid (1 Node)** | $N_r=4000, L=1152, 400\text{ steps}$ (**16x larger!**) | **16 × 36 = 576c** (`cn12246`) | **`1,104.1–1,137.2 ms`** | **`470–484x` (`82–84%` eff.), `1.62–1.67 × 10^9` unk·steps/s** |
| **`qprop1e_mpi` Hybrid (2 Nodes)** | $N_r=4000, L=1152, 400\text{ steps}$ | **32 × 36 = 1,152c** (`cn[12121,12125]`) | **`1,014.6 ms`** | **`526x` vs 1c** (18 pairs/rank < 36T; 1N already saturates $L=1152$) |
| **`qprop2e_mpi` 3D+3D He (1N Smoke)** | $N_r=160, \ell_{\max}=2, L_{\max}=2, 40\text{ steps}$ | **16 × 36 = 576c** (`cn12246`) | **`45.5 ms`** | `1.14 ms/step`, `final_norm = 1.000000000000002`, $S_{\mathrm{vN}}=0.06273$ |
| **`qprop2e_mpi` 3D+3D He (1N Prod.)** | $N_r=300, 27\text{ ch}$ (**2.43M unk**), $80\text{ steps}$ | **16 × 36 = 576c** (`cn12246`) | **`965.7 ms`** | **`12.07 ms/step` (`201M` unk·steps/s)**, $V_{ee}$ aux **`8.5 KB`**, exch **`8.51e-16`** |
| **`qprop2e_mpi` 3D+3D He (2N Prod.)** | $N_r=300, 27\text{ ch}$ (**2.43M unk**), $80\text{ steps}$ | **32 × 36 = 1,152c** (`cn[12121,12125]`) | **`556.2 ms`** | **`6.95 ms/step` (`350M` unk·steps/s) → `1.74x` (`86.8%` cross-node eff.!)**, $|\Delta E|=4.0\times 10^{-15}$, $|\Delta S_{\mathrm{vN}}|=1.3\times 10^{-11}$, exch **`9.60e-16`** |
| **`qprop1e` Mode 44 (Circular)** | $N_r=1500, L=24$ (**576 $(l,m)$ ch**), $60\text{ steps}$ | **144 cores** (`cn12286`, `2458560`) | **`242.3 ms`** | **`102.7x` speedup (`71.4%` eff., `4.94x` faster than `omp_exact`)**; Rabi vs serial **`0.0`**, drift `3.01e-13` |
| **Live 1N (16r) $\to$ 2N (32r) Ckpt** | He $N_r=160$, save step 20 $\to$ resume step 40 | `/home/share` MPI-IO (`2458560`/`2458583`) | **`164.7 ms`** | **$|\Delta E|=8.88\times 10^{-16}$, $\max|\Delta N|=1.11\times 10^{-15}$, $\max|\Delta a_z|=2.98\times 10^{-19}$** |
| **16-Cycle 3D+3D He Showstopper** | $N_r=320, 27\text{ ch}$ (**2.76M unk**), 400 nm, $22{,}064\text{ steps}$ | **32 × 36 = 1,152c** (`cn[12205,12228]`, `2458813`) | **`5.71 min`** (`342.5 s`) | `Norm` $\in [0.9165, 1.000]$, $S_{\mathrm{vN}}: 0.0607\to 0.0862$ (`+42%`), exch **`1.96e-15`**, $H_{17}/H_{18}=1.6\times 10^3\times$ (`fig8`) |

> **Key Architectural Takeaway**: Pure single-process OpenMP achieves **98.7% efficiency** inside one 36-core NUMA domain (`35.54×` on 36 cores) but hits cross-NUMA barrier saturation above 144 threads (`1,740 ms` at 576 threads). Switching to our **1-rank-per-NUMA hybrid HMPI+OpenMP topology (`16 ranks × 36 threads = 576 compute cores`)** completely eliminates cross-NUMA contention and delivers **`~484×` speedup (`84%` parallel efficiency)** across the entire 608-core node.

---

## 3. Pre-Submission Runtime & Core-Hour Estimation Formulas

Use the CLI estimator [`scripts/estimate_lineshine_cost.py`](scripts/estimate_lineshine_cost.py) or the calibrated formulas below before submitting any production job (typical accuracy within $\pm 20\%$ for well-balanced `16 ranks/node × 36 threads` runs):

### 3.1 1-Electron `qprop1e_mpi`
Calibrated 1-node throughput: $R_{1e} = 1.62 \times 10^9\;\text{unknown}\cdot\text{steps}/(\text{s}\cdot\text{node})$:
$$t_{\text{wall}}(\text{s}) \approx \frac{N_r \cdot L \cdot N_t}{1.62 \times 10^9 \cdot N_{\text{nodes}} \cdot \eta(N_{\text{nodes}})}, \qquad \text{Core-Hours} = \frac{t_{\text{wall}}(\text{s})}{3600} \cdot 592 \cdot N_{\text{nodes}}.$$

### 3.2 3D+3D 2-Electron `qprop2e_mpi` (`--vee-mode low_mem`)
Calibrated 1-node 27-channel throughput: $R_{2e,\text{ref}} = 2.01 \times 10^8\;\text{unknown}\cdot\text{steps}/(\text{s}\cdot\text{node})$ at $N_{\text{chan}}=27$ (note: 1.5x faster than our pre-access workstation projection!):
$$t_{\text{wall}}(\text{s}) \approx \frac{N_{\text{chan}} \cdot N_r^2 \cdot N_t}{2.01 \times 10^8 \cdot N_{\text{nodes}} \cdot \eta(N_{\text{nodes}})} \cdot \left(0.45 + 0.55\,\frac{N_{\text{chan}}}{27}\right).$$
*(Here $\eta(N_{\text{nodes}}) \approx 1.0$ for $N_{\text{nodes}}=1$, $\approx 0.90$ for $2\text{–}4$ nodes, $\approx 0.80$ for $8\text{–}16$ nodes, and $\approx 0.72$ for $32$ nodes to conservatively account for inter-node `MPI_Alltoallv` transposes.)*

### 3.3 Quick Reference Production Cost Table

| Target Case | Parameters | Nodes (Alloc Cores) | Est. Wall Time | Est. Core-Hours |
| :--- | :--- | :---: | :---: | :---: |
| **1e Mid-IR 2000 nm HHG** | $N_r=4000, L=1152, N_t=50{,}000$ | 1 node (592c) | ~2.4 min | ~23 ch |
| **2e He 27ch 3D HHG (Pilot)** | $N_r=300, N_{\text{chan}}=27, N_t=10{,}000$ | 1 node (592c) | **~2.0 min** | **~20 ch** |
| **2e He 27ch 3D HHG (High-Res)** | $N_r=600, N_{\text{chan}}=27, N_t=20{,}000$ | 2 nodes (1,184c) | **~9.3 min** | **~183 ch** |
| **2e He 150ch 3D Production** | $N_r=1200, N_{\text{chan}}=150, N_t=44{,}000$ | 16 nodes (9,472c) | **~3.9 hr** | **~37,000 ch** |

### 3.4 Run the Interactive Cost Estimator CLI
```bash
python3 scripts/estimate_lineshine_cost.py --solver 2e --Nr 600 --nchan 27 --steps 20000 --nodes 2
python3 scripts/estimate_lineshine_cost.py --solver 1e --Nr 4000 --L 1152 --steps 50000 --nodes 1
```

---

## 4. Essential Login-Node Setup Tips (One-Time)

1. **Always wrap vendor `setvars.sh` / `conda.sh` with `set +euo pipefail ... set -euo pipefail`** in bash scripts (`HPCKit 25.2.1` references unset variables under `set -u`).
2. **Multi-node HMPI passwordless SSH on LineShine** (required once before `nn >= 2` jobs):
   ```bash
   mkdir -p ~/.ssh && chmod 700 ~/.ssh
   ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
   cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
   cat >> ~/.ssh/config <<'EOF'
   Host cn*
       StrictHostKeyChecking no
       UserKnownHostsFile /dev/null
       LogLevel ERROR
   EOF
   chmod 600 ~/.ssh/config
   ```
3. **Timestamped login-node shell prompt** (so every command logs exact wall-clock time):
   ```bash
   echo 'export PS1="[\D{%H:%M:%S} \u@\h \W]\$ "' >> ~/.bashrc
   echo 'export HISTTIMEFORMAT="%F %T "' >> ~/.bashrc
   source ~/.bashrc
   ```
