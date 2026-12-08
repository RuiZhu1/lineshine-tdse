# 深圳超算 LineShine 并行强场 TDSE 与从头双电子（2e-TDSE）研发总纲及知识转移手册

> **用途与定位**：本文档为 [`lineshine-tdse`](file:///home/marcelo-group/Desktop/lineshine-tdse) 独立子项目的**全量知识转移书（Knowledge Transfer Master Plan）**。当你未来单独以本文件夹为根目录开启一个全新的 Antigravity Project 时，新 Agent 只需阅读本文件即可 100% 恢复项目背景、导师分工、超算硬件逻辑、全部数学推导、代码结构、已验证基准数据与下一步唯一待拍板的科研选题。

---

## 1. 项目背景、导师分工与关键时间节点

### 1.1 前期往来背景（与 Prof. Marcelo F. Ciappina 的约定）
1. **两条并行的科研主线**：
   - **主线 1（论文收尾，位于上层仓库）**：《*Energy-Constrained Majorization Witnesses of Nonclassical Light with Displaced Threshold Detectors*》（Rui Zhu 与 Marcelo Ciappina，J. Phys. B 投稿版本）。上层 Git 仓库 [quantum-light-majorization](file:///home/marcelo-group/Desktop/quantum-light-majorization) 通过 GitHub 与 Overleaf 同步，已通过 `.git/info/exclude` 排除 `/lineshine-tdse/`，**严禁污染或改动上层仓库**。
   - **主线 2（本项目，即 `lineshine-tdse`）**：面向国家超级计算深圳中心（NSCCSZ）**LineShine“灵晟”二期（单计算节点 `2 × LX2 = 608` 核 ARMv8+SVE 纯 CPU，其中 `592` 计算核 + `16` 隔离系统核，Donau 多瑙调度器 + `HPCKit 25.2.1` + `HMPI 2.3.0`）** 的单电子 `Qprop` 时间演化并行化改造（Phase 1）与从头全三维耦合分波双电子时间依赖薛定谔方程（2e-TDSE）求解器原型（Phase 2）。（注：2026-12-09 已获批 1 个月免费试用额度 `80,000` 核时、`1,216` 核 = `2` 满载节点、`300 GB` 存储。）
2. **关键时间线与经费约束**：
   - **2025/2026 年 12 月 2–5 日（北京）、12 月 8–13 日（东莞）**：Marcelo 出差，返程后先对主线 1 手稿做最后润色，随后拍板主线 2 的第一篇双电子 TDSE 论文物理突破口。
   - **2027 年上半年**：必须在 **2027 H1 前用完约 100,000 RMB（10 万元）深圳超算机时经费**（按科研优惠单价 ~`0.04–0.08 RMB / core-hour` 估算，合 **`1.25 × 10^6` 至 `2.50 × 10^6` 核时**）。
   - **分工约定**：Marcelo 提供强场双电子方向的四篇核心文献并主导物理选题；Rui 负责超算行政对接（NSCCSZ 官方联络：`service@nsccsz.cn`，`0755-86513633`）并与 AI 协同完成 `Qprop` 演化引擎并行重构与双电子 TDSE 编码、验证与上机基准测试。
3. **导师指定的技术边界**：
   - 在与 AI 的分工指令及三篇 `Qprop` 参考文献中，明确只需要 **`Qprop` 的时间演化与谐波/偶极可观测量**，**无需移植 `t-SURFF` / `i-SURFV` 光电子谱后处理模块**（原版 `Qprop 2.0/3.0` 仅对 `tsurff_mpi` 的动量 $k$ 网格做了 MPI 分割，其核心 `imag_prop` 与 `real_prop` 时间演化至今严格单线程串行）。
   - 同时 Marcelo 在邮件中指出：同一套两体耦合波函数算法也可延伸至 **物质–光场量子纠缠（entanglement between matter and light）**，从而无缝并入 Rui 的量子光学学术组合。

### 1.2 核心参考文献清单
1. **D. Bauer & P. Koval**, *QPROP: A Schrödinger-solver for intense laser–atom interaction*, Comput. Phys. Commun. **174**, 396–421 (2006) —— 确立了 4 阶隐式 Numerov/Simpson 径向离散、$r=0$ Kato 尖点条件、$y=\sqrt{3}-2$ 幺正一阶导角点以及 Eq. (43) 对称分裂 Crank–Nicolson 传播子。
2. **V. Mosert & D. Bauer**, *Photoelectron spectra with Qprop and t-SURFF*, Comput. Phys. Commun. **207**, 452–463 (2016) —— 确立了线偏振 `qprop-dim = 34`（$O(N_\ell N_r N_t)$）与椭圆偏振 `qprop-dim = 44`（$O(N_\ell^2 N_r N_t)$）结构，展示了 $\lambda=2000\;\mathrm{nm}$ 长波强场需要 $L_{\max}\approx 623$（单核跑 5 小时）的计算瓶颈。
3. **V. Tulsky & D. Bauer**, *Qprop with faster calculation of photoelectron spectra*, Comput. Phys. Commun. **251**, 107098 (2020) —— 速度规范偶极加速 $\langle\ddot z(t)\rangle = -\langle\partial_z U\rangle - E_z(t)$、16 次方吸收势与 800 nm HHG 截止律验证基线。
4. **D. McSweeney, R. Marchisio, J. Rivera-Dean, P. Stammer, P. Tzallas, M. F. Ciappina, & M. Lewenstein**, *High-order harmonic generation in two-electron systems / NSDR*, J. Phys. B (2026), `10.1088/1361-6455/aec3f6` —— 提出了双电子氦原子非次序双重复合（NSDR）的 keV HHG 双平台截止律（Case I：$4.68\,U_p + I_0$；Case II：$5.53\,U_p + I_0$），并在 **Section 6 Outlook (IV)** 中明确呼吁开展从头双电子 TDSE（含 1D+1D Grobe–Eberly 关联模型与全三维径向耦合通道求解）对照验证。

---

## 2. 硬件架构问答：为什么选深圳超算 LineShine（304 核 Armv9 LX2）而非 GPU 集群？

针对你在邮件中提出的核心问题之一——**“为何此课题需要 LineShine 这样的超算，而非普通 NVIDIA GPU 数据中心？”**——现结合本研究代码实测架构给出精确物理与计算工程结论：

1. **三对角 Thomas 求解的数据依赖性 vs. 通道级大颗粒并行**：
   - `Qprop` 单电子与本项目的三维耦合双电子 ADI 求解器每步都包含海量长度为 $N_r \approx 10^3\text{–}4\times 10^3$ 的 1D 径向 **4 阶 Numerov/Simpson 隐式三对角线性方程组（Thomas 算法）**。
   - Thomas 算法内部沿 $r$ 方向存在严格的前向/后向顺序数据依赖（$d'_i = (r_i - a_i d'_{i-1}) / (b_i - a_i c'_{i-1})$），单条三对角线上包含串行复数倒数延迟，极度厌恶 GPU 的细粒度 Warp 同步与共享内存溢出。
   - 相反，LineShine 单节点配备 **304 颗高性能通用 Armv9 LX2 核心、大容量主存与高速 NUMA 内存通道**，天然适配将不同角动量通道 $\ell$（`qprop1e`）或耦合通道-坐标切片 $(\alpha, i_2)$ / $(\alpha, i_1)$（`qprop2e`）整线装入各核心私有 L1/L2 缓存的粗粒度 OpenMP + MPI 混合并行模式。
2. **双电子波函数内存墙壁（Memory Wall）**：
   - 典型三维+三维耦合通道氦原子 TDSE 波函数在强场 mid-IR 参数下需要 $N_r \approx 1200\text{–}2400$、耦合自然宇称通道数 $N_{\rm chan} \approx 150\text{–}300$，共 $N_{\rm unk} = N_{\rm chan} N_r^2 \approx 2.16\times 10^8\text{–}1.73\times 10^9$ 个复双精度未知量，双拷贝波函数内存达 **6.4 GB–51.5 GB+**，极易超出常规单卡 GPU 显存（24–80 GB）并受限于 PCIe 传输；而在 LineShine 多节点大内存 CPU 集群上，可借助多节点 MPI + NUMA 内存池无缝容纳并保持亚毫秒级邻接通信。
3. **本机多核实测揭示的两个关键 HPC 优化（已在代码中解决，对上机至关重要）**：
   - **发现 A（IEEE-754 亚正规数微码陷阱）**：在从 $1s$ 基态起步的大通道数（$L=400$）模拟中，极小激光包络与高角动量指数尾部相乘在约第 44 步产生 $10^{-308}\text{–}10^{-323}$ 的 IEEE 亚正规浮点数，在 x86-64 CPU 上触发 100–300 周期微码陷阱并导致持有特定通道块的单个线程成为 OpenMP 栅栏长尾瓶颈。我们在 [`numerov_linalg.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/numerov_linalg.hpp) 中跨平台实现了硬件 **FTZ/DAZ**（x86 设置 MXCSR `FTZ|DAZ`，Armv9 LX2 设置 `FPCR.FZ` 位）与内联复数倒数 `fast_inv_cplx` + `-fcx-limited-range`，实测将 `Nr=2000, L=400, 100 steps` 的 12 线程耗时从 `9260 ms`（含尾部 4 倍减速）压缩至 **`976 ms`**（且保持 `H(1s)` 16 位有效数字完全不变）！
   - **发现 B（核绑定策略）**：在超线程/混合架构处理器上，必须显式设置 `OMP_PROC_BIND=spread OMP_PLACES=cores`（或 LineShine SLURM 中按 NUMA 域绑定 `8 ranks/node × 38 threads/rank`），避免低并发度时将多线程挤在同一物理核心或跨 NUMA 迁移。

---

## 3. 第一阶段（Phase 1）：`qprop1e` 并行重构与物理验证总览

### 3.1 数学原理与三套可切换演化后端
源码位于 [`include/numerov_linalg.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/numerov_linalg.hpp)、[`include/qprop1e.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/qprop1e.hpp)、[`src/qprop1e_core.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/qprop1e_core.cpp) 与 [`src/main_1e.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/main_1e.cpp)。

- **四阶径向离散与尖点修正**：在等距网格 $r_n = n h$ 上使用 $M_2^{-1}\Delta_2 \approx -\frac{1}{2}\partial_r^2$ 与 $M_1^{-1}\Delta_1 \approx \partial_r$，其中 $\ell=0$ 原点按 Bauer–Koval Eq. (36) 嵌入库仑 Kato 尖点条件，一阶导数边界按 Eq. (34) 采用 $y = \sqrt{3}-2$ 保证 $(M_1^{-1}\Delta_1)^T = -M_1^{-1}\Delta_1$ 严格反对称（从而确保无吸收势时演化严格幺正）。
- **三种演化模式**：
  1. `serial`：严格复现 Bauer & Koval (2006) Eq. (43) 原始顺序扫描，作为黄金基准。
  2. `omp_exact`：**保持与原版完全相同的算符乘积顺序**，对原子径向传播子 $e^{-2i\tau H_{\rm at}}$ 按通道全并行；在圆偏/椭圆偏振 `mode 44` 中，对固定 $(\ell, \Delta m = \pm 1)$ 的 $2\ell+1$ 个互斥 $m$ 对全部 OpenMP 并行，且对每对 $(a,b)$ 的混合导数项借助酉旋转 $Q(\chi)=\frac{1}{\sqrt{2}}\begin{pmatrix}1 & 1\\ e^{i\chi} & -e^{i\chi}\end{pmatrix}$ 精确解耦为两条独立实三对角求解，实现**与串行原版 $0.00$ 机器零差异**。
  3. `parity_split`（**LineShine 扩展主引擎**）：注意到原始 `mode 34` 按 $\ell = 0 \to L-2$ 顺序更新在 $\ell$ 维存在全串行依赖（20 线程仅得 `1.35x` 加速）。我们将其按邻接奇偶校验分为全互对易的**偶数对** $(0,1),(2,3),\dots$ 与**奇数对** $(1,2),(3,4),\dots$（`mode 44` 则分为四组完全互斥奇偶梯级）：
     $$U(\Delta t) = e^{-i\tau H_{\rm odd}} e^{-i\tau H_{\rm even}} e^{-2i\tau H_{\rm at}} e^{-i\tau H_{\rm even}} e^{-i\tau H_{\rm odd}}$$
     每层全部配对均可无锁并行，且仅需跨 MPI 进程边界交换**单条长度为 $N_r$ 的边界信道 Halo**（内置 `-DUSE_MPI` 原生 `MPI_Sendrecv` 实现及单机 `--emulate-mpi` 域仿真检验模式）。

### 3.2 Phase 1 实测验证汇总（数据源自 [`results/verification_summary.json`](file:///home/marcelo-group/Desktop/lineshine-tdse/results/verification_summary.json)）

| 验证编号 | 测试物理场景 | 核心参数 | 实测关键指标与精度 | 判据结果 |
| :--- | :--- | :--- | :--- | :--- |
| **Test 1** | H(1s) 虚时间随机初态弛豫 (BK2006 Sec. 4.1) | $N_r=1000, h=0.2, \Delta\tau=0.05, 2000\text{ 步}$ | 收敛能量 `-0.5001510772159702` a.u.（文献值 `-0.5001510772159702`），绝对误差 **`0.000e+00`** a.u. | **PASS** |
| **Test 2** | Mode 34 并行等价性、4 域 Halo 仿真与时间收敛阶 | $N_r=1000, L=24$ 及 $\Delta t \in \{0.08, 0.04, 0.02\}$ | `omp_exact` vs `serial` $\max|\Delta\Psi| = \mathbf{0}$；4 域 MPI Halo 能量差 `7.94e-15`；$\Delta t$ 减半误差比 **`0.250, 0.250`**（严格 $\mathcal{O}(\Delta t^2)$） | **PASS** |
| **Test 3** | Mode 44 圆偏振共振 Rabi 振荡 (BK2006 Sec. 4.5) | $\omega=0.375, \hat E=0.003774, L=4, 26000\text{ 步}$ | $\Omega_R = 3.9759\times 10^{-3}$，最小基态布居 `4.863e-04`（近完整 $1s \to 2p_{-1}$ 反转），vs 解析解 RMS `1.79e-03`，`omp` vs `serial = 0` | **PASS** |
| **Test 4** | Mode 34 800 nm 强场梯形脉冲 HHG 截止律 | $I=10^{14}\;\mathrm{W/cm^2}, 10\text{ 周期}, N_r=1800, L=36$ | 精确复现理论截止阶数 $I_p+3.17U_p = \mathbf{21.00\,\omega_0}$，平台奇偶谐波比 **`366.1x`**，截止后跌落 **`4891x`** | **PASS** |
| **Phase-1 专项验收** | 导师 Marcelo 24 周期平顶纯奇次 HHG + 全程 `Norm(t)` + 三后端等价性（[`run_marcelo_qprop1e_validation.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/run_marcelo_qprop1e_validation.py)） | $I=7.11\times 10^{13}\;\mathrm{W/cm^2}, 4\text{--}16\text{--}4\text{ 梯形}, N_r=1800, L=36$ | 无吸收 6 周期幺正漂移 **`7.11e-12`**；24 周期吸收 `Norm(t)` 平滑维持在 **`[0.9509, 1.0000]`**；平顶 Blackman 谱中位奇偶比 **`7.31e4x`**（$H_{13}/H_{14}=\mathbf{1.36\times 10^5\times}$，零偶次峰）；`omp_exact` vs `serial` = **`0.0`**，4 域 MPI vs OpenMP = **`0.0`** | **PASS** |

（对应出版级验证图见 [fig1_phase1_qprop1e_validation.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig1_phase1_qprop1e_validation.png) 与导师专项验收图 [fig6_marcelo_qprop1e_strict_validation.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig6_marcelo_qprop1e_strict_validation.png)）

---

## 4. 第二阶段（Phase 2）：从头双电子 TDSE 求解器与关联物理验证

Phase 2 同时交付了两套互补的并行双电子求解器：

### 4.1 主力全三维耦合分波求解器 `qprop2e` / `qprop2e_mpi`（生产级多节点 MPI + 低内存 $V_{ee}$ + 断点续算）
源码位于 [`include/qprop2e.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/qprop2e.hpp)、[`src/qprop2e_core.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/qprop2e_core.cpp) 与 [`src/main_2e.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/main_2e.cpp)：
- **耦合分波表象与分布式 1D Slab 划分**：自然宇称耦合基 $|(\ell_1, \ell_2)L, M=0; S\rangle$（$\ell_1+\ell_2+L$ 为偶数），按外层径向坐标 $i_1 \in [i_{1,\text{start}}(r), i_{1,\text{end}}(r))$ 在 $P$ 个 MPI 进程间做一维条带划分（每进程仅持有 $1/P$ 波函数切片 $\Phi[\alpha, i_{1,\text{loc}}, i_2]$），使得 $r_2$ 径向扫描、$V_{ee}$ 半步与激光偶极半步**零 MPI 通信**；$r_1$ 径向扫描与跨进程交换对称化通过零动态分配的 `MPI_Alltoallv` 块转置完成。
- **$\mathcal{O}(1)$-in-$N_r$ 低内存多极 $V_{ee}$ 引擎（`--vee-mode low_mem` 默认启用）**：利用 $W^{(k)}$ 对总角动量 $L$ 严格分块对角的性质，按 $L$ 子块通过 Horner 法即时合成无量纲比值多项式 $V^{(L)}(r_1, r_2) = \frac{1}{r_>}\sum_{k=0}^{K_{\max}} (r_</r_>)^k W^{(k,L)}$，在占网格 99.9%+ 的中远区采用 Gershgorin 谱界自适应阶数 Chebyshev 展开（实时间 Bessel $J_m$ / 虚时间修正 Bessel $I_m$，截断残差 $< 2.5\times 10^{-16}$），近核刚性角点自动切换零堆分配局部 Jacobi 对角化，将辅助内存从全表模式的数十至数百 GB 压缩至 **恒定 `< 64 KB`**（如 $N_r=600, 52\text{ 通道}$ 仅占 `30.4 KB`）！
- **原子级 MPI-IO Checkpoint / Restart 与基组平滑扩展**：支持 `--save-ckpt`、`--load-ckpt`、`--ckpt-every` 与 `--max-wall-sec` 优雅超时保护；采用 `.tmp` 原子重命名与 `MPI_File_write_at_all` / `MPI_File_read_at_all` 并行读写，支持**变进程数重启**（如 4 进程保存 $\to$ 3 进程重启）、CSV 时间序列自动去重续写，以及从 $L_{\max}=0$ 基态直接零开销注入任意高 $L_{\max}>0$ 激光演化基组。
- **两项决定性的数值对称性修正（研发中发现并彻底验证）**：
  1. **对易等步长径向 ADI**：三段式 `U_r1(dt/4) U_r2(dt/2) U_r1(dt/4)` 会因 Cayley 有理近似 $\text{CN}(\Delta t/4)^2 \ne \text{CN}(\Delta t/2)$ 在高 $\ell$ 近核刚性区引入 $O(10^{-3})$ 的 $r_1\leftrightarrow r_2$ 对称破缺；由于单电子径向哈密顿量 $[H_1, H_2] = 0$ 严格对易，改为对称等步长 **`U_r1(dt/2) U_r2(dt/2)`**，不仅减少 33% 径向计算与转置开销，且使自由交换残差降至 $10^{-15}$！
  2. **联合 Cayley 激光偶极求解器**：在有限截断基 $(\ell_i \le \ell_{\max}, L \le L_{\max})$ 中，截断后的 $D_1 = \Pi\cos\theta_1\Pi$ 与 $D_2 = \Pi\cos\theta_2\Pi$ 在截断边界不对易，若拆乘 $\exp(-i\tau r_1 D_1)\exp(-i\tau r_2 D_2)$ 会在强激光下累积 $4.15\times 10^{-6}$ 的交换对称破坏；我们改用针对组合算符 $S = \frac{\tau E_z}{2}(r_1 D_1 + r_2 D_2)$ 的直接联合酉 Cayley Crank–Nicolson 恒等变换 $\Phi_{\rm new} = \bigl(2(I + i S)^{-1} - I\bigr)\Phi_{\rm old}$，在严格保幺正（漂移 `5.68e-13`）的同时将 3,491 步强场实时演化的电子交换对称残差压低至 **`3.01e-15`**！
- **双电子可观测量与分布式量子纠缠诊断**：支持双电子 Ehrenfest 偶极加速度 $\langle \ddot z_1 + \ddot z_2\rangle = -Z\langle \frac{\cos\theta_1}{r_1^2} + \frac{\cos\theta_2}{r_2^2}\rangle - 2 E_z(t)$，以及基于负载均衡循环赛广播（Tournament Broadcast）的分布式偏迹 $\rho_1 = \mathrm{tr}_2|\Psi\rangle\langle\Psi|$ 单电子线性纠缠熵 $S_{\rm lin}(t) = 1 - \mathrm{Tr}(\rho_1^2)$。

### 4.2 配套极速一维关联双电子原型 `tdse2e_1d1d`
源码位于 [`src/tdse2e_1d1d.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/tdse2e_1d1d.cpp)，对应 Marcelo 2026 *J. Phys. B* Outlook (IV) 提及的 Grobe–Eberly 关联软库仑模型：核-电子软化取 $a^2 = 0.50$（精确给出 $\text{He}^+$ 电离能 $I_1 = 2.000\;\mathrm{a.u.}$），校准电子间软化参数 $b^2 = 0.328$ 给出氦基态能量 **`-2.903628 a.u.`**（与真实氦 `-2.903724 a.u.` 仅差 `0.096 mHa`），可在单机数十秒内完成 800 nm 多周期关联双电子 HHG 光谱与同步对比 `--sae` 参考谱线。

### 4.3 Phase 2 实测验证汇总（数据源自 [`results/verification_summary.json`](file:///home/marcelo-group/Desktop/lineshine-tdse/results/verification_summary.json)）

| 验证编号 | 测试物理场景 | 实测结果与精密基准对照 | 判据结果 |
| :--- | :--- | :--- | :--- |
| **Test 5** | 双电子多极耦合张量 $W^{(k)}$ 严格解析校验 | $\max|W^{(0)} - I| = \mathbf{3.33e-16}$；对称误差 $\mathbf{0}$；理论非对角元 $(-1)^\ell/\sqrt{2\ell+1}$ 误差 $\mathbf{4.44e-16}$ | **PASS** |
| **Test 6** | 3D+3D 氦原子 $^1S^e$ 基态分波收敛（$N_r=110, \Delta r=0.11, \Delta\tau=0.005$） | $\ell_{\max}=0\,(s^2): \mathbf{-2.878446}$ a.u.（已超越 HF `-2.86168`）；$\ell_{\max}=1: \mathbf{-2.900341}$；$\ell_{\max}=2: \mathbf{-2.902689}$；$\ell_{\max}=3\,(spdf): \mathbf{-2.903282}$ a.u.（距真实 Pekeris `-2.903724` 仅差 `0.44 mHa`，纠缠熵 $S_{\rm lin}=0.01619$） | **PASS** |
| **Test 7** | 3D+3D `qprop2e` 强场 11 通道实时演化（3,491 步，无吸收势） | `omp12` vs `serial` $\max|\Delta\Psi| = \mathbf{3.23e-15}$；全周期幺正漂移 `5.68e-13`；交换对称残差 **`3.01e-15`**；$S_{\rm lin}: 0.01658 \to 0.01693$ 显著增长 | **PASS** |
| **Test 8** | 1D+1D 关联氦 vs. SAE 强场 800 nm ($E_0=0.14$) HHG 演示 | 基态 **`-2.903628 a.u.`**；纠缠熵 $0.0291 \to 0.0346$；清晰呈现高于 SAE 平台延伸至 $I_0+4.68U_p\,(175\omega_0)$ 与 $I_0+5.53U_p\,(198\omega_0)$ 的关联次级信号 | **PASS** |
| **Test 9** | `qprop2e` 低内存 $V_{ee}$ 引擎、$\mathcal{O}(1)$ 内存不变性与原生多进程 `-DUSE_MPI` 验证 | `low_mem`+4 域 MPI vs `table` 串行 $\max|\Delta\Psi| = \mathbf{1.39e-14}$；$N_r=480, 28\text{ 通道}$ 辅助内存仅 **`8,568 B`**；4 独立 OS 进程 `-DUSE_MPI` 能量差 `2.71e-14`、纠缠熵差 `2.11e-15` | **PASS** |
| **Test 10** | 原子级 MPI-IO Checkpoint 变拓扑重启（4 进程 $\to$ 3 进程）与基组扩展 | 4 进程中断保存 $\to$ 3 进程重分片续算 vs 无中断参考：能量差 **`1.91e-14`**、$S_{\rm lin}$ 差 `5.44e-15`、CSV 偶极加速度差 **`1.01e-17`**；$L_{\max}=0\to 3$ 基态扩展能量差 **`0.00e+00`** | **PASS** |
| **Test 11** | Hartree 屏蔽 SAE、2e Schmidt/$S_{\rm vN}$、区域划分及 `tdse1e_qed` 光–物质 QED 校验 | `--sae-screened` ($\sigma=0.719603$) 精确匹配 He $I_{p,1}=0.90362834$ a.u.（误差 **`3.76e-09`**）；2e 分区之和误差 `5.55e-16`，$S_{\rm vN}: 0.0831\to 0.0870$；`tdse1e_qed` 无吸收幺正误差 `2.79e-13`、OpenMP 与串行差 `0.0`，事后筛选 Wigner 负值 **`-0.3178`** | **PASS** |
| **Test 12** | 3D 梯形双色 MPI 续算、3D 分布式 Schmidt/$S_{\rm vN}$、优超判据桥接及灵晟上机脚本包 | 3D 梯形+双色 3 进程保存 $\to$ 2 进程续算：能量差 **`4.88e-15`**、$S_{\rm vN}$ 差 **`1.85e-15`**、CSV 偶极加速度差 **`1.66e-17`**；3D Schmidt 与 $S_{\rm lin}$ 吻合误差 `2.22e-15`；`tdse1e_qed` 相干态零误报（`-1.11e-16`）而 HHG 事后筛选态阈值优超超界 **`+0.3675`**；打包体积 **`96,878 B`** | **PASS** |

（对应出版级图见 [fig3_phase2_2e_helium_and_hhg.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig3_phase2_2e_helium_and_hhg.png)、[fig4_optionA_nsdr_scaling_and_sae.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig4_optionA_nsdr_scaling_and_sae.png) 与 [fig5_optionB_entanglement_and_quantum_light.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig5_optionB_entanglement_and_quantum_light.png)）

---

## 5. 本机 1–20 线程并行扩展性与 LineShine（304 核 Armv9）机时规划模型

### 5.1 本机（12 物理核 / 20 逻辑线程 Intel i7-12700，双通道内存）实测数据
源自 [`results/scaling_benchmarks.json`](file:///home/marcelo-group/Desktop/lineshine-tdse/results/scaling_benchmarks.json) 及 [fig2_parallel_scaling_and_lineshine.png](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig2_parallel_scaling_and_lineshine.png)：

| 测试套件（硬件绑定 `spread` + FTZ/DAZ） | $P=1$ | $P=2$ | $P=4$ | $P=8$ | $P=12$ | $P=16$ | $P=20$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1e Mode 34 `parity_split`** ($N_r=2000, L=400, 100\text{ 步}$) | 4795.9 ms (1.00x) | 2494.9 ms (**1.92x**, 96.1%) | 2146.5 ms (2.23x) | 1275.3 ms (3.76x) | 976.1 ms (4.91x) | 748.7 ms (6.41x) | **645.9 ms (7.43x)** |
| **1e Mode 34 `omp_exact`**（原版串行 $\ell$ 对照） | 4803.6 ms (1.00x) | — | 3935.4 ms (1.22x) | — | 3632.2 ms (1.32x) | — | 3554.0 ms (**1.35x**) |
| **1e Mode 44 `parity_split`** ($N_r=1500, L^2=576, 60\text{ 步}$) | 4925.3 ms (1.00x) | 2575.1 ms (**1.91x**, 95.6%) | 2288.3 ms (2.15x) | 1340.3 ms (3.67x) | 1063.4 ms (4.63x) | 817.1 ms (6.03x) | **686.5 ms (7.17x)** |
| **1e Mode 44 `omp_exact`**（精确复现原序） | 5008.0 ms (1.00x) | 2624.4 ms (1.91x) | 2134.1 ms (2.35x) | 1439.1 ms (3.48x) | 1094.1 ms (4.58x) | 969.9 ms (5.16x) | 922.4 ms (5.43x) |
| **2e 3D+3D `qprop2e`** ($N_r=120, 11\text{ 通道}, 60\text{ 步}$) | 1324.1 ms (1.00x) | 700.3 ms (**1.89x**, 94.5%) | 670.6 ms (1.97x) | 415.9 ms (3.18x) | 316.9 ms (4.18x) | 256.0 ms (5.17x) | **211.7 ms (6.25x)** |
| **弱扩展 1e `parity_split`** ($L = 32 P$, 至 $L=640$) | 16.87 Mupd/s (100%) | 32.03 Mupd/s (94.9%) | 38.52 Mupd/s | 61.44 Mupd/s | 79.36 Mupd/s | 102.90 Mupd/s | **122.90 Mupd/s** |

> **观察说明**：`P=2` 效率达 **94.5%–96.1%**，证明核心并行重构几无软件同步/锁开销；桌面平台 `P >= 4` 后主要受限于消费级双通道 DDR 内存带宽饱和及 4 颗降频 E-core 拖尾；在深圳 LineShine 具备高内存通道带宽的服务器节点上，预计高线程并发效率会显著更优。

### 5.2 LineShine（304 核/节点 Armv9 LX2）多节点算力与 10 万元经费预算模型
以本机单核实测双电子计算密度 `139.32 ns / (unknown · step)` 为锚点，结合保守的跨节点效率模型（单节点 304 核效率 0.72，至 64 节点平滑衰减至 0.573）与 Armv9 单核折算因子 0.85 及 $N_{\rm chan}$ 矩阵耦合修正因子（`0.45 + 0.55 * N_chan / 11`），模型估算如下（**标注为模型外推而非超算实测值**）：

1. **生产级 800 nm 3D+3D 氦原子双电子模拟**（$N_r=1200, N_{\rm chan}=150, N_t=44,000$，波函数内存 **6.44 GB**）：
   - **1 节点（304 核）**：约 `15.7 小时`（`~4,778` 核时 / 算例）；
   - **4 节点（1,216 核）**：约 `4.24 小时`（`~5,156` 核时 / 算例）；
   - **16 节点（4,864 核）**：约 `1.14 小时`（`~5,565` 核时 / 算例）。
2. **旗舰级高分辨 keV NSDR / 长波 3D+3D 氦模拟**（$N_r=2400, N_{\rm chan}=300, N_t=60,000$，波函数内存 **51.50 GB**）：
   - **16 节点（4,864 核）**：约 `24.3 小时`（`~117,978` 核时 / 算例）；
   - **32 节点（9,728 核）**：约 `12.6 小时`（`~122,562` 核时 / 算例，单任务稳妥处于常见 24h SLURM 队列限制内）。
3. **10 万元经费分配建议（1.25M–2.50M 核时）**：
   - **15%（~25 万核时）**：在 LineShine 上完成 **Phase 1 基准与 `qprop2e_mpi` 单节点 304 核及多节点真实强/弱扩展标定**（$\mathcal{O}(1)$ 低内存 $V_{ee}$ 引擎、多节点 MPI 块转置与原子级 Checkpoint/Restart 已在本地全部落地并通过验证！）。
   - **85%（~100–225 万核时）**：围绕下方 Marcelo 选定的物理突破方向执行 **10–15 组旗舰级 3D+3D 算例 + 100+ 组生产级参数扫描**，恰能充分、高质量地花完 2027 H1 经费。

---

## 6. 【待 Marcelo 拍板】第一篇双电子 TDSE 论文物理突破口（三选一决策简报）

> Phase 1 与 Phase 2 数值引擎、验证测试及超算部署脚手架**已全部就绪**；待 Marcelo 12 月中旬返校后，仅需就第一篇双电子（2e）TDSE 论文的主打物理现象做出如下三选一决策（可作为会面唯一议程）：

| 对比维度 | **选项 A（紧扣导师 2026 *J. Phys. B*）：keV NSDR 截止律与 SAE–TAE 干涉** | **选项 B（桥梁定位，直通 Rui 量子光学体系）：强场关联双电子与光–物质纠缠** | **选项 C（经典精密基准）：双色/椭偏场 NSDI“膝盖”与亚周期重碰撞** |
| :--- | :--- | :--- | :--- |
| **核心物理命题** | 直接用全三维与 1D+1D 2e-TDSE 严格检验 McSweeney–Ciappina–Lewenstein (2026) 预测的 **NSDR 双电子 HHG 新截止律 $I_0 + 4.68\,U_p$ 与 $I_0 + 5.53\,U_p$**，量化对比 SAE 与 TAE 谐波通道之间的破坏性/相长干涉与基态耗尽修正 | 以全关联双电子波函数实时提取单电子线性纠缠熵 $S_{\rm lin}(t)$、Schmidt 模态谱与双电子 HHG 关联发射特性，并将同套两体波函数演化代码推广至 **原子–高光子数压缩态/纠缠光场（Matter–Light Entanglement）** | 求解强场非次序双电离（NSDI）在 $10^{14}\text{–}10^{15}\;\mathrm{W/cm^2}$ 区的电离“膝盖（knee）”结构，以及 $\omega\text{–}2\omega$/椭偏场调控下的关联电子对动量关联与重碰撞延迟 |
| **所需代码现状与增量** | **`tdse2e_1d1d` + `qprop2e_mpi` 已 100% 具备生产能力**（低内存 $V_{ee}$、多节点 MPI 与断点续算均已就绪，可直接上机投产！） | **`qprop2e` 与 `tdse2e_1d1d` 已内置分布式 $\rho_1$ 约化密度矩阵与 $S_{\rm lin}(t)$**；光-物质耦合仅需将电子 2 通道索引重解释为 Fock 光子数模式 $n\in[0, N_{\rm ph}]$ 即可复用 ADI/Cayley 核心！ | 需将当前 `qprop2e` ($M=0$ 线偏振) 按 `qprop1e mode 44` 范式扩展至含非零 $M$ 的广义双电子角向基以支持椭偏激光，外加两体连续态区域分割投影算符 |
| **学术价值与协同效应** | **最稳健直接的高影响文章**：精准回应导师 2026 *J. Phys. B* Section 6 Outlook (IV) 亲手留下的核心开放问题，易于与 Lewenstein / Tzallas 团队联合署名冲高影响期刊 | **最具原创性与交叉壁垒**：与 Marcelo 邮件中明确提到的 *"apply the same algorithm to entanglement between matter and light to incorporate into your portfolio"* 完全吻合，串联量子光学与阿秒物理两条线 | 物理图像扎实、超算需求刚性极强，但早期文献已有不少 1D/3D 研究，突围创新点更依赖精细新构型激光波形 |
| **机时与周期匹配度** | **100% 契合 2027 H1 消耗节奏**：先 1D+1D 扫参筛选，再投产 10–20 个高分辨 3D+3D 算例验证关键 keV 平台区 | **轻量先发、快速出图，大算例随后拓展**：先于单节点/少量节点完成纠缠动力学与光子-物质关联演化，同步推进第二篇 | 前期椭圆偏振扩展与双电子动量谱测试耗时较长，需尽早启动 MPI 升级 |
| **综合推荐优先级** | **第一推荐（首篇主打验证论文）** | **并列第一 / 最佳第二篇姊妹篇（亦可直接作为首篇差异化切入）** | 第二阶段跟进 |

### 6.2 【已率先落地】选项 A + 选项 B 联合先导研究与量子光学新引擎（最新进展）
在 Rui 拍板“**选项 A 和选项 B 一起推进**”后，团队已完成代码扩展、全套 12 项自动验证及三大联合计算战役（完整通俗图解版讲义 + 给 Marcelo 的英文执行摘要及 2027 H1 LineShine ~155 万核时预算矩阵详见 [**`OPTION_A_AND_B_STUDY_REPORT.md`**](file:///home/marcelo-group/Desktop/lineshine-tdse/OPTION_A_AND_B_STUDY_REPORT.md)）：

1. **选项 A 成果（[`fig4_optionA_nsdr_scaling_and_sae.png`](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig4_optionA_nsdr_scaling_and_sae.png)）**：
   - 在 `tdse2e_1d1d` 中构建严格单势阱 **Hartree 屏蔽 SAE 对照基准**（`--sae-screened`，$\sigma = 0.719605\;\mathrm{a.u.}$ 精确对齐中性氦 $I_{p,1}=0.90362834\;\mathrm{a.u.}$），并在 $\lambda=800\;\mathrm{nm}$、$E_0\in\{0.10,0.12,0.14,0.16\}\;\mathrm{a.u.}$ 四档强度下系统验证：在超越 SAE 截止区 $[I_{p,1}+3.5U_p,\, I_0+5.8U_p]$ 内，真实双电子 HHG 功率稳定增强 **`7.47x–9.21x`**，高频延伸与 McSweeney *et al.* (2026) NSDR 理论双截止律（$I_0+4.68U_p$ 与 $I_0+5.53U_p$）精准吻合。
   - 在 **全三维 3D+3D `qprop2e` 27 通道**（$N_r=140, \Delta r=0.16, \ell_{\max}=3, L_{\max}=4$）完成 5 周期氦原子强场锚点模拟：基态 $-2.906705\;\mathrm{a.u.}$，低内存 $V_{ee}$ 辅助内存恒定为 **`8,568 B`**，交换对称残差 **`1.08e-15`**，$S_{\rm lin}$ 从 `0.01639` 增至 **`0.02870`**。同时已为 `qprop2e` / `qprop2e_mpi` 补齐 **`--pulse trapezoid --ramp` 梯形平顶/双色激光脉冲（含断点包络校验）** 与 **分布式 3D Schmidt 谱/$S_{\rm vN}$**，全面适配灵晟超算正式三维平台扫描。
2. **选项 B 成果（[`fig5_optionB_entanglement_and_quantum_light.png`](file:///home/marcelo-group/Desktop/lineshine-tdse/figures/fig5_optionB_entanglement_and_quantum_light.png)）**：
   - **B1（双电子亚周期纠缠动力学）**：新增子空间迭代 Schmidt 谱分解与空间区域划分（$P_{BB}, P_{BI}, P_{II}$），在 $E_0=0.14\;\mathrm{a.u.}$ 下测得 $S_{\rm vN}(t)$ 在半周期回撞瞬间同步飙升至 `0.1147`，与双连续态尖峰 $P_{II}(t)$（峰值 `2.72e-4`）严丝合缝咬合。
   - **B2（从头物质–光场 QED 求解器 [`src/tdse1e_qed.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/tdse1e_qed.cpp) 与优超判据联动）**：建成 `bin/tdse1e_qed`，在 `he_sae` 原子 $Q=3\dots 43$ 谐波全谱扫描中，发现注入**压缩真空态（$r=0.6$）**可使光–物质冯·诺依曼纠缠 $S_{\rm vN}^{\rm ML}$ 暴涨 **`10^6–10^7` 倍**（峰值在 $Q=13$ 达 **`0.0350`**）并在 $Q=11$ 刻出显著 Mandel $Q_M$ 吸收深坑（`1.811 -> 0.963`）；同时对事后筛选的 $Q=15$ 谐波发射态重建二维相空间 Wigner 函数并接入 [`analyze_qed_majorization.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/analyze_qed_majorization.py)，实测 **`W_min = -0.3146 < 0`** 且**能量受限位移阈值探测器优超超界 `+0.3630`**（[`optionB_majorization_Q15.json`](file:///home/marcelo-group/Desktop/lineshine-tdse/results/optionB_majorization_Q15.json)），实现主线 1 与主线 2 物理判据闭环。

---

## 7. 新开 Antigravity Project 知识转移与快速上手指南

当后续开启以本目录为根目录的新 Antigravity 项目时，按以下顺序操作即可零摩擦接管：

### 7.1 代码与目录地图
- [`README.md`](file:///home/marcelo-group/Desktop/lineshine-tdse/README.md)：项目快速入门、目录结构总览与一键编译/测试/超算 SLURM 命令入口。
- [`OPTION_A_AND_B_STUDY_REPORT.md`](file:///home/marcelo-group/Desktop/lineshine-tdse/OPTION_A_AND_B_STUDY_REPORT.md)：选项 A + B 成果总报告（含 Rui 的零基础中文图解讲义 + 给 Marcelo 的英文执行简报与 LineShine 机时分配方案）。
- [`include/numerov_linalg.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/numerov_linalg.hpp)：4 阶 Numerov/Simpson 径向算符、Kato 尖点修正、硬件 FTZ/DAZ、`fast_inv_cplx`、Wigner-$3j$/Clebsch–Gordan/Gaunt 符号、Jacobi 及 Hermitian 本征分解（`hermitian_eigenvalues_desc`）。
- [`include/qprop1e.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/qprop1e.hpp)、[`src/qprop1e_core.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/qprop1e_core.cpp)、[`src/main_1e.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/main_1e.cpp)：Phase 1 单电子并行引擎（`serial` / `omp_exact` / `parity_split` + MPI Halo 接口）。
- [`include/qprop2e.hpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/include/qprop2e.hpp)、[`src/qprop2e_core.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/qprop2e_core.cpp)、[`src/main_2e.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/main_2e.cpp)：Phase 2 3D+3D 耦合分波双电子 TDSE 求解器（含 `--pulse trapezoid`/双色脉冲、分布式 Schmidt/$S_{\rm vN}$ 与 `--core-radius` 空间分区输出）。
- [`src/tdse2e_1d1d.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/tdse2e_1d1d.cpp)：Phase 2 1D+1D 关联氦（$b^2=0.328$）、Hartree 屏蔽 SAE 对照（`--sae-screened`）及 Schmidt/$S_{\rm vN}$ 分析器。
- [`src/tdse1e_qed.cpp`](file:///home/marcelo-group/Desktop/lineshine-tdse/src/tdse1e_qed.cpp) 与 [`scripts/analyze_qed_majorization.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/analyze_qed_majorization.py)：Option B 从头电子–Fock 光子 QED TDSE、二维 Laguerre Wigner 成像与能量受限优超判据分析器。
- [`tests/run_verification_suite.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/tests/run_verification_suite.py) 与 [`tests/mock_mpi/mpi.h`](file:///home/marcelo-group/Desktop/lineshine-tdse/tests/mock_mpi/mpi.h)：全部 12 项自动化物理、多进程 `-DUSE_MPI`、Checkpoint 断点续算、3D Schmidt、QED/Wigner 与优超判据验证套件。
- [`scripts/run_benchmarks.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/run_benchmarks.py)、[`scripts/generate_figures.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/generate_figures.py)、[`scripts/run_option_ab_study.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/run_option_ab_study.py)、[`scripts/generate_option_ab_figures.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/generate_option_ab_figures.py)：性能扩展标定、选项 A+B 联合仿真战役与五张出版级图表（`fig1–fig5`）生成器。
- [`scripts/package_for_lineshine.sh`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/package_for_lineshine.sh)、[`scripts/lineshine_preflight.sh`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/lineshine_preflight.sh)、[`scripts/lineshine_build.sh`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/lineshine_build.sh)、[`scripts/lineshine_donau_marcelo_qprop1e.sh`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/lineshine_donau_marcelo_qprop1e.sh)、[`scripts/lineshine_donau_trial_1216c.sh`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/lineshine_donau_trial_1216c.sh)、[`scripts/run_marcelo_qprop1e_validation.py`](file:///home/marcelo-group/Desktop/lineshine-tdse/scripts/run_marcelo_qprop1e_validation.py)：深圳超算灵晟（LineShine）离线打包（严格排除 `.env*`/密钥）、登录节点体检、HPCKit 25.2.1 交叉目标编译（`-march=armv8-a+sve`）、Donau（`#DSUB` + `isolcpu` 核隔离安全 `rankfile`）1–2 节点（608–1,216 核）验证与扩展启动全套脚本，以及导师 Marcelo Phase-1 纯奇次谐波/`Norm(t)`/串并行等价性专项验收脚本（旧版 SLURM 参考模板 `lineshine_slurm_304core.sh` / `lineshine_trial_scaling_1216c.sh` 保留备查）。

### 7.2 常用一键命令（须严格单条顺序执行以适配 14 GiB 本机内存）
```bash
# 1. 本地编译（g++ + OpenMP + FTZ/DAZ + -fcx-limited-range，含 qprop1e/qprop2e/tdse2e_1d1d/tdse1e_qed）
make clean && make all

# 2. 运行全部 12 项物理、MPI、断点续算、3D Schmidt、QED 与优超验证测试
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python tests/run_verification_suite.py

# 3. 运行 1..20 线程强/弱扩展测试与 fig1-fig3
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python scripts/run_benchmarks.py
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python scripts/generate_figures.py

# 4. 重跑选项 A + B 联合仿真与 fig4-fig5
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python scripts/run_option_ab_study.py
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python scripts/generate_option_ab_figures.py

# 5. 运行导师 Marcelo Phase-1 严格 Qprop 1e 验收（24 周期纯奇次谐波 + Norm(t) + 串并行/4-MPI 等价性 -> fig6）
/home/marcelo-group/miniconda3/envs/quantumcomputing/bin/python scripts/run_marcelo_qprop1e_validation.py --threads 12

# 6. 深圳超算灵晟（LineShine，Donau 调度器 + 608 核 2xLX2 节点）离线打包、登录体检、编译与 1-2 节点试用提交
bash scripts/package_for_lineshine.sh
# （连接天融信 Topsec VPN gmvpn.nsccsz.cn:44443，加载仓库外 ~/.config/lineshine/.env 并 scp 上传解压后，在灵晟登录节点执行：）
dlogin && dqueue
bash scripts/lineshine_preflight.sh
bash scripts/lineshine_build.sh
bash scripts/lineshine_donau_trial_1216c.sh --submit-marcelo <YOUR_QUEUE>
bash scripts/lineshine_donau_trial_1216c.sh --submit-scaling <YOUR_QUEUE>
```

### 7.3 LineShine 上机落地清单（已完全对齐《二期灵晟用户手册 v1.0》官方规范）
1. **凭证隔离与离线打包**：将超算登录信息存于仓库外 `~/.config/lineshine/.env`（`chmod 600`），项目 `.gitignore` 与 `package_for_lineshine.sh` 已双保险屏蔽 `.env*`/`*.pem`/`*.key`；本地打包生成约 `108 KB` 干净源码包，连上天融信 Topsec VPN（Linux 官方客户端，`gmvpn.nsccsz.cn:44443`）后 `scp` 至登录节点（`10.39.0.1`–`10.39.0.8`）。
2. **Donau 登录与 LX2 目标编译**：在鲲鹏-920 登录节点先执行 `dlogin` 获取 Donau CLI 令牌并用 `dqueue` 查队列名；执行 `bash scripts/lineshine_build.sh` 自动加载 `/work_ssd/software/HPCKit/25.2.1/setvars.sh`（BiSheng `clang++` + `HMPI 2.3.0`）并以 `-march=armv8-a+sve` 针对 LX2 计算节点编译（避免 `-mcpu=native` 落回登录节点指令集）。
3. **规避 `isolcpu` 2.6% 算力陷阱 & Phase-1 先行验收**：灵晟每个 608 核节点含 `592` 计算核 + `16` 隔离系统核（`37, 75, ..., 607`）。`lineshine_donau_marcelo_qprop1e.sh` 与 `lineshine_donau_trial_1216c.sh` 已内置 `taskset` 纯计算核掩码与官方手册第 39 页 HMPI `rankfile`（`16 ranks/node × 36 threads = 576` 计算核/节点，2 节点 = `1,152` 计算核 / `1,216` 分配核）。先跑 `--submit-marcelo <QUEUE>` 拿下 Phase-1 实机验收（纯奇次 HHG + `Norm(t)` + 1–576 核扩展）向导师交卷，再无缝转入 `--submit-scaling <QUEUE>` 及 3D+3D 双电子 `qprop2e_mpi` 生产计算！
