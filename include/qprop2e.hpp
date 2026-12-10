#pragma once

#include "numerov_linalg.hpp"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace lineshine {

enum class VeeMode {
  LOW_MEM = 0,     // O(1)-in-Nr block-L Horner + Gershgorin-Chebyshev / local Jacobi (production default)
  FULL_TABLE = 1   // Precomputed per-grid-point L-block eigendecomposition (small-Nr reference)
};

inline const char* to_string(VeeMode m) {
  switch (m) {
    case VeeMode::LOW_MEM: return "low_mem";
    case VeeMode::FULL_TABLE: return "table";
  }
  return "low_mem";
}

enum class DipoleMode {
  SPARSE_CHEB = 0, // O(N_chan) sparse CSR Chebyshev exact exp(-i dt/2 Ez (r1 D1 + r2 D2)) (production default)
  DENSE_CN = 1     // Legacy O(N_chan^3) dense Cayley Crank-Nicolson (regression reference)
};

inline const char* to_string(DipoleMode m) {
  switch (m) {
    case DipoleMode::SPARSE_CHEB: return "sparse_cheb";
    case DipoleMode::DENSE_CN: return "dense_cn";
  }
  return "sparse_cheb";
}

enum class RadialMode {
  SYM_1TRANS = 0, // Exact exchange-symmetry single-transpose ADI (cuts MPI_Alltoallv by 50%, default)
  TWO_TRANS = 1   // Legacy two-transpose ADI (regression reference)
};

inline const char* to_string(RadialMode m) {
  switch (m) {
    case RadialMode::SYM_1TRANS: return "sym_1trans";
    case RadialMode::TWO_TRANS: return "two_trans";
  }
  return "sym_1trans";
}

enum class Pulse2e : int {
  SIN2 = 0,
  TRAPEZOID = 1,
};

inline const char* to_string(Pulse2e p) {
  return (p == Pulse2e::TRAPEZOID) ? "trapezoid" : "sin2";
}

struct Channel2e {
  int l1 = 0;
  int l2 = 0;
  int L = 0;
};

struct LBlock2e {
  int L = 0;
  std::size_t offset = 0;
  std::size_t size = 0;
};

/// Thread-safe shared-memory collective hub for local multi-rank MPI emulation (--emulate-mpi R).
struct SharedMpiHub {
  int size = 1;
  std::mutex mtx;
  std::condition_variable cv;
  int arrived = 0;
  std::uint64_t gen = 0;

  std::vector<double> reduce_buf;
  std::vector<const void*> ptrs_a;
  std::vector<const std::size_t*> ptrs_b;
  const void* bcast_src = nullptr;

  explicit SharedMpiHub(int n_ranks)
      : size(n_ranks),
        ptrs_a(static_cast<std::size_t>(std::max(1, n_ranks)), nullptr),
        ptrs_b(static_cast<std::size_t>(std::max(1, n_ranks)), nullptr) {}

  void barrier() {
    if (size <= 1) return;
    std::unique_lock<std::mutex> lk(mtx);
    const std::uint64_t my_gen = gen;
    if (++arrived == size) {
      arrived = 0;
      ++gen;
      cv.notify_all();
    } else {
      cv.wait(lk, [&] { return gen != my_gen; });
    }
  }
};

/// Unified communicator abstraction supporting single-process, native MPI (-DUSE_MPI),
/// and multi-rank distributed-memory thread emulation (--emulate-mpi R).
struct Comm2e {
  int rank = 0;
  int size = 1;
  SharedMpiHub* hub = nullptr;
#ifdef USE_MPI
  MPI_Comm mpi_comm = MPI_COMM_WORLD;
  bool use_native_mpi = false;
#endif

  static Comm2e world_or_self();

  void barrier() const;
  void allreduce_sum(double* data, int count) const;
  void allreduce_max(double* data, int count) const;
  void bcast_bytes(void* data, std::size_t nbytes, int root) const;
  void alltoallv_cplx(const cplx* sendbuf, const std::size_t* sendcounts,
                      const std::size_t* sdispls, cplx* recvbuf,
                      const std::size_t* recvcounts,
                      const std::size_t* rdispls) const;
};

struct CheckpointMeta {
  std::uint64_t completed_imag_steps = 0;
  std::uint64_t completed_real_steps = 0;
  double current_time = 0.0;
  double imag_final_energy = 0.0;
  double max_unitarity_drift = 0.0;
  int saved_lmax = 0;
  int saved_Lmax = 0;
  std::size_t saved_n_chan = 0;
  bool has_phi0 = false;
  int saved_pulse = 0;
  bool has_pulse_meta = false;
  double saved_n_ramp = 1.0;
};

struct Qprop2eConfig {
  std::size_t Nr = 100;         // radial points per electron: r_i = (i+1)*dr
  double dr = 0.15;             // radial grid spacing h
  double Z = 2.0;               // nuclear charge (2.0 for Helium)
  int S = 0;                    // total spin (0 = singlet, 1 = triplet)
  int lmax = 2;                 // max individual orbital angular momentum l1, l2
  int Lmax = 0;                 // max total angular momentum L (0 for imag ground state, >=1 for laser)
  int Kmax = -1;                // max multipole order (-1 => 2*lmax)

  double imag_width = 0.0;      // absorber width at outer edge (0 => unitary)
  double imag_vmax = 50.0;
  int imag_order = 16;          // polynomial CAP order (16=legacy, 4=smooth low-reflection)

  // Laser field (length gauge (z1 + z2) * Ez(t))
  Pulse2e pulse = Pulse2e::SIN2;
  double omega = 0.05695419;
  double E0 = 0.0;              // peak electric field
  double n_cycles = 4.0;
  double n_ramp = 1.0;          // ramp duration in primary cycles (for trapezoid pulse)
  double cep = 0.0;
  double omega2 = 0.0;          // optional second-color angular frequency
  double E02 = 0.0;             // optional second-color electric field amplitude
  double cep2 = 0.0;            // optional second-color phase
  double dt = 0.05;

  std::size_t imag_steps = 0;
  double imag_dt = 0.025;
  int num_threads = 1;

  // Production upgrades: low-memory V_ee engine, sparse CSR dipole, correlation switch, checkpointing
  VeeMode vee_mode = VeeMode::LOW_MEM;
  double vee_scale = 1.0;       // 1.0 = full e-e correlation, 0.0 = uncorrelated independent electrons
  DipoleMode dipole_mode = DipoleMode::SPARSE_CHEB;
  RadialMode radial_mode = RadialMode::SYM_1TRANS;
  std::string save_ckpt_path;
  std::size_t ckpt_every = 0;
  double max_wall_sec = 0.0;
  double core_radius = 5.0;
  int schmidt_k = 24;
  std::size_t ent_every = 4;    // compute RDM purity/S_lin every N trace samples (0 = endpoints only)
  std::size_t vn_every = 0;
};

struct Qprop2eSample {
  double t = 0.0;
  double ez = 0.0;
  double norm = 1.0;
  double energy = 0.0;
  double p_init = 1.0;
  double exch_residual = 0.0;   // max |Phi - (-1)^... P_exch Phi|
  double dip_z = 0.0;           // <z1 + z2>
  double acc_z = 0.0;           // Ehrenfest <-Z(cos1/r1^2 + cos2/r2^2)> - 2*Ez(t)
  double purity = -1.0;         // Tr(rho_1^2) of single-electron RDM (-1 if skipped on sample)
  double s_lin = -1.0;          // 1 - Tr(rho_1^2) linear entanglement entropy (-1 if skipped)
  double s_vn = -1.0;           // -Tr(rho_1 ln rho_1) von Neumann entropy (-1 if skipped)
  double p_bb = 0.0;            // r1 <= Rc && r2 <= Rc
  double p_bi = 0.0;            // single electron > Rc
  double p_ii = 0.0;            // r1 > Rc && r2 > Rc
};

struct Qprop2eResult {
  double imag_final_energy = 0.0;
  double imag_wall_ms = 0.0;
  double real_wall_ms = 0.0;
  double final_norm = 1.0;
  double final_energy = 0.0;
  double final_exch_residual = 0.0;
  double max_unitarity_drift = 0.0;
  double final_s_lin = 0.0;
  double final_s_vn = 0.0;
  double final_k_eff = 1.0;
  double final_p_bb = 0.0;
  double final_p_bi = 0.0;
  double final_p_ii = 0.0;
  std::size_t real_steps = 0;
  std::size_t start_step = 0;
  std::size_t completed_steps = 0;
  bool stopped_early = false;
  std::size_t vee_aux_bytes = 0;
  std::size_t local_wavefunc_bytes = 0;
  // Per-phase profiling breakdown (ms) during real-time propagation
  double wall_vee_ms = 0.0;
  double wall_dipole_ms = 0.0;
  double wall_r1_ms = 0.0;
  double wall_r2_ms = 0.0;
  double wall_transpose_ms = 0.0;
  std::vector<Qprop2eSample> trace;
};

class Qprop2eSolver {
 public:
  explicit Qprop2eSolver(const Qprop2eConfig& cfg);
  Qprop2eSolver(const Qprop2eConfig& cfg, const Comm2e& comm);

  const Comm2e& comm() const { return comm_; }
  std::size_t num_channels() const { return channels_.size(); }
  const std::vector<Channel2e>& channels() const { return channels_; }
  const std::vector<LBlock2e>& l_blocks() const { return l_blocks_; }

  std::size_t i1_start() const { return i1_start_; }
  std::size_t local_Nr() const { return local_Nr_; }
  std::size_t local_unknowns() const { return channels_.size() * local_Nr_ * cfg_.Nr; }
  std::size_t total_unknowns() const { return channels_.size() * cfg_.Nr * cfg_.Nr; }
  std::size_t vee_aux_bytes() const;
  std::size_t local_wavefunc_bytes() const;

  /// Initialize singlet/triplet hydrogenic trial wavefunction on the local i1 slab
  void init_helium_trial(double Z_eff = 1.6875);
  double norm() const;
  double normalize();
  void symmetrize();
  double exchange_symmetry_residual() const;

  void snapshot_initial_state() { phi0_ = phi_; }
  bool has_initial_snapshot() const { return phi0_.size() == phi_.size() && !phi_.empty(); }

  /// Atomic binary checkpoint save & load (supports arbitrary MPI rank count & L-basis expansion).
  void save_checkpoint(const std::string& path, const CheckpointMeta& meta) const;
  CheckpointMeta load_checkpoint(const std::string& path);

  /// Compute field-free total 2e energy <Psi | T1 + T2 + V_n1 + V_n2 + V_cent + V_ee | Psi> / <Psi | Psi>.
  double field_free_energy() const;

  /// Run imaginary-time ADI relaxation toward lowest symmetry-allowed eigenstate.
  double run_imaginary_time(std::size_t steps, double imag_dt);

  /// Evaluate sin^2 electric field E_z(t) at time t.
  double eval_ez(double t) const;

  /// Single symmetric 2D ADI Strang propagation step [t, t + dt].
  void step_real_time(double t, double dt);

  /// Full real-time propagation with observable sampling, optional restart offset, and periodic checkpointing.
  Qprop2eResult run_real_time(std::size_t explicit_steps = 0,
                              std::size_t sample_every = 1,
                              std::size_t start_step = 0,
                              double init_max_drift = 0.0,
                              double imag_energy_for_ckpt = 0.0);

  /// Measure 2e observables including single-electron RDM purity / linear entropy across MPI ranks.
  Qprop2eSample measure(double t, bool with_entanglement = true) const;

  /// Distributed subspace-iteration extraction of single-electron RDM eigenvalues across all m1 blocks.
  void compute_schmidt_spectrum(int k_per_m,
                                std::vector<double>& out_lambdas,
                                double& out_svn,
                                double& out_slin_from_schmidt) const;

  /// Compute MPI-reduced per-channel populations (norm in each coupled channel).
  std::vector<double> channel_populations() const;

  /// Dump |Phi_{0,0,0}(r1, r2)|^2 matrix to CSV on rank 0 (gathering channel 0 across MPI ranks).
  void dump_s0_pdf_csv(const std::string& path) const;

  const std::vector<cplx>& data() const { return phi_; }
  std::vector<cplx>& data() { return phi_; }
  const std::vector<cplx>& initial_data() const { return phi0_; }
  std::vector<cplx>& initial_data() { return phi0_; }

  /// Access W^(k) multipole matrix for verification (size n_chan * n_chan row-major).
  const std::vector<double>& multipole_matrix(int k) const { return W_k_.at(static_cast<std::size_t>(k)); }

  void diff_against(const Qprop2eSolver& other, double& max_abs, double& l2_rel) const;

  /// Compare this (possibly distributed) solver's slab against a full single-rank reference solver.
  void diff_against_full_reference(const Qprop2eSolver& full_ref, double& max_abs, double& l2_rel) const;

 private:
  struct VeeThreadScratch {
    std::vector<double> H;
    std::vector<double> Htilde;
    std::vector<double> evals;
    std::vector<double> Q;
    std::vector<cplx> t_prev;
    std::vector<cplx> t_curr;
    std::vector<cplx> t_next;
    std::vector<cplx> acc;
  };

  void setup_domain_partition();
  void build_channels();
  void precompute_multipole_and_dipole();
  void precompute_vee_tables();
  void transpose_slab(const std::vector<cplx>& src, std::vector<cplx>& dst) const;
  void eval_block_vee_matrix(std::size_t blk_idx, std::size_t i1, std::size_t i2, double* out_V) const;
  void apply_vee_half(bool imag_time, double dt_half);
  void apply_dipole_half(double ez, double dt_half);
  void apply_radial_r1_sweep(cplx alpha);
  void apply_radial_r2_sweep(cplx alpha);
  void apply_radial_r1r2_symmetric(cplx alpha);
  void build_m1_slab_matrix(int m1,
                            std::size_t& nl1_act,
                            std::size_t& nl2_act,
                            std::vector<cplx>& M_loc) const;

  Qprop2eConfig cfg_;
  Comm2e comm_;

  // 1D slab partition of outer radial coordinate i1 across MPI ranks
  std::vector<std::size_t> rank_i1_start_;
  std::vector<std::size_t> rank_local_Nr_;
  std::size_t i1_start_ = 0;
  std::size_t local_Nr_ = 0;

  std::vector<Channel2e> channels_;
  std::vector<LBlock2e> l_blocks_;
  std::size_t max_block_size_ = 1;
  std::vector<int> swap_idx_;
  std::vector<double> swap_sign_;

  int Kmax_ = 0;
  std::vector<std::vector<double>> W_k_; // [k][a * n_chan + b] (kept for multipole verification & full API)
  // Compact L-block multipole tensors: block_wk_[b][(k * nL + p) * nL + q]
  std::vector<std::vector<double>> block_wk_;

  // Dipole matrices D1 (e1) and D2 (e2) and merged sparse CSR representation for O(N_chan) Chebyshev
  std::vector<double> D1_;
  std::vector<double> D2_;
  std::vector<std::size_t> dip_row_ptr_;
  std::vector<std::size_t> dip_col_idx_;
  std::vector<double> dip_d1_val_;
  std::vector<double> dip_d2_val_;
  mutable std::vector<std::vector<double>> dip_bessel_tbl_;

  // Real-time phase profiling accumulators (ms)
  mutable double prof_vee_ms_ = 0.0;
  mutable double prof_dipole_ms_ = 0.0;
  mutable double prof_r1_ms_ = 0.0;
  mutable double prof_r2_ms_ = 0.0;
  mutable double prof_transpose_ms_ = 0.0;

  // Optional FULL_TABLE storage (allocated ONLY when cfg_.vee_mode == VeeMode::FULL_TABLE):
  // Stored per local grid point idx in [0, local_Nr_ * Nr) and per L-block!
  std::vector<std::size_t> table_blk_q_off_;
  std::vector<std::size_t> table_blk_e_off_;
  std::size_t table_q_stride_ = 0;
  std::size_t table_e_stride_ = 0;
  std::vector<double> vee_Q_;
  std::vector<double> vee_eval_;

  // Radial 1e potentials per orbital l (0..lmax): pot1e_real_[l * Nr + i]
  std::vector<double> pot1e_real_;
  std::vector<double> pot1e_imag_;

  // Local slab layout: phi_[ (alpha * local_Nr_ + i1_loc) * Nr + i2 ]
  std::vector<cplx> phi_;
  std::vector<cplx> phi0_;
  // Scratch transpose slab: phi_T_[ (alpha * local_Nr_ + i2_loc) * Nr + i1 ]
  mutable std::vector<cplx> phi_T_;
  // Auxiliary MPI pack/unpack buffer (allocated only when comm_.size > 1)
  mutable std::vector<cplx> mpi_scratch_;
  mutable std::vector<TridiagScratch> scr_pool_;
  mutable std::vector<std::vector<cplx>> vec_pool_;
  mutable std::vector<VeeThreadScratch> vee_pool_;
};

} // namespace lineshine
