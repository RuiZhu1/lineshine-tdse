#pragma once

#include "numerov_linalg.hpp"

#include <string>
#include <vector>

namespace lineshine {

struct Channel2e {
  int l1 = 0;
  int l2 = 0;
  int L = 0;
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

  // Laser field (length gauge (z1 + z2) * Ez(t))
  double omega = 0.05695419;
  double E0 = 0.0;              // peak electric field
  double n_cycles = 4.0;
  double cep = 0.0;
  double dt = 0.05;

  std::size_t imag_steps = 0;
  double imag_dt = 0.025;
  int num_threads = 1;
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
  std::size_t real_steps = 0;
  std::vector<Qprop2eSample> trace;
};

class Qprop2eSolver {
 public:
  explicit Qprop2eSolver(const Qprop2eConfig& cfg);

  std::size_t num_channels() const { return channels_.size(); }
  const std::vector<Channel2e>& channels() const { return channels_; }
  std::size_t total_unknowns() const { return channels_.size() * cfg_.Nr * cfg_.Nr; }

  /// Initialize singlet hydrogenic trial wavefunction exp(-Z_eff*(r1+r2))*r1*r2 in (0,0,0) channel
  void init_helium_trial(double Z_eff = 1.6875);
  double norm() const;
  double normalize();
  void symmetrize();
  double exchange_symmetry_residual() const;

  void snapshot_initial_state() { phi0_ = phi_; }

  /// Compute field-free total 2e energy <Psi | T1 + T2 + V_n1 + V_n2 + V_cent + V_ee | Psi> / <Psi | Psi>.
  double field_free_energy() const;

  /// Run imaginary-time ADI relaxation toward lowest symmetry-allowed eigenstate.
  double run_imaginary_time(std::size_t steps, double imag_dt);

  /// Evaluate sin^2 electric field E_z(t) at time t.
  double eval_ez(double t) const;

  /// Single symmetric 2D ADI Strang propagation step [t, t + dt].
  void step_real_time(double t, double dt);

  /// Full real-time propagation with observable sampling.
  Qprop2eResult run_real_time(std::size_t explicit_steps = 0, std::size_t sample_every = 1);

  /// Measure 2e observables including single-electron RDM purity / linear entropy.
  Qprop2eSample measure(double t, bool with_entanglement = true) const;

  const std::vector<cplx>& data() const { return phi_; }
  std::vector<cplx>& data() { return phi_; }

  /// Access W^(k) multipole matrix for verification (size n_chan * n_chan row-major).
  const std::vector<double>& multipole_matrix(int k) const { return W_k_.at(static_cast<std::size_t>(k)); }

  void diff_against(const Qprop2eSolver& other, double& max_abs, double& l2_rel) const;

 private:
  void build_channels();
  void precompute_multipole_and_dipole();
  void precompute_vee_eigendecomp();
  void apply_vee_half(bool imag_time, double dt_half);
  void apply_dipole_half(double ez, double dt_half);
  void apply_radial_r1_sweep(cplx alpha);
  void apply_radial_r2_sweep(cplx alpha);

  Qprop2eConfig cfg_;
  std::vector<Channel2e> channels_;
  std::vector<int> swap_idx_;
  std::vector<double> swap_sign_;

  int Kmax_ = 0;
  std::vector<std::vector<double>> W_k_; // [k][a * n_chan + b]

  // Dipole matrices D1 (e1) and D2 (e2) and their orthogonal eigendecompositions Q * diag(lam) * Q^T
  std::vector<double> D1_;
  std::vector<double> D2_;
  std::vector<double> D1_Q_, D1_eval_;
  std::vector<double> D2_Q_, D2_eval_;

  // Upper triangle (i1 <= i2) precomputed V_ee eigendecomposition: Q and evals per pair index
  // pair_idx(i1, i2) = i1 * Nr - i1 * (i1 - 1) / 2 + (i2 - i1) for i1 <= i2
  std::vector<double> vee_Q_;    // [pair_idx * n_chan * n_chan]
  std::vector<double> vee_eval_; // [pair_idx * n_chan]

  // Radial 1e potentials per orbital l (0..lmax): pot1e_real_[l * Nr + i]
  std::vector<double> pot1e_real_;
  std::vector<double> pot1e_imag_;

  // Layout: phi_[ (alpha * Nr + i1) * Nr + i2 ]
  std::vector<cplx> phi_;
  std::vector<cplx> phi0_;
  // Scratch transpose buffer for cache-friendly contiguous r2 sweeps: [ (alpha * Nr + i2) * Nr + i1 ]
  mutable std::vector<cplx> phi_T_;
  mutable std::vector<TridiagScratch> scr_pool_;
  mutable std::vector<std::vector<cplx>> vec_pool_;
};

} // namespace lineshine
