#pragma once

#include "numerov_linalg.hpp"

#include <string>
#include <vector>

namespace lineshine {

enum class PropBackend {
  SERIAL_BK2006,
  OMP_EXACT_BK2006,
  PARITY_SPLIT
};

enum class PulseShape {
  NONE,
  SIN2_VPOT,       // Bauer & Koval / Qprop 2.0: A_z(t) = A0 * sin^2(w*t/(2*nc)) * sin(w*t + cep)
  TRAPEZOID_VPOT,  // Tulsky & Bauer HHG: smooth sin^2 ramp-up (n_ramp), flat-top (n_flat), sin^2 ramp-down (n_ramp)
  CW_CIRCULAR,     // Bauer & Koval Sec 4.5: Ex = E0*cos(wt), Ey = -E0*sin(wt)
  SIN2_CIRCULAR,   // Tulsky & Bauer attoclock: Ax = (E0/w)*sin^2*sin, Ay = (E0/w)*sin^2*cos
  SIN2_ELLIP,      // Antoine et al. PRA 53, 1725 (1996) xy elliptical pulse with sin^2 envelope (constant intensity vs eps)
  TRAPEZOID_ELLIP  // Antoine et al. (1996) xy elliptical pulse with smooth sin^2 ramp + flat-top plateau
};

struct Qprop1eConfig {
  int qprop_dim = 34;          // 34 (linear z, fixed m0) or 44 (xy elliptical)
  std::size_t Nr = 1000;       // radial grid points
  int L = 20;                  // number of l quantum numbers (0..L-1)
  int m0 = 0;                  // magnetic quantum number for qprop_dim == 34
  bool even_z_parity = false;  // Mode 44 optimization: keep only (l+m) even channels (exact for 1s in xy plane)
  double dr = 0.2;             // radial spacing h
  double Z = 1.0;              // nuclear charge
  double pot_cutoff = 0.0;     // <= 0 -> pure -Z/r Coulomb; >0 -> linear cutoff from Rco to 2*Rco
  bool he_sae = false;         // Tong-Lin (2005) 3D Helium SAE potential (Z_core=2 -> Z_asymp=1, Ip=0.9037)

  double imag_width = 0.0;     // W_im absorber width at outer edge (0 -> no absorber)
  double imag_vmax = 100.0;    // V_im,max in polynomial absorber
  int imag_order = 16;         // polynomial order of CAP (16=BK2006 default, 4=smooth low-reflection)

  // Laser parameters
  PulseShape pulse = PulseShape::TRAPEZOID_VPOT;
  double omega = 0.05695419;   // 800 nm photon energy in a.u.
  double E0 = 0.0533799;       // peak E-field (0.05338 -> 1e14 W/cm^2)
  double ellipticity = 0.0;    // laser ellipticity eps in [-1, 1] for *_ELLIP pulses (0=linear x, 1=circular)
  double n_cycles = 10.0;      // total cycles for sin2/cw, or 2*n_ramp + n_flat for trapezoid
  double n_ramp = 2.0;         // cycles in sin^2 ramp-up/down for TRAPEZOID_VPOT
  double cep = 0.0;            // carrier-envelope phase
  double dt = 0.05;            // time step

  // Imaginary time
  std::size_t imag_steps = 0;
  double imag_dt = 0.05;
  int imag_init_seed = 42;     // random seeded initial state vs analytical 1s

  // Parallelism & execution
  PropBackend backend = PropBackend::OMP_EXACT_BK2006;
  int num_threads = 1;
  int emulate_mpi_ranks = 1;   // > 1 tests channel-domain halo boundary swaps on single process (mode 34)
};

struct Qprop1eSample {
  double t = 0.0;
  double ez = 0.0;
  double ex = 0.0;
  double ey = 0.0;
  double az = 0.0;
  double ax = 0.0;
  double ay = 0.0;
  double norm = 1.0;
  double p_init = 1.0;
  double dip_z = 0.0;
  double dip_x = 0.0;
  double dip_y = 0.0;
  double acc_z = 0.0;
  double acc_x = 0.0;
  double acc_y = 0.0;
};

struct Qprop1eResult {
  double imag_final_energy = 0.0;
  double imag_wall_ms = 0.0;
  double real_wall_ms = 0.0;
  double final_norm = 1.0;
  double final_p_init = 1.0;
  double final_energy = 0.0;
  double max_unitarity_drift = 0.0;
  std::size_t real_steps = 0;
  std::vector<Qprop1eSample> trace;
};

class Qprop1eSolver {
 public:
  explicit Qprop1eSolver(const Qprop1eConfig& cfg);

  std::size_t num_channels() const { return n_chan_; }
  std::size_t total_grid_points() const { return n_chan_ * cfg_.Nr; }
  const Qprop1eConfig& config() const { return cfg_; }

  void init_random_s_wave(unsigned int seed = 42);
  void init_hydrogenic_1s();
  double normalize();
  double norm() const;

  /// Compute <Psi | H_0 | Psi> / <Psi | Psi>.
  double field_free_energy() const;

  /// Run imaginary-time relaxation to obtain ground state (no normalization omitted).
  double run_imaginary_time(std::size_t steps, double imag_dt);

  /// Store current wavefunction as initial reference state |Psi_0>.
  void snapshot_initial_state() { phi0_ = phi_; }

  /// Advance one real-time step [t, t + dt] using selected backend.
  void step_real_time(double t, double dt);

  /// Run full real-time pulse propagation and collect observables.
  Qprop1eResult run_real_time(std::size_t explicit_steps = 0, std::size_t sample_every = 1);

  /// Evaluate laser fields (Ax, Ay, Az, Ex, Ey, Ez) at time t.
  void eval_fields(double t, double& ax, double& ay, double& az,
                   double& ex, double& ey, double& ez) const;

  /// Compute current observables at time t.
  Qprop1eSample measure(double t) const;

  /// Access raw complex wavefunction data (size = n_chan * Nr).
  const std::vector<cplx>& data() const { return phi_; }
  std::vector<cplx>& data() { return phi_; }

  /// Max L-infinity and L2 difference against another wavefunction.
  void diff_against(const Qprop1eSolver& other, double& max_abs, double& l2_rel) const;

  static int lm_index(int l, int m) { return l * (l + 1) + m; }

 private:
  void precompute_potentials();
  void precompute_angular_couplings();
  double nuclear_potential(double r) const;
  double nuclear_dUdr(double r) const;

  void step_hat(cplx alpha);
  void step_exact_bk2006_34(double t_mid, double dt);
  void step_exact_bk2006_44(double t_mid, double dt);
  void step_parity_split_34(double t_mid, double dt);
  void step_parity_split_34_emulated_mpi(double t_mid, double dt, int n_domains);
  void step_parity_split_44(double t_mid, double dt);

  Qprop1eConfig cfg_;
  std::size_t n_chan_ = 1;
  std::vector<int> chan_l_;
  std::vector<int> chan_m_;
  std::vector<int> lm_to_chan_;

  std::vector<cplx> phi_;
  std::vector<cplx> phi0_;

  // Precomputed real static potentials per channel: static_real_[c * Nr + i]
  std::vector<double> static_real_;
  std::vector<double> pot_imag_; // -V_im(r) <= 0 (length Nr)
  std::vector<double> dUdr_;     // dU/dr for Ehrenfest dipole acceleration

  // Coupling coefficient c_{l,m0} for mode 34 (size L-1)
  std::vector<double> c_lm0_;

  struct Pair44 {
    int a = 0;     // index of (l, m)
    int b = 0;     // index of (l+1, m +/- 1)
    int l = 0;
    double beta = 0.0; // >0 magnitude factor
    int dm = 0;    // +1 or -1
  };
  // Pre-grouped pairs per (l, dm) for deterministic mode 44 sweep & disjoint parity sets
  std::vector<Pair44> pairs44_even_p1_;
  std::vector<Pair44> pairs44_even_m1_;
  std::vector<Pair44> pairs44_odd_p1_;
  std::vector<Pair44> pairs44_odd_m1_;
  std::vector<std::vector<Pair44>> pairs44_by_l_p1_;
  std::vector<std::vector<Pair44>> pairs44_by_l_m1_;
  mutable std::vector<TridiagScratch> scr_pool_;
  std::size_t step_counter_ = 0;
};

inline std::string to_string(PropBackend b) {
  switch (b) {
    case PropBackend::SERIAL_BK2006: return "serial";
    case PropBackend::OMP_EXACT_BK2006: return "omp_exact";
    case PropBackend::PARITY_SPLIT: return "parity_split";
  }
  return "unknown";
}

} // namespace lineshine
