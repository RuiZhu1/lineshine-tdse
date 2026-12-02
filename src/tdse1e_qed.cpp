#include "numerov_linalg.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace lineshine;

enum class QedPulse { TRAPEZOID = 0, SIN2 = 1 };
enum class QedAtom { HE_SAE = 0, H1D = 1 };
enum class PhotonInit { VACUUM = 0, COHERENT = 1, SQUEEZED = 2, FOCK = 3 };
enum class WignerState { TOTAL = 0, HERALDED_GS = 1, HERALDED_TOTAL = 2, GS = 3 };

struct ConfigQed {
  std::size_t Nx = 401;
  double dx = 0.25;
  QedAtom atom = QedAtom::HE_SAE;
  double a2 = 0.50;
  double sae_target_ip = 0.9036283446;
  double imag_width = 12.0;
  double imag_vmax = 10.0;

  // Classical driving laser
  QedPulse pulse = QedPulse::TRAPEZOID;
  double omega = 0.05695419;
  double E0 = 0.065;
  double n_cycles = 6.0;
  double n_ramp = 1.0;
  double dt = 0.05;

  // Quantized optical mode
  int Nph = 32;
  int harm_order = 15;
  double omega_q = -1.0; // if > 0 overrides harm_order * omega
  double g_coup = 0.015;
  bool static_cavity = false; // default false: smooth envelope g(t) = g_coup * env(t)

  PhotonInit photon_init = PhotonInit::VACUUM;
  double alpha0 = 0.0;
  double squeeze_r = 0.0;
  int fock_n = 0;

  std::size_t imag_steps = 800;
  double imag_dt = 0.04;
  int num_threads = 1;

  std::string trace_csv;
  std::size_t sample_every = 2;
  std::string pdist_csv;
  std::string rdm_csv;
  std::string wigner_csv;
  WignerState wigner_state = WignerState::HERALDED_GS;
  int wigner_grid = 81;
  double wigner_lim = 3.5;
};

double eval_envelope(const ConfigQed& cfg, double t) {
  if (cfg.omega <= 0.0 || t < 0.0) return 0.0;
  const double Tp = cfg.n_cycles * (2.0 * PI / cfg.omega);
  if (t > Tp) return 0.0;
  if (cfg.pulse == QedPulse::SIN2) {
    const double s = std::sin(PI * t / Tp);
    return s * s;
  }
  const double Tramp = cfg.n_ramp * (2.0 * PI / cfg.omega);
  if (cfg.n_ramp > 0.0) {
    if (t < Tramp) {
      const double s = std::sin(0.5 * PI * t / Tramp);
      return s * s;
    }
    if (t > Tp - Tramp) {
      const double s = std::sin(0.5 * PI * (Tp - t) / Tramp);
      return s * s;
    }
  }
  return 1.0;
}

double eval_ecl(const ConfigQed& cfg, double t) {
  if (cfg.E0 == 0.0) return 0.0;
  return cfg.E0 * eval_envelope(cfg, t) * std::cos(cfg.omega * t);
}

double eval_g(const ConfigQed& cfg, double t) {
  if (cfg.g_coup == 0.0) return 0.0;
  return cfg.static_cavity ? cfg.g_coup : (cfg.g_coup * eval_envelope(cfg, t));
}

class Solver1dQed {
 public:
  explicit Solver1dQed(const ConfigQed& cfg) : cfg_(cfg) {
    if (cfg_.Nx < 8 || cfg_.Nph < 1) {
      throw std::invalid_argument("Invalid Nx or Nph for Solver1dQed");
    }
    omega_q_ = (cfg_.omega_q > 0.0)
                   ? cfg_.omega_q
                   : (static_cast<double>(cfg_.harm_order) * cfg_.omega);
    const std::size_t N = cfg_.Nx;
    x_.resize(N);
    vn_.resize(N);
    dvn_dx_.resize(N);
    vim_.assign(N, 0.0);
    zero_pot_.assign(N, 0.0);

    const double mid = 0.5 * static_cast<double>(N - 1);
    const double Xmax = mid * cfg_.dx;
    const double Xim = Xmax - cfg_.imag_width;
    for (std::size_t i = 0; i < N; ++i) {
      const double x = (static_cast<double>(i) - mid) * cfg_.dx;
      x_[i] = x;
      if (cfg_.imag_width > 0.0 && std::abs(x) > Xim) {
        const double ratio = std::min(1.0, (std::abs(x) - Xim) / cfg_.imag_width);
        double p8 = ratio * ratio;
        p8 *= p8;
        p8 *= p8;
        vim_[i] = cfg_.imag_vmax * p8;
      }
    }

    init_atom_potential_and_gs();
    init_product_state();

    const int nt = std::max(1, cfg_.num_threads);
    scr_pool_.resize(static_cast<std::size_t>(nt));
    for (auto& s : scr_pool_) s.ensure(N);
    fock_pool_.resize(static_cast<std::size_t>(nt));
    for (auto& fs : fock_pool_) {
      fs.rhs.resize(static_cast<std::size_t>(cfg_.Nph));
      fs.c_im.resize(static_cast<std::size_t>(cfg_.Nph));
      fs.dprime.resize(static_cast<std::size_t>(cfg_.Nph));
    }
  }

  double atom_gs_energy() const { return atom_gs_energy_; }
  double sae_sigma() const { return sae_sigma_; }
  double omega_q() const { return omega_q_; }

  void step_real(double t, double dt) {
    const double half_dt = 0.5 * dt;
    const double t_mid = t + half_dt;
    const double ez = eval_ecl(cfg_, t_mid);
    const double g = eval_g(cfg_, t_mid);

    apply_diag_half(half_dt, ez, g);
    apply_fock_coupling_half(half_dt, g);
    apply_kinetic_full(dt);
    apply_fock_coupling_half(half_dt, g);
    apply_diag_half(half_dt, ez, g);
  }

  struct ObsQed {
    double norm = 1.0;
    double dip = 0.0;
    double acc = 0.0;
    double mean_n = 0.0;
    double var_n = 0.0;
    double mandel_Q = 0.0;
    double g2_zero = 0.0;
    double s_lin_ml = 0.0;
    double s_vn_ml = 0.0;
    double k_eff_ml = 1.0;
    double p_n_top = 0.0;
    double p_excited_photons = 0.0;
    double gs_recomb_prob = 1.0;
    double gs_recomb_mean_n = 0.0;
  };

  ObsQed measure(double t, bool with_svd) const {
    ObsQed obs;
    const std::size_t N = cfg_.Nx;
    const int Nph = cfg_.Nph;
    const double dx = cfg_.dx;
    const double ez = eval_ecl(cfg_, t);

    double nsum = 0.0, dsum = 0.0, asum = 0.0;
    std::vector<double> pn(static_cast<std::size_t>(Nph), 0.0);
    for (int n = 0; n < Nph; ++n) {
      const cplx* row = &psi_[static_cast<std::size_t>(n) * N];
      double p_n = 0.0, d_n = 0.0, a_n = 0.0;
      for (std::size_t i = 0; i < N; ++i) {
        const double p = std::norm(row[i]);
        p_n += p;
        d_n += p * x_[i];
        a_n += p * (-dvn_dx_[i]);
      }
      pn[static_cast<std::size_t>(n)] = p_n * dx;
      nsum += p_n;
      dsum += d_n;
      asum += a_n;
    }
    obs.norm = nsum * dx;
    obs.dip = dsum * dx;
    obs.acc = asum * dx - ez;

    if (obs.norm > 1e-18) {
      double m1 = 0.0, m2 = 0.0, g2_num = 0.0;
      for (int n = 0; n < Nph; ++n) {
        const double p = pn[static_cast<std::size_t>(n)] / obs.norm;
        const double nd = static_cast<double>(n);
        m1 += nd * p;
        m2 += nd * nd * p;
        if (n >= 2) g2_num += nd * (nd - 1.0) * p;
      }
      obs.mean_n = m1;
      obs.var_n = std::max(0.0, m2 - m1 * m1);
      obs.mandel_Q = (m1 > 1e-14) ? ((obs.var_n - m1) / m1) : 0.0;
      obs.g2_zero = (m1 > 1e-10) ? (g2_num / (m1 * m1)) : 0.0;
      obs.p_n_top = pn[static_cast<std::size_t>(Nph - 1)] / obs.norm;
      obs.p_excited_photons = std::max(0.0, 1.0 - pn[0] / obs.norm);
    }

    // Ground-recombined photonic vector c_g[n] = dx * sum_i conj(psi_gs[i]) * Psi[n, i]
    std::vector<cplx> cg(static_cast<std::size_t>(Nph), cplx(0.0, 0.0));
    double p_gs_tot = 0.0;
    for (int n = 0; n < Nph; ++n) {
      const cplx* row = &psi_[static_cast<std::size_t>(n) * N];
      cplx ov(0.0, 0.0);
      for (std::size_t i = 0; i < N; ++i) {
        ov += std::conj(psi_gs_[i]) * row[i];
      }
      cg[static_cast<std::size_t>(n)] = ov * dx;
      p_gs_tot += std::norm(cg[static_cast<std::size_t>(n)]);
    }
    obs.gs_recomb_prob = (obs.norm > 1e-18) ? (p_gs_tot / obs.norm) : 0.0;
    if (p_gs_tot > 1e-18) {
      double g_mean = 0.0;
      for (int n = 0; n < Nph; ++n) {
        g_mean += static_cast<double>(n) * std::norm(cg[static_cast<std::size_t>(n)]) / p_gs_tot;
      }
      obs.gs_recomb_mean_n = g_mean;
    }

    if (with_svd && obs.norm > 1e-18) {
      std::vector<cplx> rho(static_cast<std::size_t>(Nph) * static_cast<std::size_t>(Nph),
                            cplx(0.0, 0.0));
      build_photonic_rdm(obs.norm, rho);
      std::vector<double> evals;
      hermitian_eigenvalues_desc(Nph, rho, evals);
      double tr2 = 0.0, svn = 0.0;
      for (double lam : evals) {
        tr2 += lam * lam;
        if (lam > 1e-15) svn -= lam * std::log(lam);
      }
      obs.s_lin_ml = std::max(0.0, 1.0 - tr2);
      obs.s_vn_ml = svn;
      obs.k_eff_ml = (tr2 > 1e-15) ? (1.0 / tr2) : 1.0;
    }

    return obs;
  }

  void write_pdist_csv(const std::string& path) const {
    if (path.empty()) return;
    const std::size_t N = cfg_.Nx;
    const int Nph = cfg_.Nph;
    const double dx = cfg_.dx;

    double norm_val = 0.0;
    std::vector<double> p_tot(static_cast<std::size_t>(Nph), 0.0);
    std::vector<double> p_gs(static_cast<std::size_t>(Nph), 0.0);
    double gs_sum = 0.0;

    for (int n = 0; n < Nph; ++n) {
      const cplx* row = &psi_[static_cast<std::size_t>(n) * N];
      double pn = 0.0;
      cplx ov(0.0, 0.0);
      for (std::size_t i = 0; i < N; ++i) {
        pn += std::norm(row[i]);
        ov += std::conj(psi_gs_[i]) * row[i];
      }
      p_tot[static_cast<std::size_t>(n)] = pn * dx;
      norm_val += p_tot[static_cast<std::size_t>(n)];
      p_gs[static_cast<std::size_t>(n)] = std::norm(ov * dx);
      gs_sum += p_gs[static_cast<std::size_t>(n)];
    }

    std::ofstream ofs(path);
    ofs << std::setprecision(16) << "n,p_total,p_gs\n";
    for (int n = 0; n < Nph; ++n) {
      const double pt = (norm_val > 0.0) ? (p_tot[static_cast<std::size_t>(n)] / norm_val) : 0.0;
      const double pg = (gs_sum > 0.0) ? (p_gs[static_cast<std::size_t>(n)] / gs_sum) : 0.0;
      ofs << n << "," << pt << "," << pg << "\n";
    }
  }

  bool extract_selected_photonic_rdm(std::vector<cplx>& rho) const {
    const int Nph = cfg_.Nph;
    const std::size_t N = cfg_.Nx;
    const double dx = cfg_.dx;

    double norm_val = 0.0;
    for (const auto& z : psi_) norm_val += std::norm(z);
    norm_val *= dx;
    if (norm_val <= 1e-18) return false;

    rho.assign(static_cast<std::size_t>(Nph) * static_cast<std::size_t>(Nph), cplx(0.0, 0.0));
    if (cfg_.wigner_state == WignerState::TOTAL || cfg_.wigner_state == WignerState::HERALDED_TOTAL) {
      build_photonic_rdm(norm_val, rho);
    } else {
      std::vector<cplx> cg(static_cast<std::size_t>(Nph), cplx(0.0, 0.0));
      double gs_sum = 0.0;
      for (int n = 0; n < Nph; ++n) {
        const cplx* row = &psi_[static_cast<std::size_t>(n) * N];
        cplx ov(0.0, 0.0);
        for (std::size_t i = 0; i < N; ++i) ov += std::conj(psi_gs_[i]) * row[i];
        cg[static_cast<std::size_t>(n)] = ov * dx;
        gs_sum += std::norm(cg[static_cast<std::size_t>(n)]);
      }
      if (gs_sum <= 1e-18) return false;
      for (int m = 0; m < Nph; ++m) {
        for (int n = 0; n < Nph; ++n) {
          rho[static_cast<std::size_t>(m) * Nph + n] =
              cg[static_cast<std::size_t>(m)] * std::conj(cg[static_cast<std::size_t>(n)]) / gs_sum;
        }
      }
    }

    if (cfg_.wigner_state == WignerState::HERALDED_GS ||
        cfg_.wigner_state == WignerState::HERALDED_TOTAL) {
      for (int k = 0; k < Nph; ++k) {
        rho[static_cast<std::size_t>(k)] = cplx(0.0, 0.0);
        rho[static_cast<std::size_t>(k) * Nph] = cplx(0.0, 0.0);
      }
      double tr = 0.0;
      for (int k = 1; k < Nph; ++k) {
        tr += rho[static_cast<std::size_t>(k) * Nph + k].real();
      }
      if (tr <= 1e-16) return false;
      const double inv_tr = 1.0 / tr;
      for (auto& z : rho) z *= inv_tr;
    }
    return true;
  }

  void write_rdm_csv(const std::string& path) const {
    if (path.empty()) return;
    std::vector<cplx> rho;
    if (!extract_selected_photonic_rdm(rho)) return;
    const int Nph = cfg_.Nph;
    std::ofstream ofs(path);
    ofs << std::setprecision(16) << "m,n,re,im\n";
    for (int m = 0; m < Nph; ++m) {
      for (int n = 0; n < Nph; ++n) {
        const cplx v = rho[static_cast<std::size_t>(m) * Nph + n];
        ofs << m << "," << n << "," << v.real() << "," << v.imag() << "\n";
      }
    }
  }

  void evaluate_wigner(double& out_min, double& out_max, double& out_integral) const {
    out_min = 0.0;
    out_max = 0.0;
    out_integral = 0.0;
    if (cfg_.wigner_csv.empty()) return;

    const int Nph = cfg_.Nph;
    std::vector<cplx> rho;
    if (!extract_selected_photonic_rdm(rho)) return;

    const int Nw = std::max(3, cfg_.wigner_grid);
    const double Qlim = cfg_.wigner_lim;
    const double dq = (2.0 * Qlim) / static_cast<double>(Nw - 1);
    const double dqp = dq * dq;

    std::vector<double> Wgrid(static_cast<std::size_t>(Nw) * static_cast<std::size_t>(Nw), 0.0);
    const int nt = std::max(1, cfg_.num_threads);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static) if (nt > 1)
#endif
    for (int iq = 0; iq < Nw; ++iq) {
      for (int ip = 0; ip < Nw; ++ip) {
        const double q = -Qlim + static_cast<double>(iq) * dq;
        const double p = -Qlim + static_cast<double>(ip) * dq;
        const double s = 2.0 * (q * q + p * p);
        const double env = (1.0 / PI) * std::exp(-0.5 * s);
        const cplx two_alpha_conj(std::sqrt(2.0) * q, -std::sqrt(2.0) * p);

        double w_val = 0.0;
        // Loop over off-diagonal offset d = m - n >= 0 and compute Laguerre L_n^(d)(s) recursively
        for (int d = 0; d < Nph; ++d) {
          double l_prev2 = 0.0;
          double l_prev1 = 1.0;
          cplx z_pow(1.0, 0.0);
          // For n = 0: sqrt(0!/d!) * (2 alpha^*)^d
          for (int j = 1; j <= d; ++j) {
            z_pow *= two_alpha_conj / std::sqrt(static_cast<double>(j));
          }
          for (int n = 0; n + d < Nph; ++n) {
            const int m = n + d;
            double Ln = 1.0;
            if (n == 0) {
              Ln = 1.0;
            } else if (n == 1) {
              Ln = 1.0 + static_cast<double>(d) - s;
            } else {
              Ln = ((2.0 * n - 1.0 + d - s) * l_prev1 - (n - 1.0 + d) * l_prev2) /
                   static_cast<double>(n);
            }
            l_prev2 = l_prev1;
            l_prev1 = Ln;

            if (n > 0) {
              // Update sqrt(n!/m!) * z^d -> sqrt(n/m) factor
              z_pow *= std::sqrt(static_cast<double>(n) / static_cast<double>(m));
            }
            const double sgn = (n & 1) ? -1.0 : 1.0;
            const cplx w_nm = (sgn * env * Ln) * z_pow;
            const cplx rho_mn = rho[static_cast<std::size_t>(m) * Nph + n];
            if (d == 0) {
              w_val += (rho_mn * w_nm).real();
            } else {
              w_val += 2.0 * (rho_mn * w_nm).real();
            }
          }
        }
        Wgrid[static_cast<std::size_t>(ip) * Nw + iq] = w_val;
      }
    }

    double wmin = 1e300, wmax = -1e300, wint = 0.0;
    std::ofstream ofs(cfg_.wigner_csv);
    ofs << std::setprecision(10);
    for (int ip = 0; ip < Nw; ++ip) {
      for (int iq = 0; iq < Nw; ++iq) {
        const double v = Wgrid[static_cast<std::size_t>(ip) * Nw + iq];
        if (v < wmin) wmin = v;
        if (v > wmax) wmax = v;
        const double wx = (iq == 0 || iq == Nw - 1) ? 0.5 : 1.0;
        const double wy = (ip == 0 || ip == Nw - 1) ? 0.5 : 1.0;
        wint += wx * wy * v;
        ofs << v << ((iq + 1 < Nw) ? "," : "\n");
      }
    }
    out_min = wmin;
    out_max = wmax;
    out_integral = wint * dqp;
  }

 private:
  struct FockScratch {
    std::vector<cplx> rhs;
    std::vector<double> c_im;
    std::vector<cplx> dprime;
  };

  void set_sae_potential(double sig) {
    sae_sigma_ = sig;
    const double sig2 = sig * sig;
    const double Z = 2.0;
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double x = x_[i];
      const double r2a = x * x + cfg_.a2;
      const double sra = std::sqrt(r2a);
      const double r2s = x * x + sig2;
      const double srs = std::sqrt(r2s);
      vn_[i] = -Z / sra + (Z - 1.0) / srs;
      dvn_dx_[i] = x * (Z / (r2a * sra) - (Z - 1.0) / (r2s * srs));
    }
  }

  void set_h1d_potential() {
    sae_sigma_ = 0.0;
    const double a2h = 2.0;
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double x = x_[i];
      const double r2a = x * x + a2h;
      const double sr = std::sqrt(r2a);
      vn_[i] = -1.0 / sr;
      dvn_dx_[i] = x / (r2a * sr);
    }
  }

  double relax_1d_gs(std::size_t steps, double imag_dt) {
    const std::size_t N = cfg_.Nx;
    psi_gs_.resize(N);
    for (std::size_t i = 0; i < N; ++i) {
      const double r = std::sqrt(x_[i] * x_[i] + 0.5);
      psi_gs_[i] = cplx(std::exp(-r), 0.0);
    }
    auto norm_gs = [&]() {
      double s = 0.0;
      for (const auto& z : psi_gs_) s += std::norm(z);
      s *= cfg_.dx;
      if (s > 0.0) {
        const double inv = 1.0 / std::sqrt(s);
        for (auto& z : psi_gs_) z *= inv;
      }
    };
    norm_gs();
    TridiagScratch scr;
    scr.ensure(N);
    const double half_dt = 0.5 * imag_dt;
    const cplx a_full(0.5 * imag_dt, 0.0);
    for (std::size_t s = 0; s < steps; ++s) {
      for (std::size_t i = 0; i < N; ++i) psi_gs_[i] *= std::exp(-half_dt * vn_[i]);
      apply_numerov_radial_cn(N, cfg_.dx, 1, 0.0, a_full, zero_pot_.data(), nullptr,
                              psi_gs_.data(), scr);
      for (std::size_t i = 0; i < N; ++i) psi_gs_[i] *= std::exp(-half_dt * vn_[i]);
      norm_gs();
    }
    std::vector<cplx> Tphi(N);
    apply_numerov_kinetic(N, cfg_.dx, 1, 0.0, psi_gs_.data(), Tphi.data(), scr);
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      num += (std::conj(psi_gs_[i]) * (Tphi[i] + vn_[i] * psi_gs_[i])).real();
      den += std::norm(psi_gs_[i]);
    }
    return (den > 0.0) ? (num / den) : 0.0;
  }

  void init_atom_potential_and_gs() {
    if (cfg_.atom == QedAtom::H1D) {
      set_h1d_potential();
      atom_gs_energy_ = relax_1d_gs(cfg_.imag_steps, cfg_.imag_dt);
      return;
    }

    const double target_e = -std::abs(cfg_.sae_target_ip);
    double lo = 0.25;
    double hi = 12.0;
    auto eval_sig = [&](double sig) -> double {
      set_sae_potential(sig);
      return relax_1d_gs(450, 0.04);
    };
    double e_lo = eval_sig(lo);
    double e_hi = eval_sig(hi);
    if (e_lo < target_e || e_hi > target_e) {
      lo = 0.10;
      hi = 40.0;
      e_lo = eval_sig(lo);
      e_hi = eval_sig(hi);
      if (e_lo < target_e || e_hi > target_e) {
        throw std::runtime_error("Cannot bracket sae_target_ip in tdse1e_qed");
      }
    }
    double best = 0.5 * (lo + hi);
    for (int it = 0; it < 42; ++it) {
      const double mid = 0.5 * (lo + hi);
      const double em = eval_sig(mid);
      best = mid;
      if (std::abs(em - target_e) < 1e-10) break;
      if (em > target_e) lo = mid;
      else hi = mid;
    }
    set_sae_potential(best);
    atom_gs_energy_ = relax_1d_gs(cfg_.imag_steps, cfg_.imag_dt);
  }

  void init_product_state() {
    const int Nph = cfg_.Nph;
    const std::size_t N = cfg_.Nx;
    std::vector<cplx> cn(static_cast<std::size_t>(Nph), cplx(0.0, 0.0));
    if (cfg_.photon_init == PhotonInit::VACUUM) {
      cn[0] = cplx(1.0, 0.0);
    } else if (cfg_.photon_init == PhotonInit::FOCK) {
      const int k = std::min(Nph - 1, std::max(0, cfg_.fock_n));
      cn[static_cast<std::size_t>(k)] = cplx(1.0, 0.0);
    } else if (cfg_.photon_init == PhotonInit::COHERENT) {
      const double a = cfg_.alpha0;
      double val = std::exp(-0.5 * a * a);
      cn[0] = cplx(val, 0.0);
      for (int n = 1; n < Nph; ++n) {
        val *= a / std::sqrt(static_cast<double>(n));
        cn[static_cast<std::size_t>(n)] = cplx(val, 0.0);
      }
    } else if (cfg_.photon_init == PhotonInit::SQUEEZED) {
      const double r = cfg_.squeeze_r;
      const double th = std::tanh(r);
      double c = 1.0 / std::sqrt(std::cosh(r));
      cn[0] = cplx(c, 0.0);
      for (int m = 1; 2 * m < Nph; ++m) {
        // c_{2m} / c_{2m-2} = -tanh(r) * sqrt((2m-1)/(2m))
        c *= -th * std::sqrt(static_cast<double>(2 * m - 1) / static_cast<double>(2 * m));
        cn[static_cast<std::size_t>(2 * m)] = cplx(c, 0.0);
      }
    }
    double norm_c = 0.0;
    for (const auto& z : cn) norm_c += std::norm(z);
    if (norm_c > 0.0) {
      const double inv = 1.0 / std::sqrt(norm_c);
      for (auto& z : cn) z *= inv;
    }

    psi_.resize(static_cast<std::size_t>(Nph) * N);
    for (int n = 0; n < Nph; ++n) {
      const cplx cval = cn[static_cast<std::size_t>(n)];
      cplx* dst = &psi_[static_cast<std::size_t>(n) * N];
      for (std::size_t i = 0; i < N; ++i) {
        dst[i] = psi_gs_[i] * cval;
      }
    }
  }

  void apply_diag_half(double dt_half, double ez, double g) {
    const std::size_t N = cfg_.Nx;
    const int Nph = cfg_.Nph;
    const double g2_wq = (omega_q_ > 0.0) ? (g * g / omega_q_) : 0.0;
    const bool has_abs = (cfg_.imag_width > 0.0);
    const int nt = std::max(1, cfg_.num_threads);

#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static) if (nt > 1)
#endif
    for (int n = 0; n < Nph; ++n) {
      for (std::size_t i = 0; i < N; ++i) {
        const double x = x_[i];
        const double ph = -dt_half * (vn_[i] + x * ez + g2_wq * x * x +
                                      static_cast<double>(n) * omega_q_);
        const double damp = has_abs ? std::exp(-dt_half * vim_[i]) : 1.0;
        psi_[static_cast<std::size_t>(n) * N + i] *= (damp * cplx(std::cos(ph), std::sin(ph)));
      }
    }
  }

  void apply_fock_coupling_half(double dt_half, double g) {
    if (std::abs(g) < 1e-18 || cfg_.Nph <= 1) return;
    const std::size_t N = cfg_.Nx;
    const int Nph = cfg_.Nph;
    const double beta_pref = 0.5 * dt_half * g;
    const int nt = std::max(1, cfg_.num_threads);

#ifdef _OPENMP
#pragma omp parallel num_threads(nt) if (nt > 1)
#endif
    {
#ifdef _OPENMP
      const int tid = (nt > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      auto& fs = fock_pool_[static_cast<std::size_t>(tid)];
      cplx* rhs = fs.rhs.data();
      double* c_im = fs.c_im.data();
      cplx* dprime = fs.dprime.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t i = 0; i < N; ++i) {
        const double beta = beta_pref * x_[i];
        if (std::abs(beta) < 1e-18) continue;

        for (int n = 0; n < Nph; ++n) {
          const cplx u_prev = (n > 0) ? psi_[static_cast<std::size_t>(n - 1) * N + i] : cplx(0.0, 0.0);
          const cplx u_curr = psi_[static_cast<std::size_t>(n) * N + i];
          const cplx u_next = (n + 1 < Nph) ? psi_[static_cast<std::size_t>(n + 1) * N + i] : cplx(0.0, 0.0);
          const cplx coup = ((n > 0) ? (std::sqrt(static_cast<double>(n)) * u_prev) : cplx(0.0, 0.0)) +
                            ((n + 1 < Nph) ? (std::sqrt(static_cast<double>(n + 1)) * u_next) : cplx(0.0, 0.0));
          rhs[n] = u_curr - cplx(0.0, beta) * coup;
        }

        // Exact unitary tridiagonal solve for (I + i * beta * (a + a^dag))
        // Denominators are strictly real and >= 1.0!
        double d_prev = 1.0;
        c_im[0] = beta; // beta * sqrt(1) / 1.0
        dprime[0] = rhs[0];
        for (int n = 1; n < Nph; ++n) {
          const double s_n = std::sqrt(static_cast<double>(n));
          const double d_curr = 1.0 + (beta * beta * static_cast<double>(n)) / d_prev;
          const double inv_d = 1.0 / d_curr;
          c_im[n] = (n + 1 < Nph) ? (beta * std::sqrt(static_cast<double>(n + 1)) * inv_d) : 0.0;
          dprime[n] = (rhs[n] - cplx(0.0, beta * s_n) * dprime[n - 1]) * inv_d;
          d_prev = d_curr;
        }

        psi_[static_cast<std::size_t>(Nph - 1) * N + i] = dprime[Nph - 1];
        for (int n = Nph - 2; n >= 0; --n) {
          const cplx u_above = psi_[static_cast<std::size_t>(n + 1) * N + i];
          psi_[static_cast<std::size_t>(n) * N + i] = dprime[n] - cplx(0.0, c_im[n]) * u_above;
        }
      }
    }
  }

  void apply_kinetic_full(double dt) {
    const std::size_t N = cfg_.Nx;
    const int Nph = cfg_.Nph;
    const cplx a_half(0.0, 0.5 * dt);
    const int nt = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1 && Nph > 1)
#endif
    for (int n = 0; n < Nph; ++n) {
#ifdef _OPENMP
      const int tid = (nt > 1 && Nph > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      apply_numerov_radial_cn(N, cfg_.dx, 1, 0.0, a_half, zero_pot_.data(), nullptr,
                              &psi_[static_cast<std::size_t>(n) * N],
                              scr_pool_[static_cast<std::size_t>(tid)]);
    }
  }

  void build_photonic_rdm(double norm_val, std::vector<cplx>& rho) const {
    const int Nph = cfg_.Nph;
    const std::size_t N = cfg_.Nx;
    const double scale = cfg_.dx / norm_val;
    rho.assign(static_cast<std::size_t>(Nph) * static_cast<std::size_t>(Nph), cplx(0.0, 0.0));
    for (int m = 0; m < Nph; ++m) {
      const cplx* pm = &psi_[static_cast<std::size_t>(m) * N];
      for (int n = m; n < Nph; ++n) {
        const cplx* pn = &psi_[static_cast<std::size_t>(n) * N];
        cplx dot(0.0, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
          dot += pm[i] * std::conj(pn[i]);
        }
        dot *= scale;
        rho[static_cast<std::size_t>(m) * Nph + n] = dot;
        if (m != n) {
          rho[static_cast<std::size_t>(n) * Nph + m] = std::conj(dot);
        }
      }
    }
  }

  ConfigQed cfg_;
  double omega_q_ = 0.0;
  double sae_sigma_ = 0.0;
  double atom_gs_energy_ = 0.0;
  std::vector<double> x_, vn_, dvn_dx_, vim_, zero_pot_;
  std::vector<cplx> psi_gs_;
  std::vector<cplx> psi_; // [n * Nx + i]
  std::vector<TridiagScratch> scr_pool_;
  std::vector<FockScratch> fock_pool_;
};

QedAtom parse_atom(const std::string& s) {
  if (s == "he_sae") return QedAtom::HE_SAE;
  if (s == "h1d") return QedAtom::H1D;
  throw std::invalid_argument("Unknown --atom: " + s);
}

QedPulse parse_pulse(const std::string& s) {
  if (s == "trapezoid") return QedPulse::TRAPEZOID;
  if (s == "sin2") return QedPulse::SIN2;
  throw std::invalid_argument("Unknown --pulse: " + s);
}

PhotonInit parse_photon_init(const std::string& s) {
  if (s == "vacuum") return PhotonInit::VACUUM;
  if (s == "coherent") return PhotonInit::COHERENT;
  if (s == "squeezed") return PhotonInit::SQUEEZED;
  if (s == "fock") return PhotonInit::FOCK;
  throw std::invalid_argument("Unknown --photon-init: " + s);
}

WignerState parse_wigner_state(const std::string& s) {
  if (s == "total") return WignerState::TOTAL;
  if (s == "heralded_gs") return WignerState::HERALDED_GS;
  if (s == "heralded_total") return WignerState::HERALDED_TOTAL;
  if (s == "gs") return WignerState::GS;
  throw std::invalid_argument("Unknown --wigner-state: " + s);
}

} // namespace

int main(int argc, char** argv) {
  ConfigQed cfg;
  std::size_t explicit_steps = 0;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) { std::cerr << "Missing value for " << name << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (arg == "--Nx") cfg.Nx = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dx") cfg.dx = std::stod(need_val(arg));
    else if (arg == "--atom") cfg.atom = parse_atom(need_val(arg));
    else if (arg == "--a2") cfg.a2 = std::stod(need_val(arg));
    else if (arg == "--sae-target-ip") cfg.sae_target_ip = std::stod(need_val(arg));
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--pulse") cfg.pulse = parse_pulse(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--ramp") cfg.n_ramp = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--Nph") cfg.Nph = std::stoi(need_val(arg));
    else if (arg == "--harm-order") cfg.harm_order = std::stoi(need_val(arg));
    else if (arg == "--omega-q") cfg.omega_q = std::stod(need_val(arg));
    else if (arg == "--g-coup") cfg.g_coup = std::stod(need_val(arg));
    else if (arg == "--static-cavity") cfg.static_cavity = true;
    else if (arg == "--photon-init") cfg.photon_init = parse_photon_init(need_val(arg));
    else if (arg == "--alpha0") cfg.alpha0 = std::stod(need_val(arg));
    else if (arg == "--squeeze-r") cfg.squeeze_r = std::stod(need_val(arg));
    else if (arg == "--fock-n") cfg.fock_n = std::stoi(need_val(arg));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--trace-csv") cfg.trace_csv = need_val(arg);
    else if (arg == "--sample-every") cfg.sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--pdist-csv") cfg.pdist_csv = need_val(arg);
    else if (arg == "--rdm-csv") cfg.rdm_csv = need_val(arg);
    else if (arg == "--wigner-csv") cfg.wigner_csv = need_val(arg);
    else if (arg == "--wigner-state") cfg.wigner_state = parse_wigner_state(need_val(arg));
    else if (arg == "--wigner-grid") cfg.wigner_grid = std::stoi(need_val(arg));
    else if (arg == "--wigner-lim") cfg.wigner_lim = std::stod(need_val(arg));
    else { std::cerr << "Unknown arg: " << arg << "\n"; return 2; }
  }

  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg.num_threads))
  { enable_hardware_ftz_daz(); }
#endif

  Solver1dQed solver(cfg);
  const auto obs0 = solver.measure(0.0, true);

  std::size_t total_steps = explicit_steps;
  if (total_steps == 0) {
    const double Tp = (cfg.omega > 0.0) ? (cfg.n_cycles * 2.0 * PI / cfg.omega) : 0.0;
    total_steps = static_cast<std::size_t>(std::ceil(Tp / cfg.dt));
  }

  std::ofstream tfs;
  if (!cfg.trace_csv.empty() && total_steps > 0) {
    tfs.open(cfg.trace_csv);
    tfs << std::setprecision(16) << "t,ez,norm,acc,mean_n,s_lin_ml,s_vn_ml,mandel_Q\n";
    tfs << "0," << eval_ecl(cfg, 0.0) << "," << obs0.norm << "," << obs0.acc << ","
        << obs0.mean_n << "," << obs0.s_lin_ml << "," << obs0.s_vn_ml << ","
        << obs0.mandel_Q << "\n";
  }

  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg.dt;
    solver.step_real(t, cfg.dt);
    const bool at_end = (step + 1 == total_steps);
    if (!cfg.trace_csv.empty() && (at_end || ((step + 1) % cfg.sample_every == 0))) {
      const std::size_t sidx = (step + 1) / std::max<std::size_t>(1, cfg.sample_every);
      const bool do_svd = at_end || (sidx % 12 == 0);
      const auto ob = solver.measure(t + cfg.dt, do_svd);
      tfs << (t + cfg.dt) << "," << eval_ecl(cfg, t + cfg.dt) << "," << ob.norm << ","
          << ob.acc << "," << ob.mean_n << "," << ob.s_lin_ml << ","
          << (do_svd ? ob.s_vn_ml : -1.0) << "," << ob.mandel_Q << "\n";
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto obs_fin = solver.measure(static_cast<double>(total_steps) * cfg.dt, true);
  solver.write_pdist_csv(cfg.pdist_csv);
  solver.write_rdm_csv(cfg.rdm_csv);

  double wig_min = 0.0, wig_max = 0.0, wig_int = 0.0;
  solver.evaluate_wigner(wig_min, wig_max, wig_int);

  std::cout << std::setprecision(16)
            << "{\n"
            << "  \"Nx\": " << cfg.Nx << ",\n"
            << "  \"dx\": " << cfg.dx << ",\n"
            << "  \"Nph\": " << cfg.Nph << ",\n"
            << "  \"harm_order\": " << cfg.harm_order << ",\n"
            << "  \"omega_q\": " << solver.omega_q() << ",\n"
            << "  \"g_coup\": " << cfg.g_coup << ",\n"
            << "  \"atom_gs_energy\": " << solver.atom_gs_energy() << ",\n"
            << "  \"sae_sigma\": " << solver.sae_sigma() << ",\n"
            << "  \"real_steps\": " << total_steps << ",\n"
            << "  \"real_wall_ms\": " << wall_ms << ",\n"
            << "  \"init_mean_n\": " << obs0.mean_n << ",\n"
            << "  \"init_mandel_Q\": " << obs0.mandel_Q << ",\n"
            << "  \"final_norm\": " << obs_fin.norm << ",\n"
            << "  \"final_mean_n\": " << obs_fin.mean_n << ",\n"
            << "  \"delta_mean_n\": " << (obs_fin.mean_n - obs0.mean_n) << ",\n"
            << "  \"final_var_n\": " << obs_fin.var_n << ",\n"
            << "  \"final_mandel_Q\": " << obs_fin.mandel_Q << ",\n"
            << "  \"final_g2_zero\": " << obs_fin.g2_zero << ",\n"
            << "  \"final_s_lin_ml\": " << obs_fin.s_lin_ml << ",\n"
            << "  \"final_s_vn_ml\": " << obs_fin.s_vn_ml << ",\n"
            << "  \"final_k_eff_ml\": " << obs_fin.k_eff_ml << ",\n"
            << "  \"p_n_top\": " << obs_fin.p_n_top << ",\n"
            << "  \"p_excited_photons\": " << obs_fin.p_excited_photons << ",\n"
            << "  \"gs_recomb_prob\": " << obs_fin.gs_recomb_prob << ",\n"
            << "  \"gs_recomb_mean_n\": " << obs_fin.gs_recomb_mean_n << ",\n"
            << "  \"wigner_min\": " << wig_min << ",\n"
            << "  \"wigner_max\": " << wig_max << ",\n"
            << "  \"wigner_integral\": " << wig_int << "\n"
            << "}\n";
  return 0;
}
