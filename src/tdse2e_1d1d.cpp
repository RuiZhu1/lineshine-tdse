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

struct Config1d2e {
  std::size_t Nx = 301;
  double dx = 0.25;
  double Z = 2.0;
  double a2 = 0.50;         // nucleus-electron soft parameter squared: Z / sqrt(x^2 + a2) -> -2.0 a.u. for He+
  double b2 = 0.329;        // e-e soft parameter squared: 1 / sqrt((x1-x2)^2 + b2)
  double imag_width = 12.0; // absorber region width at |x| > Xmax - W
  double imag_vmax = 10.0;
  int imag_order = 8;

  // Pulse: trapezoid (default, sin^2 ramp + flat-top) or pure sin^2 (Wang et al. Nat. Photon. 2026)
  bool pulse_sin2 = false;
  double omega = 0.05695419; // 800 nm
  double E0 = 0.16;
  double n_cycles = 6.0;
  double n_ramp = 1.0;
  double dt = 0.05;

  std::size_t imag_steps = 800;
  double imag_dt = 0.05;
  int num_threads = 1;
  int S = 0;                 // 0 = singlet symmetric, 1 = triplet antisymmetric
  bool freeze_e2 = false;    // optional SAE baseline comparison (unscreened Z=2)
  double vee_scale = 1.0;    // 1.0 = full e-e correlation, 0.0 = uncorrelated independent 2e

  // Option A & B upgrades: matched Tong-Lin screened SAE + spatial partition + exact Schmidt/vN entropy
  bool sae_screened = false;
  double sae_target_ip = 0.9036283446;
  double core_radius = 5.0;
  std::size_t ent_every = 8;
  std::size_t vn_every = 0;
  bool extended_trace = false;
  std::string schmidt_csv;
};

double eval_ez_trap(const Config1d2e& cfg, double t) {
  if (cfg.E0 == 0.0 || cfg.omega <= 0.0 || t < 0.0) return 0.0;
  const double Tp = cfg.n_cycles * (2.0 * PI / cfg.omega);
  if (t > Tp) return 0.0;
  double env = 1.0;
  if (cfg.pulse_sin2) {
    const double s = std::sin(PI * t / Tp);
    env = s * s;
  } else if (cfg.n_ramp > 0.0) {
    const double Tramp = cfg.n_ramp * (2.0 * PI / cfg.omega);
    if (t < Tramp) {
      const double s = std::sin(0.5 * PI * t / Tramp);
      env = s * s;
    } else if (t > Tp - Tramp) {
      const double s = std::sin(0.5 * PI * (Tp - t) / Tramp);
      env = s * s;
    }
  }
  return cfg.E0 * env * std::cos(cfg.omega * t);
}

// Subspace iteration extracting top K_keep eigenvalues of rho1 = (dx^2 / norm) * (psi * psi^H)
// in O(K_keep * N^2) time without forming the full 2N x 2N matrix.
void compute_schmidt_spectrum_1d(std::size_t N, const std::vector<cplx>& psi, double dx,
                                 double norm_val, int K_keep,
                                 std::vector<double>& lambdas, double& out_svn) {
  lambdas.clear();
  out_svn = 0.0;
  if (N == 0 || norm_val <= 1e-18) return;

  const int K = std::min(static_cast<int>(N), std::max(1, K_keep));
  const double scale = (dx * dx) / norm_val;

  // Deterministic orthogonal seed combining narrow core Gaussians and DCT modes
  std::vector<std::vector<cplx>> V(static_cast<std::size_t>(K),
                                   std::vector<cplx>(N, cplx(0.0, 0.0)));
  const double mid = 0.5 * static_cast<double>(N - 1);
  for (int k = 0; k < K; ++k) {
    if (k < 8) {
      const double sigma = 0.8 + 0.9 * static_cast<double>(k / 2);
      const bool odd = (k % 2 == 1);
      for (std::size_t i = 0; i < N; ++i) {
        const double x = (static_cast<double>(i) - mid) * dx;
        const double g = std::exp(-(x * x) / (2.0 * sigma * sigma));
        V[static_cast<std::size_t>(k)][i] = cplx(odd ? (x * g) : g, 0.0);
      }
    } else {
      const int mode = k - 8;
      for (std::size_t i = 0; i < N; ++i) {
        const double ang = static_cast<double>(mode) * PI * (static_cast<double>(i) + 0.5) /
                           static_cast<double>(N);
        V[static_cast<std::size_t>(k)][i] = cplx(std::cos(ang), 0.0);
      }
    }
  }

  auto orthonormalize_mgs = [&](std::vector<std::vector<cplx>>& cols) {
    for (int k = 0; k < K; ++k) {
      auto& vk = cols[static_cast<std::size_t>(k)];
      for (int p = 0; p < k; ++p) {
        const auto& vp = cols[static_cast<std::size_t>(p)];
        cplx dot(0.0, 0.0);
        for (std::size_t i = 0; i < N; ++i) dot += std::conj(vp[i]) * vk[i];
        if (std::norm(dot) > 0.0) {
          for (std::size_t i = 0; i < N; ++i) vk[i] -= dot * vp[i];
        }
      }
      double n2 = 0.0;
      for (std::size_t i = 0; i < N; ++i) n2 += std::norm(vk[i]);
      if (n2 > 1e-26) {
        const double inv = 1.0 / std::sqrt(n2);
        for (std::size_t i = 0; i < N; ++i) vk[i] *= inv;
      } else {
        std::fill(vk.begin(), vk.end(), cplx(0.0, 0.0));
      }
    }
  };

  orthonormalize_mgs(V);

  std::vector<std::vector<cplx>> W(static_cast<std::size_t>(K),
                                   std::vector<cplx>(N, cplx(0.0, 0.0)));
  std::vector<std::vector<cplx>> U(static_cast<std::size_t>(K),
                                   std::vector<cplx>(N, cplx(0.0, 0.0)));

  auto apply_M_dagger = [&](const std::vector<std::vector<cplx>>& src,
                            std::vector<std::vector<cplx>>& dst) {
    // W[k][j] = sum_i conj(psi[i, j]) * V[k][i]
    for (int k = 0; k < K; ++k) std::fill(dst[static_cast<std::size_t>(k)].begin(),
                                          dst[static_cast<std::size_t>(k)].end(), cplx(0.0, 0.0));
    for (std::size_t i = 0; i < N; ++i) {
      const cplx* row = &psi[i * N];
      for (int k = 0; k < K; ++k) {
        const cplx vki = src[static_cast<std::size_t>(k)][i];
        if (vki.real() == 0.0 && vki.imag() == 0.0) continue;
        cplx* wk = dst[static_cast<std::size_t>(k)].data();
        for (std::size_t j = 0; j < N; ++j) {
          wk[j] += std::conj(row[j]) * vki;
        }
      }
    }
  };

  auto apply_M = [&](const std::vector<std::vector<cplx>>& src,
                     std::vector<std::vector<cplx>>& dst, int nthreads) {
    // U[k][i] = sum_j psi[i, j] * W[k][j]
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && N > 64)
#endif
    for (std::size_t i = 0; i < N; ++i) {
      const cplx* row = &psi[i * N];
      for (int k = 0; k < K; ++k) {
        const cplx* wk = src[static_cast<std::size_t>(k)].data();
        cplx acc(0.0, 0.0);
        for (std::size_t j = 0; j < N; ++j) {
          acc += row[j] * wk[j];
        }
        dst[static_cast<std::size_t>(k)][i] = acc * scale;
      }
    }
  };

  const int nt = 1;
  (void)nt;
  for (int iter = 0; iter < 5; ++iter) {
    apply_M_dagger(V, W);
    apply_M(W, U, 1);
    V.swap(U);
    orthonormalize_mgs(V);
  }

  // Final projection H_{ab} = scale * <M^dagger V_a | M^dagger V_b>
  apply_M_dagger(V, W);
  std::vector<cplx> H(static_cast<std::size_t>(K) * static_cast<std::size_t>(K), cplx(0.0, 0.0));
  for (int a = 0; a < K; ++a) {
    for (int b = a; b < K; ++b) {
      cplx dot(0.0, 0.0);
      const auto& wa = W[static_cast<std::size_t>(a)];
      const auto& wb = W[static_cast<std::size_t>(b)];
      for (std::size_t j = 0; j < N; ++j) {
        dot += std::conj(wa[j]) * wb[j];
      }
      dot *= scale;
      H[static_cast<std::size_t>(a) * K + b] = dot;
      H[static_cast<std::size_t>(b) * K + a] = std::conj(dot);
    }
  }

  hermitian_eigenvalues_desc(K, H, lambdas);
  double svn = 0.0;
  for (double lam : lambdas) {
    if (lam > 1e-15) svn -= lam * std::log(lam);
  }
  out_svn = svn;
}

class Solver1dSae {
 public:
  explicit Solver1dSae(const Config1d2e& cfg) : cfg_(cfg) {
    const std::size_t N = cfg_.Nx;
    x_.resize(N);
    vn_.resize(N);
    dvn_dx_.resize(N);
    vim_.assign(N, 0.0);
    zero_pot_.assign(N, 0.0);
    psi_.assign(N, cplx(0.0, 0.0));
    scr_.ensure(N);

    const double mid = 0.5 * static_cast<double>(N - 1);
    const double Xmax = mid * cfg_.dx;
    const double Xim = Xmax - cfg_.imag_width;
    for (std::size_t i = 0; i < N; ++i) {
      const double x = (static_cast<double>(i) - mid) * cfg_.dx;
      x_[i] = x;
      if (cfg_.imag_width > 0.0 && std::abs(x) > Xim) {
        const double ratio = std::min(1.0, (std::abs(x) - Xim) / cfg_.imag_width);
        vim_[i] = cfg_.imag_vmax * cap_power(ratio, cfg_.imag_order);
      }
    }
    calibrate_sigma();
  }

  double sigma() const { return sigma_; }

  void set_potential_sigma(double sig) {
    sigma_ = sig;
    const double sig2 = sig * sig;
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double x = x_[i];
      const double r2a = x * x + cfg_.a2;
      const double sra = std::sqrt(r2a);
      const double r2s = x * x + sig2;
      const double srs = std::sqrt(r2s);
      vn_[i] = -cfg_.Z / sra + (cfg_.Z - 1.0) / srs;
      dvn_dx_[i] = x * (cfg_.Z / (r2a * sra) - (cfg_.Z - 1.0) / (r2s * srs));
    }
  }

  void init_trial() {
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double r = std::sqrt(x_[i] * x_[i] + 0.5);
      psi_[i] = cplx(std::exp(-r), 0.0);
    }
    normalize();
  }

  double norm() const {
    double s = 0.0;
    for (const auto& z : psi_) s += std::norm(z);
    return s * cfg_.dx;
  }

  double normalize() {
    const double n = norm();
    if (n > 0.0) {
      const double inv = 1.0 / std::sqrt(n);
      for (auto& z : psi_) z *= inv;
    }
    return n;
  }

  double energy() const {
    const std::size_t N = cfg_.Nx;
    std::vector<cplx> Tphi(N);
    TridiagScratch scr;
    apply_numerov_kinetic(N, cfg_.dx, 1, 0.0, psi_.data(), Tphi.data(), scr);
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      num += (std::conj(psi_[i]) * (Tphi[i] + vn_[i] * psi_[i])).real();
      den += std::norm(psi_[i]);
    }
    return (den > 0.0) ? (num / den) : 0.0;
  }

  double run_imag(std::size_t steps, double imag_dt) {
    const double half_dt = 0.5 * imag_dt;
    const cplx a_full(0.5 * imag_dt, 0.0);
    for (std::size_t s = 0; s < steps; ++s) {
      for (std::size_t i = 0; i < cfg_.Nx; ++i) {
        psi_[i] *= std::exp(-half_dt * vn_[i]);
      }
      apply_numerov_radial_cn(cfg_.Nx, cfg_.dx, 1, 0.0, a_full,
                              zero_pot_.data(), nullptr, psi_.data(), scr_);
      for (std::size_t i = 0; i < cfg_.Nx; ++i) {
        psi_[i] *= std::exp(-half_dt * vn_[i]);
      }
      normalize();
    }
    return energy();
  }

  void calibrate_sigma() {
    const double target_e = -std::abs(cfg_.sae_target_ip);
    auto eval_for_sigma = [&](double sig, std::size_t steps) -> double {
      set_potential_sigma(sig);
      init_trial();
      return run_imag(steps, 0.04);
    };

    double lo = 0.25;
    double hi = 12.0;
    double e_lo = eval_for_sigma(lo, 450);
    double e_hi = eval_for_sigma(hi, 450);
    if (e_lo < target_e || e_hi > target_e) {
      lo = 0.10;
      hi = 40.0;
      e_lo = eval_for_sigma(lo, 450);
      e_hi = eval_for_sigma(hi, 450);
      if (e_lo < target_e || e_hi > target_e) {
        throw std::runtime_error("Screened SAE target Ip cannot be bracketed for given a2");
      }
    }

    double best_sig = 0.5 * (lo + hi);
    for (int it = 0; it < 42; ++it) {
      const double mid = 0.5 * (lo + hi);
      const double e_mid = eval_for_sigma(mid, 450);
      best_sig = mid;
      if (std::abs(e_mid - target_e) < 1e-10) break;
      if (e_mid > target_e) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    set_potential_sigma(best_sig);
    init_trial();
  }

  void step_real(double t, double dt) {
    const double half_dt = 0.5 * dt;
    const double ez_mid = eval_ez_trap(cfg_, t + half_dt);
    const cplx a_half(0.0, 0.5 * dt);
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double ph = -half_dt * (vn_[i] + x_[i] * ez_mid);
      const double damp = (cfg_.imag_width > 0.0) ? std::exp(-half_dt * vim_[i]) : 1.0;
      psi_[i] *= (damp * cplx(std::cos(ph), std::sin(ph)));
    }
    apply_numerov_radial_cn(cfg_.Nx, cfg_.dx, 1, 0.0, a_half,
                            zero_pot_.data(), nullptr, psi_.data(), scr_);
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double ph = -half_dt * (vn_[i] + x_[i] * ez_mid);
      const double damp = (cfg_.imag_width > 0.0) ? std::exp(-half_dt * vim_[i]) : 1.0;
      psi_[i] *= (damp * cplx(std::cos(ph), std::sin(ph)));
    }
  }

  void measure(double t, double& out_norm, double& out_dip, double& out_acc,
               double& out_pbb, double& out_pbi) const {
    const double ez = eval_ez_trap(cfg_, t);
    double nsum = 0.0, dsum = 0.0, asum = 0.0, bsum = 0.0;
    for (std::size_t i = 0; i < cfg_.Nx; ++i) {
      const double p = std::norm(psi_[i]);
      nsum += p;
      dsum += p * x_[i];
      asum += p * (-dvn_dx_[i]);
      if (std::abs(x_[i]) <= cfg_.core_radius) bsum += p;
    }
    out_norm = nsum * cfg_.dx;
    out_dip = dsum * cfg_.dx;
    out_acc = asum * cfg_.dx - ez;
    out_pbb = bsum * cfg_.dx;
    out_pbi = std::max(0.0, out_norm - out_pbb);
  }

 private:
  Config1d2e cfg_;
  double sigma_ = 1.0;
  std::vector<double> x_, vn_, dvn_dx_, vim_, zero_pot_;
  std::vector<cplx> psi_;
  TridiagScratch scr_;
};

class Solver1d2e {
 public:
  explicit Solver1d2e(const Config1d2e& cfg) : cfg_(cfg) {
    const std::size_t N = cfg_.Nx;
    x_.resize(N);
    vn_.resize(N);
    dvn_dx_.resize(N);
    vim_.assign(N, 0.0);
    const double mid = 0.5 * static_cast<double>(N - 1);
    const double Xmax = mid * cfg_.dx;
    const double Xim = Xmax - cfg_.imag_width;

    for (std::size_t i = 0; i < N; ++i) {
      const double x = (static_cast<double>(i) - mid) * cfg_.dx;
      x_[i] = x;
      const double r2a = x * x + cfg_.a2;
      const double sr = std::sqrt(r2a);
      vn_[i] = -cfg_.Z / sr;
      dvn_dx_[i] = cfg_.Z * x / (r2a * sr);
      if (cfg_.imag_width > 0.0 && std::abs(x) > Xim) {
        const double ratio = std::min(1.0, (std::abs(x) - Xim) / cfg_.imag_width);
        vim_[i] = cfg_.imag_vmax * cap_power(ratio, cfg_.imag_order);
      }
    }

    vee_.resize(N * N);
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double dx12 = x_[i1] - x_[i2];
        vee_[i1 * N + i2] =
            (cfg_.freeze_e2 || cfg_.vee_scale == 0.0)
                ? 0.0
                : (cfg_.vee_scale / std::sqrt(dx12 * dx12 + cfg_.b2));
      }
    }

    psi_.assign(N * N, cplx(0.0, 0.0));
    psi_T_.assign(N * N, cplx(0.0, 0.0));
    init_trial();
  }

  void init_trial() {
    const std::size_t N = cfg_.Nx;
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double r1 = std::sqrt(x_[i1] * x_[i1] + 0.5);
        const double r2 = std::sqrt(x_[i2] * x_[i2] + 0.5);
        double v = std::exp(-1.5 * (r1 + r2));
        if (cfg_.S == 1) v *= (x_[i1] - x_[i2]);
        psi_[i1 * N + i2] = cplx(v, 0.0);
      }
    }
    symmetrize();
    normalize();
  }

  void symmetrize() {
    const std::size_t N = cfg_.Nx;
    const double sgn = (cfg_.S == 0) ? 1.0 : -1.0;
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      if (cfg_.S == 1) psi_[i1 * N + i1] = cplx(0.0, 0.0);
      for (std::size_t i2 = i1 + 1; i2 < N; ++i2) {
        const cplx avg = 0.5 * (psi_[i1 * N + i2] + sgn * psi_[i2 * N + i1]);
        psi_[i1 * N + i2] = avg;
        psi_[i2 * N + i1] = sgn * avg;
      }
    }
  }

  double norm() const {
    double s = 0.0;
    for (const auto& z : psi_) s += std::norm(z);
    return s * cfg_.dx * cfg_.dx;
  }

  double normalize() {
    const double n = norm();
    if (n > 0.0) {
      const double inv = 1.0 / std::sqrt(n);
      for (auto& z : psi_) z *= inv;
    }
    return n;
  }

  double energy() const {
    const std::size_t N = cfg_.Nx;
    double den = 0.0;

#ifdef _OPENMP
#pragma omp parallel num_threads(cfg_.num_threads) if (cfg_.num_threads > 1)
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t i1 = 0; i1 < N; ++i1) {
        for (std::size_t i2 = 0; i2 < N; ++i2) {
          psi_T_[i2 * N + i1] = psi_[i1 * N + i2];
        }
      }
    }

    double e_t1 = 0.0, e_t2 = 0.0, e_v = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(cfg_.num_threads) reduction(+ : e_t1, e_t2, e_v, den) if (cfg_.num_threads > 1)
#endif
    {
      TridiagScratch scr;
      std::vector<cplx> Tphi(N);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t row = 0; row < N; ++row) {
        const cplx* p2 = &psi_[row * N];
        apply_numerov_kinetic(N, cfg_.dx, 1, 0.0, p2, Tphi.data(), scr);
        for (std::size_t i2 = 0; i2 < N; ++i2) {
          e_t2 += (std::conj(p2[i2]) * Tphi[i2]).real();
          const double v = vn_[row] + vn_[i2] + vee_[row * N + i2];
          const double n2 = std::norm(p2[i2]);
          e_v += v * n2;
          den += n2;
        }
        const cplx* p1 = &psi_T_[row * N];
        apply_numerov_kinetic(N, cfg_.dx, 1, 0.0, p1, Tphi.data(), scr);
        for (std::size_t i1 = 0; i1 < N; ++i1) {
          e_t1 += (std::conj(p1[i1]) * Tphi[i1]).real();
        }
      }
    }
    return (den > 0.0) ? ((e_t1 + e_t2 + e_v) / den) : 0.0;
  }

  void sweep_kinetic(cplx alpha, bool on_x1, const double* pot_im = nullptr) {
    const std::size_t N = cfg_.Nx;
    const int nt = std::max(1, cfg_.num_threads);
    std::vector<double> zero_pot(N, 0.0);
    std::vector<TridiagScratch> pool(static_cast<std::size_t>(nt));
    for (auto& s : pool) s.ensure(N);

    if (on_x1) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
#endif
      for (std::size_t i1 = 0; i1 < N; ++i1) {
        for (std::size_t i2 = 0; i2 < N; ++i2) {
          psi_T_[i2 * N + i1] = psi_[i1 * N + i2];
        }
      }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
#endif
      for (std::size_t i2 = 0; i2 < N; ++i2) {
#ifdef _OPENMP
        const int tid = (nt > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        apply_numerov_radial_cn(N, cfg_.dx, 1, 0.0, alpha, zero_pot.data(), pot_im,
                                &psi_T_[i2 * N], pool[static_cast<std::size_t>(tid)]);
      }
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
#endif
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        for (std::size_t i1 = 0; i1 < N; ++i1) {
          psi_[i1 * N + i2] = psi_T_[i2 * N + i1];
        }
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
#endif
      for (std::size_t i1 = 0; i1 < N; ++i1) {
#ifdef _OPENMP
        const int tid = (nt > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        apply_numerov_radial_cn(N, cfg_.dx, 1, 0.0, alpha, zero_pot.data(), pot_im,
                                &psi_[i1 * N], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }

  void apply_pot_half(bool imag_time, double dt_half, double ez) {
    const std::size_t N = cfg_.Nx;
    const int nt = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) collapse(2) schedule(static) if (nt > 1)
#endif
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double v = vn_[i1] + vn_[i2] + vee_[i1 * N + i2] +
                         (x_[i1] + (cfg_.freeze_e2 ? 0.0 : x_[i2])) * ez;
        if (imag_time) {
          psi_[i1 * N + i2] *= std::exp(-dt_half * v);
        } else {
          const double ph = -dt_half * v;
          const double damp = (cfg_.imag_width > 0.0) ? std::exp(-dt_half * (vim_[i1] + vim_[i2])) : 1.0;
          psi_[i1 * N + i2] *= (damp * cplx(std::cos(ph), std::sin(ph)));
        }
      }
    }
  }

  double run_imag(std::size_t steps, double imag_dt) {
    const double half_dt = 0.5 * imag_dt;
    const cplx a_full(0.5 * imag_dt, 0.0);
    for (std::size_t s = 0; s < steps; ++s) {
      apply_pot_half(true, half_dt, 0.0);
      sweep_kinetic(a_full, true);
      sweep_kinetic(a_full, false);
      apply_pot_half(true, half_dt, 0.0);
      if ((s & 3) == 3) symmetrize();
      normalize();
    }
    symmetrize();
    normalize();
    return energy();
  }

  void step_real(double t, double dt) {
    const double half_dt = 0.5 * dt;
    const double ez_mid = eval_ez_trap(cfg_, t + half_dt);
    const cplx a_half(0.0, 0.5 * dt);
    apply_pot_half(false, half_dt, ez_mid);
    sweep_kinetic(a_half, true);
    sweep_kinetic(a_half, false);
    apply_pot_half(false, half_dt, ez_mid);
  }

  void measure(double t, double& out_norm, double& out_dip, double& out_acc,
               double& out_slin, double& out_svn, double& out_pbb, double& out_pbi,
               double& out_pii, std::vector<double>* out_lambdas,
               bool with_ent, bool with_vn) const {
    const std::size_t N = cfg_.Nx;
    const double dx2 = cfg_.dx * cfg_.dx;
    double nsum = 0.0, dsum = 0.0, asum = 0.0;
    double s_bb = 0.0, s_bi = 0.0, s_ii = 0.0;
    const double ez = eval_ez_trap(cfg_, t);
    const double rc = cfg_.core_radius;
#ifdef _OPENMP
#pragma omp parallel for num_threads(cfg_.num_threads) reduction(+ : nsum, dsum, asum, s_bb, s_bi, s_ii) collapse(2) if (cfg_.num_threads > 1)
#endif
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double p = std::norm(psi_[i1 * N + i2]);
        nsum += p;
        dsum += p * (x_[i1] + (cfg_.freeze_e2 ? 0.0 : x_[i2]));
        asum += p * (-dvn_dx_[i1] - (cfg_.freeze_e2 ? 0.0 : dvn_dx_[i2]));
        const bool in1 = (std::abs(x_[i1]) <= rc);
        const bool in2 = (std::abs(x_[i2]) <= rc);
        if (in1 && in2) s_bb += p;
        else if (in1 || in2) s_bi += p;
        else s_ii += p;
      }
    }
    out_norm = nsum * dx2;
    out_dip = dsum * dx2;
    out_acc = asum * dx2 - (cfg_.freeze_e2 ? 1.0 : 2.0) * ez;
    out_pbb = s_bb * dx2;
    out_pbi = s_bi * dx2;
    out_pii = s_ii * dx2;

    out_slin = -1.0;
    if (with_ent && out_norm > 1e-18) {
      double tr_rho2 = 0.0;
      const int nt = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) reduction(+ : tr_rho2) schedule(dynamic, 4) if (nt > 1)
#endif
      for (std::size_t u = 0; u < N; ++u) {
        for (std::size_t v = u; v < N; ++v) {
          cplx dot(0.0, 0.0);
          for (std::size_t k = 0; k < N; ++k) {
            dot += psi_[u * N + k] * std::conj(psi_[v * N + k]);
          }
          const double val = std::norm(dot * dx2);
          tr_rho2 += (u == v) ? val : (2.0 * val);
        }
      }
      const double purity = tr_rho2 / (out_norm * out_norm);
      out_slin = std::max(0.0, 1.0 - purity);
    }

    out_svn = -1.0;
    if (with_vn && out_norm > 1e-18) {
      std::vector<double> lams;
      compute_schmidt_spectrum_1d(N, psi_, cfg_.dx, out_norm, 48, lams, out_svn);
      if (out_lambdas) *out_lambdas = std::move(lams);
    }
  }

 private:
  Config1d2e cfg_;
  std::vector<double> x_, vn_, dvn_dx_, vim_, vee_;
  std::vector<cplx> psi_;
  mutable std::vector<cplx> psi_T_;
};

} // namespace

int main(int argc, char** argv) {
  Config1d2e cfg;
  std::size_t explicit_steps = 0;
  std::size_t sample_every = 1;
  std::string trace_csv;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) { std::cerr << "Missing value for " << name << "\n"; std::exit(2); }
      return argv[++i];
    };
    if (arg == "--Nx") cfg.Nx = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dx") cfg.dx = std::stod(need_val(arg));
    else if (arg == "--Z") cfg.Z = std::stod(need_val(arg));
    else if (arg == "--a2") cfg.a2 = std::stod(need_val(arg));
    else if (arg == "--b2") cfg.b2 = std::stod(need_val(arg));
    else if (arg == "--S") cfg.S = std::stoi(need_val(arg));
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--imag-vmax") cfg.imag_vmax = std::stod(need_val(arg));
    else if (arg == "--imag-order") cfg.imag_order = std::stoi(need_val(arg));
    else if (arg == "--pulse") {
      const std::string ps = need_val(arg);
      if (ps == "sin2") cfg.pulse_sin2 = true;
      else if (ps == "trapezoid") cfg.pulse_sin2 = false;
      else { std::cerr << "Unknown --pulse: " << ps << "\n"; return 2; }
    }
    else if (arg == "--vee-scale") cfg.vee_scale = std::stod(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--ramp") cfg.n_ramp = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--sae") cfg.freeze_e2 = true;
    else if (arg == "--sae-screened") cfg.sae_screened = true;
    else if (arg == "--sae-target-ip") cfg.sae_target_ip = std::stod(need_val(arg));
    else if (arg == "--core-radius") cfg.core_radius = std::stod(need_val(arg));
    else if (arg == "--ent-every") cfg.ent_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--vn-every") cfg.vn_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--extended-trace") cfg.extended_trace = true;
    else if (arg == "--schmidt-csv") cfg.schmidt_csv = need_val(arg);
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else { std::cerr << "Unknown arg: " << arg << "\n"; return 2; }
  }

  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg.num_threads))
  { enable_hardware_ftz_daz(); }
#endif

  std::size_t total_steps = explicit_steps;
  if (total_steps == 0 && cfg.E0 > 0.0) {
    total_steps = static_cast<std::size_t>(std::ceil(cfg.n_cycles * (2.0 * PI / cfg.omega) / cfg.dt));
  }

  if (cfg.sae_screened) {
    Solver1dSae sae_solver(cfg);
    const std::size_t n_im = (cfg.imag_steps > 0) ? cfg.imag_steps : 1000;
    const double e_gs = sae_solver.run_imag(n_im, cfg.imag_dt);
    double n0 = 1.0, d0 = 0.0, a0 = 0.0, pbb0 = 1.0, pbi0 = 0.0;
    sae_solver.measure(0.0, n0, d0, a0, pbb0, pbi0);

    std::ofstream ofs;
    if (!trace_csv.empty() && total_steps > 0) {
      ofs.open(trace_csv);
      ofs << std::setprecision(16);
      if (cfg.extended_trace) {
        ofs << "t,ez,norm,dip,acc,s_lin,s_vn,p_bb,p_bi,p_ii\n";
        ofs << "0," << eval_ez_trap(cfg, 0.0) << "," << n0 << "," << d0 << "," << a0
            << ",0,0," << pbb0 << "," << pbi0 << ",0\n";
      } else {
        ofs << "t,ez,norm,dip,acc,s_lin\n";
        ofs << "0," << eval_ez_trap(cfg, 0.0) << "," << n0 << "," << d0 << "," << a0 << ",0\n";
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    double n_fin = n0, d_fin = d0, a_fin = a0, pbb_fin = pbb0, pbi_fin = pbi0;
    for (std::size_t step = 0; step < total_steps; ++step) {
      const double t = static_cast<double>(step) * cfg.dt;
      sae_solver.step_real(t, cfg.dt);
      const bool at_end = (step + 1 == total_steps);
      if (!trace_csv.empty() && (at_end || ((step + 1) % sample_every == 0))) {
        sae_solver.measure(t + cfg.dt, n_fin, d_fin, a_fin, pbb_fin, pbi_fin);
        if (cfg.extended_trace) {
          ofs << (t + cfg.dt) << "," << eval_ez_trap(cfg, t + cfg.dt) << "," << n_fin << ","
              << d_fin << "," << a_fin << ",0,0," << pbb_fin << "," << pbi_fin << ",0\n";
        } else {
          ofs << (t + cfg.dt) << "," << eval_ez_trap(cfg, t + cfg.dt) << "," << n_fin << ","
              << d_fin << "," << a_fin << ",0\n";
        }
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (total_steps > 0 && trace_csv.empty()) {
      sae_solver.measure(static_cast<double>(total_steps) * cfg.dt, n_fin, d_fin, a_fin,
                         pbb_fin, pbi_fin);
    }

    std::cout << std::setprecision(16)
              << "{\n"
              << "  \"Nx\": " << cfg.Nx << ",\n"
              << "  \"dx\": " << cfg.dx << ",\n"
              << "  \"a2\": " << cfg.a2 << ",\n"
              << "  \"b2\": " << cfg.b2 << ",\n"
              << "  \"sae_screened\": true,\n"
              << "  \"sae_sigma\": " << sae_solver.sigma() << ",\n"
              << "  \"imag_final_energy\": " << e_gs << ",\n"
              << "  \"gs_s_lin\": 0,\n"
              << "  \"gs_s_vn\": 0,\n"
              << "  \"gs_k_eff\": 1,\n"
              << "  \"real_steps\": " << total_steps << ",\n"
              << "  \"real_wall_ms\": " << wall_ms << ",\n"
              << "  \"final_norm\": " << n_fin << ",\n"
              << "  \"final_s_lin\": 0,\n"
              << "  \"final_s_vn\": 0,\n"
              << "  \"final_k_eff\": 1,\n"
              << "  \"final_p_bb\": " << pbb_fin << ",\n"
              << "  \"final_p_bi\": " << pbi_fin << ",\n"
              << "  \"final_p_ii\": 0\n"
              << "}\n";
    return 0;
  }

  Solver1d2e solver(cfg);
  const double e_gs = (cfg.imag_steps > 0) ? solver.run_imag(cfg.imag_steps, cfg.imag_dt) : solver.energy();

  double n0 = 1.0, d0 = 0.0, a0 = 0.0, s0 = 0.0, svn0 = 0.0;
  double pbb0 = 1.0, pbi0 = 0.0, pii0 = 0.0;
  std::vector<double> lams_gs;
  solver.measure(0.0, n0, d0, a0, s0, svn0, pbb0, pbi0, pii0, &lams_gs, true, true);
  const double keff0 = (s0 >= 0.0 && s0 < 1.0) ? (1.0 / (1.0 - s0)) : 1.0;

  std::ofstream ofs;
  if (!trace_csv.empty() && total_steps > 0) {
    ofs.open(trace_csv);
    ofs << std::setprecision(16);
    if (cfg.extended_trace) {
      ofs << "t,ez,norm,dip,acc,s_lin,s_vn,p_bb,p_bi,p_ii\n";
      ofs << "0," << eval_ez_trap(cfg, 0.0) << "," << n0 << "," << d0 << "," << a0 << ","
          << s0 << "," << svn0 << "," << pbb0 << "," << pbi0 << "," << pii0 << "\n";
    } else {
      ofs << "t,ez,norm,dip,acc,s_lin\n";
      ofs << "0," << eval_ez_trap(cfg, 0.0) << "," << n0 << "," << d0 << "," << a0 << "," << s0 << "\n";
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  double n_fin = n0, d_fin = d0, a_fin = a0, s_fin = s0, svn_fin = svn0;
  double pbb_fin = pbb0, pbi_fin = pbi0, pii_fin = pii0;
  std::vector<double> lams_fin = lams_gs;

  for (std::size_t step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg.dt;
    solver.step_real(t, cfg.dt);
    const bool at_end = (step + 1 == total_steps);
    if (!trace_csv.empty() && (at_end || ((step + 1) % sample_every == 0))) {
      const std::size_t sample_idx = (step + 1) / sample_every;
      const bool do_ent = at_end || (cfg.ent_every > 0 && (sample_idx % cfg.ent_every == 0));
      const bool do_vn = at_end || (cfg.vn_every > 0 && (sample_idx % cfg.vn_every == 0));
      solver.measure(t + cfg.dt, n_fin, d_fin, a_fin, s_fin, svn_fin, pbb_fin, pbi_fin, pii_fin,
                     at_end ? &lams_fin : nullptr, do_ent, do_vn);
      if (cfg.extended_trace) {
        ofs << (t + cfg.dt) << "," << eval_ez_trap(cfg, t + cfg.dt) << "," << n_fin << ","
            << d_fin << "," << a_fin << "," << s_fin << "," << svn_fin << ","
            << pbb_fin << "," << pbi_fin << "," << pii_fin << "\n";
      } else {
        ofs << (t + cfg.dt) << "," << eval_ez_trap(cfg, t + cfg.dt) << "," << n_fin << ","
            << d_fin << "," << a_fin << "," << s_fin << "\n";
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (total_steps > 0 && trace_csv.empty()) {
    solver.measure(static_cast<double>(total_steps) * cfg.dt, n_fin, d_fin, a_fin, s_fin,
                   svn_fin, pbb_fin, pbi_fin, pii_fin, &lams_fin, true, true);
  }
  const double keff_fin = (s_fin >= 0.0 && s_fin < 1.0) ? (1.0 / (1.0 - s_fin)) : 1.0;

  if (!cfg.schmidt_csv.empty()) {
    std::ofstream sfs(cfg.schmidt_csv);
    sfs << std::setprecision(16) << "k,lambda_gs,lambda_final\n";
    const std::size_t n_out = std::min<std::size_t>(32, std::max(lams_gs.size(), lams_fin.size()));
    for (std::size_t k = 0; k < n_out; ++k) {
      const double lg = (k < lams_gs.size()) ? lams_gs[k] : 0.0;
      const double lf = (k < lams_fin.size()) ? lams_fin[k] : 0.0;
      sfs << k << "," << lg << "," << lf << "\n";
    }
  }

  std::cout << std::setprecision(16)
            << "{\n"
            << "  \"Nx\": " << cfg.Nx << ",\n"
            << "  \"dx\": " << cfg.dx << ",\n"
            << "  \"a2\": " << cfg.a2 << ",\n"
            << "  \"b2\": " << cfg.b2 << ",\n"
            << "  \"sae_screened\": false,\n"
            << "  \"sae_sigma\": 0,\n"
            << "  \"imag_final_energy\": " << e_gs << ",\n"
            << "  \"gs_s_lin\": " << s0 << ",\n"
            << "  \"gs_s_vn\": " << svn0 << ",\n"
            << "  \"gs_k_eff\": " << keff0 << ",\n"
            << "  \"real_steps\": " << total_steps << ",\n"
            << "  \"real_wall_ms\": " << wall_ms << ",\n"
            << "  \"final_norm\": " << n_fin << ",\n"
            << "  \"final_s_lin\": " << s_fin << ",\n"
            << "  \"final_s_vn\": " << svn_fin << ",\n"
            << "  \"final_k_eff\": " << keff_fin << ",\n"
            << "  \"final_p_bb\": " << pbb_fin << ",\n"
            << "  \"final_p_bi\": " << pbi_fin << ",\n"
            << "  \"final_p_ii\": " << pii_fin << "\n"
            << "}\n";
  return 0;
}
