#if defined(__GNUC__) && !defined(__clang__)
// Work around GCC 15 AVX2/FMA SLP complex-pattern miscompilation in Mode 44
#pragma GCC optimize("no-tree-slp-vectorize")
#endif

#include "qprop1e.hpp"

#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef USE_MPI
#include <mpi.h>
#endif

namespace lineshine {

Qprop1eSolver::Qprop1eSolver(const Qprop1eConfig& cfg) : cfg_(cfg) {
  if (cfg_.qprop_dim != 34 && cfg_.qprop_dim != 44) {
    throw std::invalid_argument("qprop_dim must be 34 or 44");
  }
  if (cfg_.Nr == 0 || cfg_.L <= 0) {
    throw std::invalid_argument("Nr and L must be positive");
  }

  if (cfg_.qprop_dim == 34) {
    const int abs_m0 = std::abs(cfg_.m0);
    // Channels run from l = |m0| .. |m0| + L - 1 (for m0 == 0: 0..L-1)
    n_chan_ = static_cast<std::size_t>(cfg_.L);
    chan_l_.resize(n_chan_);
    chan_m_.assign(n_chan_, cfg_.m0);
    for (int i = 0; i < cfg_.L; ++i) {
      chan_l_[i] = abs_m0 + i;
    }
  } else {
    const std::size_t full_lm = static_cast<std::size_t>(cfg_.L) * static_cast<std::size_t>(cfg_.L);
    lm_to_chan_.assign(full_lm, -1);
    chan_l_.clear();
    chan_m_.clear();
    chan_l_.reserve(cfg_.even_z_parity ? (full_lm / 2 + static_cast<std::size_t>(cfg_.L)) : full_lm);
    chan_m_.reserve(chan_l_.capacity());
    for (int l = 0; l < cfg_.L; ++l) {
      for (int m = -l; m <= l; ++m) {
        if (cfg_.even_z_parity && (((l + m) & 1) != 0)) continue;
        const int c = static_cast<int>(chan_l_.size());
        lm_to_chan_[static_cast<std::size_t>(lm_index(l, m))] = c;
        chan_l_.push_back(l);
        chan_m_.push_back(m);
      }
    }
    n_chan_ = chan_l_.size();
  }

  phi_.assign(n_chan_ * cfg_.Nr, cplx(0.0, 0.0));
  precompute_potentials();
  precompute_angular_couplings();
  const std::size_t n_scr = static_cast<std::size_t>(std::max(1, cfg_.num_threads));
  scr_pool_.resize(n_scr);
  for (auto& s : scr_pool_) s.ensure(cfg_.Nr);
}

double Qprop1eSolver::nuclear_potential(double r) const {
  if (cfg_.he_sae) {
    // Tong & Lin, J. Phys. B 38, 2593 (2005) Table 1 for 3D He (Z_core=2, Z_asymp=1)
    constexpr double a1 = 1.231, a2 = 0.662, a3 = -1.325, a4 = 1.236, a5 = -0.231, a6 = 0.480;
    const double f = 1.0 + a1 * std::exp(-a2 * r) + a3 * r * std::exp(-a4 * r) + a5 * std::exp(-a6 * r);
    return -f / r;
  }
  if (cfg_.pot_cutoff <= 0.0) {
    return -cfg_.Z / r;
  }
  const double Rco = cfg_.pot_cutoff;
  if (r < Rco) {
    return -cfg_.Z / r;
  } else if (r < 2.0 * Rco) {
    return -cfg_.Z * (2.0 * Rco - r) / (Rco * Rco);
  }
  return 0.0;
}

double Qprop1eSolver::nuclear_dUdr(double r) const {
  if (cfg_.he_sae) {
    constexpr double a1 = 1.231, a2 = 0.662, a3 = -1.325, a4 = 1.236, a5 = -0.231, a6 = 0.480;
    const double e2 = std::exp(-a2 * r);
    const double e4 = std::exp(-a4 * r);
    const double e6 = std::exp(-a6 * r);
    const double f = 1.0 + a1 * e2 + a3 * r * e4 + a5 * e6;
    const double fp = -a1 * a2 * e2 + a3 * (1.0 - a4 * r) * e4 - a5 * a6 * e6;
    return (f - r * fp) / (r * r);
  }
  if (cfg_.pot_cutoff <= 0.0) {
    return cfg_.Z / (r * r);
  }
  const double Rco = cfg_.pot_cutoff;
  if (r < Rco) {
    return cfg_.Z / (r * r);
  } else if (r < 2.0 * Rco) {
    return cfg_.Z / (Rco * Rco);
  }
  return 0.0;
}

void Qprop1eSolver::precompute_potentials() {
  const std::size_t Nr = cfg_.Nr;
  static_real_.resize(n_chan_ * Nr);
  pot_imag_.assign(Nr, 0.0);
  dUdr_.resize(Nr);

  const double Rmax = static_cast<double>(Nr) * cfg_.dr;
  const double Wim = cfg_.imag_width;
  const double Rim = Rmax - Wim;

  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg_.dr;
    const double U = nuclear_potential(r);
    dUdr_[i] = nuclear_dUdr(r);

    if (Wim > 0.0 && r > Rim) {
      const double ratio = std::min(1.0, (r - Rim) / Wim);
      // -i * V_im(r) => imag part is negative
      pot_imag_[i] = -cfg_.imag_vmax * cap_power(ratio, cfg_.imag_order);
    }

    const double inv_2r2 = 0.5 / (r * r);
    for (std::size_t c = 0; c < n_chan_; ++c) {
      const double l_d = static_cast<double>(chan_l_[c]);
      static_real_[c * Nr + i] = U + l_d * (l_d + 1.0) * inv_2r2;
    }
  }
}

void Qprop1eSolver::precompute_angular_couplings() {
  if (cfg_.qprop_dim == 34) {
    c_lm0_.resize(static_cast<std::size_t>(std::max(0, cfg_.L - 1)));
    const double m2 = static_cast<double>(cfg_.m0) * cfg_.m0;
    for (int i = 0; i + 1 < cfg_.L; ++i) {
      const double l = static_cast<double>(chan_l_[i]);
      const double num = (l + 1.0) * (l + 1.0) - m2;
      const double den = (2.0 * l + 1.0) * (2.0 * l + 3.0);
      c_lm0_[i] = std::sqrt(num / den);
    }
  } else {
    pairs44_by_l_p1_.assign(std::max(0, cfg_.L - 1), {});
    pairs44_by_l_m1_.assign(std::max(0, cfg_.L - 1), {});
    pairs44_even_p1_.clear();
    pairs44_even_m1_.clear();
    pairs44_odd_p1_.clear();
    pairs44_odd_m1_.clear();

    for (int l = 0; l + 1 < cfg_.L; ++l) {
      for (int m = -l; m <= l; ++m) {
        const int idx_a = lm_to_chan_[static_cast<std::size_t>(lm_index(l, m))];
        if (idx_a < 0) continue;
        // Delta m = +1 -> (l+1, m+1)
        {
          const int idx_b = lm_to_chan_[static_cast<std::size_t>(lm_index(l + 1, m + 1))];
          if (idx_b >= 0) {
            const double num = static_cast<double>((l + m + 1) * (l + m + 2));
            const double den = static_cast<double>((2 * l + 1) * (2 * l + 3));
            const double beta = 0.5 * std::sqrt(num / den);
            Pair44 p{idx_a, idx_b, l, beta, +1};
            pairs44_by_l_p1_[l].push_back(p);
            if ((l & 1) == 0) pairs44_even_p1_.push_back(p);
            else pairs44_odd_p1_.push_back(p);
          }
        }
        // Delta m = -1 -> (l+1, m-1)
        {
          const int idx_b = lm_to_chan_[static_cast<std::size_t>(lm_index(l + 1, m - 1))];
          if (idx_b >= 0) {
            const double num = static_cast<double>((l - m + 1) * (l - m + 2));
            const double den = static_cast<double>((2 * l + 1) * (2 * l + 3));
            const double beta = 0.5 * std::sqrt(num / den);
            Pair44 p{idx_a, idx_b, l, beta, -1};
            pairs44_by_l_m1_[l].push_back(p);
            if ((l & 1) == 0) pairs44_even_m1_.push_back(p);
            else pairs44_odd_m1_.push_back(p);
          }
        }
      }
    }
  }
}

void Qprop1eSolver::init_random_s_wave(unsigned int seed) {
  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> dist(-1.0, 1.0);
  const std::size_t Nr = cfg_.Nr;
  // Channel 0 is l = 0 (if m0 == 0)
  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg_.dr;
    // Slight damping at far boundary so initial random energy is bounded well
    const double mask = std::exp(-0.02 * r);
    phi_[i] = cplx(dist(rng) * mask, dist(rng) * mask);
  }
  normalize();
}

void Qprop1eSolver::init_hydrogenic_1s() {
  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  const std::size_t Nr = cfg_.Nr;
  const double Z = cfg_.Z;
  const double pre = 2.0 * std::pow(Z, 1.5);
  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg_.dr;
    phi_[i] = cplx(pre * r * std::exp(-Z * r), 0.0);
  }
  normalize();
}

double Qprop1eSolver::norm() const {
  const double* ptr = reinterpret_cast<const double*>(phi_.data());
  const std::size_t n2 = 2 * phi_.size();
  double sum = 0.0;
  for (std::size_t i = 0; i < n2; ++i) {
    sum += ptr[i] * ptr[i];
  }
  return sum * cfg_.dr;
}

double Qprop1eSolver::normalize() {
  const double n = norm();
  if (n > 0.0) {
    const double inv = 1.0 / std::sqrt(n);
    for (auto& z : phi_) {
      z *= inv;
    }
  }
  return n;
}

double Qprop1eSolver::field_free_energy() const {
  const std::size_t Nr = cfg_.Nr;
  double num_e = 0.0;
  double den_n = 0.0;

#ifdef _OPENMP
  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);
#else
  const int nthreads = 1;
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : num_e, den_n)
#endif
  {
    TridiagScratch scr;
    std::vector<cplx> Tphi(Nr);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
      const cplx* pc = &phi_[c * Nr];
      const double* vr = &static_real_[c * Nr];
      apply_numerov_kinetic(Nr, cfg_.dr, chan_l_[c], cfg_.Z, pc, Tphi.data(), scr);
      for (std::size_t i = 0; i < Nr; ++i) {
        const cplx val = std::conj(pc[i]) * (Tphi[i] + vr[i] * pc[i]);
        num_e += val.real();
        den_n += std::norm(pc[i]);
      }
    }
  }
  return (den_n > 0.0) ? (num_e / den_n) : 0.0;
}

void Qprop1eSolver::step_hat(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const double* pimag = (cfg_.imag_width > 0.0) ? pot_imag_.data() : nullptr;

#ifdef _OPENMP
  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);
#else
  const int nthreads = 1;
#endif

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_chan_ > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1 && n_chan_ > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    TridiagScratch& scr = scr_pool_[static_cast<std::size_t>(tid)];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
      apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                              &static_real_[c * Nr], pimag, &phi_[c * Nr], scr);
    }
  }
}

double Qprop1eSolver::run_imaginary_time(std::size_t steps, double imag_dt) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  // Note: during imaginary time evolution (field-free, absorber disabled for bound state)
  const std::size_t Nr = cfg_.Nr;
  const cplx alpha(0.5 * imag_dt, 0.0);

#ifdef _OPENMP
  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);
#else
  const int nthreads = 1;
#endif

  TridiagScratch scr_serial;
  scr_serial.ensure(Nr);
  auto& pool = scr_pool_;

  for (std::size_t ts = 0; ts < steps; ++ts) {
    if (nthreads == 1 || n_chan_ == 1) {
      for (std::size_t c = 0; c < n_chan_; ++c) {
        apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                                &static_real_[c * Nr], nullptr, &phi_[c * Nr],
                                scr_serial);
      }
    } else {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static)
#endif
      for (std::size_t c = 0; c < n_chan_; ++c) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                                &static_real_[c * Nr], nullptr, &phi_[c * Nr],
                                pool[static_cast<std::size_t>(tid)]);
      }
    }
    normalize();
  }
  return field_free_energy();
}

void Qprop1eSolver::eval_fields(double t, double& ax, double& ay, double& az,
                                double& ex, double& ey, double& ez) const {
  ax = ay = az = ex = ey = ez = 0.0;
  const double w = cfg_.omega;
  const double E0 = cfg_.E0;
  if (cfg_.pulse == PulseShape::NONE || w <= 0.0 || E0 == 0.0 || t < 0.0) {
    return;
  }
  const double A0 = E0 / w;
  const double Tp = cfg_.n_cycles * (2.0 * PI / w);

  switch (cfg_.pulse) {
    case PulseShape::NONE:
      return;

    case PulseShape::SIN2_VPOT: {
      if (t > Tp) return;
      const double phi_env = (w * t) / (2.0 * cfg_.n_cycles);
      const double s_env = std::sin(phi_env);
      const double f = s_env * s_env;
      const double df = (w / (2.0 * cfg_.n_cycles)) * std::sin(2.0 * phi_env);
      const double phase = w * t + cfg_.cep;
      const double s_car = std::sin(phase);
      const double c_car = std::cos(phase);
      az = A0 * f * s_car;
      ez = -A0 * (df * s_car + w * f * c_car);
      return;
    }

    case PulseShape::TRAPEZOID_VPOT: {
      if (t > Tp) return;
      const double Tramp = cfg_.n_ramp * (2.0 * PI / w);
      double f = 1.0;
      double df = 0.0;
      if (t < Tramp) {
        const double arg = (0.5 * PI * t) / Tramp;
        const double s = std::sin(arg);
        f = s * s;
        df = (0.5 * PI / Tramp) * std::sin(2.0 * arg);
      } else if (t > Tp - Tramp) {
        const double s_time = Tp - t;
        const double arg = (0.5 * PI * s_time) / Tramp;
        const double s = std::sin(arg);
        f = s * s;
        df = -(0.5 * PI / Tramp) * std::sin(2.0 * arg);
      }
      const double phase = w * t + cfg_.cep;
      const double s_car = std::sin(phase);
      const double c_car = std::cos(phase);
      az = A0 * f * s_car;
      ez = -A0 * (df * s_car + w * f * c_car);
      return;
    }

    case PulseShape::CW_CIRCULAR: {
      // Check against Bauer & Koval Eq. (88), (98): Ex = E0 cos(wt), Ey = -E0 sin(wt)
      const double s = std::sin(w * t);
      const double c = std::cos(w * t);
      ax = -A0 * s;
      ay = -A0 * c;
      ex = E0 * c;
      ey = -E0 * s;
      return;
    }

    case PulseShape::SIN2_CIRCULAR: {
      if (t > Tp) return;
      const double phi_env = (w * t) / (2.0 * cfg_.n_cycles);
      const double s_env = std::sin(phi_env);
      const double f = s_env * s_env;
      const double df = (w / (2.0 * cfg_.n_cycles)) * std::sin(2.0 * phi_env);
      const double s = std::sin(w * t);
      const double c = std::cos(w * t);
      ax = A0 * f * s;
      ay = A0 * f * c;
      ex = -A0 * (df * s + w * f * c);
      ey = -A0 * (df * c - w * f * s);
      return;
    }

    case PulseShape::SIN2_ELLIP: {
      if (t > Tp) return;
      const double phi_env = (w * t) / (2.0 * cfg_.n_cycles);
      const double s_env = std::sin(phi_env);
      const double f = s_env * s_env;
      const double df = (w / (2.0 * cfg_.n_cycles)) * std::sin(2.0 * phi_env);
      const double eps = cfg_.ellipticity;
      const double inv_n = 1.0 / std::sqrt(1.0 + eps * eps);
      const double phase = w * t + cfg_.cep;
      const double s_car = std::sin(phase);
      const double c_car = std::cos(phase);
      ax = -A0 * inv_n * f * s_car;
      ay = +A0 * inv_n * eps * f * c_car;
      ex = +A0 * inv_n * (df * s_car + w * f * c_car);
      ey = -A0 * inv_n * eps * (df * c_car - w * f * s_car);
      return;
    }

    case PulseShape::TRAPEZOID_ELLIP: {
      if (t > Tp) return;
      const double Tramp = cfg_.n_ramp * (2.0 * PI / w);
      double f = 1.0;
      double df = 0.0;
      if (Tramp > 0.0 && t < Tramp) {
        const double arg = (0.5 * PI * t) / Tramp;
        const double s = std::sin(arg);
        f = s * s;
        df = (0.5 * PI / Tramp) * std::sin(2.0 * arg);
      } else if (Tramp > 0.0 && t > Tp - Tramp) {
        const double s_time = Tp - t;
        const double arg = (0.5 * PI * s_time) / Tramp;
        const double s = std::sin(arg);
        f = s * s;
        df = -(0.5 * PI / Tramp) * std::sin(2.0 * arg);
      }
      const double eps = cfg_.ellipticity;
      const double inv_n = 1.0 / std::sqrt(1.0 + eps * eps);
      const double phase = w * t + cfg_.cep;
      const double s_car = std::sin(phase);
      const double c_car = std::cos(phase);
      ax = -A0 * inv_n * f * s_car;
      ay = +A0 * inv_n * eps * f * c_car;
      ex = +A0 * inv_n * (df * s_car + w * f * c_car);
      ey = -A0 * inv_n * eps * (df * c_car - w * f * s_car);
      return;
    }
  }
}

void Qprop1eSolver::step_exact_bk2006_34(double t_mid, double dt) {
  const double tau = 0.5 * dt;
  const std::size_t Nr = cfg_.Nr;
  double ax, ay, az, ex, ey, ez;
  eval_fields(t_mid, ax, ay, az, ex, ey, ez);

  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);
  auto& pool = scr_pool_;

  // Right sweep: l = 0 -> L - 2 (ang then mix)
  for (int l = 0; l + 1 < cfg_.L; ++l) {
    const double gamma = c_lm0_[l] * az;
    cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
    cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
    apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                        cplx(0.0, 0.0), pa, pb);
    apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, pool[0]);
  }

  // Center diagonal atomic propagator exp(-i * 2*tau * H_at) == exp(-i * dt * H_at)
  {
    const cplx alpha(0.0, tau);
    const double* pimag = (cfg_.imag_width > 0.0) ? pot_imag_.data() : nullptr;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_chan_ > 1)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                              &static_real_[c * Nr], pimag, &phi_[c * Nr],
                              pool[static_cast<std::size_t>(tid)]);
    }
  }

  // Left sweep (reversed): l = L - 2 down to 0 (mix then ang)
  for (int l = cfg_.L - 2; l >= 0; --l) {
    const double gamma = c_lm0_[l] * az;
    cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
    cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
    apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, pool[0]);
    apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                        cplx(0.0, 0.0), pa, pb);
  }
}

void Qprop1eSolver::step_exact_bk2006_44(double t_mid, double dt) {
  const double tau = 0.5 * dt;
  const std::size_t Nr = cfg_.Nr;
  double ax, ay, az, ex, ey, ez;
  eval_fields(t_mid, ax, ay, az, ex, ey, ez);

  const cplx Atilde(ax, ay);
  const cplx Atilde_conj = std::conj(Atilde);
  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);

  auto& pool = scr_pool_;

  // Inside each (l, dm) slice, all (2l+1) m-pairs are completely disjoint!
  // Right sweep: l = 0 -> L - 2: apply dm=+1 then dm=-1 (ang then mix)
  for (int l = 0; l + 1 < cfg_.L; ++l) {
    const auto& p1 = pairs44_by_l_p1_[l];
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && p1.size() > 1)
#endif
    for (std::size_t k = 0; k < p1.size(); ++k) {
#ifdef _OPENMP
      const int tid = (nthreads > 1 && p1.size() > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const cplx gamma = -Atilde_conj * p1[k].beta;
      cplx* pa = &phi_[static_cast<std::size_t>(p1[k].a) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(p1[k].b) * Nr];
      apply_paired_ang_cn(Nr, cfg_.dr, tau, l + 1, gamma, cplx(0.0, 0.0), pa, pb);
      apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, pool[tid]);
    }

    const auto& m1 = pairs44_by_l_m1_[l];
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && m1.size() > 1)
#endif
    for (std::size_t k = 0; k < m1.size(); ++k) {
#ifdef _OPENMP
      const int tid = (nthreads > 1 && m1.size() > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const cplx gamma = Atilde * m1[k].beta;
      cplx* pa = &phi_[static_cast<std::size_t>(m1[k].a) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(m1[k].b) * Nr];
      apply_paired_ang_cn(Nr, cfg_.dr, tau, l + 1, gamma, cplx(0.0, 0.0), pa, pb);
      apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, pool[tid]);
    }
  }

  // Center atomic propagator across ALL n_chan_ = L^2 channels
  {
    const cplx alpha(0.0, tau);
    const double* pimag = (cfg_.imag_width > 0.0) ? pot_imag_.data() : nullptr;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_chan_ > 1)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                              &static_real_[c * Nr], pimag, &phi_[c * Nr], pool[tid]);
    }
  }

  // Left sweep (reversed): l = L - 2 down to 0: apply dm=-1 then dm=+1 (mix then ang)
  for (int l = cfg_.L - 2; l >= 0; --l) {
    const auto& m1 = pairs44_by_l_m1_[l];
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && m1.size() > 1)
#endif
    for (std::size_t k = 0; k < m1.size(); ++k) {
#ifdef _OPENMP
      const int tid = (nthreads > 1 && m1.size() > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const cplx gamma = Atilde * m1[k].beta;
      cplx* pa = &phi_[static_cast<std::size_t>(m1[k].a) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(m1[k].b) * Nr];
      apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, pool[tid]);
      apply_paired_ang_cn(Nr, cfg_.dr, tau, l + 1, gamma, cplx(0.0, 0.0), pa, pb);
    }

    const auto& p1 = pairs44_by_l_p1_[l];
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && p1.size() > 1)
#endif
    for (std::size_t k = 0; k < p1.size(); ++k) {
#ifdef _OPENMP
      const int tid = (nthreads > 1 && p1.size() > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const cplx gamma = -Atilde_conj * p1[k].beta;
      cplx* pa = &phi_[static_cast<std::size_t>(p1[k].a) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(p1[k].b) * Nr];
      apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, pool[tid]);
      apply_paired_ang_cn(Nr, cfg_.dr, tau, l + 1, gamma, cplx(0.0, 0.0), pa, pb);
    }
  }
}

void Qprop1eSolver::step_parity_split_34(double t_mid, double dt) {
  const double tau = 0.5 * dt;
  const std::size_t Nr = cfg_.Nr;
  double ax, ay, az, ex, ey, ez;
  eval_fields(t_mid, ax, ay, az, ex, ey, ez);

  const int nthreads = std::max(1, cfg_.num_threads);
  const int L = cfg_.L;
  const int n_even = (L > 1) ? (L / 2) : 0;       // l = 0, 2, 4, ... (l+1 < L)
  const int n_odd = (L > 2) ? ((L - 1) / 2) : 0;  // l = 1, 3, 5, ... (l+1 < L)
  const cplx alpha(0.0, tau);
  const double* pimag = (cfg_.imag_width > 0.0) ? pot_imag_.data() : nullptr;

  auto& pool = scr_pool_;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    TridiagScratch& scr = pool[static_cast<std::size_t>(tid)];

    // 1. ODD pairs right (ang then mix)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int idx = 0; idx < n_odd; ++idx) {
      const int l = 2 * idx + 1;
      const double gamma = c_lm0_[l] * az;
      cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
      apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                          cplx(0.0, 0.0), pa, pb);
      apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, scr);
    }

    // 2. EVEN pairs right (ang then mix)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int idx = 0; idx < n_even; ++idx) {
      const int l = 2 * idx;
      const double gamma = c_lm0_[l] * az;
      cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
      apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                          cplx(0.0, 0.0), pa, pb);
      apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, scr);
    }

    // 3. Center atomic propagator across ALL L channels
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
      apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                              &static_real_[c * Nr], pimag, &phi_[c * Nr], scr);
    }

    // 4. EVEN pairs left (mix then ang)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int idx = 0; idx < n_even; ++idx) {
      const int l = 2 * idx;
      const double gamma = c_lm0_[l] * az;
      cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
      apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, scr);
      apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                          cplx(0.0, 0.0), pa, pb);
    }

    // 5. ODD pairs left (mix then ang)
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int idx = 0; idx < n_odd; ++idx) {
      const int l = 2 * idx + 1;
      const double gamma = c_lm0_[l] * az;
      cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
      apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, scr);
      apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0),
                          cplx(0.0, 0.0), pa, pb);
    }
  }
}

void Qprop1eSolver::step_parity_split_34_emulated_mpi(double t_mid, double dt, int n_domains) {
  // Emulates exact distributed-memory MPI domain decomposition over l-blocks with
  // local domain buffers + explicit nearest-neighbor halo exchange at cross-rank pairs.
  // In a multi-node MPI run (-DUSE_MPI), each boundary swap is a single MPI_Sendrecv of Nr cplx doubles.
  if (n_domains <= 1 || n_chan_ < static_cast<std::size_t>(n_domains)) {
    step_parity_split_34(t_mid, dt);
    return;
  }

  const double tau = 0.5 * dt;
  const std::size_t Nr = cfg_.Nr;
  double ax, ay, az, ex, ey, ez;
  eval_fields(t_mid, ax, ay, az, ex, ey, ez);

  const int L = cfg_.L;
  const int nthreads = std::max(1, cfg_.num_threads);
  auto& pool = scr_pool_;

  // Partition [0, L) across domains
  std::vector<int> dom_start(n_domains), dom_end(n_domains);
  const int base = L / n_domains;
  const int rem = L % n_domains;
  int cur = 0;
  for (int r = 0; r < n_domains; ++r) {
    const int sz = base + (r < rem ? 1 : 0);
    dom_start[r] = cur;
    dom_end[r] = cur + sz;
    cur += sz;
  }

  auto apply_parity_with_halos = [&](int parity, bool ang_first) {
    // Identify all cross-domain pairs (l_bnd = dom_end[r]-1, dom_end[r]) with (l_bnd % 2 == parity)
    // Owner convention: lower channel rank r owns updates to cross-boundary pair after halo fetch,
    // then sends updated upper half back to rank r+1 (or both compute symmetrically from halos).
    std::vector<std::vector<cplx>> halo_buf(n_domains - 1, std::vector<cplx>(Nr));
    for (int r = 0; r + 1 < n_domains; ++r) {
      const int l_bnd = dom_end[r] - 1;
      if ((l_bnd & 1) == parity) {
        // Simulates MPI_Sendrecv pulling rank (r+1)'s first channel into rank r's halo buffer
        const cplx* src = &phi_[static_cast<std::size_t>(l_bnd + 1) * Nr];
        std::copy(src, src + Nr, halo_buf[r].begin());
      }
    }

    // Update interior pairs inside each domain
    const int n_pairs = (L - 2 - parity >= 0) ? ((L - 2 - parity) / 2 + 1) : 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_pairs > 1)
#endif
    for (int idx = 0; idx < n_pairs; ++idx) {
      const int l = parity + 2 * idx;
      const double gamma = c_lm0_[l] * az;
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      // Determine if l is a boundary pair owned by domain r
      bool is_bnd = false;
      int bnd_r = -1;
      for (int r = 0; r + 1 < n_domains; ++r) {
        if (l == dom_end[r] - 1) {
          is_bnd = true;
          bnd_r = r;
          break;
        }
      }
      cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      cplx* pb = is_bnd ? halo_buf[bnd_r].data() : &phi_[static_cast<std::size_t>(l + 1) * Nr];
      if (ang_first) {
        apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0), cplx(0.0, 0.0), pa, pb);
        apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, pool[tid]);
      } else {
        apply_paired_mix_step(Nr, cfg_.dr, tau, cplx(gamma, 0.0), pa, pb, pool[tid]);
        apply_paired_ang_cn(Nr, cfg_.dr, tau, chan_l_[l] + 1, cplx(gamma, 0.0), cplx(0.0, 0.0), pa, pb);
      }
    }

    // Push updated halo channel back to rank r+1
    for (int r = 0; r + 1 < n_domains; ++r) {
      const int l_bnd = dom_end[r] - 1;
      if ((l_bnd & 1) == parity) {
        cplx* dst = &phi_[static_cast<std::size_t>(l_bnd + 1) * Nr];
        std::copy(halo_buf[r].begin(), halo_buf[r].end(), dst);
      }
    }
  };

  apply_parity_with_halos(1, true);
  apply_parity_with_halos(0, true);
  step_hat(cplx(0.0, tau));
  apply_parity_with_halos(0, false);
  apply_parity_with_halos(1, false);
}

void Qprop1eSolver::step_parity_split_44(double t_mid, double dt) {
  const double tau = 0.5 * dt;
  const std::size_t Nr = cfg_.Nr;
  double ax, ay, az, ex, ey, ez;
  eval_fields(t_mid, ax, ay, az, ex, ey, ez);

  const cplx Atilde(ax, ay);
  const cplx Atilde_conj = std::conj(Atilde);
  const int nthreads = std::max(1, cfg_.num_threads);
  const cplx alpha(0.0, tau);
  const double* pimag = (cfg_.imag_width > 0.0) ? pot_imag_.data() : nullptr;

  auto& pool = scr_pool_;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    TridiagScratch& scr = pool[static_cast<std::size_t>(tid)];

    auto run_pairs = [&](const std::vector<Pair44>& plist, bool plus1, bool ang_first) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t k = 0; k < plist.size(); ++k) {
        const auto& p = plist[k];
        const cplx gamma = plus1 ? (-Atilde_conj * p.beta) : (Atilde * p.beta);
        cplx* pa = &phi_[static_cast<std::size_t>(p.a) * Nr];
        cplx* pb = &phi_[static_cast<std::size_t>(p.b) * Nr];
        if (ang_first) {
          apply_paired_ang_cn(Nr, cfg_.dr, tau, p.l + 1, gamma, cplx(0.0, 0.0), pa, pb);
          apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, scr);
        } else {
          apply_paired_mix_step(Nr, cfg_.dr, tau, gamma, pa, pb, scr);
          apply_paired_ang_cn(Nr, cfg_.dr, tau, p.l + 1, gamma, cplx(0.0, 0.0), pa, pb);
        }
      }
    };

    const bool flip_chiral = ((step_counter_ & 1u) != 0u);
    if (!flip_chiral) {
      run_pairs(pairs44_odd_m1_, false, true);
      run_pairs(pairs44_odd_p1_, true, true);
      run_pairs(pairs44_even_m1_, false, true);
      run_pairs(pairs44_even_p1_, true, true);
    } else {
      run_pairs(pairs44_odd_p1_, true, true);
      run_pairs(pairs44_odd_m1_, false, true);
      run_pairs(pairs44_even_p1_, true, true);
      run_pairs(pairs44_even_m1_, false, true);
    }

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t c = 0; c < n_chan_; ++c) {
      apply_numerov_radial_cn(Nr, cfg_.dr, chan_l_[c], cfg_.Z, alpha,
                              &static_real_[c * Nr], pimag, &phi_[c * Nr], scr);
    }

    if (!flip_chiral) {
      run_pairs(pairs44_even_p1_, true, false);
      run_pairs(pairs44_even_m1_, false, false);
      run_pairs(pairs44_odd_p1_, true, false);
      run_pairs(pairs44_odd_m1_, false, false);
    } else {
      run_pairs(pairs44_even_m1_, false, false);
      run_pairs(pairs44_even_p1_, true, false);
      run_pairs(pairs44_odd_m1_, false, false);
      run_pairs(pairs44_odd_p1_, true, false);
    }
  }
  ++step_counter_;
}

void Qprop1eSolver::step_real_time(double t, double dt) {
  const double t_mid = t + 0.5 * dt;
  if (cfg_.qprop_dim == 34) {
    if (cfg_.backend == PropBackend::PARITY_SPLIT) {
      if (cfg_.emulate_mpi_ranks > 1) {
        step_parity_split_34_emulated_mpi(t_mid, dt, cfg_.emulate_mpi_ranks);
      } else {
        step_parity_split_34(t_mid, dt);
      }
    } else {
      step_exact_bk2006_34(t_mid, dt);
    }
  } else {
    if (cfg_.backend == PropBackend::PARITY_SPLIT) {
      step_parity_split_44(t_mid, dt);
    } else {
      step_exact_bk2006_44(t_mid, dt);
    }
  }
}

Qprop1eSample Qprop1eSolver::measure(double t) const {
  Qprop1eSample s;
  s.t = t;
  eval_fields(t, s.ax, s.ay, s.az, s.ex, s.ey, s.ez);

  const std::size_t Nr = cfg_.Nr;
  const double dr = cfg_.dr;
  const int nthreads = (cfg_.backend == PropBackend::SERIAL_BK2006)
                           ? 1
                           : std::max(1, cfg_.num_threads);

  double total_norm = 0.0;
  const std::size_t total_sz = phi_.size();
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : total_norm) schedule(static) if (nthreads > 1 && total_sz > 8192)
#endif
  for (std::size_t k = 0; k < total_sz; ++k) {
    total_norm += std::norm(phi_[k]);
  }
  s.norm = total_norm * dr;

  if (phi0_.size() == total_sz) {
    double ov_re = 0.0;
    double ov_im = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : ov_re, ov_im) schedule(static) if (nthreads > 1 && total_sz > 8192)
#endif
    for (std::size_t k = 0; k < total_sz; ++k) {
      const double ar = phi0_[k].real(), ai = phi0_[k].imag();
      const double br = phi_[k].real(), bi = phi_[k].imag();
      ov_re += ar * br + ai * bi;
      ov_im += ar * bi - ai * br;
    }
    const double re_s = ov_re * dr;
    const double im_s = ov_im * dr;
    s.p_init = re_s * re_s + im_s * im_s;
  } else {
    s.p_init = s.norm;
  }

  if (cfg_.qprop_dim == 34) {
    double dz = 0.0;
    double az_exp = 0.0;
    for (int l = 0; l + 1 < cfg_.L; ++l) {
      const double c = c_lm0_[l];
      const cplx* pa = &phi_[static_cast<std::size_t>(l) * Nr];
      const cplx* pb = &phi_[static_cast<std::size_t>(l + 1) * Nr];
      double sum_z = 0.0;
      double sum_dU = 0.0;
      for (std::size_t i = 0; i < Nr; ++i) {
        const double r = static_cast<double>(i + 1) * dr;
        const double re_prod = pa[i].real() * pb[i].real() + pa[i].imag() * pb[i].imag();
        sum_z += r * re_prod;
        sum_dU += dUdr_[i] * re_prod;
      }
      dz += 2.0 * c * sum_z * dr;
      az_exp -= 2.0 * c * sum_dU * dr;
    }
    s.dip_z = dz;
    s.acc_z = az_exp - s.ez;
  } else {
    double dxy_re = 0.0, dxy_im = 0.0;
    double axy_re = 0.0, axy_im = 0.0;
    const int L_lim = cfg_.L - 1;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : dxy_re, dxy_im, axy_re, axy_im) schedule(dynamic, 1) if (nthreads > 1 && L_lim > 8)
#endif
    for (int l = 0; l < L_lim; ++l) {
      for (const auto& p : pairs44_by_l_p1_[l]) {
        const double fac = -2.0 * p.beta; // <l+1,m+1 | sin(t) e^{+iphi} | l,m>
        const cplx* pa = &phi_[static_cast<std::size_t>(p.a) * Nr];
        const cplx* pb = &phi_[static_cast<std::size_t>(p.b) * Nr];
        double sr_re = 0.0, sr_im = 0.0;
        double su_re = 0.0, su_im = 0.0;
        for (std::size_t i = 0; i < Nr; ++i) {
          const double r = static_cast<double>(i + 1) * dr;
          const double du = dUdr_[i];
          const double par = pa[i].real(), pai = pa[i].imag();
          const double pbr = pb[i].real(), pbi = pb[i].imag();
          // pr = conj(pb[i]) * pa[i]
          const double pr_re = pbr * par + pbi * pai;
          const double pr_im = pbr * pai - pbi * par;
          sr_re += r * pr_re;
          sr_im += r * pr_im;
          su_re += du * pr_re;
          su_im += du * pr_im;
        }
        dxy_re += fac * sr_re * dr;
        dxy_im += fac * sr_im * dr;
        axy_re -= fac * su_re * dr;
        axy_im -= fac * su_im * dr;
      }
      for (const auto& p : pairs44_by_l_m1_[l]) {
        const double fac = +2.0 * p.beta; // <l,m | sin(t) e^{+iphi} | l+1,m-1>
        const cplx* pa = &phi_[static_cast<std::size_t>(p.a) * Nr];
        const cplx* pb = &phi_[static_cast<std::size_t>(p.b) * Nr];
        double sr_re = 0.0, sr_im = 0.0;
        double su_re = 0.0, su_im = 0.0;
        for (std::size_t i = 0; i < Nr; ++i) {
          const double r = static_cast<double>(i + 1) * dr;
          const double du = dUdr_[i];
          const double par = pa[i].real(), pai = pa[i].imag();
          const double pbr = pb[i].real(), pbi = pb[i].imag();
          // pr = conj(pa[i]) * pb[i]
          const double pr_re = par * pbr + pai * pbi;
          const double pr_im = par * pbi - pai * pbr;
          sr_re += r * pr_re;
          sr_im += r * pr_im;
          su_re += du * pr_re;
          su_im += du * pr_im;
        }
        dxy_re += fac * sr_re * dr;
        dxy_im += fac * sr_im * dr;
        axy_re -= fac * su_re * dr;
        axy_im -= fac * su_im * dr;
      }
    }
    s.dip_x = dxy_re;
    s.dip_y = dxy_im;
    s.acc_x = axy_re - s.ex;
    s.acc_y = axy_im - s.ey;
  }

  return s;
}

Qprop1eResult Qprop1eSolver::run_real_time(std::size_t explicit_steps, std::size_t sample_every) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  Qprop1eResult res;
  std::size_t total_steps = explicit_steps;
  if (total_steps == 0) {
    const double Tp = (cfg_.omega > 0.0) ? (cfg_.n_cycles * 2.0 * PI / cfg_.omega) : 0.0;
    total_steps = static_cast<std::size_t>(std::ceil(Tp / cfg_.dt));
  }
  if (total_steps == 0) total_steps = 1;
  res.real_steps = total_steps;

  if (sample_every > 0) {
    res.trace.reserve(total_steps / sample_every + 2);
    res.trace.push_back(measure(0.0));
  }

  double max_drift = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg_.dt;
    step_real_time(t, cfg_.dt);
    if (sample_every > 0 && ((step + 1) % sample_every == 0 || step + 1 == total_steps)) {
      auto m = measure(static_cast<double>(step + 1) * cfg_.dt);
      max_drift = std::max(max_drift, std::abs(1.0 - m.norm));
      res.trace.push_back(m);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  res.real_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto m_fin = measure(static_cast<double>(total_steps) * cfg_.dt);
  res.final_norm = m_fin.norm;
  res.final_p_init = m_fin.p_init;
  res.max_unitarity_drift = std::max(max_drift, std::abs(1.0 - res.final_norm));
  res.final_energy = field_free_energy();
  return res;
}

void Qprop1eSolver::diff_against(const Qprop1eSolver& other, double& max_abs, double& l2_rel) const {
  if (phi_.size() != other.phi_.size()) {
    throw std::invalid_argument("Wavefunction sizes differ");
  }
  max_abs = 0.0;
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < phi_.size(); ++i) {
    const double d = std::abs(phi_[i] - other.phi_[i]);
    if (d > max_abs) max_abs = d;
    num += d * d;
    den += std::norm(other.phi_[i]);
  }
  l2_rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

#ifdef USE_MPI
/// Native distributed-memory MPI propagation driver for LineShine multi-node clusters.
/// Splits angular channels [0, L) into contiguous blocks across MPI_COMM_WORLD ranks,
/// exchanging at most ONE radial vector of length Nr via MPI_Sendrecv per cross-rank pair.
double run_parity_split_34_mpi(const Qprop1eConfig& cfg, std::size_t total_steps, MPI_Comm comm) {
  int rank = 0, world = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &world);

  const int L = cfg.L;
  const std::size_t Nr = cfg.Nr;
  const int base = L / world;
  const int rem = L % world;
  const int l_start = rank * base + std::min(rank, rem);
  const int local_L = base + (rank < rem ? 1 : 0);
  const int l_end = l_start + local_L;

  const double tau = 0.5 * cfg.dt;
  const int nthreads = std::max(1, cfg.num_threads);
  std::vector<cplx> local_phi(static_cast<std::size_t>(local_L) * Nr, cplx(0.0, 0.0));
  if (rank == 0 && local_L > 0) {
    const double pre = 2.0 * std::pow(cfg.Z, 1.5);
    for (std::size_t i = 0; i < Nr; ++i) {
      const double r = static_cast<double>(i + 1) * cfg.dr;
      local_phi[i] = cplx(pre * r * std::exp(-cfg.Z * r), 0.0);
    }
  }

  std::vector<double> static_real(static_cast<std::size_t>(local_L) * Nr);
  std::vector<double> pot_imag(Nr, 0.0);
  const double Rmax = static_cast<double>(Nr) * cfg.dr;
  const double Rim = Rmax - cfg.imag_width;
  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg.dr;
    if (cfg.imag_width > 0.0 && r > Rim) {
      double p = std::min(1.0, (r - Rim) / cfg.imag_width);
      p = p * p; p = p * p; p = p * p; p = p * p;
      pot_imag[i] = -cfg.imag_vmax * p;
    }
    const double U = -cfg.Z / r;
    for (int lc = 0; lc < local_L; ++lc) {
      const double ld = static_cast<double>(l_start + lc);
      static_real[static_cast<std::size_t>(lc) * Nr + i] = U + ld * (ld + 1.0) / (2.0 * r * r);
    }
  }

  std::vector<double> c_lm0(static_cast<std::size_t>(std::max(0, L - 1)), 0.0);
  const double m2 = static_cast<double>(cfg.m0) * cfg.m0;
  for (int l = 0; l + 1 < L; ++l) {
    const double ld = static_cast<double>(std::abs(cfg.m0) + l);
    c_lm0[l] = std::sqrt(((ld + 1.0) * (ld + 1.0) - m2) / ((2.0 * ld + 1.0) * (2.0 * ld + 3.0)));
  }

  Qprop1eConfig fe_cfg = cfg;
  fe_cfg.Nr = 1;
  fe_cfg.L = 1;
  Qprop1eSolver field_eval(fe_cfg);
  std::vector<TridiagScratch> pool(static_cast<std::size_t>(nthreads));
  for (auto& s : pool) s.ensure(Nr);
  std::vector<cplx> halo_right(Nr);

  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads)
  { enable_hardware_ftz_daz(); }
#endif

  MPI_Barrier(comm);
  const double t0 = MPI_Wtime();
  for (std::size_t step = 0; step < total_steps; ++step) {
    double ax, ay, az, ex, ey, ez;
    field_eval.eval_fields((static_cast<double>(step) + 0.5) * cfg.dt, ax, ay, az, ex, ey, ez);

    auto do_parity = [&](int parity, bool ang_first) {
      const bool send_to_left = (rank > 0) && (((l_start - 1) & 1) == parity);
      const bool recv_from_right = (rank + 1 < world) && (((l_end - 1) & 1) == parity);

      if (send_to_left || recv_from_right) {
        MPI_Sendrecv(
            send_to_left ? local_phi.data() : nullptr, send_to_left ? static_cast<int>(2 * Nr) : 0,
            MPI_DOUBLE, send_to_left ? (rank - 1) : MPI_PROC_NULL, 10,
            recv_from_right ? halo_right.data() : nullptr, recv_from_right ? static_cast<int>(2 * Nr) : 0,
            MPI_DOUBLE, recv_from_right ? (rank + 1) : MPI_PROC_NULL, 10,
            comm, MPI_STATUS_IGNORE);
      }

      if (!send_to_left || true) {
        // Interior pairs + right boundary pair owned by this rank
        int first_l = l_start;
        if ((first_l & 1) != parity) ++first_l;
        const int last_l_excl = std::min(L - 1, l_end);
        const int n_pairs = (first_l < last_l_excl) ? ((last_l_excl - 1 - first_l) / 2 + 1) : 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && n_pairs > 1)
#endif
        for (int idx = 0; idx < n_pairs; ++idx) {
          const int l = first_l + 2 * idx;
#ifdef _OPENMP
          const int tid = (nthreads > 1 && n_pairs > 1) ? omp_get_thread_num() : 0;
#else
          const int tid = 0;
#endif
          const double gamma = c_lm0[l] * az;
          cplx* pa = &local_phi[static_cast<std::size_t>(l - l_start) * Nr];
          cplx* pb = (l + 1 < l_end) ? &local_phi[static_cast<std::size_t>(l + 1 - l_start) * Nr]
                                     : halo_right.data();
          if (ang_first) {
            apply_paired_ang_cn(Nr, cfg.dr, tau, std::abs(cfg.m0) + l + 1, cplx(gamma, 0.0), cplx(0.0, 0.0), pa, pb);
            apply_paired_mix_step(Nr, cfg.dr, tau, cplx(gamma, 0.0), pa, pb, pool[tid]);
          } else {
            apply_paired_mix_step(Nr, cfg.dr, tau, cplx(gamma, 0.0), pa, pb, pool[tid]);
            apply_paired_ang_cn(Nr, cfg.dr, tau, std::abs(cfg.m0) + l + 1, cplx(gamma, 0.0), cplx(0.0, 0.0), pa, pb);
          }
        }
      }

      if (send_to_left || recv_from_right) {
        MPI_Sendrecv(
            recv_from_right ? halo_right.data() : nullptr, recv_from_right ? static_cast<int>(2 * Nr) : 0,
            MPI_DOUBLE, recv_from_right ? (rank + 1) : MPI_PROC_NULL, 11,
            send_to_left ? local_phi.data() : nullptr, send_to_left ? static_cast<int>(2 * Nr) : 0,
            MPI_DOUBLE, send_to_left ? (rank - 1) : MPI_PROC_NULL, 11,
            comm, MPI_STATUS_IGNORE);
      }
    };

    do_parity(1, true);
    do_parity(0, true);
    const cplx alpha(0.0, tau);
    const double* pimag = (cfg.imag_width > 0.0) ? pot_imag.data() : nullptr;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && local_L > 1)
#endif
    for (int lc = 0; lc < local_L; ++lc) {
#ifdef _OPENMP
      const int tid = (nthreads > 1 && local_L > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      apply_numerov_radial_cn(Nr, cfg.dr, std::abs(cfg.m0) + l_start + lc, cfg.Z, alpha,
                              &static_real[static_cast<std::size_t>(lc) * Nr], pimag,
                              &local_phi[static_cast<std::size_t>(lc) * Nr], pool[tid]);
    }
    do_parity(0, false);
    do_parity(1, false);
  }
  MPI_Barrier(comm);
  return (MPI_Wtime() - t0) * 1000.0;
}
#endif

} // namespace lineshine
