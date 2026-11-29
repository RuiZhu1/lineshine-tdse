#include "qprop2e.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lineshine {

Qprop2eSolver::Qprop2eSolver(const Qprop2eConfig& cfg) : cfg_(cfg) {
  if (cfg_.Nr == 0 || cfg_.lmax < 0 || cfg_.Lmax < 0) {
    throw std::invalid_argument("Invalid Nr, lmax, or Lmax for Qprop2eSolver");
  }
  if (cfg_.S != 0 && cfg_.S != 1) {
    throw std::invalid_argument("Total spin S must be 0 or 1");
  }
  Kmax_ = (cfg_.Kmax >= 0) ? cfg_.Kmax : (2 * cfg_.lmax);

  build_channels();
  precompute_multipole_and_dipole();
  precompute_vee_eigendecomp();

  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_l = static_cast<std::size_t>(cfg_.lmax + 1);
  pot1e_real_.resize(n_l * Nr);
  pot1e_imag_.assign(Nr, 0.0);

  const double Rmax = static_cast<double>(Nr) * cfg_.dr;
  const double Wim = cfg_.imag_width;
  const double Rim = Rmax - Wim;

  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * cfg_.dr;
    const double U = -cfg_.Z / r;
    const double inv_2r2 = 0.5 / (r * r);
    if (Wim > 0.0 && r > Rim) {
      const double ratio = std::min(1.0, (r - Rim) / Wim);
      double p16 = ratio * ratio;
      p16 *= p16;
      p16 *= p16;
      p16 *= p16;
      pot1e_imag_[i] = -cfg_.imag_vmax * p16;
    }
    for (int l = 0; l <= cfg_.lmax; ++l) {
      const double ld = static_cast<double>(l);
      pot1e_real_[static_cast<std::size_t>(l) * Nr + i] = U + ld * (ld + 1.0) * inv_2r2;
    }
  }

  phi_.assign(channels_.size() * Nr * Nr, cplx(0.0, 0.0));
  phi_T_.assign(channels_.size() * Nr * Nr, cplx(0.0, 0.0));
  const std::size_t n_t = static_cast<std::size_t>(std::max(1, cfg_.num_threads));
  scr_pool_.resize(n_t);
  for (auto& s : scr_pool_) s.ensure(Nr);
  vec_pool_.assign(n_t, std::vector<cplx>(3 * channels_.size() + channels_.size() * channels_.size(), cplx(0.0, 0.0)));
}

void Qprop2eSolver::build_channels() {
  channels_.clear();
  for (int L = 0; L <= cfg_.Lmax; ++L) {
    for (int l1 = 0; l1 <= cfg_.lmax; ++l1) {
      for (int l2 = 0; l2 <= cfg_.lmax; ++l2) {
        if (L < std::abs(l1 - l2) || L > l1 + l2) continue;
        // Natural parity sector: (-1)^(l1 + l2) == (-1)^L
        if (((l1 + l2 + L) & 1) != 0) continue;
        channels_.push_back(Channel2e{l1, l2, L});
      }
    }
  }
  if (channels_.empty()) {
    throw std::runtime_error("No valid two-electron angular channels generated");
  }

  const std::size_t n_chan = channels_.size();
  swap_idx_.resize(n_chan);
  swap_sign_.resize(n_chan);
  for (std::size_t a = 0; a < n_chan; ++a) {
    const auto& ca = channels_[a];
    int found = -1;
    for (std::size_t b = 0; b < n_chan; ++b) {
      if (channels_[b].l1 == ca.l2 && channels_[b].l2 == ca.l1 && channels_[b].L == ca.L) {
        found = static_cast<int>(b);
        break;
      }
    }
    if (found < 0) {
      throw std::runtime_error("Incomplete exchange pair in channel basis");
    }
    swap_idx_[a] = found;
    swap_sign_[a] = (((ca.l1 + ca.l2 - ca.L + cfg_.S) & 1) != 0) ? -1.0 : 1.0;
  }
}

void Qprop2eSolver::precompute_multipole_and_dipole() {
  const std::size_t n_chan = channels_.size();
  W_k_.assign(static_cast<std::size_t>(Kmax_ + 1), std::vector<double>(n_chan * n_chan, 0.0));
  D1_.assign(n_chan * n_chan, 0.0);
  D2_.assign(n_chan * n_chan, 0.0);

  for (std::size_t a = 0; a < n_chan; ++a) {
    const int l1 = channels_[a].l1;
    const int l2 = channels_[a].l2;
    const int L = channels_[a].L;

    for (std::size_t b = a; b < n_chan; ++b) {
      const int l1p = channels_[b].l1;
      const int l2p = channels_[b].l2;
      const int Lp = channels_[b].L;

      // Multipole W^(k) conserves total L (and M=0)
      if (L == Lp) {
        for (int k = 0; k <= Kmax_; ++k) {
          if (k < std::abs(l1 - l1p) || k > l1 + l1p) continue;
          if (k < std::abs(l2 - l2p) || k > l2 + l2p) continue;
          if (((l1 + l1p + k) & 1) != 0 || ((l2 + l2p + k) & 1) != 0) continue;

          double val = 0.0;
          for (int m1 = -l1; m1 <= l1; ++m1) {
            const int m2 = -m1;
            if (std::abs(m2) > l2) continue;
            const double cg_a = clebsch_gordan(l1, m1, l2, m2, L, 0);
            if (cg_a == 0.0) continue;
            for (int m1p = -l1p; m1p <= l1p; ++m1p) {
              const int m2p = -m1p;
              if (std::abs(m2p) > l2p) continue;
              const int q = m1p - m1;
              if (std::abs(q) > k) continue;
              const double cg_b = clebsch_gordan(l1p, m1p, l2p, m2p, L, 0);
              if (cg_b == 0.0) continue;
              const double ck1 = multipole_ck(k, l1p, m1p, l1, m1);
              const double ck2 = multipole_ck(k, l2, m2, l2p, m2p);
              val += cg_a * cg_b * ck1 * ck2;
            }
          }
          W_k_[k][a * n_chan + b] = val;
          W_k_[k][b * n_chan + a] = val;
        }
      }

      // Dipole matrix D1 = <alpha | cos(theta_1) | beta> (q=0, k=1 on e1, delta_{l2, l2p})
      if (l2 == l2p && std::abs(l1 - l1p) == 1 && std::abs(L - Lp) <= 1) {
        double d1 = 0.0;
        for (int m1 = -l1; m1 <= l1; ++m1) {
          const int m2 = -m1;
          if (std::abs(m1) > l1p || std::abs(m2) > l2) continue;
          const double cg_a = clebsch_gordan(l1, m1, l2, m2, L, 0);
          const double cg_b = clebsch_gordan(l1p, m1, l2p, m2, Lp, 0);
          const double c1 = multipole_ck(1, l1, m1, l1p, m1);
          d1 += cg_a * cg_b * c1;
        }
        D1_[a * n_chan + b] = d1;
        D1_[b * n_chan + a] = d1;
      }

      // Dipole matrix D2 = <alpha | cos(theta_2) | beta> (q=0, k=1 on e2, delta_{l1, l1p})
      if (l1 == l1p && std::abs(l2 - l2p) == 1 && std::abs(L - Lp) <= 1) {
        double d2 = 0.0;
        for (int m2 = -l2; m2 <= l2; ++m2) {
          const int m1 = -m2;
          if (std::abs(m2) > l2p || std::abs(m1) > l1) continue;
          const double cg_a = clebsch_gordan(l1, m1, l2, m2, L, 0);
          const double cg_b = clebsch_gordan(l1p, m1, l2p, m2, Lp, 0);
          const double c2 = multipole_ck(1, l2, m2, l2p, m2);
          d2 += cg_a * cg_b * c2;
        }
        D2_[a * n_chan + b] = d2;
        D2_[b * n_chan + a] = d2;
      }
    }
  }

  // Diagonalize D1 and D2 once for fast, exact unitary dipole propagation
  const int nc_int = static_cast<int>(n_chan);
  {
    std::vector<double> mat = D1_;
    jacobi_symmetric_eigen(nc_int, mat, D1_eval_, D1_Q_);
  }
  {
    std::vector<double> mat = D2_;
    jacobi_symmetric_eigen(nc_int, mat, D2_eval_, D2_Q_);
  }
}

void Qprop2eSolver::precompute_vee_eigendecomp() {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t n_tri = Nr * (Nr + 1) / 2;

  vee_Q_.assign(n_tri * n_chan * n_chan, 0.0);
  vee_eval_.assign(n_tri * n_chan, 0.0);

  const int nc_int = static_cast<int>(n_chan);
  const int nthreads = std::max(1, cfg_.num_threads);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_tri > 32)
#endif
  {
    std::vector<double> mat(n_chan * n_chan);
    std::vector<double> evals(n_chan);
    std::vector<double> Q(n_chan * n_chan);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      const double r_min = static_cast<double>(i1 + 1) * cfg_.dr;
      for (std::size_t i2 = i1; i2 < Nr; ++i2) {
        const double r_max = static_cast<double>(i2 + 1) * cfg_.dr;
        const double ratio = r_min / r_max;
        double rad_k = 1.0 / r_max;

        std::fill(mat.begin(), mat.end(), 0.0);
        for (int k = 0; k <= Kmax_; ++k) {
          const auto& wk = W_k_[static_cast<std::size_t>(k)];
          for (std::size_t m = 0; m < n_chan * n_chan; ++m) {
            mat[m] += rad_k * wk[m];
          }
          rad_k *= ratio;
        }

        jacobi_symmetric_eigen(nc_int, mat, evals, Q);

        const std::size_t pidx = i1 * Nr - (i1 * (i1 - 1)) / 2 + (i2 - i1);
        std::copy(evals.begin(), evals.end(), &vee_eval_[pidx * n_chan]);
        std::copy(Q.begin(), Q.end(), &vee_Q_[pidx * n_chan * n_chan]);
      }
    }
  }
}

void Qprop2eSolver::init_helium_trial(double Z_eff) {
  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  const std::size_t Nr = cfg_.Nr;
  for (std::size_t i1 = 0; i1 < Nr; ++i1) {
    const double r1 = static_cast<double>(i1 + 1) * cfg_.dr;
    for (std::size_t i2 = 0; i2 < Nr; ++i2) {
      const double r2 = static_cast<double>(i2 + 1) * cfg_.dr;
      double amp = r1 * r2 * std::exp(-Z_eff * (r1 + r2));
      if (cfg_.S == 1) {
        // Antisymmetric trial for spin triplet S = 1
        amp = (r1 - r2) * r1 * r2 * std::exp(-0.7 * Z_eff * (r1 + r2));
      }
      phi_[i1 * Nr + i2] = cplx(amp, 0.0);
    }
  }
  symmetrize();
  normalize();
}

double Qprop2eSolver::norm() const {
  const double* ptr = reinterpret_cast<const double*>(phi_.data());
  const std::size_t n2 = 2 * phi_.size();
  double sum = 0.0;
  for (std::size_t i = 0; i < n2; ++i) {
    sum += ptr[i] * ptr[i];
  }
  return sum * cfg_.dr * cfg_.dr;
}

double Qprop2eSolver::normalize() {
  const double n = norm();
  if (n > 0.0) {
    const double inv = 1.0 / std::sqrt(n);
    for (auto& z : phi_) z *= inv;
  }
  return n;
}

void Qprop2eSolver::symmetrize() {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  for (std::size_t a = 0; a < n_chan; ++a) {
    const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
    if (b < a) continue;
    const double sgn = swap_sign_[a];
    if (a == b) {
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        phi_[a * Nr * Nr + i1 * Nr + i1] =
            0.5 * (1.0 + sgn) * phi_[a * Nr * Nr + i1 * Nr + i1];
        for (std::size_t i2 = i1 + 1; i2 < Nr; ++i2) {
          const std::size_t p1 = a * Nr * Nr + i1 * Nr + i2;
          const std::size_t p2 = a * Nr * Nr + i2 * Nr + i1;
          const cplx avg = 0.5 * (phi_[p1] + sgn * phi_[p2]);
          phi_[p1] = avg;
          phi_[p2] = sgn * avg;
        }
      }
    } else {
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          const std::size_t p1 = a * Nr * Nr + i1 * Nr + i2;
          const std::size_t p2 = b * Nr * Nr + i2 * Nr + i1;
          const cplx avg = 0.5 * (phi_[p1] + sgn * phi_[p2]);
          phi_[p1] = avg;
          phi_[p2] = sgn * avg;
        }
      }
    }
  }
}

double Qprop2eSolver::exchange_symmetry_residual() const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  double max_res = 0.0;
  for (std::size_t a = 0; a < n_chan; ++a) {
    const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
    const double sgn = swap_sign_[a];
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const cplx va = phi_[a * Nr * Nr + i1 * Nr + i2];
        const cplx vb = phi_[b * Nr * Nr + i2 * Nr + i1];
        const double d = std::abs(va - sgn * vb);
        if (d > max_res) max_res = d;
      }
    }
  }
  return max_res;
}

void Qprop2eSolver::apply_vee_half(bool imag_time, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const int nthreads = std::max(1, cfg_.num_threads);

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    cplx* v_loc = vec_pool_[static_cast<std::size_t>(tid)].data();
    cplx* v_rot = v_loc + n_chan;
    cplx* exp_fac = v_loc + 2 * n_chan;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < Nr * Nr; ++idx) {
      const std::size_t i1 = idx / Nr;
      const std::size_t i2 = idx % Nr;
      const std::size_t rlo = (i1 <= i2) ? i1 : i2;
      const std::size_t rhi = (i1 <= i2) ? i2 : i1;
      const std::size_t pidx = rlo * Nr - (rlo * (rlo - 1)) / 2 + (rhi - rlo);

      const double* evals = &vee_eval_[pidx * n_chan];
      const double* Q = &vee_Q_[pidx * n_chan * n_chan];

      for (std::size_t a = 0; a < n_chan; ++a) {
        v_loc[a] = phi_[a * stride + idx];
        if (imag_time) {
          exp_fac[a] = cplx(std::exp(-dt_half * evals[a]), 0.0);
        } else {
          const double phase = -dt_half * evals[a];
          exp_fac[a] = cplx(std::cos(phase), std::sin(phase));
        }
      }

      // v_rot = exp(scale * diag(evals)) * (Q^T * v_loc)
      for (std::size_t c = 0; c < n_chan; ++c) {
        cplx acc(0.0, 0.0);
        for (std::size_t a = 0; a < n_chan; ++a) {
          acc += Q[a * n_chan + c] * v_loc[a];
        }
        v_rot[c] = exp_fac[c] * acc;
      }

      // phi_new = Q * v_rot
      for (std::size_t a = 0; a < n_chan; ++a) {
        cplx acc(0.0, 0.0);
        for (std::size_t c = 0; c < n_chan; ++c) {
          acc += Q[a * n_chan + c] * v_rot[c];
        }
        phi_[a * stride + idx] = acc;
      }
    }
  }
}

void Qprop2eSolver::apply_dipole_half(double ez, double dt_half) {
  if (std::abs(ez) < 1e-18 || dt_half == 0.0 || channels_.size() <= 1) return;
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const int nthreads = std::max(1, cfg_.num_threads);
  // Symmetric unitary Cayley Crank-Nicolson for combined operator (r1*D1 + r2*D2)*Ez:
  //   phi_new = (I + i S)^{-1} (I - i S) phi_old = (2*(I + i S)^{-1} - I) phi_old
  // with S = 0.5 * dt_half * Ez * (r1 * D1 + r2 * D2). Preserves unitarity & exact P_12 symmetry!
  const double s_coeff = 0.5 * dt_half * ez;

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    cplx* v_loc = vec_pool_[static_cast<std::size_t>(tid)].data();
    cplx* rhs = v_loc + n_chan;
    cplx* A = v_loc + 3 * n_chan;

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < Nr * Nr; ++idx) {
      const std::size_t i1 = idx / Nr;
      const std::size_t i2 = idx % Nr;
      const double f1 = s_coeff * (static_cast<double>(i1 + 1) * cfg_.dr);
      const double f2 = s_coeff * (static_cast<double>(i2 + 1) * cfg_.dr);

      for (std::size_t a = 0; a < n_chan; ++a) {
        const cplx val = phi_[a * stride + idx];
        v_loc[a] = val;
        rhs[a] = val;
        for (std::size_t b = 0; b < n_chan; ++b) {
          const double s_ab = f1 * D1_[a * n_chan + b] + f2 * D2_[a * n_chan + b];
          A[a * n_chan + b] = cplx(a == b ? 1.0 : 0.0, s_ab);
        }
      }

      // Gaussian elimination with partial pivoting solving A * rhs_sol = rhs
      for (std::size_t k = 0; k < n_chan; ++k) {
        std::size_t piv = k;
        double best = std::norm(A[k * n_chan + k]);
        for (std::size_t r = k + 1; r < n_chan; ++r) {
          const double cand = std::norm(A[r * n_chan + k]);
          if (cand > best) {
            best = cand;
            piv = r;
          }
        }
        if (piv != k) {
          for (std::size_t c = k; c < n_chan; ++c) {
            std::swap(A[k * n_chan + c], A[piv * n_chan + c]);
          }
          std::swap(rhs[k], rhs[piv]);
        }
        const cplx inv_kk = 1.0 / A[k * n_chan + k];
        for (std::size_t r = k + 1; r < n_chan; ++r) {
          const cplx fac = A[r * n_chan + k] * inv_kk;
          if (std::norm(fac) == 0.0) continue;
          for (std::size_t c = k + 1; c < n_chan; ++c) {
            A[r * n_chan + c] -= fac * A[k * n_chan + c];
          }
          rhs[r] -= fac * rhs[k];
        }
      }

      for (std::size_t k = n_chan; k-- > 0;) {
        cplx acc = rhs[k];
        for (std::size_t c = k + 1; c < n_chan; ++c) {
          acc -= A[k * n_chan + c] * rhs[c];
        }
        rhs[k] = acc / A[k * n_chan + k];
        phi_[k * stride + idx] = 2.0 * rhs[k] - v_loc[k];
      }
    }
  }
}

void Qprop2eSolver::apply_radial_r1_sweep(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  // Transpose phi_[a, i1, i2] -> phi_T_[a, i2, i1]
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      const cplx* src = &phi_[a * stride + i1 * Nr];
      cplx* dst_base = &phi_T_[a * stride + i1];
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        dst_base[i2 * Nr] = src[i2];
      }
    }
  }

  // Sweep contiguous 1D radial lines along i1 for every (a, i2)
  auto& pool = scr_pool_;

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t i2 = 0; i2 < Nr; ++i2) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const int l1 = channels_[a].l1;
      apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                              &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                              &phi_T_[a * stride + i2 * Nr], pool[static_cast<std::size_t>(tid)]);
    }
  }

  // Transpose back phi_T_[a, i2, i1] -> phi_[a, i1, i2]
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t i2 = 0; i2 < Nr; ++i2) {
      const cplx* src = &phi_T_[a * stride + i2 * Nr];
      cplx* dst_base = &phi_[a * stride + i2];
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        dst_base[i1 * Nr] = src[i1];
      }
    }
  }
}

void Qprop2eSolver::apply_radial_r2_sweep(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  auto& pool = scr_pool_;

#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const int l2 = channels_[a].l2;
      apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                              &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                              &phi_[a * stride + i1 * Nr], pool[static_cast<std::size_t>(tid)]);
    }
  }
}

double Qprop2eSolver::field_free_energy() const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const int nthreads = std::max(1, cfg_.num_threads);

  // 1. Transpose phi_ into phi_T_ to evaluate T1 along i1 with contiguous stride
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      const cplx* src = &phi_[a * stride + i1 * Nr];
      cplx* dst_base = &phi_T_[a * stride + i1];
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        dst_base[i2 * Nr] = src[i2];
      }
    }
  }

  double e_t1 = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_t1) if (nthreads > 1)
#endif
  {
    TridiagScratch scr;
    std::vector<cplx> Tphi(Nr);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const cplx* line = &phi_T_[a * stride + i2 * Nr];
        apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l1, cfg_.Z, line, Tphi.data(), scr);
        const double* v1 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l1) * Nr];
        for (std::size_t i1 = 0; i1 < Nr; ++i1) {
          e_t1 += (std::conj(line[i1]) * (Tphi[i1] + v1[i1] * line[i1])).real();
        }
      }
    }
  }

  double e_t2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_t2) if (nthreads > 1)
#endif
  {
    TridiagScratch scr;
    std::vector<cplx> Tphi(Nr);
#ifdef _OPENMP
#pragma omp for collapse(2) schedule(static)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        const cplx* line = &phi_[a * stride + i1 * Nr];
        apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l2, cfg_.Z, line, Tphi.data(), scr);
        const double* v2 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l2) * Nr];
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          e_t2 += (std::conj(line[i2]) * (Tphi[i2] + v2[i2] * line[i2])).real();
        }
      }
    }
  }

  // 3. Electron-electron repulsion <Psi | V_ee | Psi>
  double e_ee = 0.0;
  double den_n = 0.0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_ee, den_n) if (nthreads > 1)
#endif
  {
    std::vector<cplx> v_loc(n_chan);
    std::vector<cplx> v_rot(n_chan);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < Nr * Nr; ++idx) {
      const std::size_t i1 = idx / Nr;
      const std::size_t i2 = idx % Nr;
      const std::size_t rlo = (i1 <= i2) ? i1 : i2;
      const std::size_t rhi = (i1 <= i2) ? i2 : i1;
      const std::size_t pidx = rlo * Nr - (rlo * (rlo - 1)) / 2 + (rhi - rlo);
      const double* evals = &vee_eval_[pidx * n_chan];
      const double* Q = &vee_Q_[pidx * n_chan * n_chan];

      for (std::size_t a = 0; a < n_chan; ++a) {
        v_loc[a] = phi_[a * stride + idx];
        den_n += std::norm(v_loc[a]);
      }
      for (std::size_t c = 0; c < n_chan; ++c) {
        cplx acc(0.0, 0.0);
        for (std::size_t a = 0; a < n_chan; ++a) {
          acc += Q[a * n_chan + c] * v_loc[a];
        }
        e_ee += evals[c] * std::norm(acc);
      }
    }
  }

  return (den_n > 0.0) ? ((e_t1 + e_t2 + e_ee) / den_n) : 0.0;
}

double Qprop2eSolver::run_imaginary_time(std::size_t steps, double imag_dt) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  const double half_dt = 0.5 * imag_dt;
  const cplx alpha_full(0.5 * imag_dt, 0.0);

  for (std::size_t ts = 0; ts < steps; ++ts) {
    apply_vee_half(true, half_dt);
    // [H_r1, H_r2] = 0: single equal-step CN pair U_r1(dt) U_r2(dt) preserves exact r1 <-> r2 exchange symmetry!
    apply_radial_r1_sweep(alpha_full);
    apply_radial_r2_sweep(alpha_full);
    apply_vee_half(true, half_dt);
    if ((ts & 3) == 3) {
      symmetrize();
    }
    normalize();
  }
  symmetrize();
  normalize();
  return field_free_energy();
}

double Qprop2eSolver::eval_ez(double t) const {
  if (cfg_.E0 == 0.0 || cfg_.omega <= 0.0 || t < 0.0) return 0.0;
  const double Tp = cfg_.n_cycles * (2.0 * PI / cfg_.omega);
  if (t > Tp) return 0.0;
  const double s = std::sin(cfg_.omega * t / (2.0 * cfg_.n_cycles));
  return cfg_.E0 * s * s * std::cos(cfg_.omega * t + cfg_.cep);
}

void Qprop2eSolver::step_real_time(double t, double dt) {
  const double half_dt = 0.5 * dt;
  const double ez_mid = eval_ez(t + half_dt);
  const cplx alpha_half(0.0, 0.5 * dt);

  apply_vee_half(false, half_dt);
  apply_dipole_half(ez_mid, half_dt);
  // [H_r1, H_r2] = 0: equal-step U_r1(dt) U_r2(dt) is time-symmetric and preserves exact P_12 symmetry
  apply_radial_r1_sweep(alpha_half);
  apply_radial_r2_sweep(alpha_half);
  apply_dipole_half(ez_mid, half_dt);
  apply_vee_half(false, half_dt);
}

Qprop2eSample Qprop2eSolver::measure(double t, bool with_entanglement) const {
  Qprop2eSample s;
  s.t = t;
  s.ez = eval_ez(t);

  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = Nr * Nr;
  const double dr = cfg_.dr;
  const double dr2 = dr * dr;

  double n2 = 0.0;
  for (const auto& z : phi_) n2 += std::norm(z);
  s.norm = n2 * dr2;

  if (phi0_.size() == phi_.size()) {
    cplx ov(0.0, 0.0);
    for (std::size_t k = 0; k < phi_.size(); ++k) {
      ov += std::conj(phi0_[k]) * phi_[k];
    }
    s.p_init = std::norm(ov * dr2);
  } else {
    s.p_init = s.norm;
  }

  s.exch_residual = exchange_symmetry_residual();

  // Dipole expectation <z1 + z2> and Ehrenfest acceleration <-Z (cos1/r1^2 + cos2/r2^2)> - 2 Ez
  double dz = 0.0;
  double acc_nuc = 0.0;
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t b = a + 1; b < n_chan; ++b) {
      const double d1 = D1_[a * n_chan + b];
      const double d2 = D2_[a * n_chan + b];
      if (d1 == 0.0 && d2 == 0.0) continue;
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        const double r1 = static_cast<double>(i1 + 1) * dr;
        const double inv_r1_2 = 1.0 / (r1 * r1);
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          const double r2 = static_cast<double>(i2 + 1) * dr;
          const double inv_r2_2 = 1.0 / (r2 * r2);
          const double re = 2.0 * (std::conj(phi_[a * stride + i1 * Nr + i2]) *
                                   phi_[b * stride + i1 * Nr + i2]).real();
          dz += re * (d1 * r1 + d2 * r2);
          acc_nuc -= cfg_.Z * re * (d1 * inv_r1_2 + d2 * inv_r2_2);
        }
      }
    }
  }
  s.dip_z = dz * dr2;
  s.acc_z = acc_nuc * dr2 - 2.0 * s.ez;

  if (with_entanglement && s.norm > 1e-18) {
    // Uncouple into m1 = -lmax .. lmax blocks and compute Tr(rho_1^2) / (Tr rho_1)^2
    const int n_l1 = cfg_.lmax + 1;
    const std::size_t dim1 = static_cast<std::size_t>(n_l1) * Nr;
    double tr_rho2 = 0.0;

    for (int m1 = -cfg_.lmax; m1 <= cfg_.lmax; ++m1) {
      const int m2 = -m1;
      // Collect active channels contributing to fixed (m1, m2)
      struct ActiveCG {
        std::size_t alpha;
        std::size_t l1;
        std::size_t l2;
        double cg;
      };
      std::vector<ActiveCG> terms;
      for (std::size_t a = 0; a < n_chan; ++a) {
        const auto& ch = channels_[a];
        if (std::abs(m1) > ch.l1 || std::abs(m2) > ch.l2) continue;
        const double cg = clebsch_gordan(ch.l1, m1, ch.l2, m2, ch.L, 0);
        if (std::abs(cg) > 1e-15) {
          terms.push_back(ActiveCG{a, static_cast<std::size_t>(ch.l1),
                                   static_cast<std::size_t>(ch.l2), cg});
        }
      }
      if (terms.empty()) continue;

      // M[(l1*Nr + i1) * dim1 + (l2*Nr + i2)] = dr * sum_L CG * phi[alpha, i1, i2]
      std::vector<cplx> M(dim1 * dim1, cplx(0.0, 0.0));
      for (const auto& tm : terms) {
        const double w = dr * tm.cg;
        const cplx* src = &phi_[tm.alpha * stride];
        const std::size_t r_off = tm.l1 * Nr;
        const std::size_t c_off = tm.l2 * Nr;
        for (std::size_t i1 = 0; i1 < Nr; ++i1) {
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            M[(r_off + i1) * dim1 + (c_off + i2)] += w * src[i1 * Nr + i2];
          }
        }
      }

      // Compute active rows/cols with non-zero weight to skip empty l-blocks
      std::vector<std::size_t> active_rows, active_cols;
      for (std::size_t u = 0; u < dim1; ++u) {
        double rnorm = 0.0;
        for (std::size_t v = 0; v < dim1; ++v) rnorm += std::norm(M[u * dim1 + v]);
        if (rnorm > 0.0) active_rows.push_back(u);
      }
      const std::size_t R = active_rows.size();
      if (R == 0) continue;

      // rho_m = M * M^H on active_rows (size R x R); compute Tr(rho_m^2) = sum_{u,v} |rho_m[u,v]|^2
      const int nthreads = std::max(1, cfg_.num_threads);
      double sum_rho2_m = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum_rho2_m) schedule(dynamic, 4) if (nthreads > 1 && R > 16)
#endif
      for (std::size_t iu = 0; iu < R; ++iu) {
        const std::size_t u = active_rows[iu];
        for (std::size_t iv = iu; iv < R; ++iv) {
          const std::size_t v = active_rows[iv];
          cplx dot(0.0, 0.0);
          for (std::size_t k = 0; k < dim1; ++k) {
            dot += M[u * dim1 + k] * std::conj(M[v * dim1 + k]);
          }
          const double d2 = std::norm(dot);
          sum_rho2_m += (iu == iv) ? d2 : (2.0 * d2);
        }
      }
      tr_rho2 += sum_rho2_m;
    }

    s.purity = tr_rho2 / (s.norm * s.norm);
    s.s_lin = std::max(0.0, 1.0 - s.purity);
  }

  return s;
}

Qprop2eResult Qprop2eSolver::run_real_time(std::size_t explicit_steps, std::size_t sample_every) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  Qprop2eResult res;
  std::size_t total_steps = explicit_steps;
  if (total_steps == 0) {
    const double Tp = (cfg_.omega > 0.0) ? (cfg_.n_cycles * 2.0 * PI / cfg_.omega) : 0.0;
    total_steps = static_cast<std::size_t>(std::ceil(Tp / cfg_.dt));
  }
  if (total_steps == 0) total_steps = 1;
  res.real_steps = total_steps;

  if (sample_every > 0) {
    res.trace.reserve(total_steps / sample_every + 2);
    auto m0 = measure(0.0, true);
    m0.energy = field_free_energy();
    res.trace.push_back(m0);
  }

  double max_drift = 0.0;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg_.dt;
    step_real_time(t, cfg_.dt);
    if (sample_every > 0 && ((step + 1) % sample_every == 0 || step + 1 == total_steps)) {
      const bool do_ent = (step + 1 == total_steps) || (((step + 1) / sample_every) % 4 == 0);
      auto m = measure(static_cast<double>(step + 1) * cfg_.dt, do_ent);
      max_drift = std::max(max_drift, std::abs(1.0 - m.norm));
      res.trace.push_back(m);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  res.real_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const auto m_fin = measure(static_cast<double>(total_steps) * cfg_.dt, true);
  res.final_norm = m_fin.norm;
  res.final_energy = field_free_energy();
  res.final_exch_residual = m_fin.exch_residual;
  res.max_unitarity_drift = std::max(max_drift, std::abs(1.0 - res.final_norm));
  res.final_s_lin = m_fin.s_lin;
  return res;
}

void Qprop2eSolver::diff_against(const Qprop2eSolver& other, double& max_abs, double& l2_rel) const {
  if (phi_.size() != other.phi_.size()) {
    throw std::invalid_argument("2e wavefunction sizes differ");
  }
  max_abs = 0.0;
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < phi_.size(); ++i) {
    const double d = std::abs(phi_[i] - other.phi_[i]);
    if (d > max_abs) max_abs = d;
    num += d * d;
    den += std::norm(other.phi_[i]);
  }
  l2_rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
}

} // namespace lineshine
