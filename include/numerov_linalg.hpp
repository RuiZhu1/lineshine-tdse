#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif

namespace lineshine {

using cplx = std::complex<double>;
constexpr double PI = 3.14159265358979323846264338327950288;

/// Enable IEEE-754 hardware Flush-To-Zero / Denormals-Are-Zero on the calling thread.
/// Prevents 100x-300x x86 microcode traps when multi-channel TDSE tails decay below ~1e-308.
inline void enable_hardware_ftz_daz() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#elif defined(__aarch64__)
  unsigned long long fpcr = 0;
  asm volatile("mrs %0, fpcr" : "=r"(fpcr));
  fpcr |= (1ULL << 24); // FZ bit on Armv8/Armv9
  asm volatile("msr fpcr, %0" :: "r"(fpcr));
#endif
}

inline cplx fast_inv_cplx(cplx z) {
  const double re = z.real();
  const double im = z.imag();
  const double inv_n = 1.0 / (re * re + im * im);
  return cplx(re * inv_n, -im * inv_n);
}

/// Thread-local scratch arrays for allocation-free Thomas tridiagonal solves.
struct TridiagScratch {
  std::vector<cplx> cprime;
  std::vector<cplx> dprime;
  std::vector<cplx> rhs;
  std::vector<cplx> aux1;
  std::vector<cplx> aux2;

  void ensure(std::size_t n) {
    if (cprime.size() < n) {
      cprime.resize(n);
      dprime.resize(n);
      rhs.resize(n);
      aux1.resize(n);
      aux2.resize(n);
    }
  }
};

/// Real tridiagonal Thomas solver in-place (diag * x = rhs), zero heap allocations.
/// sub[0] is unused; sup[n-1] is unused; rhs_x is overwritten by solution.
inline void solve_tridiag_real_const(std::size_t n, const double* sub,
                                     const double* diag, const double* sup,
                                     cplx* rhs_x, TridiagScratch& scr) {
  if (n == 0) return;
  scr.ensure(n);
  double inv = 1.0 / diag[0];
  // Use real parts stored in cprime.real() via reinterpret or complex scratch
  scr.cprime[0] = (n > 1) ? cplx(sup[0] * inv, 0.0) : cplx(0.0, 0.0);
  scr.dprime[0] = rhs_x[0] * inv;
  for (std::size_t i = 1; i < n; ++i) {
    const double cp_prev = scr.cprime[i - 1].real();
    const double denom = diag[i] - sub[i] * cp_prev;
    const double idenom = 1.0 / denom;
    scr.cprime[i] = (i + 1 < n) ? cplx(sup[i] * idenom, 0.0) : cplx(0.0, 0.0);
    scr.dprime[i] = (rhs_x[i] - sub[i] * scr.dprime[i - 1]) * idenom;
  }
  rhs_x[n - 1] = scr.dprime[n - 1];
  for (std::size_t k = n - 1; k-- > 0;) {
    rhs_x[k] = scr.dprime[k] - scr.cprime[k].real() * rhs_x[k + 1];
  }
}

/// Complex tridiagonal Thomas solver where A_lhs * x = rhs, with sub/diag/sup generated on the fly.
/// This specialized Crank-Nicolson radial Numerov solver executes:
///   (M2 + alpha * D2 + alpha * M2 * diag(V)) phi_new = (M2 - alpha * D2 - alpha * M2 * diag(V)) phi_old
/// where M2 = -2 * (I + (h^2/12) * D2), including Kato cusp modification at i=0 for l==0 && Z>0.
inline void apply_numerov_radial_cn(
    std::size_t Nr, double h, int l, double Z, cplx alpha,
    const double* pot_real,     // length Nr (Coulomb + centrifugal + V_ext)
    const double* pot_imag,     // nullable, length Nr (absorbing potential -Vim <= 0 in imag part, so V = pot_real - i*abs)
    cplx* phi,                  // in/out length Nr
    TridiagScratch& scr) {
  if (Nr == 0) return;
  scr.ensure(Nr);

  const double inv_h2 = 1.0 / (h * h);
  const double d2_off = inv_h2;
  const double m2_off = -1.0 / 6.0;

  // Kato cusp at origin (Bauer & Koval CPC 174 (2006) Eq. 36) applies ONLY for l == 0 and Z > 0
  double d2_00 = -2.0 * inv_h2;
  double m2_00 = -10.0 / 6.0;
  if (l == 0 && Z > 0.0) {
    const double Zh = Z * h;
    d2_00 = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh));
    m2_00 = -2.0 * (1.0 + (h * h / 12.0) * d2_00);
  }

  auto V_at = [&](std::size_t idx) -> cplx {
    const double vr = pot_real[idx];
    const double vi = pot_imag ? pot_imag[idx] : 0.0;
    return cplx(vr, vi);
  };

  // Step 1: Compute rhs = (M2 - alpha * D2 - alpha * M2 * V) * phi_old
  // Row j contribution: (M2_{i,j} * (1 - alpha * V_j) - alpha * D2_{i,j}) * phi_j
  // Wait: cache V_j for neighbors!
  cplx v_prev = V_at(0);
  cplx v_curr = v_prev;
  for (std::size_t i = 0; i < Nr; ++i) {
    const double m2_ii = (i == 0) ? m2_00 : (-10.0 / 6.0);
    const double d2_ii = (i == 0) ? d2_00 : (-2.0 * inv_h2);

    const cplx f_ii = m2_ii * (1.0 - alpha * v_curr) - alpha * d2_ii;
    cplx acc = f_ii * phi[i];
    if (i > 0) {
      const cplx f_ij = m2_off * (1.0 - alpha * v_prev) - alpha * d2_off;
      acc += f_ij * phi[i - 1];
    }
    cplx v_next = (i + 1 < Nr) ? V_at(i + 1) : cplx(0.0, 0.0);
    if (i + 1 < Nr) {
      const cplx f_ij = m2_off * (1.0 - alpha * v_next) - alpha * d2_off;
      acc += f_ij * phi[i + 1];
    }
    scr.rhs[i] = acc;
    v_prev = v_curr;
    v_curr = v_next;
  }

  // Step 2: Forward Thomas elimination for A_+ = M2 + alpha * D2 + alpha * M2 * V
  {
    const cplx v0 = V_at(0);
    const cplx diag0 = m2_00 * (1.0 + alpha * v0) + alpha * d2_00;
    const cplx inv0 = fast_inv_cplx(diag0);
    if (Nr > 1) {
      const cplx v1 = V_at(1);
      const cplx sup0 = m2_off * (1.0 + alpha * v1) + alpha * d2_off;
      scr.cprime[0] = sup0 * inv0;
    } else {
      scr.cprime[0] = cplx(0.0, 0.0);
    }
    scr.dprime[0] = scr.rhs[0] * inv0;
  }

  v_prev = V_at(0);
  v_curr = (Nr > 1) ? V_at(1) : v_prev;
  for (std::size_t i = 1; i < Nr; ++i) {
    const cplx v_next = (i + 1 < Nr) ? V_at(i + 1) : cplx(0.0, 0.0);
    const cplx sub_i = m2_off * (1.0 + alpha * v_prev) + alpha * d2_off;
    const cplx diag_i = (-10.0 / 6.0) * (1.0 + alpha * v_curr) + alpha * (-2.0 * inv_h2);
    const cplx denom = diag_i - sub_i * scr.cprime[i - 1];
    const cplx idenom = fast_inv_cplx(denom);
    if (i + 1 < Nr) {
      const cplx sup_i = m2_off * (1.0 + alpha * v_next) + alpha * d2_off;
      scr.cprime[i] = sup_i * idenom;
    } else {
      scr.cprime[i] = cplx(0.0, 0.0);
    }
    scr.dprime[i] = (scr.rhs[i] - sub_i * scr.dprime[i - 1]) * idenom;
    v_prev = v_curr;
    v_curr = v_next;
  }

  // Step 3: Back substitution
  phi[Nr - 1] = scr.dprime[Nr - 1];
  for (std::size_t k = Nr - 1; k-- > 0;) {
    phi[k] = scr.dprime[k] - scr.cprime[k] * phi[k + 1];
  }
}

/// Apply radial kinetic energy operator T_rad = M2^{-1} * D2 to `phi` and write to `out`.
inline void apply_numerov_kinetic(std::size_t Nr, double h, int l, double Z,
                                  const cplx* phi, cplx* out,
                                  TridiagScratch& scr) {
  if (Nr == 0) return;
  scr.ensure(Nr);
  const double inv_h2 = 1.0 / (h * h);
  double d2_00 = -2.0 * inv_h2;
  double m2_00 = -10.0 / 6.0;
  if (l == 0 && Z > 0.0) {
    const double Zh = Z * h;
    d2_00 = -2.0 * inv_h2 * (1.0 - Zh / (12.0 - 10.0 * Zh));
    m2_00 = -2.0 * (1.0 + (h * h / 12.0) * d2_00);
  }

  // rhs = D2 * phi
  out[0] = d2_00 * phi[0] + ((Nr > 1) ? inv_h2 * phi[1] : cplx(0.0, 0.0));
  for (std::size_t i = 1; i + 1 < Nr; ++i) {
    out[i] = inv_h2 * (phi[i - 1] - 2.0 * phi[i] + phi[i + 1]);
  }
  if (Nr > 1) {
    out[Nr - 1] = inv_h2 * (phi[Nr - 2] - 2.0 * phi[Nr - 1]);
  }

  // Solve M2 * out = rhs (note sub/sup are constant -1/6)
  const double m2_off = -1.0 / 6.0;
  const double m2_bulk = -10.0 / 6.0;
  const double inv0 = 1.0 / m2_00;
  scr.cprime[0] = (Nr > 1) ? cplx(m2_off * inv0, 0.0) : cplx(0.0, 0.0);
  scr.dprime[0] = out[0] * inv0;
  for (std::size_t i = 1; i < Nr; ++i) {
    const double denom = m2_bulk - m2_off * scr.cprime[i - 1].real();
    const double idenom = 1.0 / denom;
    scr.cprime[i] = (i + 1 < Nr) ? cplx(m2_off * idenom, 0.0) : cplx(0.0, 0.0);
    scr.dprime[i] = (out[i] - m2_off * scr.dprime[i - 1]) * idenom;
  }
  out[Nr - 1] = scr.dprime[Nr - 1];
  for (std::size_t k = Nr - 1; k-- > 0;) {
    out[k] = scr.dprime[k] - scr.cprime[k].real() * out[k + 1];
  }
}

/// Apply 4th-order unitary first-derivative CN step for H = -i * sgn * |gamma| * M1^{-1} * D1
/// over duration `tau` (so Crank-Nicolson solves (M1 + c * D1) * u_new = (M1 - c * D1) * u_old
/// with c = +sgn * (tau / 2) * |gamma| for real-time propagation; Bauer & Koval Eq. 31, 34).
inline void apply_simpson_d1_cn(std::size_t Nr, double h, double c_step,
                                  cplx* u, TridiagScratch& scr) {
  if (Nr == 0 || c_step == 0.0) return;
  scr.ensure(Nr);

  // y = sqrt(3) - 2 ensures skew-symmetry of M1^{-1} D1 (Eq. 34)
  static const double y_corner = std::sqrt(3.0) - 2.0;
  const double m1_bulk = 4.0 / 6.0;
  const double m1_edge = (4.0 + y_corner) / 6.0;
  const double m1_off = 1.0 / 6.0;
  const double inv_2h = 0.5 / h;
  const double d1_00 = y_corner * inv_2h;
  const double d1_NN = -y_corner * inv_2h;

  // rhs = (M1 - c_step * D1) * u
  // Row 0: diag = m1_edge - c*d1_00, sup = m1_off - c*(+inv_2h)
  scr.rhs[0] = (m1_edge - c_step * d1_00) * u[0] +
               ((Nr > 1) ? (m1_off - c_step * inv_2h) * u[1] : cplx(0.0, 0.0));
  const double sub_rhs = m1_off + c_step * inv_2h; // M1_{i,i-1} - c*(-inv_2h)
  const double sup_rhs = m1_off - c_step * inv_2h; // M1_{i,i+1} - c*(+inv_2h)
  for (std::size_t i = 1; i + 1 < Nr; ++i) {
    scr.rhs[i] = sub_rhs * u[i - 1] + m1_bulk * u[i] + sup_rhs * u[i + 1];
  }
  if (Nr > 1) {
    scr.rhs[Nr - 1] = sub_rhs * u[Nr - 2] + (m1_edge - c_step * d1_NN) * u[Nr - 1];
  }

  // LHS: (M1 + c_step * D1) * u_new = rhs
  const double sub_lhs = m1_off - c_step * inv_2h; // M1_{i,i-1} + c*(-inv_2h)
  const double sup_lhs = m1_off + c_step * inv_2h; // M1_{i,i+1} + c*(+inv_2h)

  const double diag0 = m1_edge + c_step * d1_00;
  const double inv0 = 1.0 / diag0;
  scr.cprime[0] = (Nr > 1) ? cplx(sup_lhs * inv0, 0.0) : cplx(0.0, 0.0);
  scr.dprime[0] = scr.rhs[0] * inv0;

  for (std::size_t i = 1; i + 1 < Nr; ++i) {
    const double denom = m1_bulk - sub_lhs * scr.cprime[i - 1].real();
    const double idenom = 1.0 / denom;
    scr.cprime[i] = cplx(sup_lhs * idenom, 0.0);
    scr.dprime[i] = (scr.rhs[i] - sub_lhs * scr.dprime[i - 1]) * idenom;
  }
  if (Nr > 1) {
    const double diagN = m1_edge + c_step * d1_NN;
    const double denom = diagN - sub_lhs * scr.cprime[Nr - 2].real();
    scr.cprime[Nr - 1] = cplx(0.0, 0.0);
    scr.dprime[Nr - 1] = (scr.rhs[Nr - 1] - sub_lhs * scr.dprime[Nr - 2]) / denom;
  }

  u[Nr - 1] = scr.dprime[Nr - 1];
  for (std::size_t k = Nr - 1; k-- > 0;) {
    u[k] = scr.dprime[k] - scr.cprime[k].real() * u[k + 1];
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#define LINESHINE_NO_SLP __attribute__((optimize("no-tree-slp-vectorize")))
#else
#define LINESHINE_NO_SLP
#endif

/// Apply paired two-channel mixed derivative step:
///   exp(-i * dt * H_mix),  H_mix = -i * [[0, conj(gamma)], [gamma, 0]] \otimes M1^{-1} D1
/// Exact unitary 2x2 diagonalization Q(chi) followed by two decoupled real CN steps.
LINESHINE_NO_SLP
inline void apply_paired_mix_step(std::size_t Nr, double h, double dt_sub,
                                  cplx gamma, cplx* phi_a, cplx* phi_b,
                                  TridiagScratch& scr) {
  const double mag = std::abs(gamma);
  if (mag < 1e-18 || dt_sub == 0.0) return;
  scr.ensure(Nr);

  const double pr = gamma.real() / mag;
  const double pi = gamma.imag() / mag;
  constexpr double inv_sqrt2 = 0.70710678118654752440;

  cplx* u_plus = scr.aux1.data();
  cplx* u_minus = scr.aux2.data();
  for (std::size_t i = 0; i < Nr; ++i) {
    const double ar = phi_a[i].real(), ai = phi_a[i].imag();
    const double br = phi_b[i].real(), bi = phi_b[i].imag();
    const double brot_r = pr * br + pi * bi;
    const double brot_i = pr * bi - pi * br;
    u_plus[i] = cplx(inv_sqrt2 * (ar + brot_r), inv_sqrt2 * (ai + brot_i));
    u_minus[i] = cplx(inv_sqrt2 * (ar - brot_r), inv_sqrt2 * (ai - brot_i));
  }

  // Note: CN uses c = +0.5 * dt_sub * mag for +mode and -0.5 * dt_sub * mag for -mode
  const double c_half = 0.5 * dt_sub * mag;
  apply_simpson_d1_cn(Nr, h, +c_half, u_plus, scr);
  apply_simpson_d1_cn(Nr, h, -c_half, u_minus, scr);

  for (std::size_t i = 0; i < Nr; ++i) {
    const double upr = u_plus[i].real(), upi = u_plus[i].imag();
    const double umr = u_minus[i].real(), umi = u_minus[i].imag();
    phi_a[i] = cplx(inv_sqrt2 * (upr + umr), inv_sqrt2 * (upi + umi));
    const double dr_u = inv_sqrt2 * (upr - umr);
    const double di_u = inv_sqrt2 * (upi - umi);
    phi_b[i] = cplx(pr * dr_u - pi * di_u, pr * di_u + pi * dr_u);
  }
}

/// Exact 2x2 unitary Crank-Nicolson propagation for pure angular matrix:
///   H_ang(r_i) = [[0, conj(kappa_i)], [kappa_i, 0]]
/// Wait: Cayley unitary step (I + i*(dt/2)*H)^{-1} (I - i*(dt/2)*H) has CLOSED FORM!
/// For H = [[0, w^*], [w, 0]] with a = i*(dt/2)*w^*, b = i*(dt/2)*w:
///   (I + M)^{-1}(I - M) = 1/(1 + |s|^2) * [[1 - |s|^2, -2 i (dt/2) w^*], [-2 i (dt/2) w, 1 - |s|^2]], where s = (dt/2)|w|.
LINESHINE_NO_SLP
inline void apply_paired_ang_cn(std::size_t Nr, double h, double dt_sub,
                                  int lp1, cplx gamma_vecpot,
                                  cplx gamma_length, // non-zero only if length gauge E(t) != 0
                                  cplx* phi_a, cplx* phi_b) {
  const double half_dt = 0.5 * dt_sub;
  const double lp1_d = static_cast<double>(lp1);
  const double gv_r = gamma_vecpot.real(), gv_i = gamma_vecpot.imag();
  const double gl_r = gamma_length.real(), gl_i = gamma_length.imag();
  // kappa(r) = gamma_length * r + i * (l+1) * gamma_vecpot / r
  for (std::size_t i = 0; i < Nr; ++i) {
    const double r = static_cast<double>(i + 1) * h;
    const double inv_r = lp1_d / r;
    const double kr = gl_r * r - inv_r * gv_i;
    const double ki = gl_i * r + inv_r * gv_r;
    const double s2 = half_dt * half_dt * (kr * kr + ki * ki);
    const double inv_den = 1.0 / (1.0 + s2);
    const double c_diag = (1.0 - s2) * inv_den;
    const double scale = -2.0 * half_dt * inv_den;
    const double off_ab_r = scale * ki;
    const double off_ab_i = scale * kr;
    const double off_ba_r = -off_ab_r;
    const double off_ba_i = off_ab_i;
    const double ar = phi_a[i].real(), ai = phi_a[i].imag();
    const double br = phi_b[i].real(), bi = phi_b[i].imag();
    phi_a[i] = cplx(c_diag * ar + off_ab_r * br - off_ab_i * bi,
                    c_diag * ai + off_ab_r * bi + off_ab_i * br);
    phi_b[i] = cplx(c_diag * br + off_ba_r * ar - off_ba_i * ai,
                    c_diag * bi + off_ba_r * ai + off_ba_i * ar);
  }
}

/// Exact table of log(n!) up to n = 500 in long double precision for Wigner 3j / 6j.
inline const std::vector<long double>& log_fact_table() {
  static const std::vector<long double> table = []() {
    std::vector<long double> t(512, 0.0L);
    for (std::size_t i = 2; i < t.size(); ++i) {
      t[i] = t[i - 1] + std::log(static_cast<long double>(i));
    }
    return t;
  }();
  return table;
}

/// Exact Wigner 3j symbol (j1 j2 j3; m1 m2 m3) for integer angular momenta via Racah formula.
inline double wigner3j(int j1, int j2, int j3, int m1, int m2, int m3) {
  if (j1 < 0 || j2 < 0 || j3 < 0) return 0.0;
  if (m1 + m2 + m3 != 0) return 0.0;
  if (std::abs(m1) > j1 || std::abs(m2) > j2 || std::abs(m3) > j3) return 0.0;
  if (j3 < std::abs(j1 - j2) || j3 > j1 + j2) return 0.0;
  if (m1 == 0 && m2 == 0 && ((j1 + j2 + j3) & 1)) return 0.0;

  const auto& lf = log_fact_table();
  const int a1 = j1 + j2 - j3;
  const int a2 = j1 - j2 + j3;
  const int a3 = -j1 + j2 + j3;
  const int d = j1 + j2 + j3 + 1;
  const long double half_log =
      0.5L * (lf[a1] + lf[a2] + lf[a3] - lf[d] +
              lf[j1 - m1] + lf[j1 + m1] + lf[j2 - m2] + lf[j2 + m2] +
              lf[j3 - m3] + lf[j3 + m3]);

  const int tmin = std::max({0, -(j3 - j2 + m1), -(j3 - j1 - m2)});
  const int tmax = std::min({a1, j1 - m1, j2 + m2});
  long double sum = 0.0L;
  for (int t = tmin; t <= tmax; ++t) {
    const long double log_den = lf[t] + lf[j3 - j2 + t + m1] + lf[j3 - j1 + t - m2] +
                                lf[a1 - t] + lf[j1 - m1 - t] + lf[j2 + m2 - t];
    const long double term = std::exp(half_log - log_den);
    sum += (t & 1) ? -term : term;
  }
  const int phase = ((j1 - j2 - m3) & 1) ? -1 : 1;
  return static_cast<double>(phase * sum);
}

/// Clebsch-Gordan coefficient <j1 m1, j2 m2 | J M> for integer quantum numbers.
inline double clebsch_gordan(int j1, int m1, int j2, int m2, int J, int M) {
  if (m1 + m2 != M) return 0.0;
  const int phase = ((j1 - j2 + M) & 1) ? -1 : 1;
  return phase * std::sqrt(2.0 * J + 1.0) * wigner3j(j1, j2, J, m1, m2, -M);
}

/// Gaunt integral <l1 m1 | Y_{k q} | l2 m2> * sqrt(4 pi / (2k + 1)):
/// Specifically: G_norm = 4*pi/(2k+1) * \int Y_{l1 m1}^* Y_{k q} Y_{l2 m2} dOmega,
/// wait: in multipole expansion 1/|r1-r2| = \sum_k r_<^k/r_>^{k+1} * (4*pi/(2k+1)) \sum_q Y_{kq}^*(Omega1) Y_{kq}(Omega2).
/// Define c^k(l1 m1; l2 m2) = \int dOmega Y_{l1 m1}^* [sqrt(4*pi/(2k+1)) Y_{k, m1-m2}] Y_{l2 m2}
///                         = (-1)^{m1} sqrt((2*l1+1)*(2*l2+1)) * (l1 k l2; 0 0 0) * (l1 k l2; -m1, m1-m2, m2).
inline double multipole_ck(int k, int l1, int m1, int l2, int m2) {
  const int q = m1 - m2;
  if (std::abs(q) > k) return 0.0;
  const int phase = (std::abs(m1) & 1) ? -1 : 1;
  return phase * std::sqrt(static_cast<double>((2 * l1 + 1) * (2 * l2 + 1))) *
         wigner3j(l1, k, l2, 0, 0, 0) * wigner3j(l1, k, l2, -m1, q, m2);
}

/// Allocation-free cyclic Jacobi eigensolver for small n x n real symmetric matrices (A = Q diag(evals) Q^T).
/// A (n*n), evals (n), and Q (n*n) must be preallocated by the caller; A is overwritten in-place.
inline void jacobi_symmetric_eigen_raw(int n, double* A, double* evals,
                                       double* Q, int max_sweeps = 60) {
  for (int i = 0; i < n * n; ++i) Q[i] = 0.0;
  for (int i = 0; i < n; ++i) Q[i * n + i] = 1.0;

  if (n <= 1) {
    if (n == 1) evals[0] = A[0];
    return;
  }

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double off_norm = 0.0;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        off_norm += std::abs(A[p * n + q]);
      }
    }
    if (off_norm < 1e-15 * std::max(1, n)) break;

    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = A[p * n + q];
        if (std::abs(apq) < 1e-16) continue;
        const double app = A[p * n + p];
        const double aqq = A[q * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                      : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        const double h = t * apq;

        A[p * n + p] = app - h;
        A[q * n + q] = aqq + h;
        A[p * n + q] = 0.0;
        A[q * n + p] = 0.0;

        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * n + p];
          const double arq = A[r * n + q];
          A[r * n + p] = c * arp - s * arq;
          A[p * n + r] = A[r * n + p];
          A[r * n + q] = s * arp + c * arq;
          A[q * n + r] = A[r * n + q];
        }
        for (int r = 0; r < n; ++r) {
          const double qrp = Q[r * n + p];
          const double qrq = Q[r * n + q];
          Q[r * n + p] = c * qrp - s * qrq;
          Q[r * n + q] = s * qrp + c * qrq;
        }
      }
    }
  }

  for (int i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

/// Cyclic Jacobi eigensolver for small N x N real symmetric matrices (A = Q diag(evals) Q^T).
/// Q columns are eigenvectors (row-major matrix: Q[i*n + col]).
inline void jacobi_symmetric_eigen(int n, std::vector<double>& A,
                                   std::vector<double>& evals,
                                   std::vector<double>& Q,
                                   int max_sweeps = 60) {
  if (n <= 0) {
    evals.clear();
    Q.clear();
    return;
  }
  evals.resize(static_cast<std::size_t>(n));
  Q.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));
  jacobi_symmetric_eigen_raw(n, A.data(), evals.data(), Q.data(), max_sweeps);
}

/// Exact power series for Bessel J_m(R) on 0 <= R <= 1.0 (converges to < 1e-18 in <= 12 terms, zero cancellation).
inline double bessel_j_unit(int m, double R) {
  if (R == 0.0) return (m == 0) ? 1.0 : 0.0;
  const double half_R = 0.5 * R;
  double pref = 1.0;
  for (int k = 1; k <= m; ++k) {
    pref *= half_R / static_cast<double>(k);
  }
  const double z = -0.25 * R * R;
  double term = 1.0;
  double sum = 1.0;
  for (int s = 1; s <= 12; ++s) {
    term *= z / (static_cast<double>(s) * static_cast<double>(m + s));
    sum += term;
    if (std::abs(term) < 1e-18 * std::abs(sum)) break;
  }
  return pref * sum;
}

/// Exact power series for modified Bessel I_m(R) on 0 <= R <= 1.0 (positive terms only).
inline double bessel_i_unit(int m, double R) {
  if (R == 0.0) return (m == 0) ? 1.0 : 0.0;
  const double half_R = 0.5 * R;
  double pref = 1.0;
  for (int k = 1; k <= m; ++k) {
    pref *= half_R / static_cast<double>(k);
  }
  const double z = 0.25 * R * R;
  double term = 1.0;
  double sum = 1.0;
  for (int s = 1; s <= 12; ++s) {
    term *= z / (static_cast<double>(s) * static_cast<double>(m + s));
    sum += term;
    if (term < 1e-18 * sum) break;
  }
  return pref * sum;
}

/// Compute Bessel J_0(R)..J_M(R) to full double precision for arbitrary R >= 0
/// via Miller's downward recurrence with Neumann normalization J_0 + 2*sum_{k>=1} J_{2k} = 1.
/// Stops automatically once 2*|J_m(R)| < tol for m > R.
inline void bessel_j_all(double R, std::vector<double>& out, double tol = 2.5e-16) {
  out.clear();
  if (R <= 0.0) {
    out.push_back(1.0);
    return;
  }
  if (R <= 1.0) {
    out.push_back(bessel_j_unit(0, R));
    for (int m = 1; m <= 28; ++m) {
      const double jm = bessel_j_unit(m, R);
      out.push_back(jm);
      if (2.0 * std::abs(jm) < tol) break;
    }
    return;
  }

  // Upper bound on needed order M and starting order M_top (even) for Miller recurrence
  const int M_need = static_cast<int>(std::ceil(R + 18.0 + 4.5 * std::sqrt(R)));
  int M_top = M_need + std::max(24, static_cast<int>(std::ceil(4.0 * std::sqrt(R))));
  if (M_top & 1) ++M_top;

  out.assign(static_cast<std::size_t>(M_need + 1), 0.0);
  double y_next = 0.0;
  double y_curr = 1.0;
  double norm_sum = 0.0; // accumulates J_0 + 2*(J_2 + J_4 + ...)
  const double two_over_R = 2.0 / R;

  for (int k = M_top; k >= 1; --k) {
    const double y_prev = static_cast<double>(k) * two_over_R * y_curr - y_next;
    const int idx = k - 1;
    if (idx <= M_need) {
      out[static_cast<std::size_t>(idx)] = y_prev;
    }
    if ((idx & 1) == 0) {
      norm_sum += (idx == 0) ? y_prev : (2.0 * y_prev);
    }
    y_next = y_curr;
    y_curr = y_prev;

    if (std::abs(y_curr) > 1e100) {
      constexpr double kScale = 1e-100;
      y_curr *= kScale;
      y_next *= kScale;
      norm_sum *= kScale;
      const int hi = std::min(idx, M_need);
      for (int j = hi; j <= M_need; ++j) {
        out[static_cast<std::size_t>(j)] *= kScale;
      }
    }
  }

  const double inv_norm = 1.0 / norm_sum;
  for (double& v : out) v *= inv_norm;

  // Trim trailing negligible orders above R
  int last = M_need;
  while (last > 1 && static_cast<double>(last) > R + 1.0 &&
         2.0 * std::abs(out[static_cast<std::size_t>(last)]) < tol) {
    --last;
  }
  out.resize(static_cast<std::size_t>(last + 1));
}

/// Smooth polynomial CAP profile ratio^order (ratio in [0, 1], order >= 2).
inline double cap_power(double ratio, int order) {
  if (ratio <= 0.0) return 0.0;
  if (ratio >= 1.0) return 1.0;
  if (order == 4) {
    const double r2 = ratio * ratio;
    return r2 * r2;
  }
  if (order == 8) {
    double r2 = ratio * ratio;
    r2 *= r2;
    return r2 * r2;
  }
  if (order == 16) {
    double p = ratio * ratio;
    p *= p;
    p *= p;
    return p * p;
  }
  return std::pow(ratio, static_cast<double>(std::max(1, order)));
}

/// Exact eigenvalues (descending, non-negative) of an n x n complex Hermitian matrix H = A + i B
/// via real symmetric 2n x 2n embedding M = [[A, -B], [B, A]].
inline void hermitian_eigenvalues_desc(int n, const std::vector<cplx>& H,
                                       std::vector<double>& evals) {
  if (n <= 0) {
    evals.clear();
    return;
  }
  const int m = 2 * n;
  std::vector<double> M(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      const cplx hrc = H[static_cast<std::size_t>(r) * static_cast<std::size_t>(n) + static_cast<std::size_t>(c)];
      const double a = hrc.real();
      const double b = hrc.imag();
      M[static_cast<std::size_t>(r) * m + c] = a;
      M[static_cast<std::size_t>(r) * m + (n + c)] = -b;
      M[static_cast<std::size_t>(n + r) * m + c] = b;
      M[static_cast<std::size_t>(n + r) * m + (n + c)] = a;
    }
  }
  std::vector<double> raw_evals;
  std::vector<double> Q;
  jacobi_symmetric_eigen(m, M, raw_evals, Q);
  std::sort(raw_evals.begin(), raw_evals.end(), [](double x, double y) { return x > y; });
  evals.resize(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    const double avg = 0.5 * (raw_evals[static_cast<std::size_t>(2 * k)] +
                              raw_evals[static_cast<std::size_t>(2 * k + 1)]);
    evals[static_cast<std::size_t>(k)] = std::max(0.0, avg);
  }
}

} // namespace lineshine
