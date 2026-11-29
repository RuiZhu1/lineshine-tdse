#include "numerov_linalg.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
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

  // Pulse (trapezoidal sin^2 ramp-up/down like McSweeney et al. 2026 / Tulsky & Bauer)
  double omega = 0.05695419; // 800 nm
  double E0 = 0.16;
  double n_cycles = 6.0;
  double n_ramp = 1.0;
  double dt = 0.05;

  std::size_t imag_steps = 800;
  double imag_dt = 0.05;
  int num_threads = 1;
  int S = 0;                 // 0 = singlet symmetric, 1 = triplet antisymmetric
  bool freeze_e2 = false;    // optional SAE baseline comparison
};

double eval_ez_trap(const Config1d2e& cfg, double t) {
  if (cfg.E0 == 0.0 || cfg.omega <= 0.0 || t < 0.0) return 0.0;
  const double Tp = cfg.n_cycles * (2.0 * PI / cfg.omega);
  if (t > Tp) return 0.0;
  const double Tramp = cfg.n_ramp * (2.0 * PI / cfg.omega);
  double env = 1.0;
  if (cfg.n_ramp > 0.0) {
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
        double p8 = ratio * ratio;
        p8 *= p8;
        p8 *= p8;
        vim_[i] = cfg_.imag_vmax * p8;
      }
    }

    vee_.resize(N * N);
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double dx12 = x_[i1] - x_[i2];
        vee_[i1 * N + i2] = cfg_.freeze_e2 ? 0.0 : (1.0 / std::sqrt(dx12 * dx12 + cfg_.b2));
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
    double e_kin_pot = 0.0;
    double den = 0.0;
    const double inv_dx2 = 1.0 / (cfg_.dx * cfg_.dx);

    // Numerov kinetic or clean 4th-order along x1 and x2
    // Use l=-1 (no Kato cusp) apply_numerov_kinetic!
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
    (void)inv_dx2;
    (void)e_kin_pot;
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
               double& out_slin, bool with_ent) const {
    const std::size_t N = cfg_.Nx;
    const double dx2 = cfg_.dx * cfg_.dx;
    double nsum = 0.0, dsum = 0.0, asum = 0.0;
    const double ez = eval_ez_trap(cfg_, t);
#ifdef _OPENMP
#pragma omp parallel for num_threads(cfg_.num_threads) reduction(+ : nsum, dsum, asum) collapse(2) if (cfg_.num_threads > 1)
#endif
    for (std::size_t i1 = 0; i1 < N; ++i1) {
      for (std::size_t i2 = 0; i2 < N; ++i2) {
        const double p = std::norm(psi_[i1 * N + i2]);
        nsum += p;
        dsum += p * (x_[i1] + (cfg_.freeze_e2 ? 0.0 : x_[i2]));
        asum += p * (-dvn_dx_[i1] - (cfg_.freeze_e2 ? 0.0 : dvn_dx_[i2]));
      }
    }
    out_norm = nsum * dx2;
    out_dip = dsum * dx2;
    out_acc = asum * dx2 - (cfg_.freeze_e2 ? 1.0 : 2.0) * ez;

    out_slin = -1.0;
    if (with_ent && out_norm > 1e-18) {
      // M = dx * psi_ (N x N symmetric/Hermitian matrix -> rho1 = M * M^H)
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
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else { std::cerr << "Unknown arg: " << arg << "\n"; return 2; }
  }

  Solver1d2e solver(cfg);
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  const double e_gs = (cfg.imag_steps > 0) ? solver.run_imag(cfg.imag_steps, cfg.imag_dt) : solver.energy();

  double n0, d0, a0, s0;
  solver.measure(0.0, n0, d0, a0, s0, true);

  std::size_t total_steps = explicit_steps;
  if (total_steps == 0 && cfg.E0 > 0.0) {
    total_steps = static_cast<std::size_t>(std::ceil(cfg.n_cycles * (2.0 * PI / cfg.omega) / cfg.dt));
  }

  std::ofstream ofs;
  if (!trace_csv.empty() && total_steps > 0) {
    ofs.open(trace_csv);
    ofs << std::setprecision(16) << "t,ez,norm,dip,acc,s_lin\n";
    ofs << "0," << eval_ez_trap(cfg, 0.0) << "," << n0 << "," << d0 << "," << a0 << "," << s0 << "\n";
  }

  const auto t0 = std::chrono::steady_clock::now();
  double n_fin = n0, d_fin = d0, a_fin = a0, s_fin = s0;
  for (std::size_t step = 0; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg.dt;
    solver.step_real(t, cfg.dt);
    const bool at_end = (step + 1 == total_steps);
    if (!trace_csv.empty() && (at_end || ((step + 1) % sample_every == 0))) {
      const bool do_ent = at_end || (((step + 1) / sample_every) % 8 == 0);
      solver.measure(t + cfg.dt, n_fin, d_fin, a_fin, s_fin, do_ent);
      ofs << (t + cfg.dt) << "," << eval_ez_trap(cfg, t + cfg.dt) << "," << n_fin << ","
          << d_fin << "," << a_fin << "," << s_fin << "\n";
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (total_steps > 0 && trace_csv.empty()) {
    solver.measure(static_cast<double>(total_steps) * cfg.dt, n_fin, d_fin, a_fin, s_fin, true);
  }

  std::cout << std::setprecision(16)
            << "{\n"
            << "  \"Nx\": " << cfg.Nx << ",\n"
            << "  \"dx\": " << cfg.dx << ",\n"
            << "  \"a2\": " << cfg.a2 << ",\n"
            << "  \"b2\": " << cfg.b2 << ",\n"
            << "  \"imag_final_energy\": " << e_gs << ",\n"
            << "  \"gs_s_lin\": " << s0 << ",\n"
            << "  \"real_steps\": " << total_steps << ",\n"
            << "  \"real_wall_ms\": " << wall_ms << ",\n"
            << "  \"final_norm\": " << n_fin << ",\n"
            << "  \"final_s_lin\": " << s_fin << "\n"
            << "}\n";
  return 0;
}
