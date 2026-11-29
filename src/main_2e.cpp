#include "qprop2e.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace lineshine;

void print_usage() {
  std::cerr << "Usage: qprop2e [options]\n"
            << "  --Nr N --dr H --Z Z --S 0|1 --lmax L --Lmax L --Kmax K\n"
            << "  --imag-width W --omega W --E0 E --cycles NC --cep PHI --dt DT --steps S\n"
            << "  --imag-steps NS --imag-dt DT --threads P\n"
            << "  --compare-serial --trace-csv PATH --sample-every K\n"
            << "  --dump-s0-pdf PATH (writes |Phi_000(r1,r2)|^2 matrix)\n";
}
} // namespace

int main(int argc, char** argv) {
  Qprop2eConfig cfg;
  std::size_t explicit_steps = 0;
  std::size_t sample_every = 1;
  std::string trace_csv;
  std::string dump_s0_pdf;
  bool compare_serial = false;
  bool print_wk = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") { print_usage(); return 0; }
    else if (arg == "--Nr") cfg.Nr = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dr") cfg.dr = std::stod(need_val(arg));
    else if (arg == "--Z") cfg.Z = std::stod(need_val(arg));
    else if (arg == "--S") cfg.S = std::stoi(need_val(arg));
    else if (arg == "--lmax") cfg.lmax = std::stoi(need_val(arg));
    else if (arg == "--Lmax") cfg.Lmax = std::stoi(need_val(arg));
    else if (arg == "--Kmax") cfg.Kmax = std::stoi(need_val(arg));
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--cep") cfg.cep = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--compare-serial") compare_serial = true;
    else if (arg == "--print-wk") print_wk = true;
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dump-s0-pdf") dump_s0_pdf = need_val(arg);
    else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 2;
    }
  }

  Qprop2eSolver solver(cfg);
  if (print_wk) {
    const int kmax = (cfg.Kmax >= 0) ? cfg.Kmax : (2 * cfg.lmax);
    const std::size_t nc = solver.num_channels();
    std::cout << std::setprecision(16) << "{\n  \"channels\": [";
    for (std::size_t a = 0; a < nc; ++a) {
      const auto& ch = solver.channels()[a];
      std::cout << "[" << ch.l1 << "," << ch.l2 << "," << ch.L << "]" << ((a + 1 < nc) ? "," : "");
    }
    std::cout << "],\n  \"W_k\": [\n";
    for (int k = 0; k <= kmax; ++k) {
      const auto& wk = solver.multipole_matrix(k);
      std::cout << "    [";
      for (std::size_t i = 0; i < wk.size(); ++i) {
        std::cout << wk[i] << ((i + 1 < wk.size()) ? "," : "");
      }
      std::cout << "]" << ((k < kmax) ? ",\n" : "\n");
    }
    std::cout << "  ]\n}\n";
    return 0;
  }
  solver.init_helium_trial(1.6875);

  double imag_energy = solver.field_free_energy();
  if (cfg.imag_steps > 0) {
    imag_energy = solver.run_imaginary_time(cfg.imag_steps, cfg.imag_dt);
  }
  solver.snapshot_initial_state();
  const auto m_gs = solver.measure(0.0, true);

  if (!dump_s0_pdf.empty()) {
    std::ofstream ofs(dump_s0_pdf);
    ofs << std::setprecision(10);
    const std::size_t Nr = cfg.Nr;
    // Channel 0 is (0, 0, 0)
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const double p = std::norm(solver.data()[i1 * Nr + i2]);
        ofs << p << ((i2 + 1 < Nr) ? "," : "\n");
      }
    }
  }

  std::vector<cplx> gs_copy;
  if (compare_serial) gs_copy = solver.data();

  Qprop2eResult res;
  if (explicit_steps > 0 || cfg.E0 > 0.0) {
    res = solver.run_real_time(explicit_steps, trace_csv.empty() ? 0 : sample_every);
  } else {
    res.final_norm = m_gs.norm;
    res.final_energy = imag_energy;
    res.final_exch_residual = m_gs.exch_residual;
    res.final_s_lin = m_gs.s_lin;
    res.real_steps = 0;
  }

  double cmp_max_abs = -1.0, cmp_l2_rel = -1.0, cmp_serial_ms = -1.0;
  if (compare_serial && res.real_steps > 0) {
    Qprop2eConfig ref_cfg = cfg;
    ref_cfg.num_threads = 1;
    Qprop2eSolver ref_solver(ref_cfg);
    ref_solver.data() = gs_copy;
    ref_solver.snapshot_initial_state();
    const auto ref_res = ref_solver.run_real_time(res.real_steps, 0);
    solver.diff_against(ref_solver, cmp_max_abs, cmp_l2_rel);
    cmp_serial_ms = ref_res.real_wall_ms;
  }

  if (!trace_csv.empty() && !res.trace.empty()) {
    std::ofstream ofs(trace_csv);
    ofs << std::setprecision(16);
    ofs << "t,ez,norm,p_init,exch_residual,dip_z,acc_z,purity,s_lin\n";
    for (const auto& s : res.trace) {
      ofs << s.t << "," << s.ez << "," << s.norm << "," << s.p_init << ","
          << s.exch_residual << "," << s.dip_z << "," << s.acc_z << ","
          << s.purity << "," << s.s_lin << "\n";
    }
  }

  // Also print channel populations in final state
  const std::size_t Nr = cfg.Nr;
  const std::size_t stride = Nr * Nr;
  const double dr2 = cfg.dr * cfg.dr;

  std::cout << std::setprecision(16)
            << "{\n"
            << "  \"Nr\": " << cfg.Nr << ",\n"
            << "  \"dr\": " << cfg.dr << ",\n"
            << "  \"Z\": " << cfg.Z << ",\n"
            << "  \"S\": " << cfg.S << ",\n"
            << "  \"lmax\": " << cfg.lmax << ",\n"
            << "  \"Lmax\": " << cfg.Lmax << ",\n"
            << "  \"Kmax\": " << (cfg.Kmax >= 0 ? cfg.Kmax : 2 * cfg.lmax) << ",\n"
            << "  \"n_chan\": " << solver.num_channels() << ",\n"
            << "  \"total_unknowns\": " << solver.total_unknowns() << ",\n"
            << "  \"threads\": " << cfg.num_threads << ",\n"
            << "  \"imag_steps\": " << cfg.imag_steps << ",\n"
            << "  \"imag_final_energy\": " << imag_energy << ",\n"
            << "  \"gs_norm\": " << m_gs.norm << ",\n"
            << "  \"gs_exch_residual\": " << m_gs.exch_residual << ",\n"
            << "  \"gs_s_lin\": " << m_gs.s_lin << ",\n"
            << "  \"real_steps\": " << res.real_steps << ",\n"
            << "  \"real_wall_ms\": " << res.real_wall_ms << ",\n"
            << "  \"final_norm\": " << res.final_norm << ",\n"
            << "  \"final_energy\": " << res.final_energy << ",\n"
            << "  \"final_exch_residual\": " << res.final_exch_residual << ",\n"
            << "  \"max_unitarity_drift\": " << res.max_unitarity_drift << ",\n"
            << "  \"final_s_lin\": " << res.final_s_lin << ",\n"
            << "  \"compare_serial_ms\": " << cmp_serial_ms << ",\n"
            << "  \"compare_max_abs_psi\": " << cmp_max_abs << ",\n"
            << "  \"compare_l2_rel_psi\": " << cmp_l2_rel << ",\n"
            << "  \"channel_pops\": [";
  for (std::size_t a = 0; a < solver.num_channels(); ++a) {
    double pop = 0.0;
    const cplx* pa = &solver.data()[a * stride];
    for (std::size_t k = 0; k < stride; ++k) pop += std::norm(pa[k]);
    std::cout << (pop * dr2) << ((a + 1 < solver.num_channels()) ? ", " : "");
  }
  std::cout << "]\n}\n";
  return 0;
}
