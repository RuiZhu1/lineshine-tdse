#include "qprop1e.hpp"

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

#ifdef USE_MPI
#include <mpi.h>
namespace lineshine {
double run_parity_split_34_mpi(const Qprop1eConfig& cfg, std::size_t total_steps, MPI_Comm comm);
}
#endif

namespace {

using namespace lineshine;

void print_usage() {
  std::cerr << "Usage: qprop1e [options]\n"
            << "  --dim 34|44 --even-z-parity --Nr N --L L --m0 M --dr H --Z Z --pot-cutoff RCO --he-sae\n"
            << "  --imag-width W --imag-vmax V --imag-order P\n"
            << "  --pulse none|sin2|trapezoid|cw_circ|sin2_circ|sin2_ellip|trapezoid_ellip\n"
            << "  --omega W --E0 E --ellipticity EPS --cycles NC --ramp NR --cep PHI --dt DT --steps S\n"
            << "  --imag-steps NS --imag-dt DT --init random|1s\n"
            << "  --backend serial|omp_exact|parity_split --threads P --emulate-mpi D\n"
            << "  --compare-serial --trace-csv PATH --sample-every K\n";
}

PulseShape parse_pulse(const std::string& s) {
  if (s == "none") return PulseShape::NONE;
  if (s == "sin2") return PulseShape::SIN2_VPOT;
  if (s == "trapezoid") return PulseShape::TRAPEZOID_VPOT;
  if (s == "cw_circ") return PulseShape::CW_CIRCULAR;
  if (s == "sin2_circ") return PulseShape::SIN2_CIRCULAR;
  if (s == "sin2_ellip") return PulseShape::SIN2_ELLIP;
  if (s == "trapezoid_ellip") return PulseShape::TRAPEZOID_ELLIP;
  throw std::invalid_argument("Unknown pulse: " + s);
}

PropBackend parse_backend(const std::string& s) {
  if (s == "serial") return PropBackend::SERIAL_BK2006;
  if (s == "omp_exact") return PropBackend::OMP_EXACT_BK2006;
  if (s == "parity_split") return PropBackend::PARITY_SPLIT;
  throw std::invalid_argument("Unknown backend: " + s);
}

} // namespace

int main(int argc, char** argv) {
#ifdef USE_MPI
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  int mpi_rank = 0, mpi_world = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &mpi_world);
#endif

  Qprop1eConfig cfg;
  std::size_t explicit_steps = 0;
  std::size_t sample_every = 1;
  std::string init_mode = "1s";
  std::string trace_csv;
  bool compare_serial = false;
  bool mpi_bench = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else if (arg == "--dim") cfg.qprop_dim = std::stoi(need_val(arg));
    else if (arg == "--even-z-parity") cfg.even_z_parity = true;
    else if (arg == "--Nr") cfg.Nr = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--L") cfg.L = std::stoi(need_val(arg));
    else if (arg == "--m0") cfg.m0 = std::stoi(need_val(arg));
    else if (arg == "--dr") cfg.dr = std::stod(need_val(arg));
    else if (arg == "--Z") cfg.Z = std::stod(need_val(arg));
    else if (arg == "--pot-cutoff") cfg.pot_cutoff = std::stod(need_val(arg));
    else if (arg == "--he-sae") { cfg.he_sae = true; cfg.Z = 2.0; }
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--imag-vmax") cfg.imag_vmax = std::stod(need_val(arg));
    else if (arg == "--imag-order") cfg.imag_order = std::stoi(need_val(arg));
    else if (arg == "--pulse") cfg.pulse = parse_pulse(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--ellipticity") cfg.ellipticity = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--ramp") cfg.n_ramp = std::stod(need_val(arg));
    else if (arg == "--cep") cfg.cep = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--init") init_mode = need_val(arg);
    else if (arg == "--backend") cfg.backend = parse_backend(need_val(arg));
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--emulate-mpi") cfg.emulate_mpi_ranks = std::stoi(need_val(arg));
    else if (arg == "--compare-serial") compare_serial = true;
    else if (arg == "--mpi-bench") mpi_bench = true;
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 2;
    }
  }

#ifdef USE_MPI
  if (mpi_bench && cfg.qprop_dim == 34) {
    std::size_t steps = explicit_steps ? explicit_steps : 100;
    const double wall_ms = run_parity_split_34_mpi(cfg, steps, MPI_COMM_WORLD);
    if (mpi_rank == 0) {
      std::cout << std::setprecision(16)
                << "{\"mpi_ranks\": " << mpi_world
                << ", \"threads_per_rank\": " << cfg.num_threads
                << ", \"Nr\": " << cfg.Nr
                << ", \"L\": " << cfg.L
                << ", \"steps\": " << steps
                << ", \"real_wall_ms\": " << wall_ms << "}\n";
    }
    MPI_Finalize();
    return 0;
  }
#else
  (void)mpi_bench;
#endif

  Qprop1eSolver solver(cfg);
  if (init_mode == "random") {
    solver.init_random_s_wave(static_cast<unsigned int>(cfg.imag_init_seed));
  } else if (init_mode == "1s") {
    solver.init_hydrogenic_1s();
  } else {
    std::cerr << "Unknown --init mode: " << init_mode << "\n";
    return 2;
  }

  double imag_energy = solver.field_free_energy();
  if (cfg.imag_steps > 0) {
    imag_energy = solver.run_imaginary_time(cfg.imag_steps, cfg.imag_dt);
  }
  solver.snapshot_initial_state();

  double cmp_max_abs = -1.0;
  double cmp_l2_rel = -1.0;
  double cmp_acc_max = -1.0;
  double cmp_serial_ms = -1.0;

  std::vector<cplx> initial_copy;
  if (compare_serial) {
    initial_copy = solver.data();
  }

  Qprop1eResult res;
  if (explicit_steps > 0 || cfg.pulse != PulseShape::NONE) {
    res = solver.run_real_time(explicit_steps, trace_csv.empty() ? 0 : sample_every);
    if (trace_csv.empty()) {
      // Collect minimal trace unless requested
    }
  } else {
    res.final_norm = solver.norm();
    res.final_energy = imag_energy;
    res.final_p_init = 1.0;
    res.real_steps = 0;
  }

  if (compare_serial && res.real_steps > 0) {
    Qprop1eConfig ref_cfg = cfg;
    ref_cfg.backend = PropBackend::SERIAL_BK2006;
    ref_cfg.num_threads = 1;
    ref_cfg.emulate_mpi_ranks = 1;
    Qprop1eSolver ref_solver(ref_cfg);
    ref_solver.data() = initial_copy;
    ref_solver.snapshot_initial_state();
    const auto ref_res = ref_solver.run_real_time(res.real_steps, sample_every);
    solver.diff_against(ref_solver, cmp_max_abs, cmp_l2_rel);
    cmp_serial_ms = ref_res.real_wall_ms;
    const auto m_test = solver.measure(static_cast<double>(res.real_steps) * cfg.dt);
    const auto m_ref = ref_solver.measure(static_cast<double>(res.real_steps) * cfg.dt);
    if (cfg.qprop_dim == 34) {
      cmp_acc_max = std::abs(m_test.acc_z - m_ref.acc_z);
    } else {
      cmp_acc_max = std::hypot(m_test.acc_x - m_ref.acc_x, m_test.acc_y - m_ref.acc_y);
    }
  }

  if (!trace_csv.empty() && !res.trace.empty()) {
    std::ofstream ofs(trace_csv);
    ofs << std::setprecision(16);
    ofs << "t,ex,ey,ez,ax,ay,az,norm,p_init,dip_x,dip_y,dip_z,acc_x,acc_y,acc_z\n";
    for (const auto& s : res.trace) {
      ofs << s.t << "," << s.ex << "," << s.ey << "," << s.ez << ","
          << s.ax << "," << s.ay << "," << s.az << ","
          << s.norm << "," << s.p_init << ","
          << s.dip_x << "," << s.dip_y << "," << s.dip_z << ","
          << s.acc_x << "," << s.acc_y << "," << s.acc_z << "\n";
    }
  }

  std::cout << std::setprecision(16)
            << "{\n"
            << "  \"qprop_dim\": " << cfg.qprop_dim << ",\n"
            << "  \"even_z_parity\": " << (cfg.even_z_parity ? "true" : "false") << ",\n"
            << "  \"ellipticity\": " << cfg.ellipticity << ",\n"
            << "  \"backend\": \"" << to_string(cfg.backend) << "\",\n"
            << "  \"threads\": " << cfg.num_threads << ",\n"
            << "  \"emulate_mpi\": " << cfg.emulate_mpi_ranks << ",\n"
            << "  \"Nr\": " << cfg.Nr << ",\n"
            << "  \"L\": " << cfg.L << ",\n"
            << "  \"n_chan\": " << solver.num_channels() << ",\n"
            << "  \"dr\": " << cfg.dr << ",\n"
            << "  \"dt\": " << cfg.dt << ",\n"
            << "  \"imag_steps\": " << cfg.imag_steps << ",\n"
            << "  \"imag_final_energy\": " << imag_energy << ",\n"
            << "  \"real_steps\": " << res.real_steps << ",\n"
            << "  \"real_wall_ms\": " << res.real_wall_ms << ",\n"
            << "  \"final_norm\": " << res.final_norm << ",\n"
            << "  \"final_p_init\": " << res.final_p_init << ",\n"
            << "  \"final_energy\": " << res.final_energy << ",\n"
            << "  \"max_unitarity_drift\": " << res.max_unitarity_drift << ",\n"
            << "  \"compare_serial_ms\": " << cmp_serial_ms << ",\n"
            << "  \"compare_max_abs_psi\": " << cmp_max_abs << ",\n"
            << "  \"compare_l2_rel_psi\": " << cmp_l2_rel << ",\n"
            << "  \"compare_final_acc_diff\": " << cmp_acc_max << "\n"
            << "}\n";

#ifdef USE_MPI
  MPI_Finalize();
#endif
  return 0;
}
