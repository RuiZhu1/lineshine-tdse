#include "qprop2e.hpp"

#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace lineshine;

void print_usage() {
  std::cerr << "Usage: qprop2e [options]\n"
            << "  --Nr N --dr H --Z Z --S 0|1 --lmax L --Lmax L --Kmax K\n"
            << "  --imag-width W --imag-vmax V --imag-order P --pulse sin2|trapezoid --omega W --E0 E --cycles NC --ramp NR --cep PHI\n"
            << "  --omega2 W2 --E02 E2 --cep2 PHI2 --dt DT --steps S\n"
            << "  --imag-steps NS --imag-dt DT --threads P --emulate-mpi R\n"
            << "  --vee-mode low_mem|table --vee-scale S --dipole-mode sparse_cheb|dense_cn --radial-mode sym_1trans|two_trans\n"
            << "  --compare-serial --compare-vee-table\n"
            << "  --save-ckpt PATH --load-ckpt PATH --ckpt-every K --max-wall-sec SEC\n"
            << "  --core-radius RC --schmidt-k K --vn-every K --schmidt-csv PATH\n"
            << "  --trace-csv PATH --sample-every K\n"
            << "  --dump-s0-pdf PATH (writes |Phi_000(r1,r2)|^2 matrix)\n";
}

VeeMode parse_vee_mode(const std::string& s) {
  if (s == "low_mem") return VeeMode::LOW_MEM;
  if (s == "table") return VeeMode::FULL_TABLE;
  throw std::invalid_argument("Unknown --vee-mode: " + s + " (expected low_mem or table)");
}

DipoleMode parse_dipole_mode(const std::string& s) {
  if (s == "sparse_cheb") return DipoleMode::SPARSE_CHEB;
  if (s == "dense_cn") return DipoleMode::DENSE_CN;
  throw std::invalid_argument("Unknown --dipole-mode: " + s + " (expected sparse_cheb or dense_cn)");
}

RadialMode parse_radial_mode(const std::string& s) {
  if (s == "sym_1trans") return RadialMode::SYM_1TRANS;
  if (s == "two_trans") return RadialMode::TWO_TRANS;
  throw std::invalid_argument("Unknown --radial-mode: " + s + " (expected sym_1trans or two_trans)");
}

Pulse2e parse_pulse(const std::string& s) {
  if (s == "sin2") return Pulse2e::SIN2;
  if (s == "trapezoid") return Pulse2e::TRAPEZOID;
  throw std::invalid_argument("Unknown --pulse: " + s + " (expected sin2 or trapezoid)");
}

void write_or_merge_trace_csv(const std::string& trace_csv,
                              const std::vector<Qprop2eSample>& new_samples,
                              std::size_t start_step,
                              double dt) {
  if (trace_csv.empty() || new_samples.empty()) return;

  std::vector<std::string> kept_lines;
  if (start_step > 0) {
    std::ifstream ifs(trace_csv);
    if (ifs) {
      std::string line;
      bool first = true;
      const double t_cut = static_cast<double>(start_step) * dt + 1e-12;
      while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (first) {
          first = false;
          continue;
        }
        std::stringstream ss(line);
        double t_val = 0.0;
        if ((ss >> t_val) && t_val <= t_cut) {
          kept_lines.push_back(line);
        }
      }
    }
  }

  std::ofstream ofs(trace_csv, std::ios::trunc);
  ofs << std::setprecision(16);
  ofs << "t,ez,norm,p_init,exch_residual,dip_z,acc_z,purity,s_lin,s_vn,p_bb,p_bi,p_ii\n";
  for (const auto& l : kept_lines) {
    ofs << l << "\n";
  }
  for (const auto& s : new_samples) {
    ofs << s.t << "," << s.ez << "," << s.norm << "," << s.p_init << ","
        << s.exch_residual << "," << s.dip_z << "," << s.acc_z << ","
        << s.purity << "," << s.s_lin << "," << s.s_vn << ","
        << s.p_bb << "," << s.p_bi << "," << s.p_ii << "\n";
  }
}

struct RankZeroSummary {
  std::size_t n_chan = 0;
  std::size_t total_unknowns = 0;
  double imag_energy = 0.0;
  double gs_s_vn = 0.0;
  Qprop2eSample m_gs;
  Qprop2eResult res;
  std::vector<double> channel_pops;
  std::vector<double> gs_lams;
  std::vector<double> fin_lams;
  double cmp_max_abs = -1.0;
  double cmp_l2_rel = -1.0;
  double cmp_serial_ms = -1.0;
};

} // namespace

int main(int argc, char** argv) {
#ifdef USE_MPI
  int provided = 0;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#endif
  const Comm2e world_comm = Comm2e::world_or_self();

  Qprop2eConfig cfg;
  std::size_t explicit_steps = 0;
  std::size_t sample_every = 1;
  int emulate_mpi = 1;
  std::string load_ckpt_path;
  std::string trace_csv;
  std::string schmidt_csv;
  std::string dump_s0_pdf;
  bool compare_serial = false;
  bool compare_vee_table = false;
  bool print_wk = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need_val = [&](const std::string& name) -> std::string {
      if (i + 1 >= argc) {
        if (world_comm.rank == 0) std::cerr << "Missing value for " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      if (world_comm.rank == 0) print_usage();
#ifdef USE_MPI
      MPI_Finalize();
#endif
      return 0;
    }
    else if (arg == "--Nr") cfg.Nr = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dr") cfg.dr = std::stod(need_val(arg));
    else if (arg == "--Z") cfg.Z = std::stod(need_val(arg));
    else if (arg == "--S") cfg.S = std::stoi(need_val(arg));
    else if (arg == "--lmax") cfg.lmax = std::stoi(need_val(arg));
    else if (arg == "--Lmax") cfg.Lmax = std::stoi(need_val(arg));
    else if (arg == "--Kmax") cfg.Kmax = std::stoi(need_val(arg));
    else if (arg == "--imag-width") cfg.imag_width = std::stod(need_val(arg));
    else if (arg == "--imag-vmax") cfg.imag_vmax = std::stod(need_val(arg));
    else if (arg == "--imag-order") cfg.imag_order = std::stoi(need_val(arg));
    else if (arg == "--pulse") cfg.pulse = parse_pulse(need_val(arg));
    else if (arg == "--omega") cfg.omega = std::stod(need_val(arg));
    else if (arg == "--E0") cfg.E0 = std::stod(need_val(arg));
    else if (arg == "--cycles") cfg.n_cycles = std::stod(need_val(arg));
    else if (arg == "--ramp") cfg.n_ramp = std::stod(need_val(arg));
    else if (arg == "--cep") cfg.cep = std::stod(need_val(arg));
    else if (arg == "--omega2") cfg.omega2 = std::stod(need_val(arg));
    else if (arg == "--E02") cfg.E02 = std::stod(need_val(arg));
    else if (arg == "--cep2") cfg.cep2 = std::stod(need_val(arg));
    else if (arg == "--dt") cfg.dt = std::stod(need_val(arg));
    else if (arg == "--steps") explicit_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-steps") cfg.imag_steps = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--imag-dt") cfg.imag_dt = std::stod(need_val(arg));
    else if (arg == "--threads") cfg.num_threads = std::stoi(need_val(arg));
    else if (arg == "--emulate-mpi") emulate_mpi = std::max(1, std::stoi(need_val(arg)));
    else if (arg == "--vee-mode") cfg.vee_mode = parse_vee_mode(need_val(arg));
    else if (arg == "--vee-scale") cfg.vee_scale = std::stod(need_val(arg));
    else if (arg == "--dipole-mode") cfg.dipole_mode = parse_dipole_mode(need_val(arg));
    else if (arg == "--radial-mode") cfg.radial_mode = parse_radial_mode(need_val(arg));
    else if (arg == "--save-ckpt") cfg.save_ckpt_path = need_val(arg);
    else if (arg == "--load-ckpt") load_ckpt_path = need_val(arg);
    else if (arg == "--ckpt-every") cfg.ckpt_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--max-wall-sec") cfg.max_wall_sec = std::stod(need_val(arg));
    else if (arg == "--core-radius") cfg.core_radius = std::stod(need_val(arg));
    else if (arg == "--schmidt-k") cfg.schmidt_k = std::max(1, std::stoi(need_val(arg)));
    else if (arg == "--ent-every") cfg.ent_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--vn-every") cfg.vn_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--schmidt-csv") schmidt_csv = need_val(arg);
    else if (arg == "--compare-serial") compare_serial = true;
    else if (arg == "--compare-vee-table") { compare_serial = true; compare_vee_table = true; }
    else if (arg == "--print-wk") print_wk = true;
    else if (arg == "--trace-csv") trace_csv = need_val(arg);
    else if (arg == "--sample-every") sample_every = static_cast<std::size_t>(std::stoul(need_val(arg)));
    else if (arg == "--dump-s0-pdf") dump_s0_pdf = need_val(arg);
    else {
      if (world_comm.rank == 0) std::cerr << "Unknown argument: " << arg << "\n";
#ifdef USE_MPI
      MPI_Finalize();
#endif
      return 2;
    }
  }

  if (print_wk) {
    if (world_comm.rank == 0) {
      Qprop2eConfig wk_cfg = cfg;
      wk_cfg.vee_mode = VeeMode::LOW_MEM;
      Qprop2eSolver solver(wk_cfg, Comm2e{});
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
    }
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return 0;
  }

  // Optional single-rank serial reference run (when --compare-serial or --compare-vee-table is passed)
  std::unique_ptr<Qprop2eSolver> ref_solver_ptr;
  double ref_real_wall_ms = -1.0;
  if (compare_serial && world_comm.size == 1) {
    Qprop2eConfig ref_cfg = cfg;
    ref_cfg.num_threads = 1;
    ref_cfg.save_ckpt_path.clear();
    ref_cfg.ckpt_every = 0;
    ref_cfg.max_wall_sec = 0.0;
    if (compare_vee_table) ref_cfg.vee_mode = VeeMode::FULL_TABLE;
    ref_solver_ptr = std::make_unique<Qprop2eSolver>(ref_cfg, Comm2e{});

    std::size_t ref_start_step = 0;
    double ref_init_drift = 0.0;
    double ref_imag_e = 0.0;
    if (!load_ckpt_path.empty()) {
      const auto meta = ref_solver_ptr->load_checkpoint(load_ckpt_path);
      ref_imag_e = meta.imag_final_energy;
      ref_start_step = static_cast<std::size_t>(meta.completed_real_steps);
      ref_init_drift = meta.max_unitarity_drift;
      if (ref_cfg.imag_steps > 0) {
        ref_imag_e = ref_solver_ptr->run_imaginary_time(ref_cfg.imag_steps, ref_cfg.imag_dt);
        ref_solver_ptr->snapshot_initial_state();
      } else if (!ref_solver_ptr->has_initial_snapshot()) {
        ref_solver_ptr->snapshot_initial_state();
      }
    } else {
      ref_solver_ptr->init_helium_trial(1.6875);
      ref_imag_e = ref_solver_ptr->field_free_energy();
      if (ref_cfg.imag_steps > 0) {
        ref_imag_e = ref_solver_ptr->run_imaginary_time(ref_cfg.imag_steps, ref_cfg.imag_dt);
      }
      ref_solver_ptr->snapshot_initial_state();
    }
    if (explicit_steps > 0 || ref_cfg.E0 > 0.0) {
      const auto ref_res = ref_solver_ptr->run_real_time(explicit_steps, 0, ref_start_step,
                                                         ref_init_drift, ref_imag_e);
      ref_real_wall_ms = ref_res.real_wall_ms;
    } else {
      ref_real_wall_ms = 0.0;
    }
  }

  RankZeroSummary out_sum;
  const int eff_ranks = (world_comm.size > 1) ? world_comm.size : emulate_mpi;

  auto execute_rank = [&](const Comm2e& c) {
    Qprop2eSolver solver(cfg, c);
    std::size_t start_step = 0;
    double init_drift = 0.0;
    double imag_energy = 0.0;
    std::uint64_t total_imag_done = cfg.imag_steps;

    if (!load_ckpt_path.empty()) {
      const auto meta = solver.load_checkpoint(load_ckpt_path);
      imag_energy = meta.imag_final_energy;
      start_step = static_cast<std::size_t>(meta.completed_real_steps);
      init_drift = meta.max_unitarity_drift;
      total_imag_done = meta.completed_imag_steps + cfg.imag_steps;
      if (cfg.imag_steps > 0) {
        imag_energy = solver.run_imaginary_time(cfg.imag_steps, cfg.imag_dt);
        solver.snapshot_initial_state();
      } else if (!solver.has_initial_snapshot()) {
        solver.snapshot_initial_state();
      } else if (imag_energy == 0.0) {
        imag_energy = solver.field_free_energy();
      }
    } else {
      solver.init_helium_trial(1.6875);
      imag_energy = solver.field_free_energy();
      if (cfg.imag_steps > 0) {
        imag_energy = solver.run_imaginary_time(cfg.imag_steps, cfg.imag_dt);
      }
      solver.snapshot_initial_state();
    }

    const auto m_gs = solver.measure(static_cast<double>(start_step) * cfg.dt, true);
    std::vector<double> gs_lams, fin_lams;
    double gs_s_vn = 0.0, gs_slin_sch = 0.0;
    solver.compute_schmidt_spectrum(cfg.schmidt_k, gs_lams, gs_s_vn, gs_slin_sch);
    if (!dump_s0_pdf.empty()) {
      solver.dump_s0_pdf_csv(dump_s0_pdf);
    }

    Qprop2eResult res;
    if (explicit_steps > 0 || cfg.E0 > 0.0 || cfg.E02 != 0.0) {
      res = solver.run_real_time(explicit_steps, trace_csv.empty() ? 0 : sample_every,
                                 start_step, init_drift, imag_energy);
      if (!schmidt_csv.empty()) {
        double fin_svn_tmp = 0.0, fin_slin_tmp = 0.0;
        solver.compute_schmidt_spectrum(cfg.schmidt_k, fin_lams, fin_svn_tmp, fin_slin_tmp);
      }
    } else {
      res.imag_final_energy = imag_energy;
      res.final_norm = m_gs.norm;
      res.final_energy = imag_energy;
      res.final_exch_residual = m_gs.exch_residual;
      res.final_s_lin = m_gs.s_lin;
      res.final_s_vn = gs_s_vn;
      res.final_k_eff = (m_gs.purity > 1e-15) ? (1.0 / m_gs.purity) : 1.0;
      res.final_p_bb = m_gs.p_bb;
      res.final_p_bi = m_gs.p_bi;
      res.final_p_ii = m_gs.p_ii;
      res.real_steps = 0;
      res.start_step = 0;
      res.completed_steps = 0;
      res.vee_aux_bytes = solver.vee_aux_bytes();
      res.local_wavefunc_bytes = solver.local_wavefunc_bytes();
      fin_lams = gs_lams;
      if (!cfg.save_ckpt_path.empty()) {
        CheckpointMeta meta;
        meta.completed_imag_steps = total_imag_done;
        meta.completed_real_steps = 0;
        meta.current_time = 0.0;
        meta.imag_final_energy = imag_energy;
        meta.max_unitarity_drift = 0.0;
        meta.has_phi0 = solver.has_initial_snapshot();
        solver.save_checkpoint(cfg.save_ckpt_path, meta);
      }
    }

    double c_max = -1.0, c_l2 = -1.0;
    if (ref_solver_ptr) {
      solver.diff_against_full_reference(*ref_solver_ptr, c_max, c_l2);
    }
    const auto pops = solver.channel_populations();

    if (c.rank == 0) {
      out_sum.n_chan = solver.num_channels();
      out_sum.total_unknowns = solver.total_unknowns();
      out_sum.imag_energy = imag_energy;
      out_sum.gs_s_vn = gs_s_vn;
      out_sum.m_gs = m_gs;
      out_sum.res = std::move(res);
      out_sum.channel_pops = std::move(pops);
      out_sum.gs_lams = std::move(gs_lams);
      out_sum.fin_lams = std::move(fin_lams);
      out_sum.cmp_max_abs = c_max;
      out_sum.cmp_l2_rel = c_l2;
      out_sum.cmp_serial_ms = ref_real_wall_ms;
    }
  };

  if (world_comm.size == 1 && emulate_mpi > 1) {
    SharedMpiHub hub(emulate_mpi);
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errs(static_cast<std::size_t>(emulate_mpi));
    workers.reserve(static_cast<std::size_t>(emulate_mpi));
    for (int r = 0; r < emulate_mpi; ++r) {
      workers.emplace_back([&, r]() {
        try {
          Comm2e c;
          c.rank = r;
          c.size = emulate_mpi;
          c.hub = &hub;
          execute_rank(c);
        } catch (...) {
          errs[static_cast<std::size_t>(r)] = std::current_exception();
        }
      });
    }
    for (auto& th : workers) th.join();
    for (auto& ep : errs) {
      if (ep) std::rethrow_exception(ep);
    }
  } else {
    execute_rank(world_comm);
  }

  if (world_comm.rank == 0) {
    write_or_merge_trace_csv(trace_csv, out_sum.res.trace, out_sum.res.start_step, cfg.dt);
    if (!schmidt_csv.empty()) {
      std::ofstream sfs(schmidt_csv);
      sfs << std::setprecision(16) << "k,lambda_gs,lambda_final\n";
      const std::size_t n_rows = std::max(out_sum.gs_lams.size(), out_sum.fin_lams.size());
      for (std::size_t k = 0; k < n_rows; ++k) {
        const double lg = (k < out_sum.gs_lams.size()) ? out_sum.gs_lams[k] : 0.0;
        const double lf = (k < out_sum.fin_lams.size()) ? out_sum.fin_lams[k] : 0.0;
        sfs << k << "," << lg << "," << lf << "\n";
      }
    }

    std::cout << std::setprecision(16)
              << "{\n"
              << "  \"Nr\": " << cfg.Nr << ",\n"
              << "  \"dr\": " << cfg.dr << ",\n"
              << "  \"Z\": " << cfg.Z << ",\n"
              << "  \"S\": " << cfg.S << ",\n"
              << "  \"lmax\": " << cfg.lmax << ",\n"
              << "  \"Lmax\": " << cfg.Lmax << ",\n"
              << "  \"Kmax\": " << (cfg.Kmax >= 0 ? cfg.Kmax : 2 * cfg.lmax) << ",\n"
              << "  \"pulse\": \"" << to_string(cfg.pulse) << "\",\n"
              << "  \"n_ramp\": " << cfg.n_ramp << ",\n"
              << "  \"n_chan\": " << out_sum.n_chan << ",\n"
              << "  \"total_unknowns\": " << out_sum.total_unknowns << ",\n"
              << "  \"mpi_ranks\": " << eff_ranks << ",\n"
              << "  \"threads\": " << cfg.num_threads << ",\n"
              << "  \"vee_mode\": \"" << to_string(cfg.vee_mode) << "\",\n"
              << "  \"vee_scale\": " << cfg.vee_scale << ",\n"
              << "  \"dipole_mode\": \"" << to_string(cfg.dipole_mode) << "\",\n"
              << "  \"radial_mode\": \"" << to_string(cfg.radial_mode) << "\",\n"
              << "  \"imag_order\": " << cfg.imag_order << ",\n"
              << "  \"vee_aux_bytes\": " << out_sum.res.vee_aux_bytes << ",\n"
              << "  \"rank0_wavefunc_bytes\": " << out_sum.res.local_wavefunc_bytes << ",\n"
              << "  \"imag_steps\": " << cfg.imag_steps << ",\n"
              << "  \"imag_final_energy\": " << out_sum.imag_energy << ",\n"
              << "  \"gs_norm\": " << out_sum.m_gs.norm << ",\n"
              << "  \"gs_exch_residual\": " << out_sum.m_gs.exch_residual << ",\n"
              << "  \"gs_s_lin\": " << out_sum.m_gs.s_lin << ",\n"
              << "  \"gs_s_vn\": " << out_sum.gs_s_vn << ",\n"
              << "  \"start_step\": " << out_sum.res.start_step << ",\n"
              << "  \"completed_steps\": " << out_sum.res.completed_steps << ",\n"
              << "  \"stopped_early\": " << (out_sum.res.stopped_early ? "true" : "false") << ",\n"
              << "  \"real_steps\": " << out_sum.res.real_steps << ",\n"
              << "  \"real_wall_ms\": " << out_sum.res.real_wall_ms << ",\n"
              << "  \"wall_vee_ms\": " << out_sum.res.wall_vee_ms << ",\n"
              << "  \"wall_dipole_ms\": " << out_sum.res.wall_dipole_ms << ",\n"
              << "  \"wall_r1_ms\": " << out_sum.res.wall_r1_ms << ",\n"
              << "  \"wall_r2_ms\": " << out_sum.res.wall_r2_ms << ",\n"
              << "  \"wall_transpose_ms\": " << out_sum.res.wall_transpose_ms << ",\n"
              << "  \"final_norm\": " << out_sum.res.final_norm << ",\n"
              << "  \"final_energy\": " << out_sum.res.final_energy << ",\n"
              << "  \"final_exch_residual\": " << out_sum.res.final_exch_residual << ",\n"
              << "  \"max_unitarity_drift\": " << out_sum.res.max_unitarity_drift << ",\n"
              << "  \"final_s_lin\": " << out_sum.res.final_s_lin << ",\n"
              << "  \"final_s_vn\": " << out_sum.res.final_s_vn << ",\n"
              << "  \"final_k_eff\": " << out_sum.res.final_k_eff << ",\n"
              << "  \"final_p_bb\": " << out_sum.res.final_p_bb << ",\n"
              << "  \"final_p_bi\": " << out_sum.res.final_p_bi << ",\n"
              << "  \"final_p_ii\": " << out_sum.res.final_p_ii << ",\n"
              << "  \"compare_serial_ms\": " << out_sum.cmp_serial_ms << ",\n"
              << "  \"compare_max_abs_psi\": " << out_sum.cmp_max_abs << ",\n"
              << "  \"compare_l2_rel_psi\": " << out_sum.cmp_l2_rel << ",\n"
              << "  \"channel_pops\": [";
    for (std::size_t a = 0; a < out_sum.channel_pops.size(); ++a) {
      std::cout << out_sum.channel_pops[a]
                << ((a + 1 < out_sum.channel_pops.size()) ? ", " : "");
    }
    std::cout << "]\n}\n";
  }

#ifdef USE_MPI
  MPI_Finalize();
#endif
  return 0;
}
