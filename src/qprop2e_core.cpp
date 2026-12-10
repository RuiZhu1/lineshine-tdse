#include "qprop2e.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lineshine {

namespace {
constexpr char CKPT_MAGIC[8] = {'L', 'S', '2', 'E', 'C', 'K', 'P', 'T'};
constexpr std::uint32_t CKPT_VERSION = 1;
constexpr std::size_t CKPT_HEADER_BYTES = 128;

struct PackedCkptHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t flags;
  std::uint64_t Nr;
  double dr;
  double Z;
  std::int32_t S;
  std::int32_t lmax;
  std::int32_t Lmax;
  std::int32_t Kmax;
  std::uint64_t n_chan;
  std::uint64_t completed_imag_steps;
  std::uint64_t completed_real_steps;
  double current_time;
  double imag_final_energy;
  double max_unitarity_drift;
  std::int32_t pulse_type;
  std::int32_t has_pulse_meta;
  double n_ramp;
  char reserved[8];
};
static_assert(sizeof(PackedCkptHeader) == CKPT_HEADER_BYTES,
              "PackedCkptHeader must be exactly 128 bytes");

struct PackedChan {
  std::int32_t l1;
  std::int32_t l2;
  std::int32_t L;
};
static_assert(sizeof(PackedChan) == 12, "PackedChan must be 12 bytes");
} // namespace

// ============================================================================
// Comm2e Collective Implementations
// ============================================================================

Comm2e Comm2e::world_or_self() {
  Comm2e c;
#ifdef USE_MPI
  int initialized = 0;
  MPI_Initialized(&initialized);
  if (initialized) {
    c.use_native_mpi = true;
    c.mpi_comm = MPI_COMM_WORLD;
    MPI_Comm_rank(MPI_COMM_WORLD, &c.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &c.size);
  }
#endif
  return c;
}

void Comm2e::barrier() const {
  if (size <= 1) return;
  if (hub != nullptr) {
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    MPI_Barrier(mpi_comm);
  }
#endif
}

void Comm2e::allreduce_sum(double* data, int count) const {
  if (size <= 1 || count <= 0) return;
  if (hub != nullptr) {
    const std::size_t cnt = static_cast<std::size_t>(count);
    const std::size_t sz = static_cast<std::size_t>(size);
    if (rank == 0) hub->reduce_buf.resize(sz * cnt);
    hub->barrier();
    std::copy(data, data + cnt, &hub->reduce_buf[static_cast<std::size_t>(rank) * cnt]);
    hub->barrier();
    for (std::size_t k = 0; k < cnt; ++k) {
      double acc = 0.0;
      for (std::size_t r = 0; r < sz; ++r) {
        acc += hub->reduce_buf[r * cnt + k];
      }
      data[k] = acc;
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_SUM, mpi_comm);
  }
#endif
}

void Comm2e::allreduce_max(double* data, int count) const {
  if (size <= 1 || count <= 0) return;
  if (hub != nullptr) {
    const std::size_t cnt = static_cast<std::size_t>(count);
    const std::size_t sz = static_cast<std::size_t>(size);
    if (rank == 0) hub->reduce_buf.resize(sz * cnt);
    hub->barrier();
    std::copy(data, data + cnt, &hub->reduce_buf[static_cast<std::size_t>(rank) * cnt]);
    hub->barrier();
    for (std::size_t k = 0; k < cnt; ++k) {
      double mx = hub->reduce_buf[k];
      for (std::size_t r = 1; r < sz; ++r) {
        mx = std::max(mx, hub->reduce_buf[r * cnt + k]);
      }
      data[k] = mx;
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE, MPI_MAX, mpi_comm);
  }
#endif
}

void Comm2e::bcast_bytes(void* data, std::size_t nbytes, int root) const {
  if (size <= 1 || nbytes == 0) return;
  if (hub != nullptr) {
    if (rank == root) hub->bcast_src = data;
    hub->barrier();
    if (rank != root) std::memcpy(data, hub->bcast_src, nbytes);
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    char* ptr = static_cast<char*>(data);
    std::size_t rem = nbytes;
    constexpr std::size_t kMaxChunk = 1ULL << 30;
    while (rem > 0) {
      const int chunk = static_cast<int>(std::min(rem, kMaxChunk));
      MPI_Bcast(ptr, chunk, MPI_BYTE, root, mpi_comm);
      ptr += chunk;
      rem -= static_cast<std::size_t>(chunk);
    }
  }
#endif
}

void Comm2e::alltoallv_cplx(const cplx* sendbuf, const std::size_t* sendcounts,
                            const std::size_t* sdispls, cplx* recvbuf,
                            const std::size_t* recvcounts,
                            const std::size_t* rdispls) const {
  if (size <= 1) {
    if (sendcounts[0] > 0 && sendbuf + sdispls[0] != recvbuf + rdispls[0]) {
      std::copy(sendbuf + sdispls[0], sendbuf + sdispls[0] + sendcounts[0],
                recvbuf + rdispls[0]);
    }
    return;
  }
  if (hub != nullptr) {
    hub->ptrs_a[static_cast<std::size_t>(rank)] = sendbuf;
    hub->ptrs_b[static_cast<std::size_t>(rank)] = sdispls;
    hub->barrier();
    for (int src = 0; src < size; ++src) {
      const std::size_t cnt = recvcounts[static_cast<std::size_t>(src)];
      if (cnt > 0) {
        const cplx* sptr =
            static_cast<const cplx*>(hub->ptrs_a[static_cast<std::size_t>(src)]) +
            hub->ptrs_b[static_cast<std::size_t>(src)][static_cast<std::size_t>(rank)];
        std::copy(sptr, sptr + cnt, recvbuf + rdispls[static_cast<std::size_t>(src)]);
      }
    }
    hub->barrier();
    return;
  }
#ifdef USE_MPI
  if (use_native_mpi) {
    const std::size_t sz = static_cast<std::size_t>(size);
    bool fits_int32 = true;
    constexpr std::size_t kMaxDoublesInt =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    for (std::size_t r = 0; r < sz; ++r) {
      if (2 * (sdispls[r] + sendcounts[r]) > kMaxDoublesInt ||
          2 * (rdispls[r] + recvcounts[r]) > kMaxDoublesInt) {
        fits_int32 = false;
        break;
      }
    }
    if (fits_int32) {
      std::vector<int> sc(sz), sd(sz), rc(sz), rd(sz);
      for (std::size_t r = 0; r < sz; ++r) {
        sc[r] = static_cast<int>(2 * sendcounts[r]);
        sd[r] = static_cast<int>(2 * sdispls[r]);
        rc[r] = static_cast<int>(2 * recvcounts[r]);
        rd[r] = static_cast<int>(2 * rdispls[r]);
      }
      MPI_Alltoallv(reinterpret_cast<const double*>(sendbuf), sc.data(), sd.data(),
                    MPI_DOUBLE, reinterpret_cast<double*>(recvbuf), rc.data(),
                    rd.data(), MPI_DOUBLE, mpi_comm);
    } else {
      // 64-bit safe pairwise schedule for ultra-large >16 GB/rank slabs
      constexpr std::size_t kMaxCplxChunk = 1ULL << 28; // 2^28 cplx = 4 GiB
      for (int step = 0; step < size; ++step) {
        const int dst = (rank + step) % size;
        const int src = (rank - step + size) % size;
        const cplx* sp = sendbuf + sdispls[static_cast<std::size_t>(dst)];
        cplx* rp = recvbuf + rdispls[static_cast<std::size_t>(src)];
        std::size_t s_rem = sendcounts[static_cast<std::size_t>(dst)];
        std::size_t r_rem = recvcounts[static_cast<std::size_t>(src)];
        if (dst == rank) {
          if (s_rem > 0 && sp != rp) std::copy(sp, sp + s_rem, rp);
          continue;
        }
        while (s_rem > 0 || r_rem > 0) {
          const std::size_t s_now = std::min(s_rem, kMaxCplxChunk);
          const std::size_t r_now = std::min(r_rem, kMaxCplxChunk);
          MPI_Sendrecv(reinterpret_cast<const double*>(sp), static_cast<int>(2 * s_now),
                       MPI_DOUBLE, dst, 42,
                       reinterpret_cast<double*>(rp), static_cast<int>(2 * r_now),
                       MPI_DOUBLE, src, 42, mpi_comm, MPI_STATUS_IGNORE);
          sp += s_now;
          rp += r_now;
          s_rem -= s_now;
          r_rem -= r_now;
        }
      }
    }
  }
#endif
}

// ============================================================================
// Qprop2eSolver Construction & Precomputation
// ============================================================================

Qprop2eSolver::Qprop2eSolver(const Qprop2eConfig& cfg)
    : Qprop2eSolver(cfg, Comm2e::world_or_self()) {}

Qprop2eSolver::Qprop2eSolver(const Qprop2eConfig& cfg, const Comm2e& comm)
    : cfg_(cfg), comm_(comm) {
  if (cfg_.Nr == 0 || cfg_.lmax < 0 || cfg_.Lmax < 0) {
    throw std::invalid_argument("Invalid Nr, lmax, or Lmax for Qprop2eSolver");
  }
  if (cfg_.S != 0 && cfg_.S != 1) {
    throw std::invalid_argument("Total spin S must be 0 or 1");
  }
  if (comm_.size < 1 || comm_.rank < 0 || comm_.rank >= comm_.size) {
    throw std::invalid_argument("Invalid MPI communicator rank/size");
  }
  Kmax_ = (cfg_.Kmax >= 0) ? cfg_.Kmax : (2 * cfg_.lmax);

  setup_domain_partition();
  build_channels();
  precompute_multipole_and_dipole();
  precompute_vee_tables();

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
      pot1e_imag_[i] = -cfg_.imag_vmax * cap_power(ratio, cfg_.imag_order);
    }
    for (int l = 0; l <= cfg_.lmax; ++l) {
      const double ld = static_cast<double>(l);
      pot1e_real_[static_cast<std::size_t>(l) * Nr + i] = U + ld * (ld + 1.0) * inv_2r2;
    }
  }

  const std::size_t loc_sz = channels_.size() * local_Nr_ * Nr;
  phi_.assign(loc_sz, cplx(0.0, 0.0));
  phi_T_.assign(loc_sz, cplx(0.0, 0.0));
  if (comm_.size > 1) {
    mpi_scratch_.assign(loc_sz, cplx(0.0, 0.0));
  }

  const std::size_t n_t = static_cast<std::size_t>(std::max(1, cfg_.num_threads));
  scr_pool_.resize(n_t);
  for (auto& s : scr_pool_) s.ensure(Nr);
  const std::size_t vec_sz = (cfg_.dipole_mode == DipoleMode::DENSE_CN)
                                 ? (3 * channels_.size() + channels_.size() * channels_.size())
                                 : (4 * channels_.size());
  vec_pool_.assign(n_t, std::vector<cplx>(vec_sz, cplx(0.0, 0.0)));
  if (cfg_.dipole_mode == DipoleMode::SPARSE_CHEB) {
    dip_bessel_tbl_.resize(2 * Nr);
  }
  vee_pool_.resize(n_t);
  for (auto& vs : vee_pool_) {
    vs.H.assign(max_block_size_ * max_block_size_, 0.0);
    vs.Htilde.assign(max_block_size_ * max_block_size_, 0.0);
    vs.evals.assign(max_block_size_, 0.0);
    vs.Q.assign(max_block_size_ * max_block_size_, 0.0);
    vs.t_prev.assign(max_block_size_, cplx(0.0, 0.0));
    vs.t_curr.assign(max_block_size_, cplx(0.0, 0.0));
    vs.t_next.assign(max_block_size_, cplx(0.0, 0.0));
    vs.acc.assign(max_block_size_, cplx(0.0, 0.0));
  }
}

void Qprop2eSolver::setup_domain_partition() {
  const std::size_t P = static_cast<std::size_t>(comm_.size);
  rank_i1_start_.resize(P);
  rank_local_Nr_.resize(P);
  const std::size_t base = cfg_.Nr / P;
  const std::size_t rem = cfg_.Nr % P;
  std::size_t cur = 0;
  for (std::size_t r = 0; r < P; ++r) {
    const std::size_t sz = base + (r < rem ? 1 : 0);
    rank_i1_start_[r] = cur;
    rank_local_Nr_[r] = sz;
    cur += sz;
  }
  i1_start_ = rank_i1_start_[static_cast<std::size_t>(comm_.rank)];
  local_Nr_ = rank_local_Nr_[static_cast<std::size_t>(comm_.rank)];
}

void Qprop2eSolver::build_channels() {
  channels_.clear();
  l_blocks_.clear();
  max_block_size_ = 1;

  for (int L = 0; L <= cfg_.Lmax; ++L) {
    const std::size_t start = channels_.size();
    for (int l1 = 0; l1 <= cfg_.lmax; ++l1) {
      for (int l2 = 0; l2 <= cfg_.lmax; ++l2) {
        if (L < std::abs(l1 - l2) || L > l1 + l2) continue;
        // Natural parity sector: (-1)^(l1 + l2) == (-1)^L
        if (((l1 + l2 + L) & 1) != 0) continue;
        channels_.push_back(Channel2e{l1, l2, L});
      }
    }
    const std::size_t sz = channels_.size() - start;
    if (sz > 0) {
      l_blocks_.push_back(LBlock2e{L, start, sz});
      if (sz > max_block_size_) max_block_size_ = sz;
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
          W_k_[static_cast<std::size_t>(k)][a * n_chan + b] = val;
          W_k_[static_cast<std::size_t>(k)][b * n_chan + a] = val;
        }
      }

      // Dipole matrix D1 = <alpha | cos(theta_1) | beta>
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

      // Dipole matrix D2 = <alpha | cos(theta_2) | beta>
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

  // Extract compact per-L-block multipole tensors block_wk_[b][(k * nL + p) * nL + q]
  // scaled by cfg_.vee_scale (1.0 = full e-e correlation, 0.0 = uncorrelated electrons)
  block_wk_.resize(l_blocks_.size());
  for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
    const std::size_t off = l_blocks_[b].offset;
    const std::size_t nL = l_blocks_[b].size;
    auto& bwk = block_wk_[b];
    bwk.assign(static_cast<std::size_t>(Kmax_ + 1) * nL * nL, 0.0);
    for (int k = 0; k <= Kmax_; ++k) {
      const auto& wk = W_k_[static_cast<std::size_t>(k)];
      double* dst = &bwk[static_cast<std::size_t>(k) * nL * nL];
      for (std::size_t p = 0; p < nL; ++p) {
        for (std::size_t q = 0; q < nL; ++q) {
          dst[p * nL + q] = cfg_.vee_scale * wk[(off + p) * n_chan + (off + q)];
        }
      }
    }
  }

  // Build merged sparse CSR for (D1, D2): only ~4-6 nonzeros per row!
  dip_row_ptr_.assign(n_chan + 1, 0);
  dip_col_idx_.clear();
  dip_d1_val_.clear();
  dip_d2_val_.clear();
  dip_col_idx_.reserve(n_chan * 8);
  dip_d1_val_.reserve(n_chan * 8);
  dip_d2_val_.reserve(n_chan * 8);
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t b = 0; b < n_chan; ++b) {
      const double v1 = D1_[a * n_chan + b];
      const double v2 = D2_[a * n_chan + b];
      if (v1 != 0.0 || v2 != 0.0) {
        dip_col_idx_.push_back(b);
        dip_d1_val_.push_back(v1);
        dip_d2_val_.push_back(v2);
      }
    }
    dip_row_ptr_[a + 1] = dip_col_idx_.size();
  }
}

void Qprop2eSolver::eval_block_vee_matrix(std::size_t blk_idx, std::size_t i1,
                                          std::size_t i2, double* out_V) const {
  const std::size_t nL = l_blocks_[blk_idx].size;
  const std::size_t nL2 = nL * nL;
  const std::size_t ilo = (i1 <= i2) ? i1 : i2;
  const std::size_t ihi = (i1 <= i2) ? i2 : i1;
  const double u = static_cast<double>(ilo + 1) / static_cast<double>(ihi + 1);
  const double inv_rhi = 1.0 / (static_cast<double>(ihi + 1) * cfg_.dr);
  const double* bwk = block_wk_[blk_idx].data();

  // Horner's rule from k = Kmax_ down to 0
  const double* wk_top = &bwk[static_cast<std::size_t>(Kmax_) * nL2];
  for (std::size_t m = 0; m < nL2; ++m) out_V[m] = wk_top[m];
  for (int k = Kmax_ - 1; k >= 0; --k) {
    const double* wk = &bwk[static_cast<std::size_t>(k) * nL2];
    for (std::size_t m = 0; m < nL2; ++m) {
      out_V[m] = out_V[m] * u + wk[m];
    }
  }
  for (std::size_t m = 0; m < nL2; ++m) {
    out_V[m] *= inv_rhi;
  }
}

void Qprop2eSolver::precompute_vee_tables() {
  vee_Q_.clear();
  vee_eval_.clear();
  table_blk_q_off_.clear();
  table_blk_e_off_.clear();
  table_q_stride_ = 0;
  table_e_stride_ = 0;

  if (cfg_.vee_mode != VeeMode::FULL_TABLE) {
    return;
  }

  table_blk_q_off_.resize(l_blocks_.size());
  table_blk_e_off_.resize(l_blocks_.size());
  for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
    table_blk_q_off_[b] = table_q_stride_;
    table_blk_e_off_[b] = table_e_stride_;
    const std::size_t nL = l_blocks_[b].size;
    table_q_stride_ += nL * nL;
    table_e_stride_ += nL;
  }

  const std::size_t n_pts = local_Nr_ * cfg_.Nr;
  vee_Q_.assign(n_pts * table_q_stride_, 0.0);
  vee_eval_.assign(n_pts * table_e_stride_, 0.0);

  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1 && n_pts > 32)
#endif
  {
    std::vector<double> mat(max_block_size_ * max_block_size_);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / cfg_.Nr;
      const std::size_t i2 = idx % cfg_.Nr;
      for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
        const std::size_t nL = l_blocks_[b].size;
        eval_block_vee_matrix(b, i1, i2, mat.data());
        jacobi_symmetric_eigen_raw(
            static_cast<int>(nL), mat.data(),
            &vee_eval_[idx * table_e_stride_ + table_blk_e_off_[b]],
            &vee_Q_[idx * table_q_stride_ + table_blk_q_off_[b]]);
      }
    }
  }
}

std::size_t Qprop2eSolver::vee_aux_bytes() const {
  std::size_t bytes = 0;
  for (const auto& bwk : block_wk_) bytes += bwk.size() * sizeof(double);
  bytes += (vee_Q_.size() + vee_eval_.size()) * sizeof(double);
  return bytes;
}

std::size_t Qprop2eSolver::local_wavefunc_bytes() const {
  return (phi_.size() + phi_T_.size() + phi0_.size() + mpi_scratch_.size()) * sizeof(cplx);
}

// ============================================================================
// Distributed Slab Transpose & Wavefunction Symmetries
// ============================================================================

void Qprop2eSolver::transpose_slab(const std::vector<cplx>& src,
                                   std::vector<cplx>& dst) const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const int nthreads = std::max(1, cfg_.num_threads);

  if (comm_.size <= 1) {
    const std::size_t stride = Nr * Nr;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t i1 = 0; i1 < Nr; ++i1) {
        const cplx* s = &src[a * stride + i1 * Nr];
        cplx* d_base = &dst[a * stride + i1];
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          d_base[i2 * Nr] = s[i2];
        }
      }
    }
    return;
  }

  const std::size_t P = static_cast<std::size_t>(comm_.size);
  const std::size_t Lr = local_Nr_;
  const std::size_t loc_stride = Lr * Nr;

  std::vector<std::size_t> counts(P), displs(P);
  std::size_t running = 0;
  for (std::size_t r = 0; r < P; ++r) {
    counts[r] = n_chan * Lr * rank_local_Nr_[r];
    displs[r] = running;
    running += counts[r];
  }

  // 1. Pack src[a, u_loc, start(d) + v_loc] -> mpi_scratch_
  if (Lr > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t d = 0; d < P; ++d) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t Ld = rank_local_Nr_[d];
        if (Ld == 0) continue;
        const std::size_t col0 = rank_i1_start_[d];
        cplx* out_p = &mpi_scratch_[displs[d] + a * Lr * Ld];
        const cplx* in_base = &src[a * loc_stride];
        for (std::size_t u = 0; u < Lr; ++u) {
          const cplx* row = &in_base[u * Nr + col0];
          std::copy(row, row + Ld, &out_p[u * Ld]);
        }
      }
    }
  }

  // 2. Collective all-to-all exchange into dst (used temporarily as recvbuf)
  comm_.alltoallv_cplx(mpi_scratch_.data(), counts.data(), displs.data(),
                       dst.data(), counts.data(), displs.data());

  // 3. Unpack received blocks dst[s][a, u_s, v_loc] -> mpi_scratch_[a, v_loc, start(s) + u_s]
  if (Lr > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t s = 0; s < P; ++s) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t Ls = rank_local_Nr_[s];
        if (Ls == 0) continue;
        const std::size_t col0 = rank_i1_start_[s];
        const cplx* in_p = &dst[displs[s] + a * Ls * Lr];
        cplx* out_base = &mpi_scratch_[a * loc_stride];
        for (std::size_t v = 0; v < Lr; ++v) {
          cplx* out_row = &out_base[v * Nr + col0];
          for (std::size_t u = 0; u < Ls; ++u) {
            out_row[u] = in_p[u * Lr + v];
          }
        }
      }
    }
  }

  // 4. O(1) swap so dst holds final transposed slab [a, v_loc, u]
  dst.swap(mpi_scratch_);
}

void Qprop2eSolver::init_helium_trial(double Z_eff) {
  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  const std::size_t Nr = cfg_.Nr;
  for (std::size_t u = 0; u < local_Nr_; ++u) {
    const double r1 = static_cast<double>(i1_start_ + u + 1) * cfg_.dr;
    for (std::size_t i2 = 0; i2 < Nr; ++i2) {
      const double r2 = static_cast<double>(i2 + 1) * cfg_.dr;
      double amp = r1 * r2 * std::exp(-Z_eff * (r1 + r2));
      if (cfg_.S == 1) {
        amp = (r1 - r2) * r1 * r2 * std::exp(-0.7 * Z_eff * (r1 + r2));
      }
      // Channel 0 is (0, 0, 0) when Lmax >= 0
      phi_[u * Nr + i2] = cplx(amp, 0.0);
    }
  }
  symmetrize();
  normalize();
}

double Qprop2eSolver::norm() const {
  const double* ptr = reinterpret_cast<const double*>(phi_.data());
  const std::size_t n2 = 2 * phi_.size();
  double sum = 0.0;
  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum) schedule(static) if (nthreads > 1 && n2 > 4096)
#endif
  for (std::size_t i = 0; i < n2; ++i) {
    sum += ptr[i] * ptr[i];
  }
  comm_.allreduce_sum(&sum, 1);
  return sum * cfg_.dr * cfg_.dr;
}

double Qprop2eSolver::normalize() {
  const double n = norm();
  if (n > 0.0) {
    const double inv = 1.0 / std::sqrt(n);
    const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && phi_.size() > 2048)
#endif
    for (std::size_t i = 0; i < phi_.size(); ++i) {
      phi_[i] *= inv;
    }
  }
  return n;
}

void Qprop2eSolver::symmetrize() {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();

  if (comm_.size <= 1) {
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
    return;
  }

  // Distributed symmetrization: phi_T_[b, u_loc, v] == GlobalPhi[b, v, i1_start + u_loc]
  transpose_slab(phi_, phi_T_);
  const std::size_t loc_stride = local_Nr_ * Nr;
  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1 && local_Nr_ > 0)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t u = 0; u < local_Nr_; ++u) {
      const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
      const double sgn = swap_sign_[a];
      cplx* pa = &phi_[a * loc_stride + u * Nr];
      const cplx* pb_T = &phi_T_[b * loc_stride + u * Nr];
      for (std::size_t v = 0; v < Nr; ++v) {
        pa[v] = 0.5 * (pa[v] + sgn * pb_T[v]);
      }
    }
  }
}

double Qprop2eSolver::exchange_symmetry_residual() const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  double max_res = 0.0;

  if (comm_.size <= 1) {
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

  transpose_slab(phi_, phi_T_);
  const std::size_t loc_stride = local_Nr_ * Nr;
  const int nthreads = std::max(1, cfg_.num_threads);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) reduction(max : max_res) schedule(static) if (nthreads > 1 && local_Nr_ > 0)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t u = 0; u < local_Nr_; ++u) {
      const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
      const double sgn = swap_sign_[a];
      const cplx* pa = &phi_[a * loc_stride + u * Nr];
      const cplx* pb_T = &phi_T_[b * loc_stride + u * Nr];
      for (std::size_t v = 0; v < Nr; ++v) {
        const double d = std::abs(pa[v] - sgn * pb_T[v]);
        if (d > max_res) max_res = d;
      }
    }
  }
  comm_.allreduce_max(&max_res, 1);
  return max_res;
}

// ============================================================================
// Core Propagation Operators (Low-Memory V_ee, Unitary Dipole, Radial ADI)
// ============================================================================

void Qprop2eSolver::apply_vee_half(bool imag_time, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_pts = local_Nr_ * Nr;
  if (n_pts == 0 || dt_half == 0.0 || cfg_.vee_scale == 0.0) return;

  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);

  if (cfg_.vee_mode == VeeMode::FULL_TABLE) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
    {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      auto& vs = vee_pool_[static_cast<std::size_t>(tid)];
      cplx* v_loc = vs.t_prev.data();
      cplx* v_rot = vs.t_curr.data();
      cplx* exp_fac = vs.t_next.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t idx = 0; idx < n_pts; ++idx) {
        for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
          const std::size_t off = l_blocks_[b].offset;
          const std::size_t nL = l_blocks_[b].size;
          const double* evals = &vee_eval_[idx * table_e_stride_ + table_blk_e_off_[b]];
          const double* Q = &vee_Q_[idx * table_q_stride_ + table_blk_q_off_[b]];

          bool non_zero = false;
          for (std::size_t p = 0; p < nL; ++p) {
            const cplx z = phi_[(off + p) * stride + idx];
            v_loc[p] = z;
            if (z.real() != 0.0 || z.imag() != 0.0) non_zero = true;
          }
          if (!non_zero) continue;

          for (std::size_t p = 0; p < nL; ++p) {
            if (imag_time) {
              exp_fac[p] = cplx(std::exp(-dt_half * evals[p]), 0.0);
            } else {
              const double phase = -dt_half * evals[p];
              exp_fac[p] = cplx(std::cos(phase), std::sin(phase));
            }
          }
          for (std::size_t c = 0; c < nL; ++c) {
            cplx acc(0.0, 0.0);
            for (std::size_t p = 0; p < nL; ++p) {
              acc += Q[p * nL + c] * v_loc[p];
            }
            v_rot[c] = exp_fac[c] * acc;
          }
          for (std::size_t p = 0; p < nL; ++p) {
            cplx acc(0.0, 0.0);
            for (std::size_t c = 0; c < nL; ++c) {
              acc += Q[p * nL + c] * v_rot[c];
            }
            phi_[(off + p) * stride + idx] = acc;
          }
        }
      }
    }
    return;
  }

  // Production LOW_MEM engine: O(1)-in-Nr block-L Horner + Gershgorin-Chebyshev / local Jacobi
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    auto& vs = vee_pool_[static_cast<std::size_t>(tid)];
    double* H = vs.H.data();
    double* Htilde = vs.Htilde.data();
    double* evals = vs.evals.data();
    double* Q = vs.Q.data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / Nr;
      const std::size_t i2 = idx % Nr;

      for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
        const std::size_t off = l_blocks_[b].offset;
        const std::size_t nL = l_blocks_[b].size;

        if (nL == 1) {
          const cplx z = phi_[off * stride + idx];
          if (z.real() == 0.0 && z.imag() == 0.0) continue;
          double v00 = 0.0;
          eval_block_vee_matrix(b, i1, i2, &v00);
          const double theta = -dt_half * v00;
          phi_[off * stride + idx] =
              imag_time ? (std::exp(theta) * z)
                        : (cplx(std::cos(theta), std::sin(theta)) * z);
          continue;
        }

        cplx* t_prev = vs.t_prev.data();
        bool non_zero = false;
        for (std::size_t p = 0; p < nL; ++p) {
          const cplx z = phi_[(off + p) * stride + idx];
          t_prev[p] = z;
          if (z.real() != 0.0 || z.imag() != 0.0) non_zero = true;
        }
        if (!non_zero) continue;

        eval_block_vee_matrix(b, i1, i2, H);
        const std::size_t nL2 = nL * nL;
        for (std::size_t m = 0; m < nL2; ++m) H[m] *= dt_half;

        double a_min = 1e300;
        double b_max = -1e300;
        for (std::size_t p = 0; p < nL; ++p) {
          double rad = 0.0;
          const double* row = &H[p * nL];
          for (std::size_t q = 0; q < nL; ++q) {
            if (q != p) rad += std::abs(row[q]);
          }
          const double hpp = row[p];
          if (hpp - rad < a_min) a_min = hpp - rad;
          if (hpp + rad > b_max) b_max = hpp + rad;
        }
        const double c_mid = 0.5 * (a_min + b_max);
        const double R_half = 0.5 * (b_max - a_min);

        if (R_half <= 1e-16) {
          const cplx fac = imag_time
                               ? cplx(std::exp(-c_mid), 0.0)
                               : cplx(std::cos(-c_mid), std::sin(-c_mid));
          for (std::size_t p = 0; p < nL; ++p) {
            phi_[(off + p) * stride + idx] = fac * t_prev[p];
          }
        } else if (R_half <= 1.0) {
          const double inv_R = 1.0 / R_half;
          for (std::size_t p = 0; p < nL; ++p) {
            for (std::size_t q = 0; q < nL; ++q) {
              Htilde[p * nL + q] = (H[p * nL + q] - (p == q ? c_mid : 0.0)) * inv_R;
            }
          }

          cplx* t_curr = vs.t_curr.data();
          cplx* t_next = vs.t_next.data();
          cplx* acc = vs.acc.data();

          for (std::size_t p = 0; p < nL; ++p) {
            cplx s(0.0, 0.0);
            const double* row = &Htilde[p * nL];
            for (std::size_t q = 0; q < nL; ++q) {
              s += row[q] * t_prev[q];
            }
            t_curr[p] = s;
          }

          if (!imag_time) {
            const double j0 = bessel_j_unit(0, R_half);
            const double j1 = 2.0 * bessel_j_unit(1, R_half);
            for (std::size_t p = 0; p < nL; ++p) {
              acc[p] = j0 * t_prev[p] + cplx(0.0, -j1) * t_curr[p];
            }
            for (int m = 2; m <= 24; ++m) {
              const double jm = 2.0 * bessel_j_unit(m, R_half);
              if (jm < 2.5e-16) break;
              for (std::size_t p = 0; p < nL; ++p) {
                cplx s(0.0, 0.0);
                const double* row = &Htilde[p * nL];
                for (std::size_t q = 0; q < nL; ++q) {
                  s += row[q] * t_curr[q];
                }
                t_next[p] = 2.0 * s - t_prev[p];
              }
              cplx phase_jm;
              switch (m & 3) {
                case 0: phase_jm = cplx(jm, 0.0); break;
                case 1: phase_jm = cplx(0.0, -jm); break;
                case 2: phase_jm = cplx(-jm, 0.0); break;
                default: phase_jm = cplx(0.0, jm); break;
              }
              for (std::size_t p = 0; p < nL; ++p) {
                acc[p] += phase_jm * t_next[p];
              }
              std::swap(t_prev, t_curr);
              std::swap(t_curr, t_next);
            }
            const cplx pref(std::cos(-c_mid), std::sin(-c_mid));
            for (std::size_t p = 0; p < nL; ++p) {
              phi_[(off + p) * stride + idx] = pref * acc[p];
            }
          } else {
            const double i0 = bessel_i_unit(0, R_half);
            const double i1 = -2.0 * bessel_i_unit(1, R_half);
            for (std::size_t p = 0; p < nL; ++p) {
              acc[p] = i0 * t_prev[p] + i1 * t_curr[p];
            }
            for (int m = 2; m <= 24; ++m) {
              const double im_val = 2.0 * bessel_i_unit(m, R_half);
              if (im_val < 2.5e-16 * i0) break;
              const double signed_im = (m & 1) ? -im_val : im_val;
              for (std::size_t p = 0; p < nL; ++p) {
                cplx s(0.0, 0.0);
                const double* row = &Htilde[p * nL];
                for (std::size_t q = 0; q < nL; ++q) {
                  s += row[q] * t_curr[q];
                }
                t_next[p] = 2.0 * s - t_prev[p];
                acc[p] += signed_im * t_next[p];
              }
              std::swap(t_prev, t_curr);
              std::swap(t_curr, t_next);
            }
            const double pref = std::exp(-c_mid);
            for (std::size_t p = 0; p < nL; ++p) {
              phi_[(off + p) * stride + idx] = pref * acc[p];
            }
          }
        } else {
          // Stiff near-origin corner (R_half > 1): exact allocation-free local block Jacobi
          cplx* v_rot = vs.t_curr.data();
          jacobi_symmetric_eigen_raw(static_cast<int>(nL), H, evals, Q);
          for (std::size_t c = 0; c < nL; ++c) {
            cplx s(0.0, 0.0);
            for (std::size_t p = 0; p < nL; ++p) {
              s += Q[p * nL + c] * t_prev[p];
            }
            const cplx fac = imag_time
                                 ? cplx(std::exp(-evals[c]), 0.0)
                                 : cplx(std::cos(-evals[c]), std::sin(-evals[c]));
            v_rot[c] = fac * s;
          }
          for (std::size_t p = 0; p < nL; ++p) {
            cplx s(0.0, 0.0);
            for (std::size_t c = 0; c < nL; ++c) {
              s += Q[p * nL + c] * v_rot[c];
            }
            phi_[(off + p) * stride + idx] = s;
          }
        }
      }
    }
  }
}

void Qprop2eSolver::apply_dipole_half(double ez, double dt_half) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_pts = local_Nr_ * Nr;
  if (std::abs(ez) < 1e-18 || dt_half == 0.0 || channels_.size() <= 1 || n_pts == 0) return;

  const std::size_t n_chan = channels_.size();
  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);

  if (cfg_.dipole_mode == DipoleMode::SPARSE_CHEB) {
    // O(N_chan) exact unitary exp(-i dt_half Ez (r1 D1 + r2 D2)) via merged CSR Chebyshev!
    // Since ||D1||_2 <= 1 and ||D2||_2 <= 1, eigenvalues of dt_half*Ez*(r1*D1+r2*D2)
    // lie strictly inside [-R, +R] where R = |dt_half*Ez|*(r1+r2) depends ONLY on s = i1 + i2.
    const double coeff = dt_half * ez;
    const double abs_coeff_dr = std::abs(coeff) * cfg_.dr;
    const double sgn = (coeff >= 0.0) ? 1.0 : -1.0;

    const std::size_t s_min = i1_start_;
    const std::size_t s_max = i1_start_ + local_Nr_ - 1 + (Nr - 1);
    if (dip_bessel_tbl_.size() <= s_max) dip_bessel_tbl_.resize(s_max + 1);
    for (std::size_t s = s_min; s <= s_max; ++s) {
      const double R_s = abs_coeff_dr * static_cast<double>(s + 2);
      bessel_j_all(R_s, dip_bessel_tbl_[s], 2.5e-16);
    }

    const std::size_t* row_ptr = dip_row_ptr_.data();
    const std::size_t* col_idx = dip_col_idx_.data();
    const double* d1_val = dip_d1_val_.data();
    const double* d2_val = dip_d2_val_.data();

#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) if (nthreads > 1)
#endif
    {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      cplx* base = vec_pool_[static_cast<std::size_t>(tid)].data();

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t idx = 0; idx < n_pts; ++idx) {
        const std::size_t i1 = i1_start_ + idx / Nr;
        const std::size_t i2 = idx % Nr;
        const std::size_t s_idx = i1 + i2;
        const auto& jm_vec = dip_bessel_tbl_[s_idx];
        const std::size_t n_ord = jm_vec.size();
        if (n_ord <= 1) continue;

        cplx* t_prev = base;
        cplx* t_curr = base + n_chan;
        cplx* t_next = base + 2 * n_chan;
        cplx* acc = base + 3 * n_chan;

        bool non_zero = false;
        for (std::size_t a = 0; a < n_chan; ++a) {
          const cplx val = phi_[a * stride + idx];
          t_prev[a] = val;
          if (val.real() != 0.0 || val.imag() != 0.0) non_zero = true;
        }
        if (!non_zero) continue;

        const double inv_rsum = sgn / static_cast<double>(s_idx + 2);
        const double w1 = static_cast<double>(i1 + 1) * inv_rsum;
        const double w2 = static_cast<double>(i2 + 1) * inv_rsum;

        // T_1 = Stilde * T_0
        for (std::size_t a = 0; a < n_chan; ++a) {
          cplx sum(0.0, 0.0);
          const std::size_t p0 = row_ptr[a];
          const std::size_t p1 = row_ptr[a + 1];
          for (std::size_t p = p0; p < p1; ++p) {
            sum += (w1 * d1_val[p] + w2 * d2_val[p]) * t_prev[col_idx[p]];
          }
          t_curr[a] = sum;
        }

        const double j0 = jm_vec[0];
        const double j1 = 2.0 * jm_vec[1];
        for (std::size_t a = 0; a < n_chan; ++a) {
          acc[a] = j0 * t_prev[a] + cplx(0.0, -j1) * t_curr[a];
        }

        for (std::size_t m = 2; m < n_ord; ++m) {
          const double jm2 = 2.0 * jm_vec[m];
          cplx phase_jm;
          switch (m & 3u) {
            case 0u: phase_jm = cplx(jm2, 0.0); break;
            case 1u: phase_jm = cplx(0.0, -jm2); break;
            case 2u: phase_jm = cplx(-jm2, 0.0); break;
            default: phase_jm = cplx(0.0, jm2); break;
          }
          for (std::size_t a = 0; a < n_chan; ++a) {
            cplx sum(0.0, 0.0);
            const std::size_t p0 = row_ptr[a];
            const std::size_t p1 = row_ptr[a + 1];
            for (std::size_t p = p0; p < p1; ++p) {
              sum += (w1 * d1_val[p] + w2 * d2_val[p]) * t_curr[col_idx[p]];
            }
            const cplx tn = 2.0 * sum - t_prev[a];
            t_next[a] = tn;
            acc[a] += phase_jm * tn;
          }
          cplx* tmp = t_prev;
          t_prev = t_curr;
          t_curr = t_next;
          t_next = tmp;
        }

        for (std::size_t a = 0; a < n_chan; ++a) {
          phi_[a * stride + idx] = acc[a];
        }
      }
    }
    return;
  }

  // Legacy DENSE_CN: Symmetric unitary Cayley Crank-Nicolson for (r1*D1 + r2*D2)*Ez:
  //   phi_new = (2*(I + i S)^{-1} - I) phi_old, S = 0.5 * dt_half * Ez * (r1 * D1 + r2 * D2)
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
    for (std::size_t idx = 0; idx < n_pts; ++idx) {
      const std::size_t i1 = i1_start_ + idx / Nr;
      const std::size_t i2 = idx % Nr;
      const double f1 = s_coeff * (static_cast<double>(i1 + 1) * cfg_.dr);
      const double f2 = s_coeff * (static_cast<double>(i2 + 1) * cfg_.dr);

      bool non_zero = false;
      for (std::size_t a = 0; a < n_chan; ++a) {
        const cplx val = phi_[a * stride + idx];
        v_loc[a] = val;
        rhs[a] = val;
        if (val.real() != 0.0 || val.imag() != 0.0) non_zero = true;
      }
      if (!non_zero) continue;

      for (std::size_t a = 0; a < n_chan; ++a) {
        for (std::size_t b = 0; b < n_chan; ++b) {
          const double s_ab = f1 * D1_[a * n_chan + b] + f2 * D2_[a * n_chan + b];
          A[a * n_chan + b] = cplx(a == b ? 1.0 : 0.0, s_ab);
        }
      }

      // Gaussian elimination with partial pivoting & sparsity skipping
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
        const cplx inv_kk = fast_inv_cplx(A[k * n_chan + k]);
        for (std::size_t r = k + 1; r < n_chan; ++r) {
          const cplx ark = A[r * n_chan + k];
          if (ark.real() == 0.0 && ark.imag() == 0.0) continue;
          const cplx fac = ark * inv_kk;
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
        rhs[k] = acc * fast_inv_cplx(A[k * n_chan + k]);
        phi_[k * stride + idx] = 2.0 * rhs[k] - v_loc[k];
      }
    }
  }
}

void Qprop2eSolver::apply_radial_r1_sweep(cplx alpha) {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  // 1. Transpose phi_[a, i1_loc, i2] -> phi_T_[a, i2_loc, i1]
  const auto tt0 = std::chrono::steady_clock::now();
  transpose_slab(phi_, phi_T_);
  const auto tt1 = std::chrono::steady_clock::now();

  // 2. Sweep contiguous 1D radial lines along i1 = 0..Nr-1 for every local (a, i2_loc)
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l1 = channels_[a].l1;
        apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                                &phi_T_[a * stride + u2 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }

  // 3. Transpose back phi_T_[a, i2_loc, i1] -> phi_[a, i1_loc, i2]
  const auto tt2 = std::chrono::steady_clock::now();
  transpose_slab(phi_T_, phi_);
  const auto tt3 = std::chrono::steady_clock::now();
  if (alpha.imag() != 0.0) {
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(tt1 - tt0).count() +
                          std::chrono::duration<double, std::milli>(tt3 - tt2).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(tt2 - tt1).count();
  }
}

void Qprop2eSolver::apply_radial_r2_sweep(cplx alpha) {
  if (local_Nr_ == 0) return;
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);

  auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
#ifdef _OPENMP
      const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      const int l2 = channels_[a].l2;
      apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                              &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                              &phi_[a * stride + u1 * Nr], pool[static_cast<std::size_t>(tid)]);
    }
  }
}

void Qprop2eSolver::apply_radial_r1r2_symmetric(cplx alpha) {
  // Exact exchange-symmetry single-transpose ADI step for exp(-i dt (H1 + H2)):
  //   1. Sweep r2 locally on phi_[a, u_loc, v] -> (exp(-i dt H2) Phi)_a(u, v)
  //   2. ONE MPI_Alltoallv transpose phi_ -> phi_T_[a, v_loc, u]
  //   3. Sweep r1 locally on phi_T_[a, v_loc, u] -> Phi_new_a(u, v) = (exp(-i dt (H1+H2)) Phi)_a(u, v)
  //   4. Zero-communication local exchange recovery: since [H1+H2, P_12] = 0,
  //      phi_[a, v_loc, u] = Phi_new_a(v, u) = swap_sign[a] * Phi_new_{swap_idx[a]}(u, v)
  //                        = swap_sign[a] * phi_T_[swap_idx[a], v_loc, u]!
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * Nr;
  const double* pimag = (cfg_.imag_width > 0.0 && alpha.imag() != 0.0) ? pot1e_imag_.data() : nullptr;
  const int nthreads = std::max(1, cfg_.num_threads);
  const bool record = (alpha.imag() != 0.0);

  const auto t0 = std::chrono::steady_clock::now();
  // 1. Local r2 sweep on phi_
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l2 = channels_[a].l2;
        apply_numerov_radial_cn(Nr, cfg_.dr, l2, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l2) * Nr], pimag,
                                &phi_[a * stride + u1 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();

  // 2. Single distributed slab transpose phi_ -> phi_T_
  transpose_slab(phi_, phi_T_);
  const auto t2 = std::chrono::steady_clock::now();

  // 3. Local r1 sweep on phi_T_
  if (local_Nr_ > 0) {
    auto& pool = scr_pool_;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) collapse(2) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
#ifdef _OPENMP
        const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        const int l1 = channels_[a].l1;
        apply_numerov_radial_cn(Nr, cfg_.dr, l1, cfg_.Z, alpha,
                                &pot1e_real_[static_cast<std::size_t>(l1) * Nr], pimag,
                                &phi_T_[a * stride + u2 * Nr], pool[static_cast<std::size_t>(tid)]);
      }
    }

    // 4. Zero-MPI local channel-exchange copy: phi_[a, idx] = swap_sign[a] * phi_T_[swap_idx[a], idx]
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      const std::size_t b = static_cast<std::size_t>(swap_idx_[a]);
      const double sgn = swap_sign_[a];
      const cplx* src_p = &phi_T_[b * stride];
      cplx* dst_p = &phi_[a * stride];
      if (sgn > 0.0) {
        std::copy(src_p, src_p + stride, dst_p);
      } else {
        for (std::size_t k = 0; k < stride; ++k) {
          dst_p[k] = -src_p[k];
        }
      }
    }
  }
  const auto t3 = std::chrono::steady_clock::now();

  if (record) {
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    prof_transpose_ms_ += std::chrono::duration<double, std::milli>(t2 - t1).count();
    prof_r1_ms_ += std::chrono::duration<double, std::milli>(t3 - t2).count();
  }
}

// ============================================================================
// Energy, Observables & Distributed Entanglement RDM
// ============================================================================

double Qprop2eSolver::field_free_energy() const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t n_pts = local_Nr_ * Nr;
  const std::size_t stride = n_pts;
  const int nthreads = std::max(1, cfg_.num_threads);

  // 1. Transpose phi_ into phi_T_ to evaluate T1 along i1 with contiguous stride
  transpose_slab(phi_, phi_T_);

  double e_t1 = 0.0;
  if (local_Nr_ > 0) {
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
        for (std::size_t u2 = 0; u2 < local_Nr_; ++u2) {
          const cplx* line = &phi_T_[a * stride + u2 * Nr];
          apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l1, cfg_.Z, line, Tphi.data(), scr);
          const double* v1 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l1) * Nr];
          for (std::size_t i1 = 0; i1 < Nr; ++i1) {
            e_t1 += (std::conj(line[i1]) * (Tphi[i1] + v1[i1] * line[i1])).real();
          }
        }
      }
    }
  }

  double e_t2 = 0.0;
  if (local_Nr_ > 0) {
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
        for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
          const cplx* line = &phi_[a * stride + u1 * Nr];
          apply_numerov_kinetic(Nr, cfg_.dr, channels_[a].l2, cfg_.Z, line, Tphi.data(), scr);
          const double* v2 = &pot1e_real_[static_cast<std::size_t>(channels_[a].l2) * Nr];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            e_t2 += (std::conj(line[i2]) * (Tphi[i2] + v2[i2] * line[i2])).real();
          }
        }
      }
    }
  }

  // 3. Electron-electron repulsion <Psi | V_ee | Psi> via direct L-block quadratic form
  double e_ee = 0.0;
  double den_n = 0.0;
  if (n_pts > 0) {
#ifdef _OPENMP
#pragma omp parallel num_threads(nthreads) reduction(+ : e_ee, den_n) if (nthreads > 1)
#endif
    {
      std::vector<double> Vblk(max_block_size_ * max_block_size_);
      std::vector<cplx> v_loc(max_block_size_);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (std::size_t idx = 0; idx < n_pts; ++idx) {
        const std::size_t i1 = i1_start_ + idx / Nr;
        const std::size_t i2 = idx % Nr;
        for (std::size_t b = 0; b < l_blocks_.size(); ++b) {
          const std::size_t off = l_blocks_[b].offset;
          const std::size_t nL = l_blocks_[b].size;
          bool non_zero = false;
          for (std::size_t p = 0; p < nL; ++p) {
            const cplx z = phi_[(off + p) * stride + idx];
            v_loc[p] = z;
            const double nz = std::norm(z);
            den_n += nz;
            if (nz > 0.0) non_zero = true;
          }
          if (!non_zero) continue;

          eval_block_vee_matrix(b, i1, i2, Vblk.data());
          for (std::size_t p = 0; p < nL; ++p) {
            double diag_re = Vblk[p * nL + p] * std::norm(v_loc[p]);
            double off_re = 0.0;
            for (std::size_t q = p + 1; q < nL; ++q) {
              off_re += Vblk[p * nL + q] * (std::conj(v_loc[p]) * v_loc[q]).real();
            }
            e_ee += diag_re + 2.0 * off_re;
          }
        }
      }
    }
  }

  double sums[4] = {e_t1, e_t2, e_ee, den_n};
  comm_.allreduce_sum(sums, 4);
  return (sums[3] > 0.0) ? ((sums[0] + sums[1] + sums[2]) / sums[3]) : 0.0;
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
    if (cfg_.radial_mode == RadialMode::SYM_1TRANS) {
      apply_radial_r1r2_symmetric(alpha_full);
    } else {
      apply_radial_r1_sweep(alpha_full);
      apply_radial_r2_sweep(alpha_full);
    }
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
  if ((cfg_.E0 == 0.0 && cfg_.E02 == 0.0) || cfg_.omega <= 0.0 || t < 0.0) return 0.0;
  const double Tp = cfg_.n_cycles * (2.0 * PI / cfg_.omega);
  if (t > Tp) return 0.0;

  double env = 1.0;
  if (cfg_.pulse == Pulse2e::SIN2 || cfg_.n_ramp <= 0.0 || 2.0 * cfg_.n_ramp >= cfg_.n_cycles) {
    const double s = std::sin(PI * t / Tp);
    env = s * s;
  } else {
    const double Tramp = cfg_.n_ramp * (2.0 * PI / cfg_.omega);
    if (t < Tramp) {
      const double s = std::sin(0.5 * PI * t / Tramp);
      env = s * s;
    } else if (t > Tp - Tramp) {
      const double s = std::sin(0.5 * PI * (Tp - t) / Tramp);
      env = s * s;
    }
  }

  double carrier = cfg_.E0 * std::cos(cfg_.omega * t + cfg_.cep);
  if (cfg_.E02 != 0.0 && cfg_.omega2 > 0.0) {
    carrier += cfg_.E02 * std::cos(cfg_.omega2 * t + cfg_.cep2);
  }
  return env * carrier;
}

void Qprop2eSolver::step_real_time(double t, double dt) {
  const double half_dt = 0.5 * dt;
  const double ez_mid = eval_ez(t + half_dt);
  const cplx alpha_half(0.0, 0.5 * dt);

  const auto c0 = std::chrono::steady_clock::now();
  apply_vee_half(false, half_dt);
  const auto c1 = std::chrono::steady_clock::now();
  apply_dipole_half(ez_mid, half_dt);
  const auto c2 = std::chrono::steady_clock::now();
  if (cfg_.radial_mode == RadialMode::SYM_1TRANS) {
    apply_radial_r1r2_symmetric(alpha_half);
  } else {
    apply_radial_r1_sweep(alpha_half);
    const auto c3 = std::chrono::steady_clock::now();
    apply_radial_r2_sweep(alpha_half);
    const auto c4 = std::chrono::steady_clock::now();
    prof_r2_ms_ += std::chrono::duration<double, std::milli>(c4 - c3).count();
  }
  const auto c4b = std::chrono::steady_clock::now();
  apply_dipole_half(ez_mid, half_dt);
  const auto c5 = std::chrono::steady_clock::now();
  apply_vee_half(false, half_dt);
  const auto c6 = std::chrono::steady_clock::now();

  prof_vee_ms_ += std::chrono::duration<double, std::milli>(c1 - c0).count() +
                  std::chrono::duration<double, std::milli>(c6 - c5).count();
  prof_dipole_ms_ += std::chrono::duration<double, std::milli>(c2 - c1).count() +
                     std::chrono::duration<double, std::milli>(c5 - c4b).count();
}

Qprop2eSample Qprop2eSolver::measure(double t, bool with_entanglement) const {
  Qprop2eSample s;
  s.t = t;
  s.ez = eval_ez(t);

  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const std::size_t n_pts = local_Nr_ * Nr;
  const std::size_t stride = n_pts;
  const double dr = cfg_.dr;
  const double dr2 = dr * dr;
  const int nthreads = std::max(1, cfg_.num_threads);

  double n2 = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : n2) schedule(static) if (nthreads > 1 && phi_.size() > 2048)
#endif
  for (std::size_t k = 0; k < phi_.size(); ++k) n2 += std::norm(phi_[k]);
  comm_.allreduce_sum(&n2, 1);
  s.norm = n2 * dr2;

  bool global_has_phi0 = (phi0_.size() == phi_.size());
  if (global_has_phi0) {
    double ov_re = 0.0, ov_im = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : ov_re, ov_im) schedule(static) if (nthreads > 1 && phi_.size() > 2048)
#endif
    for (std::size_t k = 0; k < phi_.size(); ++k) {
      const cplx pr = std::conj(phi0_[k]) * phi_[k];
      ov_re += pr.real();
      ov_im += pr.imag();
    }
    double ov_arr[2] = {ov_re, ov_im};
    comm_.allreduce_sum(ov_arr, 2);
    s.p_init = std::norm(cplx(ov_arr[0], ov_arr[1]) * dr2);
  } else {
    s.p_init = s.norm;
  }

  s.exch_residual = with_entanglement ? exchange_symmetry_residual() : -1.0;

  // Spatial core/continuum partition P_BB, P_BI, P_II
  double s_bb = 0.0, s_bi = 0.0, s_ii = 0.0;
  if (local_Nr_ > 0) {
    const double rc = cfg_.core_radius;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : s_bb, s_bi, s_ii) collapse(2) schedule(static) if (nthreads > 1 && local_Nr_ > 8)
#endif
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
        const double r1 = static_cast<double>(i1_start_ + u1 + 1) * dr;
        const bool in1 = (r1 <= rc);
        const cplx* row = &phi_[a * stride + u1 * Nr];
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          const double p = std::norm(row[i2]);
          const double r2 = static_cast<double>(i2 + 1) * dr;
          const bool in2 = (r2 <= rc);
          if (in1 && in2) s_bb += p;
          else if (in1 || in2) s_bi += p;
          else s_ii += p;
        }
      }
    }
  }
  double part[3] = {s_bb, s_bi, s_ii};
  comm_.allreduce_sum(part, 3);
  s.p_bb = part[0] * dr2;
  s.p_bi = part[1] * dr2;
  s.p_ii = part[2] * dr2;

  // Dipole expectation <z1 + z2> and Ehrenfest acceleration <-Z (cos1/r1^2 + cos2/r2^2)> - 2 Ez
  double dz = 0.0;
  double acc_nuc = 0.0;
  if (local_Nr_ > 0) {
    for (std::size_t a = 0; a < n_chan; ++a) {
      for (std::size_t b = a + 1; b < n_chan; ++b) {
        const double d1 = D1_[a * n_chan + b];
        const double d2 = D2_[a * n_chan + b];
        if (d1 == 0.0 && d2 == 0.0) continue;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : dz, acc_nuc) schedule(static) if (nthreads > 1 && local_Nr_ > 8)
#endif
        for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
          const double r1 = static_cast<double>(i1_start_ + u1 + 1) * dr;
          const double inv_r1_2 = 1.0 / (r1 * r1);
          const cplx* pa = &phi_[a * stride + u1 * Nr];
          const cplx* pb = &phi_[b * stride + u1 * Nr];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double r2 = static_cast<double>(i2 + 1) * dr;
            const double inv_r2_2 = 1.0 / (r2 * r2);
            const double re = 2.0 * (std::conj(pa[i2]) * pb[i2]).real();
            dz += re * (d1 * r1 + d2 * r2);
            acc_nuc -= cfg_.Z * re * (d1 * inv_r1_2 + d2 * inv_r2_2);
          }
        }
      }
    }
  }
  double dip_arr[2] = {dz, acc_nuc};
  comm_.allreduce_sum(dip_arr, 2);
  s.dip_z = dip_arr[0] * dr2;
  s.acc_z = dip_arr[1] * dr2 - 2.0 * s.ez;

  if (with_entanglement && s.norm > 1e-18) {
    // Distributed single-electron RDM purity Tr(rho_1^2) / (Tr rho_1)^2 across m1 = 0 .. lmax
    // exploiting exact M_L = 0 azimuthal reflection symmetry (m1 <-> -m1, multiplicity 2 for m1 > 0).
    double tr_rho2_local = 0.0;
    const int P = comm_.size;
    const int rank = comm_.rank;

    for (int m1 = 0; m1 <= cfg_.lmax; ++m1) {
      const double mult = (m1 == 0) ? 1.0 : 2.0;
      std::size_t nl1_act = 0, nl2_act = 0;
      std::vector<cplx> M_loc;
      build_m1_slab_matrix(m1, nl1_act, nl2_act, M_loc);
      if (nl1_act == 0 || nl2_act == 0) continue;

      const std::size_t cols = nl2_act * Nr;
      const std::size_t rows_loc = nl1_act * local_Nr_;

      // Filter non-zero local rows
      std::vector<std::size_t> act_loc;
      act_loc.reserve(rows_loc);
      for (std::size_t u = 0; u < rows_loc; ++u) {
        double rn = 0.0;
        const cplx* row = &M_loc[u * cols];
        for (std::size_t k = 0; k < cols; ++k) rn += std::norm(row[k]);
        if (rn > 0.0) act_loc.push_back(u);
      }

      // 1. Diagonal rank block (p == rank): || M_loc * M_loc^H ||_F^2
      const std::size_t Rloc = act_loc.size();
      double sum_diag = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum_diag) schedule(dynamic, 4) if (nthreads > 1 && Rloc > 16)
#endif
      for (std::size_t iu = 0; iu < Rloc; ++iu) {
        const cplx* ru = &M_loc[act_loc[iu] * cols];
        for (std::size_t iv = iu; iv < Rloc; ++iv) {
          const cplx* rv = &M_loc[act_loc[iv] * cols];
          cplx dot(0.0, 0.0);
          for (std::size_t k = 0; k < cols; ++k) {
            dot += ru[k] * std::conj(rv[k]);
          }
          const double d2 = std::norm(dot);
          sum_diag += (iu == iv) ? d2 : (2.0 * d2);
        }
      }
      tr_rho2_local += mult * sum_diag;

      // 2. Off-diagonal rank pairs (p != q) via load-balanced tournament broadcast
      if (P > 1) {
        const std::size_t max_L = (Nr + static_cast<std::size_t>(P) - 1) / static_cast<std::size_t>(P);
        std::vector<cplx> M_peer(nl1_act * max_L * cols);
        for (int q = 0; q < P; ++q) {
          const std::size_t rows_q = nl1_act * rank_local_Nr_[static_cast<std::size_t>(q)];
          if (rows_q == 0) continue;
          if (rank == q) {
            std::copy(M_loc.begin(), M_loc.end(), M_peer.begin());
          }
          comm_.bcast_bytes(M_peer.data(), rows_q * cols * sizeof(cplx), q);
          if (rank == q || Rloc == 0) continue;

          const int dist = (q - rank + P) % P;
          const bool handle_pair =
              (dist < (P + 1) / 2) || ((P % 2 == 0) && (dist == P / 2) && (rank < q));
          if (!handle_pair) continue;

          std::vector<std::size_t> act_peer;
          act_peer.reserve(rows_q);
          for (std::size_t v = 0; v < rows_q; ++v) {
            double rn = 0.0;
            const cplx* row = &M_peer[v * cols];
            for (std::size_t k = 0; k < cols; ++k) rn += std::norm(row[k]);
            if (rn > 0.0) act_peer.push_back(v);
          }
          const std::size_t Rpeer = act_peer.size();
          if (Rpeer == 0) continue;

          double sum_off = 0.0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) reduction(+ : sum_off) schedule(dynamic, 4) if (nthreads > 1 && Rloc > 8)
#endif
          for (std::size_t iu = 0; iu < Rloc; ++iu) {
            const cplx* ru = &M_loc[act_loc[iu] * cols];
            for (std::size_t iv = 0; iv < Rpeer; ++iv) {
              const cplx* rv = &M_peer[act_peer[iv] * cols];
              cplx dot(0.0, 0.0);
              for (std::size_t k = 0; k < cols; ++k) {
                dot += ru[k] * std::conj(rv[k]);
              }
              sum_off += 2.0 * std::norm(dot);
            }
          }
          tr_rho2_local += mult * sum_off;
        }
      }
    }

    comm_.allreduce_sum(&tr_rho2_local, 1);
    s.purity = tr_rho2_local / (s.norm * s.norm);
    s.s_lin = std::max(0.0, 1.0 - s.purity);
  }

  return s;
}

void Qprop2eSolver::build_m1_slab_matrix(int m1,
                                         std::size_t& nl1_act,
                                         std::size_t& nl2_act,
                                         std::vector<cplx>& M_loc) const {
  nl1_act = 0;
  nl2_act = 0;
  M_loc.clear();
  const int m2 = -m1;
  struct ActiveCG {
    std::size_t alpha;
    int l1;
    int l2;
    double cg;
  };
  std::vector<ActiveCG> terms;
  std::vector<int> l1_map(static_cast<std::size_t>(cfg_.lmax + 1), -1);
  std::vector<int> l2_map(static_cast<std::size_t>(cfg_.lmax + 1), -1);

  const std::size_t n_chan = channels_.size();
  for (std::size_t a = 0; a < n_chan; ++a) {
    const auto& ch = channels_[a];
    if (std::abs(m1) > ch.l1 || std::abs(m2) > ch.l2) continue;
    const double cg = clebsch_gordan(ch.l1, m1, ch.l2, m2, ch.L, 0);
    if (std::abs(cg) > 1e-15) {
      if (l1_map[static_cast<std::size_t>(ch.l1)] < 0) {
        l1_map[static_cast<std::size_t>(ch.l1)] = static_cast<int>(nl1_act++);
      }
      if (l2_map[static_cast<std::size_t>(ch.l2)] < 0) {
        l2_map[static_cast<std::size_t>(ch.l2)] = static_cast<int>(nl2_act++);
      }
      terms.push_back(ActiveCG{a, ch.l1, ch.l2, cg});
    }
  }
  if (terms.empty() || nl1_act == 0 || nl2_act == 0) {
    nl1_act = 0;
    nl2_act = 0;
    return;
  }

  const std::size_t Nr = cfg_.Nr;
  const std::size_t stride = local_Nr_ * Nr;
  const std::size_t cols = nl2_act * Nr;
  const std::size_t rows_loc = nl1_act * local_Nr_;
  M_loc.assign(rows_loc * cols, cplx(0.0, 0.0));
  if (local_Nr_ == 0) return;

  for (const auto& tm : terms) {
    const double w = cfg_.dr * tm.cg;
    const cplx* src = &phi_[tm.alpha * stride];
    const std::size_t r_off =
        static_cast<std::size_t>(l1_map[static_cast<std::size_t>(tm.l1)]) * local_Nr_;
    const std::size_t c_off =
        static_cast<std::size_t>(l2_map[static_cast<std::size_t>(tm.l2)]) * Nr;
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
      cplx* dst_row = &M_loc[(r_off + u1) * cols + c_off];
      const cplx* src_row = &src[u1 * Nr];
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        dst_row[i2] += w * src_row[i2];
      }
    }
  }
}

void Qprop2eSolver::compute_schmidt_spectrum(int k_per_m,
                                             std::vector<double>& out_lambdas,
                                             double& out_svn,
                                             double& out_slin_from_schmidt) const {
  out_lambdas.clear();
  out_svn = 0.0;
  out_slin_from_schmidt = 0.0;

  const double norm_val = norm();
  if (norm_val <= 1e-18) return;

  const std::size_t Nr = cfg_.Nr;
  const int nthreads = std::max(1, cfg_.num_threads);
  const double inv_norm = 1.0 / norm_val;

  std::vector<double> all_lams;
  for (int m1 = 0; m1 <= cfg_.lmax; ++m1) {
    std::size_t nl1_act = 0, nl2_act = 0;
    std::vector<cplx> M_loc;
    build_m1_slab_matrix(m1, nl1_act, nl2_act, M_loc);
    if (nl1_act == 0 || nl2_act == 0) continue;

    const std::size_t cols = nl2_act * Nr;
    const std::size_t rows_loc = nl1_act * local_Nr_;
    const int Km = std::min<int>(static_cast<int>(cols), std::max(1, k_per_m));

    std::vector<std::vector<cplx>> W(static_cast<std::size_t>(Km),
                                     std::vector<cplx>(cols, cplx(0.0, 0.0)));
    const bool exact_full = (Km == static_cast<int>(cols));
    if (exact_full) {
      for (int k = 0; k < Km; ++k) {
        W[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)] = cplx(1.0, 0.0);
      }
    } else {
      static constexpr double kSigmas[6] = {0.55, 1.0, 1.8, 3.2, 6.0, 12.0};
      for (int k = 0; k < Km; ++k) {
        const std::size_t il = static_cast<std::size_t>(k) % nl2_act;
        const int sub_k = k / static_cast<int>(nl2_act);
        const std::size_t off = il * Nr;
        if (sub_k < 6) {
          const double sig = kSigmas[sub_k];
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double r = static_cast<double>(i2 + 1) * cfg_.dr;
            W[static_cast<std::size_t>(k)][off + i2] = cplx(r * std::exp(-r / sig), 0.0);
          }
        } else {
          const int mode = sub_k - 5;
          for (std::size_t i2 = 0; i2 < Nr; ++i2) {
            const double ang = static_cast<double>(mode) * PI * static_cast<double>(i2 + 1) /
                               static_cast<double>(Nr + 1);
            W[static_cast<std::size_t>(k)][off + i2] = cplx(std::sin(ang), 0.0);
          }
        }
      }
    }

    auto orthonormalize = [&](std::vector<std::vector<cplx>>& vecs) {
      for (int k = 0; k < Km; ++k) {
        auto& vk = vecs[static_cast<std::size_t>(k)];
        for (int pass = 0; pass < 2; ++pass) {
          for (int p = 0; p < k; ++p) {
            const auto& vp = vecs[static_cast<std::size_t>(p)];
            cplx dot(0.0, 0.0);
            for (std::size_t c = 0; c < cols; ++c) dot += std::conj(vp[c]) * vk[c];
            if (std::norm(dot) > 0.0) {
              for (std::size_t c = 0; c < cols; ++c) vk[c] -= dot * vp[c];
            }
          }
        }
        double n2 = 0.0;
        for (std::size_t c = 0; c < cols; ++c) n2 += std::norm(vk[c]);
        if (n2 > 1e-28) {
          const double inv = 1.0 / std::sqrt(n2);
          for (std::size_t c = 0; c < cols; ++c) vk[c] *= inv;
        } else {
          std::fill(vk.begin(), vk.end(), cplx(0.0, 0.0));
        }
      }
    };

    if (!exact_full) orthonormalize(W);

    std::vector<std::vector<cplx>> U_loc(static_cast<std::size_t>(Km),
                                         std::vector<cplx>(rows_loc, cplx(0.0, 0.0)));
    auto compute_U_loc = [&]() {
      if (rows_loc == 0) return;
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && rows_loc > 32)
#endif
      for (std::size_t r = 0; r < rows_loc; ++r) {
        const cplx* mrow = &M_loc[r * cols];
        for (int k = 0; k < Km; ++k) {
          const cplx* wk = W[static_cast<std::size_t>(k)].data();
          cplx acc(0.0, 0.0);
          for (std::size_t c = 0; c < cols; ++c) acc += mrow[c] * wk[c];
          U_loc[static_cast<std::size_t>(k)][r] = acc;
        }
      }
    };

    const int n_iter = exact_full ? 0 : 6;
    if (n_iter > 0) {
      std::vector<double> Z_packed(static_cast<std::size_t>(Km) * cols * 2u, 0.0);
      for (int it = 0; it < n_iter; ++it) {
        compute_U_loc();
        std::fill(Z_packed.begin(), Z_packed.end(), 0.0);
        if (rows_loc > 0) {
#ifdef _OPENMP
#pragma omp parallel for num_threads(nthreads) schedule(static) if (nthreads > 1 && cols > 32)
#endif
          for (std::size_t c = 0; c < cols; ++c) {
            for (int k = 0; k < Km; ++k) {
              const cplx* uk = U_loc[static_cast<std::size_t>(k)].data();
              cplx acc(0.0, 0.0);
              for (std::size_t r = 0; r < rows_loc; ++r) {
                acc += std::conj(M_loc[r * cols + c]) * uk[r];
              }
              const std::size_t idx = (static_cast<std::size_t>(k) * cols + c) * 2u;
              Z_packed[idx] = acc.real() * inv_norm;
              Z_packed[idx + 1u] = acc.imag() * inv_norm;
            }
          }
        }
        comm_.allreduce_sum(Z_packed.data(), static_cast<int>(Z_packed.size()));
        for (int k = 0; k < Km; ++k) {
          cplx* wk = W[static_cast<std::size_t>(k)].data();
          for (std::size_t c = 0; c < cols; ++c) {
            const std::size_t idx = (static_cast<std::size_t>(k) * cols + c) * 2u;
            wk[c] = cplx(Z_packed[idx], Z_packed[idx + 1u]);
          }
        }
        orthonormalize(W);
      }
    }

    compute_U_loc();
    std::vector<double> H_packed(static_cast<std::size_t>(Km) * static_cast<std::size_t>(Km) * 2u, 0.0);
    if (rows_loc > 0) {
      for (int a = 0; a < Km; ++a) {
        const cplx* ua = U_loc[static_cast<std::size_t>(a)].data();
        for (int b = a; b < Km; ++b) {
          const cplx* ub = U_loc[static_cast<std::size_t>(b)].data();
          cplx dot(0.0, 0.0);
          for (std::size_t r = 0; r < rows_loc; ++r) {
            dot += std::conj(ua[r]) * ub[r];
          }
          dot *= inv_norm;
          const std::size_t ab = (static_cast<std::size_t>(a) * Km + b) * 2u;
          H_packed[ab] = dot.real();
          H_packed[ab + 1u] = dot.imag();
          if (b != a) {
            const std::size_t ba = (static_cast<std::size_t>(b) * Km + a) * 2u;
            H_packed[ba] = dot.real();
            H_packed[ba + 1u] = -dot.imag();
          }
        }
      }
    }
    comm_.allreduce_sum(H_packed.data(), static_cast<int>(H_packed.size()));

    std::vector<cplx> H(static_cast<std::size_t>(Km) * static_cast<std::size_t>(Km));
    for (int a = 0; a < Km; ++a) {
      for (int b = 0; b < Km; ++b) {
        const std::size_t idx = (static_cast<std::size_t>(a) * Km + b) * 2u;
        H[static_cast<std::size_t>(a) * Km + b] = cplx(H_packed[idx], H_packed[idx + 1u]);
      }
    }
    std::vector<double> evals_m;
    hermitian_eigenvalues_desc(Km, H, evals_m);
    const int mult = (m1 == 0) ? 1 : 2;
    for (double lam : evals_m) {
      if (lam > 1e-18) {
        for (int copy = 0; copy < mult; ++copy) all_lams.push_back(lam);
      }
    }
  }

  std::sort(all_lams.begin(), all_lams.end(), std::greater<double>());
  out_lambdas = std::move(all_lams);
  double sum_l2 = 0.0;
  double svn = 0.0;
  for (double lam : out_lambdas) {
    sum_l2 += lam * lam;
    if (lam > 1e-15) svn -= lam * std::log(lam);
  }
  out_svn = svn;
  out_slin_from_schmidt = std::max(0.0, 1.0 - sum_l2);
}

std::vector<double> Qprop2eSolver::channel_populations() const {
  const std::size_t n_chan = channels_.size();
  const std::size_t stride = local_Nr_ * cfg_.Nr;
  const double dr2 = cfg_.dr * cfg_.dr;
  std::vector<double> pops(n_chan, 0.0);
  for (std::size_t a = 0; a < n_chan; ++a) {
    double p = 0.0;
    const cplx* pa = &phi_[a * stride];
    for (std::size_t k = 0; k < stride; ++k) p += std::norm(pa[k]);
    pops[a] = p * dr2;
  }
  if (n_chan > 0) {
    comm_.allreduce_sum(pops.data(), static_cast<int>(n_chan));
  }
  return pops;
}

void Qprop2eSolver::dump_s0_pdf_csv(const std::string& path) const {
  const std::size_t Nr = cfg_.Nr;
  if (comm_.size <= 1) {
    std::ofstream ofs(path);
    ofs << std::setprecision(10);
    for (std::size_t i1 = 0; i1 < Nr; ++i1) {
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const double p = std::norm(phi_[i1 * Nr + i2]);
        ofs << p << ((i2 + 1 < Nr) ? "," : "\n");
      }
    }
    return;
  }

  // Multi-rank ordered append of channel 0 rows
  if (comm_.rank == 0) {
    std::ofstream ofs(path, std::ios::trunc);
  }
  comm_.barrier();
  for (int r = 0; r < comm_.size; ++r) {
    if (comm_.rank == r && local_Nr_ > 0) {
      std::ofstream ofs(path, std::ios::app);
      ofs << std::setprecision(10);
      for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
        for (std::size_t i2 = 0; i2 < Nr; ++i2) {
          const double p = std::norm(phi_[u1 * Nr + i2]);
          ofs << p << ((i2 + 1 < Nr) ? "," : "\n");
        }
      }
    }
    comm_.barrier();
  }
}

// ============================================================================
// Atomic Binary Checkpoint Save & Restart (Arbitrary MPI Ranks & Basis Expansion)
// ============================================================================

void Qprop2eSolver::save_checkpoint(const std::string& path,
                                    const CheckpointMeta& meta) const {
  if (path.empty()) return;
  const std::string tmp_path = path + ".tmp";
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  const bool write_phi0 = (phi0_.size() == phi_.size() && !phi0_.empty()) ||
                          (local_Nr_ == 0 && meta.has_phi0);
  // Synchronize has_phi0 across all ranks (in case a trailing rank has local_Nr_ == 0)
  double phi0_flag = write_phi0 ? 1.0 : 0.0;
  comm_.allreduce_max(&phi0_flag, 1);
  const bool global_has_phi0 = (phi0_flag > 0.5);

  PackedCkptHeader hdr{};
  std::memcpy(hdr.magic, CKPT_MAGIC, 8);
  hdr.version = CKPT_VERSION;
  hdr.flags = global_has_phi0 ? 1u : 0u;
  hdr.Nr = static_cast<std::uint64_t>(Nr);
  hdr.dr = cfg_.dr;
  hdr.Z = cfg_.Z;
  hdr.S = static_cast<std::int32_t>(cfg_.S);
  hdr.lmax = static_cast<std::int32_t>(cfg_.lmax);
  hdr.Lmax = static_cast<std::int32_t>(cfg_.Lmax);
  hdr.Kmax = static_cast<std::int32_t>(Kmax_);
  hdr.n_chan = static_cast<std::uint64_t>(n_chan);
  hdr.completed_imag_steps = meta.completed_imag_steps;
  hdr.completed_real_steps = meta.completed_real_steps;
  hdr.current_time = meta.current_time;
  hdr.imag_final_energy = meta.imag_final_energy;
  hdr.max_unitarity_drift = meta.max_unitarity_drift;
  hdr.pulse_type = static_cast<std::int32_t>(cfg_.pulse);
  hdr.has_pulse_meta = 1;
  hdr.n_ramp = cfg_.n_ramp;

  std::vector<PackedChan> ctable(n_chan);
  for (std::size_t a = 0; a < n_chan; ++a) {
    ctable[a] = PackedChan{static_cast<std::int32_t>(channels_[a].l1),
                           static_cast<std::int32_t>(channels_[a].l2),
                           static_cast<std::int32_t>(channels_[a].L)};
  }

  const std::size_t chan_table_bytes = n_chan * sizeof(PackedChan);
  const std::size_t data_offset = CKPT_HEADER_BYTES + chan_table_bytes;
  const std::size_t single_wf_bytes = n_chan * Nr * Nr * sizeof(cplx);
  const std::size_t loc_stride = local_Nr_ * Nr;

#ifdef USE_MPI
  if (comm_.use_native_mpi && comm_.size > 1) {
    if (comm_.rank == 0) std::remove(tmp_path.c_str());
    comm_.barrier();
    MPI_File fh;
    if (MPI_File_open(comm_.mpi_comm, tmp_path.c_str(),
                      MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_File_open failed for checkpoint: " + tmp_path);
    }
    if (comm_.rank == 0) {
      MPI_File_write_at(fh, 0, &hdr, static_cast<int>(sizeof(hdr)), MPI_BYTE, MPI_STATUS_IGNORE);
      MPI_File_write_at(fh, static_cast<MPI_Offset>(CKPT_HEADER_BYTES), ctable.data(),
                        static_cast<int>(chan_table_bytes), MPI_BYTE, MPI_STATUS_IGNORE);
    }
    for (std::size_t a = 0; a < n_chan; ++a) {
      const MPI_Offset off = static_cast<MPI_Offset>(
          data_offset + (a * Nr + i1_start_) * Nr * sizeof(cplx));
      MPI_File_write_at_all(fh, off, reinterpret_cast<const double*>(&phi_[a * loc_stride]),
                            static_cast<int>(2 * loc_stride), MPI_DOUBLE, MPI_STATUS_IGNORE);
    }
    if (global_has_phi0) {
      for (std::size_t a = 0; a < n_chan; ++a) {
        const MPI_Offset off = static_cast<MPI_Offset>(
            data_offset + single_wf_bytes + (a * Nr + i1_start_) * Nr * sizeof(cplx));
        const double* p0 = (loc_stride > 0)
                               ? reinterpret_cast<const double*>(&phi0_[a * loc_stride])
                               : nullptr;
        MPI_File_write_at_all(fh, off, p0, static_cast<int>(2 * loc_stride),
                              MPI_DOUBLE, MPI_STATUS_IGNORE);
      }
    }
    MPI_File_sync(fh);
    MPI_File_close(&fh);
    comm_.barrier();
    if (comm_.rank == 0) {
      if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
        throw std::runtime_error("Failed to rename checkpoint into place: " + path);
      }
    }
    comm_.barrier();
    return;
  }
#endif

  // Single-rank or threaded multi-rank (--emulate-mpi R) deterministic offset I/O
  if (comm_.rank == 0) {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot open checkpoint file for write: " + tmp_path);
    ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    ofs.write(reinterpret_cast<const char*>(ctable.data()),
              static_cast<std::streamsize>(chan_table_bytes));
    // Pre-size file so arbitrary rank seekp writes cleanly
    const std::size_t total_bytes = data_offset + (global_has_phi0 ? 2 : 1) * single_wf_bytes;
    if (total_bytes > 0) {
      ofs.seekp(static_cast<std::streamoff>(total_bytes - 1));
      const char zero = 0;
      ofs.write(&zero, 1);
    }
    ofs.close();
  }
  comm_.barrier();

  for (int r = 0; r < comm_.size; ++r) {
    if (comm_.rank == r && loc_stride > 0) {
      std::fstream fs(tmp_path, std::ios::binary | std::ios::in | std::ios::out);
      if (!fs) throw std::runtime_error("Cannot reopen checkpoint slab: " + tmp_path);
      for (std::size_t a = 0; a < n_chan; ++a) {
        const std::size_t off = data_offset + (a * Nr + i1_start_) * Nr * sizeof(cplx);
        fs.seekp(static_cast<std::streamoff>(off));
        fs.write(reinterpret_cast<const char*>(&phi_[a * loc_stride]),
                 static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
      }
      if (global_has_phi0) {
        for (std::size_t a = 0; a < n_chan; ++a) {
          const std::size_t off =
              data_offset + single_wf_bytes + (a * Nr + i1_start_) * Nr * sizeof(cplx);
          fs.seekp(static_cast<std::streamoff>(off));
          fs.write(reinterpret_cast<const char*>(&phi0_[a * loc_stride]),
                   static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
        }
      }
      fs.close();
    }
    comm_.barrier();
  }

  if (comm_.rank == 0) {
    if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
      throw std::runtime_error("Failed to rename checkpoint into place: " + path);
    }
  }
  comm_.barrier();
}

CheckpointMeta Qprop2eSolver::load_checkpoint(const std::string& path) {
  PackedCkptHeader hdr{};
  if (comm_.rank == 0) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open checkpoint file for read: " + path);
    ifs.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!ifs) throw std::runtime_error("Truncated checkpoint header: " + path);
  }
  comm_.bcast_bytes(&hdr, sizeof(hdr), 0);

  if (std::memcmp(hdr.magic, CKPT_MAGIC, 8) != 0 || hdr.version != CKPT_VERSION) {
    throw std::runtime_error("Invalid checkpoint magic or unsupported version: " + path);
  }
  if (hdr.Nr != cfg_.Nr || std::abs(hdr.dr - cfg_.dr) > 1e-12 ||
      std::abs(hdr.Z - cfg_.Z) > 1e-12 || hdr.S != cfg_.S) {
    throw std::runtime_error("Checkpoint (Nr, dr, Z, S) mismatch against solver config");
  }
  if (hdr.lmax > cfg_.lmax || hdr.Lmax > cfg_.Lmax) {
    throw std::runtime_error("Checkpoint basis (lmax, Lmax) exceeds target solver basis");
  }
  if (hdr.completed_real_steps > 0 && (hdr.lmax != cfg_.lmax || hdr.Lmax != cfg_.Lmax)) {
    throw std::runtime_error(
        "Mid-pulse real-time checkpoint restart requires matching (lmax, Lmax)");
  }
  if (hdr.completed_real_steps > 0 && hdr.has_pulse_meta != 0) {
    if (hdr.pulse_type != static_cast<std::int32_t>(cfg_.pulse) ||
        (cfg_.pulse == Pulse2e::TRAPEZOID && std::abs(hdr.n_ramp - cfg_.n_ramp) > 1e-12)) {
      throw std::runtime_error(
          "Mid-pulse checkpoint pulse envelope mismatch against solver config");
    }
  }

  const std::size_t saved_nc = static_cast<std::size_t>(hdr.n_chan);
  std::vector<PackedChan> ctable(saved_nc);
  if (comm_.rank == 0 && saved_nc > 0) {
    std::ifstream ifs(path, std::ios::binary);
    ifs.seekg(static_cast<std::streamoff>(CKPT_HEADER_BYTES));
    ifs.read(reinterpret_cast<char*>(ctable.data()),
             static_cast<std::streamsize>(saved_nc * sizeof(PackedChan)));
    if (!ifs) throw std::runtime_error("Truncated checkpoint channel table: " + path);
  }
  if (saved_nc > 0) {
    comm_.bcast_bytes(ctable.data(), saved_nc * sizeof(PackedChan), 0);
  }

  // Map saved channels into current solver's channel list
  std::vector<int> chan_map(saved_nc, -1);
  for (std::size_t sa = 0; sa < saved_nc; ++sa) {
    for (std::size_t ca = 0; ca < channels_.size(); ++ca) {
      if (channels_[ca].l1 == ctable[sa].l1 &&
          channels_[ca].l2 == ctable[sa].l2 &&
          channels_[ca].L == ctable[sa].L) {
        chan_map[sa] = static_cast<int>(ca);
        break;
      }
    }
    if (chan_map[sa] < 0) {
      throw std::runtime_error("Saved checkpoint channel not found in target solver basis");
    }
  }

  const std::size_t Nr = cfg_.Nr;
  const std::size_t loc_stride = local_Nr_ * Nr;
  const std::size_t data_offset = CKPT_HEADER_BYTES + saved_nc * sizeof(PackedChan);
  const std::size_t saved_wf_bytes = saved_nc * Nr * Nr * sizeof(cplx);
  const bool saved_has_phi0 = ((hdr.flags & 1u) != 0u);

  std::fill(phi_.begin(), phi_.end(), cplx(0.0, 0.0));
  if (saved_has_phi0) {
    phi0_.assign(phi_.size(), cplx(0.0, 0.0));
  } else {
    phi0_.clear();
  }

#ifdef USE_MPI
  if (comm_.use_native_mpi && comm_.size > 1) {
    MPI_File fh;
    if (MPI_File_open(comm_.mpi_comm, path.c_str(), MPI_MODE_RDONLY,
                      MPI_INFO_NULL, &fh) != MPI_SUCCESS) {
      throw std::runtime_error("MPI_File_open failed on load: " + path);
    }
    for (std::size_t sa = 0; sa < saved_nc; ++sa) {
      const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
      const MPI_Offset off = static_cast<MPI_Offset>(
          data_offset + (sa * Nr + i1_start_) * Nr * sizeof(cplx));
      double* dst = (loc_stride > 0) ? reinterpret_cast<double*>(&phi_[ca * loc_stride]) : nullptr;
      MPI_File_read_at_all(fh, off, dst, static_cast<int>(2 * loc_stride),
                           MPI_DOUBLE, MPI_STATUS_IGNORE);
    }
    if (saved_has_phi0) {
      for (std::size_t sa = 0; sa < saved_nc; ++sa) {
        const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
        const MPI_Offset off = static_cast<MPI_Offset>(
            data_offset + saved_wf_bytes + (sa * Nr + i1_start_) * Nr * sizeof(cplx));
        double* dst = (loc_stride > 0) ? reinterpret_cast<double*>(&phi0_[ca * loc_stride]) : nullptr;
        MPI_File_read_at_all(fh, off, dst, static_cast<int>(2 * loc_stride),
                             MPI_DOUBLE, MPI_STATUS_IGNORE);
      }
    }
    MPI_File_close(&fh);
    comm_.barrier();
  } else
#endif
  {
    for (int r = 0; r < comm_.size; ++r) {
      if (comm_.rank == r && loc_stride > 0) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) throw std::runtime_error("Cannot open checkpoint slab for read: " + path);
        for (std::size_t sa = 0; sa < saved_nc; ++sa) {
          const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
          const std::size_t off = data_offset + (sa * Nr + i1_start_) * Nr * sizeof(cplx);
          ifs.seekg(static_cast<std::streamoff>(off));
          ifs.read(reinterpret_cast<char*>(&phi_[ca * loc_stride]),
                   static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
          if (!ifs) throw std::runtime_error("Truncated checkpoint wavefunction data: " + path);
        }
        if (saved_has_phi0) {
          for (std::size_t sa = 0; sa < saved_nc; ++sa) {
            const std::size_t ca = static_cast<std::size_t>(chan_map[sa]);
            const std::size_t off =
                data_offset + saved_wf_bytes + (sa * Nr + i1_start_) * Nr * sizeof(cplx);
            ifs.seekg(static_cast<std::streamoff>(off));
            ifs.read(reinterpret_cast<char*>(&phi0_[ca * loc_stride]),
                     static_cast<std::streamsize>(loc_stride * sizeof(cplx)));
            if (!ifs) throw std::runtime_error("Truncated checkpoint phi0 data: " + path);
          }
        }
      }
      comm_.barrier();
    }
  }

  CheckpointMeta meta;
  meta.completed_imag_steps = hdr.completed_imag_steps;
  meta.completed_real_steps = hdr.completed_real_steps;
  meta.current_time = hdr.current_time;
  meta.imag_final_energy = hdr.imag_final_energy;
  meta.max_unitarity_drift = hdr.max_unitarity_drift;
  meta.saved_lmax = hdr.lmax;
  meta.saved_Lmax = hdr.Lmax;
  meta.saved_n_chan = saved_nc;
  meta.has_phi0 = saved_has_phi0;
  meta.saved_pulse = hdr.pulse_type;
  meta.has_pulse_meta = (hdr.has_pulse_meta != 0);
  meta.saved_n_ramp = hdr.n_ramp;
  return meta;
}

// ============================================================================
// Real-Time Driver (Supports Restart Offset, Periodic Checkpoints & Wall Guard)
// ============================================================================

Qprop2eResult Qprop2eSolver::run_real_time(std::size_t explicit_steps,
                                           std::size_t sample_every,
                                           std::size_t start_step,
                                           double init_max_drift,
                                           double imag_energy_for_ckpt) {
  enable_hardware_ftz_daz();
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, cfg_.num_threads))
  { enable_hardware_ftz_daz(); }
#endif
  Qprop2eResult res;
  res.imag_final_energy = imag_energy_for_ckpt;
  res.vee_aux_bytes = vee_aux_bytes();
  res.local_wavefunc_bytes = local_wavefunc_bytes();

  std::size_t total_steps = explicit_steps;
  if (total_steps == 0) {
    const double Tp = (cfg_.omega > 0.0) ? (cfg_.n_cycles * 2.0 * PI / cfg_.omega) : 0.0;
    total_steps = static_cast<std::size_t>(std::ceil(Tp / cfg_.dt));
  }
  if (total_steps == 0) total_steps = 1;
  res.real_steps = total_steps;
  res.start_step = std::min(start_step, total_steps);

  if (sample_every > 0 && res.start_step == 0) {
    res.trace.reserve(total_steps / sample_every + 2);
    auto m0 = measure(0.0, true);
    m0.energy = field_free_energy();
    if (cfg_.vn_every > 0) {
      std::vector<double> tmp_lams;
      double slin_unused = 0.0;
      compute_schmidt_spectrum(cfg_.schmidt_k, tmp_lams, m0.s_vn, slin_unused);
    }
    res.trace.push_back(m0);
  }

  prof_vee_ms_ = 0.0;
  prof_dipole_ms_ = 0.0;
  prof_r1_ms_ = 0.0;
  prof_r2_ms_ = 0.0;
  prof_transpose_ms_ = 0.0;

  double max_drift = init_max_drift;
  std::size_t done_step = res.start_step;
  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t step = res.start_step; step < total_steps; ++step) {
    const double t = static_cast<double>(step) * cfg_.dt;
    step_real_time(t, cfg_.dt);
    done_step = step + 1;

    if (sample_every > 0 && (done_step % sample_every == 0 || done_step == total_steps)) {
      const bool do_ent = (done_step == total_steps) ||
                          (cfg_.ent_every > 0 && ((done_step / sample_every) % cfg_.ent_every == 0));
      auto m = measure(static_cast<double>(done_step) * cfg_.dt, do_ent);
      if (cfg_.vn_every > 0 && done_step < total_steps &&
          ((done_step / sample_every) % cfg_.vn_every == 0)) {
        std::vector<double> tmp_lams;
        double slin_unused = 0.0;
        compute_schmidt_spectrum(cfg_.schmidt_k, tmp_lams, m.s_vn, slin_unused);
      }
      max_drift = std::max(max_drift, std::abs(1.0 - m.norm));
      res.trace.push_back(m);
    }

    const bool periodic_ckpt =
        (!cfg_.save_ckpt_path.empty() && cfg_.ckpt_every > 0 && (done_step % cfg_.ckpt_every == 0));
    bool hit_wall_limit = false;
    if (cfg_.max_wall_sec > 0.0 && done_step < total_steps) {
      double elapsed_s = 0.0;
      if (comm_.rank == 0) {
        elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      }
      comm_.bcast_bytes(&elapsed_s, sizeof(double), 0);
      if (elapsed_s >= cfg_.max_wall_sec) hit_wall_limit = true;
    }

    if (periodic_ckpt || hit_wall_limit) {
      CheckpointMeta meta;
      meta.completed_imag_steps = cfg_.imag_steps;
      meta.completed_real_steps = done_step;
      meta.current_time = static_cast<double>(done_step) * cfg_.dt;
      meta.imag_final_energy = imag_energy_for_ckpt;
      meta.max_unitarity_drift = max_drift;
      meta.has_phi0 = !phi0_.empty();
      if (!cfg_.save_ckpt_path.empty()) {
        save_checkpoint(cfg_.save_ckpt_path, meta);
      }
      if (hit_wall_limit) {
        res.stopped_early = true;
        break;
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  res.real_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  res.wall_vee_ms = prof_vee_ms_;
  res.wall_dipole_ms = prof_dipole_ms_;
  res.wall_r1_ms = prof_r1_ms_;
  res.wall_r2_ms = prof_r2_ms_;
  res.wall_transpose_ms = prof_transpose_ms_;
  res.completed_steps = done_step;

  const auto m_fin = measure(static_cast<double>(done_step) * cfg_.dt, true);
  std::vector<double> fin_lams;
  double slin_sch = 0.0;
  compute_schmidt_spectrum(cfg_.schmidt_k, fin_lams, res.final_s_vn, slin_sch);
  res.final_k_eff = (m_fin.purity > 1e-15) ? (1.0 / m_fin.purity) : 1.0;
  if (sample_every > 0 && !res.trace.empty() &&
      std::abs(res.trace.back().t - static_cast<double>(done_step) * cfg_.dt) < 1e-12) {
    res.trace.back().s_vn = res.final_s_vn;
  }
  res.final_norm = m_fin.norm;
  res.final_energy = field_free_energy();
  res.final_exch_residual = m_fin.exch_residual;
  res.max_unitarity_drift = std::max(max_drift, std::abs(1.0 - res.final_norm));
  res.final_s_lin = m_fin.s_lin;
  res.final_p_bb = m_fin.p_bb;
  res.final_p_bi = m_fin.p_bi;
  res.final_p_ii = m_fin.p_ii;

  if (!cfg_.save_ckpt_path.empty() && !res.stopped_early) {
    CheckpointMeta meta;
    meta.completed_imag_steps = cfg_.imag_steps;
    meta.completed_real_steps = done_step;
    meta.current_time = static_cast<double>(done_step) * cfg_.dt;
    meta.imag_final_energy = imag_energy_for_ckpt;
    meta.max_unitarity_drift = res.max_unitarity_drift;
    meta.has_phi0 = !phi0_.empty();
    save_checkpoint(cfg_.save_ckpt_path, meta);
  }

  return res;
}

void Qprop2eSolver::diff_against(const Qprop2eSolver& other, double& max_abs,
                                 double& l2_rel) const {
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
  comm_.allreduce_max(&max_abs, 1);
  double nd[2] = {num, den};
  comm_.allreduce_sum(nd, 2);
  l2_rel = (nd[1] > 0.0) ? std::sqrt(nd[0] / nd[1]) : std::sqrt(nd[0]);
}

void Qprop2eSolver::diff_against_full_reference(const Qprop2eSolver& full_ref,
                                                double& max_abs,
                                                double& l2_rel) const {
  const std::size_t Nr = cfg_.Nr;
  const std::size_t n_chan = channels_.size();
  if (full_ref.num_channels() != n_chan || full_ref.data().size() != n_chan * Nr * Nr) {
    throw std::invalid_argument("Reference solver must be full single-rank wavefunction");
  }
  max_abs = 0.0;
  double num = 0.0, den = 0.0;
  const std::size_t loc_stride = local_Nr_ * Nr;
  const std::size_t ref_stride = Nr * Nr;
  for (std::size_t a = 0; a < n_chan; ++a) {
    for (std::size_t u1 = 0; u1 < local_Nr_; ++u1) {
      const cplx* ploc = &phi_[a * loc_stride + u1 * Nr];
      const cplx* pref = &full_ref.data()[a * ref_stride + (i1_start_ + u1) * Nr];
      for (std::size_t i2 = 0; i2 < Nr; ++i2) {
        const double d = std::abs(ploc[i2] - pref[i2]);
        if (d > max_abs) max_abs = d;
        num += d * d;
        den += std::norm(pref[i2]);
      }
    }
  }
  comm_.allreduce_max(&max_abs, 1);
  double nd[2] = {num, den};
  comm_.allreduce_sum(nd, 2);
  l2_rel = (nd[1] > 0.0) ? std::sqrt(nd[0] / nd[1]) : std::sqrt(nd[0]);
}

} // namespace lineshine
