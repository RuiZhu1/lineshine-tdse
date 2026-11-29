#pragma once
// Self-contained multi-process Linux fork()+mmap() MPI-3 test harness for local verification
// of -DUSE_MPI code paths (qprop1e_mpi & qprop2e_mpi) when system OpenMPI/MPICH is absent.
// Launch with: MOCK_MPI_NP=4 ./bin/qprop2e_mpi_mock ...

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sched.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;
using MPI_Info = int;
using MPI_File = int;
using MPI_Offset = long long;

struct MPI_Status {
  int MPI_SOURCE = 0;
  int MPI_TAG = 0;
  int MPI_ERROR = 0;
};

constexpr MPI_Comm MPI_COMM_WORLD = 1;
constexpr MPI_Datatype MPI_BYTE = 1;
constexpr MPI_Datatype MPI_DOUBLE = 2;
constexpr MPI_Op MPI_SUM = 1;
constexpr MPI_Op MPI_MAX = 2;
constexpr MPI_Info MPI_INFO_NULL = 0;
constexpr int MPI_THREAD_FUNNELED = 1;
constexpr int MPI_SUCCESS = 0;
constexpr int MPI_PROC_NULL = -2;
#define MPI_IN_PLACE (reinterpret_cast<void*>(-1LL))
#define MPI_STATUS_IGNORE (reinterpret_cast<MPI_Status*>(0))

constexpr int MPI_MODE_RDONLY = 1;
constexpr int MPI_MODE_WRONLY = 2;
constexpr int MPI_MODE_CREATE = 4;

namespace mock_mpi_detail {

constexpr std::size_t kMaxRanks = 16;
constexpr std::size_t kArenaBytes = 32ULL * 1024ULL * 1024ULL; // 32 MiB shared staging

struct SharedState {
  std::atomic<int> arrived{0};
  std::atomic<std::uint64_t> gen{0};
  std::size_t slot_off[kMaxRanks];
  std::size_t slot_len[kMaxRanks];
  int send_dest[kMaxRanks];
  int send_tag[kMaxRanks];
  alignas(64) unsigned char arena[kArenaBytes];
};

struct StateHolder {
  SharedState* shm = nullptr;
  int rank = 0;
  int size = 1;
  bool initialized = false;
  std::vector<pid_t> children;
};

inline StateHolder& state() {
  static StateHolder s;
  return s;
}

inline std::size_t dtype_size(MPI_Datatype dt) {
  return (dt == MPI_DOUBLE) ? sizeof(double) : 1ULL;
}

inline void shm_barrier() {
  auto& st = state();
  if (st.size <= 1 || st.shm == nullptr) return;
  const std::uint64_t g = st.shm->gen.load(std::memory_order_acquire);
  if (st.shm->arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == st.size) {
    st.shm->arrived.store(0, std::memory_order_relaxed);
    st.shm->gen.fetch_add(1, std::memory_order_release);
  } else {
    while (st.shm->gen.load(std::memory_order_acquire) == g) {
      sched_yield();
    }
  }
}

} // namespace mock_mpi_detail

inline int MPI_Initialized(int* flag) {
  *flag = mock_mpi_detail::state().initialized ? 1 : 0;
  return MPI_SUCCESS;
}

inline int MPI_Init_thread(int*, char***, int, int* provided) {
  auto& st = mock_mpi_detail::state();
  if (provided) *provided = MPI_THREAD_FUNNELED;
  int np = 1;
  if (const char* env = std::getenv("MOCK_MPI_NP")) {
    np = std::atoi(env);
  }
  if (np < 1) np = 1;
  if (np > static_cast<int>(mock_mpi_detail::kMaxRanks)) {
    np = static_cast<int>(mock_mpi_detail::kMaxRanks);
  }
  st.size = np;
  st.rank = 0;
  st.initialized = true;
  if (np == 1) return MPI_SUCCESS;

  void* mem = mmap(nullptr, sizeof(mock_mpi_detail::SharedState),
                   PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) throw std::runtime_error("mmap failed in mock MPI_Init_thread");
  st.shm = new (mem) mock_mpi_detail::SharedState();

  for (int r = 1; r < np; ++r) {
    const pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed in mock MPI_Init_thread");
    if (pid == 0) {
      st.rank = r;
      st.children.clear();
      mock_mpi_detail::shm_barrier();
      return MPI_SUCCESS;
    }
    st.children.push_back(pid);
  }
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_Finalize() {
  auto& st = mock_mpi_detail::state();
  mock_mpi_detail::shm_barrier();
  st.initialized = false;
  if (st.size > 1) {
    if (st.rank > 0) {
      _exit(0);
    }
    int fail = 0;
    for (pid_t pid : st.children) {
      int status = 0;
      waitpid(pid, &status, 0);
      if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) fail = 1;
    }
    munmap(st.shm, sizeof(mock_mpi_detail::SharedState));
    st.shm = nullptr;
    if (fail) _exit(1);
  }
  return MPI_SUCCESS;
}

inline int MPI_Comm_rank(MPI_Comm, int* rank) {
  *rank = mock_mpi_detail::state().rank;
  return MPI_SUCCESS;
}

inline int MPI_Comm_size(MPI_Comm, int* size) {
  *size = mock_mpi_detail::state().size;
  return MPI_SUCCESS;
}

inline double MPI_Wtime() {
  using clk = std::chrono::steady_clock;
  static const auto t0 = clk::now();
  return std::chrono::duration<double>(clk::now() - t0).count();
}

inline int MPI_Barrier(MPI_Comm) {
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype, int root, MPI_Comm) {
  auto& st = mock_mpi_detail::state();
  const std::size_t total = static_cast<std::size_t>(count) * mock_mpi_detail::dtype_size(datatype);
  if (st.size <= 1 || total == 0) return MPI_SUCCESS;
  unsigned char* ptr = static_cast<unsigned char*>(buffer);
  std::size_t done = 0;
  while (done < total) {
    const std::size_t chunk = std::min(total - done, mock_mpi_detail::kArenaBytes);
    if (st.rank == root) {
      std::memcpy(st.shm->arena, ptr + done, chunk);
    }
    mock_mpi_detail::shm_barrier();
    if (st.rank != root) {
      std::memcpy(ptr + done, st.shm->arena, chunk);
    }
    mock_mpi_detail::shm_barrier();
    done += chunk;
  }
  return MPI_SUCCESS;
}

inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count,
                         MPI_Datatype datatype, MPI_Op op, MPI_Comm) {
  auto& st = mock_mpi_detail::state();
  if (count <= 0 || datatype != MPI_DOUBLE) return MPI_SUCCESS;
  const double* src = (sendbuf == MPI_IN_PLACE) ? static_cast<const double*>(recvbuf)
                                                : static_cast<const double*>(sendbuf);
  double* dst = static_cast<double*>(recvbuf);
  if (st.size <= 1) {
    if (src != dst) std::memcpy(dst, src, static_cast<std::size_t>(count) * sizeof(double));
    return MPI_SUCCESS;
  }
  double* arena_d = reinterpret_cast<double*>(st.shm->arena);
  const std::size_t max_per_rank =
      (mock_mpi_detail::kArenaBytes / sizeof(double)) / static_cast<std::size_t>(st.size);
  std::size_t done = 0;
  const std::size_t total = static_cast<std::size_t>(count);
  while (done < total) {
    const std::size_t chunk = std::min(total - done, max_per_rank);
    std::memcpy(&arena_d[static_cast<std::size_t>(st.rank) * chunk], src + done,
                chunk * sizeof(double));
    mock_mpi_detail::shm_barrier();
    for (std::size_t k = 0; k < chunk; ++k) {
      double val = arena_d[k];
      for (int r = 1; r < st.size; ++r) {
        const double v = arena_d[static_cast<std::size_t>(r) * chunk + k];
        if (op == MPI_SUM) val += v;
        else if (op == MPI_MAX && v > val) val = v;
      }
      dst[done + k] = val;
    }
    mock_mpi_detail::shm_barrier();
    done += chunk;
  }
  return MPI_SUCCESS;
}

inline int MPI_Sendrecv(const void* sendbuf, int sendcount, MPI_Datatype sendtype,
                        int dest, int sendtag, void* recvbuf, int recvcount,
                        MPI_Datatype recvtype, int source, int recvtag,
                        MPI_Comm, MPI_Status*) {
  auto& st = mock_mpi_detail::state();
  const std::size_t sbytes =
      (dest != MPI_PROC_NULL && sendcount > 0)
          ? static_cast<std::size_t>(sendcount) * mock_mpi_detail::dtype_size(sendtype)
          : 0;
  const std::size_t rbytes =
      (source != MPI_PROC_NULL && recvcount > 0)
          ? static_cast<std::size_t>(recvcount) * mock_mpi_detail::dtype_size(recvtype)
          : 0;
  const std::size_t slot_cap = mock_mpi_detail::kArenaBytes / static_cast<std::size_t>(st.size);
  if (sbytes > slot_cap || rbytes > slot_cap) {
    throw std::runtime_error("Mock MPI_Sendrecv message exceeds test slot capacity");
  }
  st.shm->send_dest[st.rank] = dest;
  st.shm->send_tag[st.rank] = sendtag;
  st.shm->slot_len[st.rank] = sbytes;
  if (sbytes > 0) {
    std::memcpy(&st.shm->arena[static_cast<std::size_t>(st.rank) * slot_cap], sendbuf, sbytes);
  }
  mock_mpi_detail::shm_barrier();
  if (source != MPI_PROC_NULL && rbytes > 0) {
    if (st.shm->send_dest[source] != st.rank || st.shm->send_tag[source] != recvtag) {
      throw std::runtime_error("Mock MPI_Sendrecv source/tag mismatch");
    }
    std::memcpy(recvbuf, &st.shm->arena[static_cast<std::size_t>(source) * slot_cap], rbytes);
  }
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_Alltoallv(const void* sendbuf, const int* sendcounts, const int* sdispls,
                         MPI_Datatype sendtype, void* recvbuf, const int* recvcounts,
                         const int* rdispls, MPI_Datatype recvtype, MPI_Comm) {
  auto& st = mock_mpi_detail::state();
  const std::size_t esz = mock_mpi_detail::dtype_size(sendtype);
  const std::size_t rsz = mock_mpi_detail::dtype_size(recvtype);
  const unsigned char* sp = static_cast<const unsigned char*>(sendbuf);
  unsigned char* rp = static_cast<unsigned char*>(recvbuf);
  if (st.size <= 1) {
    if (sendcounts[0] > 0 && sp + sdispls[0] * esz != rp + rdispls[0] * rsz) {
      std::memcpy(rp + static_cast<std::size_t>(rdispls[0]) * rsz,
                  sp + static_cast<std::size_t>(sdispls[0]) * esz,
                  static_cast<std::size_t>(sendcounts[0]) * esz);
    }
    return MPI_SUCCESS;
  }

  // Stage each source rank s one at a time through the 32 MiB shared arena
  for (int s = 0; s < st.size; ++s) {
    if (st.rank == s) {
      std::size_t off = 0;
      for (int d = 0; d < st.size; ++d) {
        const std::size_t nb = static_cast<std::size_t>(sendcounts[d]) * esz;
        st.shm->slot_off[d] = off;
        st.shm->slot_len[d] = nb;
        if (off + nb > mock_mpi_detail::kArenaBytes) {
          throw std::runtime_error("Mock MPI_Alltoallv exceeds 32 MiB test arena");
        }
        if (nb > 0) {
          std::memcpy(st.shm->arena + off,
                      sp + static_cast<std::size_t>(sdispls[d]) * esz, nb);
        }
        off += nb;
      }
    }
    mock_mpi_detail::shm_barrier();
    const std::size_t my_nb = static_cast<std::size_t>(recvcounts[s]) * rsz;
    if (my_nb > 0) {
      std::memcpy(rp + static_cast<std::size_t>(rdispls[s]) * rsz,
                  st.shm->arena + st.shm->slot_off[st.rank], my_nb);
    }
    mock_mpi_detail::shm_barrier();
  }
  return MPI_SUCCESS;
}

inline int MPI_File_open(MPI_Comm, const char* filename, int amode, MPI_Info, MPI_File* fh) {
  int flags = 0;
  if ((amode & MPI_MODE_WRONLY) && (amode & MPI_MODE_RDONLY)) flags = O_RDWR;
  else if (amode & MPI_MODE_WRONLY) flags = O_WRONLY;
  else flags = O_RDONLY;
  if (amode & MPI_MODE_CREATE) flags |= O_CREAT;

  if ((amode & MPI_MODE_CREATE) && mock_mpi_detail::state().rank == 0) {
    const int fd0 = ::open(filename, flags, 0644);
    if (fd0 < 0) return -1;
    ::close(fd0);
  }
  mock_mpi_detail::shm_barrier();
  const int fd = ::open(filename, flags & ~O_CREAT, 0644);
  if (fd < 0) return -1;
  *fh = fd;
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_File_write_at(MPI_File fh, MPI_Offset offset, const void* buf,
                             int count, MPI_Datatype datatype, MPI_Status*) {
  const std::size_t nb = static_cast<std::size_t>(count) * mock_mpi_detail::dtype_size(datatype);
  if (nb == 0) return MPI_SUCCESS;
  const ssize_t w = ::pwrite(fh, buf, nb, static_cast<off_t>(offset));
  return (w == static_cast<ssize_t>(nb)) ? MPI_SUCCESS : -1;
}

inline int MPI_File_write_at_all(MPI_File fh, MPI_Offset offset, const void* buf,
                                 int count, MPI_Datatype datatype, MPI_Status* status) {
  const int rc = MPI_File_write_at(fh, offset, buf, count, datatype, status);
  mock_mpi_detail::shm_barrier();
  return rc;
}

inline int MPI_File_read_at_all(MPI_File fh, MPI_Offset offset, void* buf,
                                int count, MPI_Datatype datatype, MPI_Status*) {
  const std::size_t nb = static_cast<std::size_t>(count) * mock_mpi_detail::dtype_size(datatype);
  if (nb > 0) {
    const ssize_t r = ::pread(fh, buf, nb, static_cast<off_t>(offset));
    if (r != static_cast<ssize_t>(nb)) return -1;
  }
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_File_sync(MPI_File fh) {
  mock_mpi_detail::shm_barrier();
  if (mock_mpi_detail::state().rank == 0) ::fsync(fh);
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}

inline int MPI_File_close(MPI_File* fh) {
  mock_mpi_detail::shm_barrier();
  if (*fh >= 0) ::close(*fh);
  *fh = -1;
  mock_mpi_detail::shm_barrier();
  return MPI_SUCCESS;
}
