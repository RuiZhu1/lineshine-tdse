CXX ?= g++
MPICXX ?= mpicxx
CXXFLAGS ?= -std=c++17 -O3 -march=native -fcx-limited-range -fopenmp -Wall -Wextra -Iinclude

.PHONY: all clean mpi

all: bin/qprop1e bin/qprop2e bin/tdse2e_1d1d bin/tdse1e_qed

bin/qprop1e: src/qprop1e_core.cpp src/main_1e.cpp include/qprop1e.hpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/qprop1e_core.cpp src/main_1e.cpp -o $@ -lm

bin/qprop2e: src/qprop2e_core.cpp src/main_2e.cpp include/qprop2e.hpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/qprop2e_core.cpp src/main_2e.cpp -o $@ -lm

bin/tdse2e_1d1d: src/tdse2e_1d1d.cpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/tdse2e_1d1d.cpp -o $@ -lm

bin/tdse1e_qed: src/tdse1e_qed.cpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) src/tdse1e_qed.cpp -o $@ -lm

mpi: bin/qprop1e_mpi bin/qprop2e_mpi

bin/qprop1e_mpi: src/qprop1e_core.cpp src/main_1e.cpp include/qprop1e.hpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI src/qprop1e_core.cpp src/main_1e.cpp -o $@ -lm

bin/qprop2e_mpi: src/qprop2e_core.cpp src/main_2e.cpp include/qprop2e.hpp include/numerov_linalg.hpp
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) -DUSE_MPI src/qprop2e_core.cpp src/main_2e.cpp -o $@ -lm

clean:
	rm -rf bin/*.o bin/qprop1e bin/qprop2e bin/tdse2e_1d1d bin/tdse1e_qed bin/qprop1e_mpi bin/qprop2e_mpi
