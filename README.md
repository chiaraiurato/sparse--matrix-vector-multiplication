# Dense Matrix-MultiVector Multiplication

This is the final project for the Parallel Computing Systems and Applications course
(MSc Computer Engineering, University of Rome Tor Vergata, May 2026).

## Project Overview

This project implements dense matrix-multivector multiplication ($Y = A \times X$)
using a hybrid MPI + X architecture, where the X layer is implemented and evaluated
with CUDA and OpenMP.

- **MPI** is used to distribute data and perform the reduction of results among processes.
- **CUDA** is used to compute the local multiplication on the device of each process.
- **OpenMP** is used to parallelize local CPU-side multiplication with shared-memory threads.

The parallel strategy uses a 2D Cartesian MPI process grid to decompose matrix
$A$ into local blocks. Each MPI rank processes its local sub-matrix,
exchanges the required multivector slices, and contributes to the final global
reduction of the results.

## Build

Load required modules:

```bash
module load mpi
module load cuda
```

From the build directory:

```bash
cmake ..
make
```

## Benchmark

Run benchmark experiments with:

```bash
MODE=<id> ./run_bench.sh
```

Local matrix multiplication modes:

- MODE=0: naive kernel
- MODE=1: naive optimized kernel
- MODE=2: row-wise kernel
- MODE=3: tiled kernel
- MODE=4: texture memory kernel
- MODE=5: small-k optimized kernel
- MODE=6: register tiling kernel
- MODE=7: simple openmp
- MODE=8: tiled openmp
- MODE=9: register openmp

If you want to run a single run from the build directory:

```bash
mpirun -np <nprocs> ./main_mpi <M> <N> <k> <P> <Q> <log_path> [mode] [validate] [debug_mode]
```

where:
- `nprocs` is the number of MPI processes
- `M` and `N` are the dimensions of matrix `A` (`M` rows and `N` columns)
- `k` is the number of columns in the multivector `X`
- `P` and `Q` are the dimensions of the 2D process grid, with `P * Q = nprocs`
- `log_path` is the path to the CSV log file
- `validate` enables the check against the serial reference when set to `1`
- `debug_mode` prints local matrices after scatter and product when set to `1`