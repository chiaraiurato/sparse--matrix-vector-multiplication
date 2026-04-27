# Dense Matrix-MultiVector Multiplication

This is the final project for the Parallel Computing Systems and Applications course
(MSc Computer Engineering, University of Rome Tor Vergata, May 2026).

## Project Overview

This project implements dense matrix-multivector multiplication ($Y = A \times X$)
using a hybrid MPI + CUDA architecture.

- **MPI** is used to distribute data and perform the reduction of results among processes.
- **CUDA** is used to compute the local multiplication on the device of each process.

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

Kernel modes:

- MODE=0: naive kernel
- MODE=1: naive optimized kernel
- MODE=2: row-wise kernel
- MODE=3: tiled kernel
- MODE=4: transposed tiled kernel
- MODE=5: texture memory kernel
- MODE=6: small-k optimized kernel

If you want to run a single run then from the build directory:

```bash
mpirun -np 4 ./main_mpi M N k output.csv MODE VALIDATION PRINT
```
