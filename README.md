# sparse-matrix-vector-multiplication

## How to compile

```
module load mpi
module load cuda
```

Then move into the directory 'build'
```
cmake ..
```

```
make 
```

```
MODE=0 ./run_bench.sh  to run with naive kernel
MODE=1 ./run_bench.sh  to run with naive optimized kernel 
MODE=2 ./run_bench.sh  to run with row-wise kernel 
MODE=3 ./run_bench.sh  to run with tiled kernel 
MODE=4 ./run_bench.sh  to run with transposed tiled kernel 
MODE=5 ./run_bench.sh  to run with texture memory
```

## How to validate the code in build directory 
mpirun -np 4 ./main_mpi 4 4 3 risultati.csv MODE VALIDATION PRINT 

field VALIDATION and the field PRINT can be 0 or 1 