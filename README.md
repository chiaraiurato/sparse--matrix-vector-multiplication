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
MODE=5 ./run_bench.sh  to run with texture memory (NOT YET IMPLEMENTED)
```