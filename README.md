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
MODE=0 ./run_bench.sh  to run with kernel row-wise 
MODE=1 ./run_bench.sh  to run with kernel tiled 
```