# sparse-matrix-vector-multiplication

## How to compile

```
module load mpi
```

Then move into the directory 'build'
```
cmake ..
```

```
make 
```

```
MODE=0 ./run_bench  to run with transpose vector 
MODE=1 ./run_bench  to run with texture mamory  
```