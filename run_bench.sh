#!/bin/sh
# run_bench.sh

# make sure logs dir exists
mkdir -p logs

log="logs/test.csv"
echo "Running Dense Matrix-Vector Multiplication -> $log"
./build/parallel-matrix-vector-multiplication  2 2 3 "$log"
