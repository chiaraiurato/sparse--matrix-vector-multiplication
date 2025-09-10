#!/bin/sh
# run_bench.sh

# make sure logs dir exists
mkdir -p logs

for matrix in matrix/*.mtx; do
    [ -e "$matrix" ] || continue   # skip if no match
    base=$(basename "$matrix" .mtx)
    log="logs/${base}.log"
    echo "Running on $matrix -> $log"
    ./main "$matrix" "$log"
done
