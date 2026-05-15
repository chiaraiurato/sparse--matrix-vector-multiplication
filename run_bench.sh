#!/bin/sh

set -e

mkdir -p logs
BIN_MPI="./build/main_mpi"
BIN_SERIAL="./build/main_serial"
NP=${NP:-4}
P=${P:-2}
Q=${Q:-2}
TIMEOUT=${TIMEOUT:-300}

run_mode(){
    local m="$1"
    if [ "$m" = "serial" ]; then
        log="plot/test_serial.csv"
        current_bin=$BIN_SERIAL
    else
        case "$m" in 
            "0") log="plot/test_naive_p${NP}.csv" ;;
            "1") log="plot/test_optimized_naive_p${NP}.csv" ;;
            "2") log="plot/test_rowwise_p${NP}.csv" ;;
            "3") log="plot/test_tiled_p${NP}.csv" ;;
            "4") log="plot/test_texture_p${NP}.csv" ;;
            "5") log="plot/test_smallk_p${NP}.csv" ;;
            "6") log="plot/test_register_tiled_p${NP}.csv" ;; 
            "7") log="plot/test_openmp_p${NP}.csv" ;;
            "8") log="plot/test_openmp_opt_p${NP}.csv" ;;
            "9") log="plot/test_openmp_loop_p${NP}.csv" ;;
            *) echo "Invalid mode $m."; exit 1 ;;
        esac
        current_bin=$BIN_MPI    
    fi
    echo "" 
    echo "----------------------------------------"
    echo "Mode $m | NP=$NP | log -> $log"
    echo "----------------------------------------"


# Clear previous results
rm -f "$log"

# Base sizes
BASE_SIZES="512 1024 2048 4096 8192"
K_VALUES="3 6 8 20 32 64 128"
echo "Running Dense Matrix-Multivector Multiplication benchmarks with $NP process -> $log"

for BASE in $BASE_SIZES; do
    for K in $K_VALUES; do

        # Case 1: M = N (square)
        M=$BASE; N=$BASE
        execute_cmd $M $N $K $log $m

        # Case 2: M = 3*N  (tall matrix)
        N=$BASE; M=$((3 * BASE))
        execute_cmd $M $N $K $log $m

        # Case 3: N = 2*M  (wide matrix)
        M=$BASE; N=$((2 * BASE))
        execute_cmd $M $N $K $log $m


    done
done

echo "Done. Results written to $log"
}

execute_cmd() {
    local M=$1; local N=$2; local K=$3; local log=$4; local m=$5
    
    echo "  Executing: M=$M N=$N k=$K"
    
    if [ "$m" = "serial" ]; then
        timeout $TIMEOUT $BIN_SERIAL $M $N $K "$log" || echo "  TIMEOUT/ERROR: Serial M=$M N=$N"
    else
        timeout $TIMEOUT mpirun -np $NP $BIN_MPI $M $N $K $P $Q "$log" $m || echo "  TIMEOUT/ERROR: MPI Mode $m M=$M N=$N"
    fi
}

mode_label() {
    case "$1" in
        "serial") echo "SERIAL" ;;
        0) echo "MPI + CUDA (naive)" ;;
        1) echo "MPI + CUDA (optimized naive)" ;;
        2) echo "MPI + CUDA (row-wise)" ;;
        3) echo "MPI + CUDA (tiled)" ;;
        4) echo "MPI + CUDA (texture memory)" ;;
        5) echo "MPI + CUDA (small k optimized)" ;;
        6) echo "MPI + CUDA (register tiled)" ;;
        7) echo "MPI + OpenMP";; 
        8) echo "MPI + OpenMP (optimized)";;
        9) echo "MPI + OpenMP (loop-unrolling)";;
        *) echo "unknown"                        ;;
    esac
}


case "$MODE" in
    serial|s|S) run_mode "serial" ;;
    0|1|2|3|4|5|6|7|8|9) run_mode "$MODE" ;;
    *)
        echo "Use: MODE=<mode> [NP=<n>] [TIMEOUT=<s>] $0"
        echo "  MODE available:"
        echo "    serial = Serial implementation"
        echo "    0      = MPI + CUDA naive"
        echo "    1      = MPI + CUDA optimized naive"
        echo "    2      = MPI + CUDA row-wise"
        echo "    3      = MPI + CUDA tiled"
        echo "    4      = MPI + CUDA texture memory"
        echo "    5      = MPI + CUDA small k optimized"
        echo "    6      = MPI + CUDA register tiled"
        echo "    7      = MPI + OpenMP naive"
        echo "    8      = MPI + OpenMP optimized"
        echo "    9      = MPI + OpenMP (loop-unrolling)"
        exit 1
        ;;
esac