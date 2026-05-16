#!/bin/bash

set -e

BIN_MPI="./build/main_mpi"
NP=6
TIMEOUT=120  

# MODES="7 8 9" 

# GRIDS="1,6 2,3 3,2 6,1"

# SCENARIOS="Tall,49152,16384,32 Wide,16384,32768,32 Square,16384,16384,32"

# MASTER_LOG="plot/grid_analysis_np6_omp2.csv"


MODES="1 2 3 4 5 6" 

GRIDS="1,6 2,3 3,2 6,1"

SCENARIOS="Tall,49152,16384,32 Wide,16384,32768,32 Square,16384,16384,32"

MASTER_LOG="plot/grid_analysis_np6_cuda.csv"


echo "benchmark,M,N,k,scatter_time,transfer_time,product_time,total_time,gflops,P,Q,shape" > "$MASTER_LOG"

echo "--- Begin MPI (NP=$NP) ---"

for mode in $MODES; do
    echo "Kernel Mode: $mode"
    
    for grid_conf in $GRIDS; do
        P=${grid_conf%,*}
        Q=${grid_conf#*,}
        
        echo "  Grid configuration: ${P}x${Q}"
        
        for scenario in $SCENARIOS; do
            NAME=$(echo $scenario | cut -d, -f1)
            M=$(echo $scenario | cut -d, -f2)
            N=$(echo $scenario | cut -d, -f3)
            K=$(echo $scenario | cut -d, -f4)
            
            TEMP_LOG="plot/temp_run.csv"
            rm -f "$TEMP_LOG"
            
            echo "    > Scenario: $NAME ($M x $N, K=$K)"
            
            set +e 
            timeout $TIMEOUT mpirun -np $NP --oversubscribe $BIN_MPI $M $N $K $P $Q "$TEMP_LOG" $mode 0 0
            EXIT_STATUS=$?
            set -e
            
            if [ $EXIT_STATUS -eq 0 ] && [ -f "$TEMP_LOG" ]; then
                tail -n +2 "$TEMP_LOG" | while read -r line; do
                    echo "${line},${P},${Q},${NAME}" >> "$MASTER_LOG"
                done
            else
                echo "      [ERRORE] Test failed"
            fi
        done
    done
done

rm -f plot/temp_run.csv
echo "----------------------------------------------------------"
echo "Analysis completed. Results saved in: $MASTER_LOG"