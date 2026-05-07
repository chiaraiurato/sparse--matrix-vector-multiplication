#!/bin/bash

set -e

BIN_MPI="./build/main_mpi"
NP=${NP:-4}
P=${P:-2}
Q=${Q:-2}
VALIDATION_LOG="plot/validation_results.csv"
VALIDATE_FLAG=1        # this activates validation mode in the executable    
DEBUG_MODE=0
TIMEOUT_VAL=300
BASE_SIZES="512 1024 2048 4096 8192"
K_VALUES="3 6 8 20 32"
MODES="0 1 2 3 4 5 6"

mkdir -p plot
echo "Mode,M,N,K,Result,RelError" > "$VALIDATION_LOG"

echo "-------------------------------------------------------"
echo " BEGIN VALIDATION (NP=$NP)"
echo "-------------------------------------------------------"

for mode in $MODES; do
    echo "Testing Mode: $mode"
    for BASE in $BASE_SIZES; do
        for K in $K_VALUES; do
            # Definiamo le geometrie
            geos=("$BASE $BASE" "$((3 * BASE)) $BASE" "$BASE $((2 * BASE))")
            
            for g in "${geos[@]}"; do
                M=$(echo $g | cut -d' ' -f1)
                N=$(echo $g | cut -d' ' -f2)
                
                printf "Exec: Mode=%s M=%-5d N=%-5d K=%-2d | " "$mode" "$M" "$N" "$K"
                
                set +e
                output=$(timeout $TIMEOUT_VAL mpirun -np $NP $BIN_MPI $M $N $K $P $Q "plot/tmp_val.csv" $mode $VALIDATE_FLAG $DEBUG_MODE 2>&1)
                exit_code=$?
                set -e
                
                if [ $exit_code -eq 124 ]; then
                    status="TIMEOUT"
                    rel_err="N/A"
                elif echo "$output" | grep -q "PASS"; then
                    status="PASS"
                    rel_err=$(echo "$output" | grep "rel_err" | sed -E 's/.*rel_err=([^ ]*).*/\1/')
                else
                    status="FAIL"
                    rel_err=$(echo "$output" | grep "rel_err" | sed -E 's/.*rel_err=([^ ]*).*/\1/' || echo "N/A")
                fi
                
                echo "$status (err: $rel_err)"
                echo "$mode,$M,$N,$K,$status,$rel_err" >> "$VALIDATION_LOG"
            done
        done
    done
done

rm -f plot/tmp_val.csv
echo "-------------------------------------------------------"
echo "Validation completed. Results in: $VALIDATION_LOG"