#!/bin/bash

SERIAL_FILE="plot/test_serial.csv"

if [ ! -f "$SERIAL_FILE" ]; then
    echo "Error: $SERIAL_FILE not found!"
    exit 1
fi

echo "Init speedup modification..."

for FILE in plot/test_*.csv; do
    if [ "$FILE" == "$SERIAL_FILE" ] || [ "$FILE" == "plot/validation_results.csv" ]; then
        continue
    fi

    echo "Updating: $FILE"
    TMP_FILE="${FILE}.tmp"
    HEADER=$(head -n 1 "$FILE")

    if [[ "$HEADER" != *"speedup"* ]]; then
        NEW_HEADER="${HEADER},speedup"
    else
        NEW_HEADER="$HEADER"
    fi

    echo "$NEW_HEADER" > "$TMP_FILE"

    tail -n +2 "$FILE" | while IFS=',' read -r BENCH M N K SCAT TRANS PROD TOTAL GFLOPS REST || [ -n "$BENCH" ]; do
        T_SERIAL=$(awk -F',' -v m="$M" -v n="$N" -v k_val="$K" \
            '$2==m && $3==n && $4==k_val {print $7}' "$SERIAL_FILE" | head -n 1)

        if [ -n "$T_SERIAL" ] && (( $(echo "$PROD > 0" | bc -l) )); then
            SPEEDUP=$(echo "scale=4; $T_SERIAL / $PROD" | bc -l)
        else
            SPEEDUP="N/A"
        fi

        echo "${BENCH},${M},${N},${K},${SCAT},${TRANS},${PROD},${TOTAL},${GFLOPS},${SPEEDUP}" >> "$TMP_FILE"
    done

    mv "$TMP_FILE" "$FILE"
done

echo "Update completed."