// logger.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../lib/err.h"
#include "../lib/logger.h"

static FILE *log_file = NULL;

/**
 * Opens the log file at log_path in append mode and writes the CSV header
 * if the file is empty or does not yet exist.
 * Returns 0 on success, -1 if the file cannot be opened.
 */
int logger_init(const char *log_path) {
    if (log_file) return 0;

    // Write the header only when creating a new or empty file
    int write_header = 1;
    FILE *check = fopen(log_path, "r");
    if (check) {
        fseek(check, 0, SEEK_END);
        if (ftell(check) > 0) write_header = 0;
        fclose(check);
    }

    log_file = fopen(log_path, "a");
    if (!log_file) return -1;

    if (write_header) {
        fprintf(log_file, "benchmark,M,N,k,scatter_time,transfer_time,product_time,total_time,gflops\n");
        fflush(log_file);
    }

    return 0;
}

/**
 * Flushes and closes the log file.
 */
void logger_close(void) {
    if (log_file) {
        fflush(log_file);
        fclose(log_file);
        log_file = NULL;
    }
}

/**
 * Appends one benchmark row to the CSV log.
 *
 * For the serial implementation, pass 0.0 for scatter_time and transfer_time.
 * For the MPI-only implementation, pass 0.0 for transfer_time.
 * For the MPI+CUDA implementation, all fields are meaningful.
 *
 * name          : label for this run (e.g. "Serial", "MPI", "MPI+CUDA")
 * M, N, k       : matrix dimensions
 * scatter_time  : time spent in scatter/distribute (seconds)
 * transfer_time : time spent in H<->D transfers (seconds, CUDA only)
 * product_time  : time spent in the compute kernel only (seconds)
 * total_time    : scatter + transfer + product (seconds)
 * gflops        : computed as 2*M*N*k / product_time / 1e9
 */
void log_benchmark(const char *name, int M, int N, int k,
                   double scatter_time, double transfer_time,
                   double product_time, double total_time,
                   double gflops) {
    if (!log_file) return;
    fprintf(log_file, "%s,%d,%d,%d,%f,%f,%f,%f,%f\n",
            name, M, N, k,
            scatter_time, transfer_time,
            product_time, total_time,
            gflops);
    fflush(log_file);
}