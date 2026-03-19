#ifndef LOGGER_H
#define LOGGER_H
#include "../lib/utils.h"

/**
 * Opens (or creates) the CSV log at `log_path` and writes the header row.
 * Returns 0 on success, non-zero on failure.
 */
int logger_init(const char *log_path);

/** Flushes and closes the log file. */
void logger_close(void);

/**
 * Logs one Matrix-Multivector benchmark line:
 * Benchmark type, M, N, k,scatter_time, transfer_time, product_time, total_time, gflops
 */
void log_benchmark(const char *name, int M, int N, int k,
                   double scatter_time, double transfer_time,
                   double product_time, double total_time,
                   double gflops);

#endif // LOGGER_H