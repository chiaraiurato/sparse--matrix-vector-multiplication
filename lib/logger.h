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
 * Logs one Dense Matrix-Multivector benchmark line:
 * matrix_name, M, N, k, avg_duration, gflops
 */
void log_dense_benchmark(const char* name, int M, int N, int k, double avg_time, double gflops);

#endif // LOGGER_H