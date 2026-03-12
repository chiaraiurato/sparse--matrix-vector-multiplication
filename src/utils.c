// utils.c
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double compute_gflops_dense(double duration, int M, int N, int k) {
    if (duration <= 0) return 0;
    return (2.0 * M * N * k) / (duration * 1e9);
}

void log_prog_usage(const char *prog) {
    fprintf(stderr, "Usage: %s <M> <N> <k> <log_path>\n", prog);
}

/* Returns current wall-clock time in seconds */
double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}