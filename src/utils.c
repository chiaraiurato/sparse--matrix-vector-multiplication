// utils.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double compute_gflops_dense(double duration, int M, int N, int k) {
      if (duration <= 0) return 0;
      return (2.0 * M * N * k) / (duration * 1e9);
}

void log_prog_usage(const char *prog) {
      fprintf(stderr, "Usage: %s <M> <N> <k> <log_path>\n", prog);
}