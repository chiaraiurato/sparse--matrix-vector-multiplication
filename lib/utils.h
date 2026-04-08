#ifndef UTILS_H
#define UTILS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#define MAX_PATH 256
#define NUM_INVOCATIONS 10

typedef struct benchmark_result {
      double duration; // in seconds
      double transfer_time; // CUDA transfer time device to host 
      double product_time; // CUDA product time 
      double scatter_time; // MPI scatter time 
      double gather_time; // MPI gather time 
      double total_time;
      double gflops;
} Bench;

#define LOG_WARN(fmt, ...)                                                     \
      do {                                                                     \
            fprintf(stdout, "[WARN ] %s:%d: " fmt "\n", __FILE__, __LINE__,    \
                    ##__VA_ARGS__);                                            \
      } while (0)

#define LOG_INFO(fmt, ...)                                                     \
      do {                                                                     \
            fprintf(stdout, "[INFO ] %s:%d: " fmt "\n", __FILE__, __LINE__,    \
                    ##__VA_ARGS__);                                            \
      } while (0)

void log_prog_usage(const char *prog);

double now(void);

double compute_gflops_dense(double duration, int M, int N, int k);

void print_matrix(const char *name, const float *mat, int rows, int cols);
void print_assignment(const float *A, const float *X, const float *Y, int M, int N, int k);

#endif // UTILS_H