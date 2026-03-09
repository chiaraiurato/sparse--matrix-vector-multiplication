//main.c

#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../lib/err.h"
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/serial.h"

#define NUM_INVOCATIONS 10

int main(int argc, char **argv) {

      if (argc < 4) {
        log_prog_usage(argv[0]);
        return EXIT_FAILURE;
      }

      int M = atoi(argv[1]);
      int N = atoi(argv[2]);
      int k = atoi(argv[3]);

      // Allocate dense matrix A (M x N) 
      double *A = (double *)malloc(M * N * sizeof(double));
      
      // Allocate multivector X (N x k) and Y (M x k)
      double *X = (double *)malloc(N * k * sizeof(double));
      double *Y = (double *)calloc(M * k, sizeof(double)); 

      // We choose a fixed seed for reproducibility of the benchmark results
      srand(42);
      for (int i = 0; i < M * N; i++) {
            A[i] = (double)rand() / RAND_MAX;
      }
      for (int i = 0; i < N * k; i++) {
            X[i] = (double)rand() / RAND_MAX;
      }

      // Serial implementation
      Bench res;
      double start_t = now(); 

      for (int i = 0; i < NUM_INVOCATIONS; i++) {
            matmul_serial(A, X, Y, M, N, k);
      }

      double end_t = now();
      
      // Compute average duration per invocation
      res.duration = (end_t - start_t) / NUM_INVOCATIONS;
      // Compute GFLOPS
      res.gflops = compute_gflops_dense(res.duration, M, N, k);

      LOG_INFO("M=%d, N=%d, k=%d -> Avg Time: %f, GFLOPS: %f", M, N, k, res.duration, res.gflops);

      log_dense_benchmark("RandomMatrix", M, N, k, res.duration, res.gflops);

      // Cleanup
      free(A);
      free(X);
      free(Y);
      logger_close();

      return EXIT_SUCCESS;
}