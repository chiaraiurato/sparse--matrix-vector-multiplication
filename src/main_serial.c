#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include "../lib/err.h"
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/matrix.h"

/**
 * This functions implements a serial matrix-multivector multiplication where:
 * A: matrix M x N (stored row-major)
 * X: multivector N x k (stored row-major)
 * Y: multivector M x k (stored row-major)
 */
void matmul_serial(float *A, float *X, float *Y, int M, int N, int k) {

    // Compute Y = A * X
    for (int i = 0; i < M; i++) {         // For each row of A
        for (int j = 0; j < k; j++) {     // For each column of X 
            float sum = 0.0;
            for (int l = 0; l < N; l++) {
                // A[i][l] * X[l][j]
                sum += A[i * N + l] * X[l * k + j];
            }
            Y[i * k + j] = sum; 
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 5) {
        log_prog_usage(argv[0]);
        return EXIT_FAILURE;
    }

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int k = atoi(argv[3]);
    const char *log_path = argv[4];

    if (logger_init(log_path) != 0) {
        fprintf(stderr, "ERROR: could not open log file '%s'\n", log_path);
        return EXIT_FAILURE;
    }

    bool is_square;

    is_square = (N==k && k==M) ? true : false;

    // Allocate and fill matrices
    float *A = generate_matrix(M, N);
    float *X = generate_matrix(N, k);
    float *Y = generate_matrix_zero(M, k);

    if (!A || !X || !Y) {
        free(A); free(X); free(Y);
        return EXIT_FAILURE;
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
    log_benchmark("Serial", M, N, k, 0.0, 0.0, res.duration, res.duration, res.gflops);

    // Cleanup
    free(A);
    free(X);
    free(Y);
    logger_close();
    return EXIT_SUCCESS;
}