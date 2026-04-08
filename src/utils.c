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


void print_matrix(const char *name, const float *mat, int rows, int cols) {
    printf("\n--- Matrix %s (%d x %d) ---\n", name, rows, cols);
    
    if (rows > 16 || cols > 16) {
        printf("  [Matrix too large to print fully, showing top-left 5x5]\n");
        int r_limit = (rows < 5) ? rows : 5;
        int c_limit = (cols < 5) ? cols : 5;
        for (int i = 0; i < r_limit; i++) {
            for (int j = 0; j < c_limit; j++) {
                printf("%7.2f ", mat[i * cols + j]);
            }
            printf("...\n");
        }
        return;
    }

    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%7.2f ", mat[i * cols + j]);
        }
        printf("\n");
    }
}

void print_assignment(const float *A, const float *X, const float *Y, 
                        int M, int N, int k) 
{
    printf("\n========================================");
    printf("\n    Matrix-Multivector Multiplication      ");
    printf("\n========================================\n");

    if (A) print_matrix("A", A, M, N);
    if (X) print_matrix("X", X, N, k);
    if (Y) print_matrix("Y ", Y, M, k);

    printf("\n========================================\n");
}