#include <stdlib.h>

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