#ifndef SERIAL_H
#define SERIAL_H

#include <stdio.h>

/**
 * This functions implements a serial matrix-multivector multiplication where:
 * A: matrix M x N (stored row-major)
 * X: multivector N x k (stored row-major)
 * Y: multivector M x k (stored row-major)
 */

static inline void matmul_serial(const float *A, const float *X, float *Y, int M, int N, int k) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < k; j++) {
            float sum = 0.0;
            for (int l = 0; l < N; l++) {
                sum += A[i * N + l] * X[l * k + j];
            }
            Y[i * k + j] = sum; 
        }
    }
}

#endif  /* SERIAL_H */