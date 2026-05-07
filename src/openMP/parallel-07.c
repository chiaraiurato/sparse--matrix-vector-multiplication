#include <omp.h>

/**
 * Simple OpenMP implementation of local matrix-vector multiplication.
 */
void matmul_openmp(const float *A, const float *X, float *Y, int mb, int nb, int k) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < mb; i++) {
        for (int j = 0; j < k; j++) {
            float sum = 0.0f;
            for (int l = 0; l < nb; l++) {
                sum += A[i * nb + l] * X[l * k + j];
            }
            Y[i * k + j] = sum;
        }
    }
}