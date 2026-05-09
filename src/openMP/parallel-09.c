#include <omp.h>

#define UNROLL_I 8

/**
 * Optimized OpenMP implementation that uses deep unrolling and SIMD pragmas.
 */
void matmul_openmp_register(const float *A, const float *X, float *Y,
                       int mb, int nb, int k)
{
    #pragma omp parallel
    {
        #pragma omp for schedule(static)
        for (int i = 0; i <= mb - UNROLL_I; i += UNROLL_I) {
            for (int l = 0; l < nb; l++) {
                // Here we unroll the i-loop by a factor of 8
                float a0 = A[(i + 0) * nb + l];
                float a1 = A[(i + 1) * nb + l];
                float a2 = A[(i + 2) * nb + l];
                float a3 = A[(i + 3) * nb + l];
                float a4 = A[(i + 4) * nb + l];
                float a5 = A[(i + 5) * nb + l];
                float a6 = A[(i + 6) * nb + l];
                float a7 = A[(i + 7) * nb + l];

                #pragma omp simd
                for (int j = 0; j < k; j++) {
                    float x_val = X[l * k + j];
                    Y[(i + 0) * k + j] += a0 * x_val;
                    Y[(i + 1) * k + j] += a1 * x_val;
                    Y[(i + 2) * k + j] += a2 * x_val;
                    Y[(i + 3) * k + j] += a3 * x_val;
                    Y[(i + 4) * k + j] += a4 * x_val;
                    Y[(i + 5) * k + j] += a5 * x_val;
                    Y[(i + 6) * k + j] += a6 * x_val;
                    Y[(i + 7) * k + j] += a7 * x_val;
                }
            }
        }

        #pragma omp for schedule(static) nowait
        for (int i = (mb - (mb % UNROLL_I)); i < mb; i++) {
            for (int l = 0; l < nb; l++) {
                float a_val = A[i * nb + l];
                #pragma omp simd
                for (int j = 0; j < k; j++) {
                    Y[i * k + j] += a_val * X[l * k + j];
                }
            }
        }
    }
}
