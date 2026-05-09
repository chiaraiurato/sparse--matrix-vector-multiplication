#pragma GCC optimize ("unroll-loops")
#include <omp.h>

#define TILE_I 64
#define TILE_L 64

/**
 * Optimized OpenMP implementation that uses tiling.
 */
void matmul_openmp_opt(const float *A, const float *X, float *Y,
                       int mb, int nb, int k)
{
    omp_set_num_threads(5);

    #pragma omp parallel for schedule(static)
    for (int i0 = 0; i0 < mb; i0 += TILE_I) {
        int i_max = (i0 + TILE_I < mb) ? i0 + TILE_I : mb;

        for (int l0 = 0; l0 < nb; l0 += TILE_L) {
            int l_max = (l0 + TILE_L < nb) ? l0 + TILE_L : nb;

            for (int i = i0; i < i_max; i++) {
                for (int l = l0; l < l_max; l++) {
                    float a_val = A[i * nb + l];
                    #pragma omp simd
                    for (int j = 0; j < k; j++) {
                        Y[i * k + j] += a_val * X[l * k + j];
                    }
                }
            }
        }
    }
}