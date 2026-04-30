#pragma GCC optimize ("unroll-loops")
#include <omp.h>

#define TILE_I 64
#define TILE_L 64

void matmul_openmp_opt(const float *A, const float *X, float *Y,
                       int mb, int nb, int k)
{
    // 20 thread = i tuoi 20 core fisici (no hyperthreading per calcoli FP)
    omp_set_num_threads(20);

    // Parallelizza SOLO sul loop delle righe di A
    // Ogni thread lavora su righe diverse di Y → nessun conflitto  S
    #pragma omp parallel for schedule(static)
    for (int i0 = 0; i0 < mb; i0 += TILE_I) {
        int i_max = (i0 + TILE_I < mb) ? i0 + TILE_I : mb;

        // Tiling su nb: tiene il blocco di A in L1 (64×64×4B = 16 KB)
        for (int l0 = 0; l0 < nb; l0 += TILE_L) {
            int l_max = (l0 + TILE_L < nb) ? l0 + TILE_L : nb;

            for (int i = i0; i < i_max; i++) {
                for (int l = l0; l < l_max; l++) {
                    float a_val = A[i * nb + l];
                    // Loop j su tutta la riga: GCC con -march=cascadelake
                    // lo vettorizza con AVX-512 (16 float per ciclo)
                    for (int j = 0; j < k; j++) {
                        Y[i * k + j] += a_val * X[l * k + j];
                    }
                }
            }
        }
    }
}