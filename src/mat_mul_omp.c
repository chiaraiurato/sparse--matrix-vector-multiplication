#include <omp.h>
#include "../lib/mat_mul_omp.h"
#include <stdlib.h>

/*
 * omp_mat_mul.c
 *
 * Dense matrix-multivector product C = A * B, parallelized with OpenMP.
 *
 * Loop structure:
 *   - outer loop over rows of A (i)  \
 *   - middle loop over columns of B (j) > fused with collapse(2) -> thread pool
 *   - inner loop over shared dimension N (l)  -> sequential reduction
 *
 * collapse(2) fuses the i and j loops into a single iteration space of
 * size M*k, which exposes more parallelism when either M or k is small
 * (e.g. k = 3, 6, 8 as required by the project spec).
 *
 * schedule(static) gives predictable, balanced load partitioning for
 * the uniform dense workload of a matrix multiply.
 *
 * The private accumulator `acc` avoids false sharing on C and lets
 * the compiler vectorize the inner loop over l freely.
 */

void omp_matmul(const float *A, const float *B, float *C,
                int M, int N, int k)
{
    /*
     * Trasponi B da (N x k) a Bt (k x N).
     * Prima:  B[l * k + j]  -> stride k tra elementi dello stesso j (lento)
     * Dopo: Bt[j * N + l]  -> accesso sequenziale nel loop interno (veloce)
     */
    float *Bt = (float *)malloc((size_t)k * N * sizeof(float));
    for (int j = 0; j < k; j++)
        for (int l = 0; l < N; l++)
            Bt[j * N + l] = B[l * k + j];

    #pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < k; j++) {
            float acc = 0.0f;

            const float *a_row  = A  + i * N; 
            const float *bt_row = Bt + j * N; 

            for (int l = 0; l < N; l++)
                acc += a_row[l] * bt_row[l];
            C[i * k + j] = acc;
        }
    }
    free(Bt);
}