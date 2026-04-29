#include <omp.h>

/**
 * Calcola il prodotto locale Y = A * X usando OpenMP sulla CPU.
 * A: mb x nb
 * X: nb x k
 * Y: mb x k
 */
void matmul_openmp(const float *A, const float *X, float *Y, int mb, int nb, int k) {
    // Usiamo collapse(2) per parallelizzare sia le righe di A che le colonne di X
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