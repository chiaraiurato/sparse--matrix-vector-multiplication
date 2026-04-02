#ifndef OMP_MAT_MUL_H
#define OMP_MAT_MUL_H

/**
 * omp_mat_mul.h
 *
 * CPU-only dense matrix-multivector product parallelized with OpenMP.
 * Drop-in replacement for the CUDA kernel for mode=2 benchmarks.
 */

/**
 * Computes C = A * B using OpenMP parallelization (CPU only).
 *
 * A : row-major matrix of shape (M x N)
 * B : row-major matrix of shape (N x k)
 * C : row-major output matrix of shape (M x k), must be pre-zeroed by caller
 * M, N, k : matrix dimensions
 */
void omp_matmul(const float *A, const float *B, float *C,
                int M, int N, int k);

#endif /* OMP_MAT_MUL_H */