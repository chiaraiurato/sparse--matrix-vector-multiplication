#include <cuda_runtime.h>
#include <stdio.h>


/**
 * Naive matrix-multivector product.
 *
 * Each thread computes one element of Y.
 * - Use Global Memory Access
 *
 */
__global__ void matmul_naive(const float *A, const float *X, float *Y,
                              int mb, int nb, int k)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < mb && col < k) {
        float sum = 0.0f;
        for (int l = 0; l < nb; ++l) {
            sum += A[row * nb + l] * X[l * k + col];
        }
        Y[row * k + col] = sum;
    }
}