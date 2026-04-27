#include <cuda_runtime.h>
#include <stdio.h>


/**
 * Optimized naive matrix-multivector product.
 *
 * Each thread computes one element of Y
 * - Use Coalesced Memory Access.
 *
 */
__global__ void matmul_naive_optimized(const float *A, const float *X, float *Y, 
                             int mb, int nb, int k)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < mb && col < k) {
        float sum = 0.0f;
        for (int l = 0; l < nb; ++l) {
            sum += A[row * nb + l] * X[l * k + col];
        }
        Y[row * k + col] = sum;
    }
}