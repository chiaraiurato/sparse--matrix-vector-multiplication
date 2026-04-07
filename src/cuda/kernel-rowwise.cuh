#include <cuda_runtime.h>
#include <stdio.h>


/**
 * Row-wise matrix-multivector product.
 *
 * Each thread computes one full row of Y.
 *
 * Grid  : (ceil(mb / 256),)
 * Block : (256,)
 */
__global__ void matmul_rowwise(const float * __restrict__ A,
                                      const float * __restrict__ X,
                                      float       * __restrict__ Y,
                                      int mb, int nb, int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mb) return;

    for (int j = 0; j < k; j++) {
        float acc = 0.0f;
        for (int l = 0; l < nb; l++)
            // A[i][l] * X[l][j]
            acc += A[i * nb + l] * X[l * k + j];
        Y[i * k + j] = acc;
    }
}

// __global__ void matmul_rowwise_transposed(const float *A, const float *X, float *Y, 
//                                           int mb, int nb, int k) 
// {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= mb) return;

//     for (int j = 0; j < k; j++) {
//         float acc = 0.0f;
        
//         for (int l = 0; l < nb; l++) {
//             // A[i][l] * X_T[j][l] 
//             acc += A[i * nb + l] * X[j * nb + l];
//         }
//         Y[i * k + j] = acc;
//     }
// }