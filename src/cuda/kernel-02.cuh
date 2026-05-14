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
// __global__ void matmul_rowwise(const float * __restrict__ A,
//                                       const float * __restrict__ X,
//                                       float       * __restrict__ Y,
//                                       int mb, int nb, int k)
// {
//     int i = blockIdx.x * blockDim.x + threadIdx.x;
//     if (i >= mb) return;

//     for (int j = 0; j < k; j++) {
//         float acc = 0.0f;
//         for (int l = 0; l < nb; l++)
//             // A[i][l] * X[l][j]
//             acc += A[i * nb + l] * X[l * k + j];
//         Y[i * k + j] = acc;
//     }
// }

#define TILE_NB 32
// template <int K>
__global__ void matmul_rowwise(const float * __restrict__ A,
                                      const float * __restrict__ X,
                                      float       * __restrict__ Y,
                                      int mb, int nb, int k)
{

    __shared__ float sh_A[256][TILE_NB]; 

    int row = blockIdx.x * blockDim.x + threadIdx.x;


    float acc[128] = {0.0f}; 


    for (int l_tile = 0; l_tile < (nb + TILE_NB - 1) / TILE_NB; l_tile++) {
        for (int l_offset = 0; l_offset < TILE_NB; l_offset++) {
            int current_l = l_tile * TILE_NB + l_offset;
            if (row < mb && current_l < nb) {
                sh_A[threadIdx.x][l_offset] = A[row * nb + current_l];
            } else {
                sh_A[threadIdx.x][l_offset] = 0.0f;
            }
        }

        __syncthreads(); 
        for (int l_offset = 0; l_offset < TILE_NB; l_offset++) {
            int current_l = l_tile * TILE_NB + l_offset;
            if (current_l < nb) {
                for (int j = 0; j < k; j++) {
                    acc[j] += sh_A[threadIdx.x][l_offset] * X[current_l * k + j];
                }
            }
        }

        __syncthreads(); 
    }

    if (row < mb) {
        for (int j = 0; j < k; j++) {
            Y[row * k + j] = acc[j];
        }
    }
}