#include <cuda_runtime.h>
#include <stdio.h>


/**
 * Texture-based matrix-vector multiplication.
 * - Matrix A is loaded into shared memory.
 * - Matrix X instead is loaded into Texture Memory to reduce shared memory bank pressure.
 */
__global__ void matmul_texture(const float * __restrict__ A,
                               cudaTextureObject_t texX,
                               float * __restrict__ Y,
                               int mb, int nb, int k)
{
    __shared__ float sA[TILE_M][TILE_N];

    int global_i = blockIdx.y * TILE_M + threadIdx.y;
    int global_j = blockIdx.x * TILE_K + threadIdx.x;

    float acc = 0.0f;

    for (int t = 0; t < (nb + TILE_N - 1) / TILE_N; t++) {

        for (int i = threadIdx.x; i < TILE_N; i += blockDim.x) {
            int a_col = t * TILE_N + i;

            sA[threadIdx.y][i] =
                (global_i < mb && a_col < nb)
                ? A[global_i * nb + a_col]
                : 0.0f;
        }
        __syncthreads();

        // Compute using texture directly 
        #pragma unroll
        for (int l = 0; l < TILE_N; l++) {

            int x_row = t * TILE_N + l;

            float x = (x_row < nb && global_j < k)
                ? tex2D<float>(texX,
                               global_j + 0.5f,
                               x_row + 0.5f)
                : 0.0f;

            acc += sA[threadIdx.y][l] * x;
        }

        __syncthreads();
    }

    if (global_i < mb && global_j < k)
        Y[global_i * k + global_j] = acc;
}