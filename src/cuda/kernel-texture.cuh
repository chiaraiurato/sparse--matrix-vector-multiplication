#include <cuda_runtime.h>
#include <stdio.h>

/* *** KERNEL 3 TEXTURE MEMORY mode == 1 *** 
* X is bound as a cudaTextureObject_t (2D, float).
 * tex2D(tex, x, y) fetches element at column x, row y of the texture.
 * X is stored as (nb x k) row-major, so tex2D(tex, j, l) = X[l*k + j].
 *
 * Grid  : (ceil(k/TILE_K), ceil(mb/TILE_M))
 * Block : (TILE_K, TILE_M) */

__global__ void matmul_texture(const float * __restrict__ A,
                                cudaTextureObject_t       texX,
                                float       * __restrict__ Y,
                                int mb, int nb, int k)
{
    __shared__ float sA[TILE_M][TILE_N];
    __shared__ float sX[TILE_N][TILE_K];

    int global_i = blockIdx.y * TILE_M + threadIdx.y;
    int global_j = blockIdx.x * TILE_K + threadIdx.x;

    float acc = 0.0f;

    for (int t = 0; t < (nb + TILE_N - 1) / TILE_N; t++) {
        int a_col = t * TILE_N + threadIdx.x;
        int x_row = t * TILE_N + threadIdx.y;

        /* Load tile of A from global memory */
        sA[threadIdx.y][threadIdx.x] =
            (global_i < mb && a_col < nb) ? A[global_i * nb + a_col] : 0.0f;

        /*
         * Load tile of X via texture cache.
         * tex2D(texX, col, row) -> X[x_row * k + global_j]
         * Column = global_j  (x-coordinate in texture)
         * Row    = x_row     (y-coordinate in texture)
         */
        sX[threadIdx.y][threadIdx.x] =
            (x_row < nb && global_j < k)
                ? tex2D<float>(texX, (float)global_j, (float)x_row)
                : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int l = 0; l < TILE_N; l++)
            acc += sA[threadIdx.y][l] * sX[l][threadIdx.x];

        __syncthreads();
    }

    if (global_i < mb && global_j < k)
        Y[global_i * k + global_j] = acc;
}