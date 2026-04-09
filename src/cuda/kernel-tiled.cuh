#include <cuda_runtime.h>
#include <stdio.h>

/**
 * Tiled matrix-multivector product using shared memory.
 *
 * Grid  : (ceil(k/TILE_K),  ceil(mb/TILE_M))
 * Block : (TILE_K, TILE_M)  ->  threadIdx.x = column j, threadIdx.y = row i
 *
 * Each thread accumulates one element of Y by iterating over TILE_N-wide
 * tiles of A and X loaded into shared memory, reducing global memory traffic.
 *
 * A: mb x nb  (row-major)
 * X: nb x k   (row-major)
 * Y: mb x k   (row-major)
 */
__global__ void matmul_tiled(const float * __restrict__ A,
                                    const float * __restrict__ X,
                                    float       * __restrict__ Y,
                                    int mb, int nb, int k)
{
    __shared__ float sA[TILE_M][TILE_N];
    __shared__ float sX[TILE_N][TILE_K];

    int global_i = blockIdx.y * TILE_M + threadIdx.y;  // row of Y
    int global_j = blockIdx.x * TILE_K + threadIdx.x;  // column of Y

    float acc = 0.0f;

    // Iterate over tiles along the reduction dimension nb
    for (int t = 0; t < (nb + TILE_N - 1) / TILE_N; t++) {

        int a_col = t * TILE_N + threadIdx.x;   // column index in A
        int x_row = t * TILE_N + threadIdx.y;   // row index in X

        if (threadIdx.x < TILE_N) {
            int a_col = t * TILE_N + threadIdx.x;
            if (global_i < mb && a_col < nb)
                sA[threadIdx.y][threadIdx.x] = A[global_i * nb + a_col];
            else
                sA[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (x_row < nb && global_j < k)
            sX[threadIdx.y][threadIdx.x] = X[x_row * k + global_j];
        else
            sX[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        // Dot product over the tile
        #pragma unroll
        for (int l = 0; l < TILE_N; l++)
            acc += sA[threadIdx.y][l] * sX[l][threadIdx.x];

        __syncthreads();
    }

    // Write result 
    if (global_i < mb && global_j < k)
        Y[global_i * k + global_j] = acc;
}