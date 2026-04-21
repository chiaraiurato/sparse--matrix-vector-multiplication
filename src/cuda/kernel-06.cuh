 #include <cuda_runtime.h>

/**
 * mat_mul_small_k.cu
 *
 * Kernel optimized for small k.
 *
 * Strategy: one WARP per row of A.
 *   - The 32 threads of the warp divide the size of nb into strides of 32.
 *   - Each thread partially accumulates the k outputs of its row.
 *   - Reduction is done via __shfl_down_sync.
 *   - X is loaded in tiles into shared memory for reuse.
 */

#include <cuda_runtime.h>
#include <stdio.h>

#ifndef TILE_NB_SK
#define TILE_NB_SK          64 
#endif

#ifndef WARPS_PER_BLOCK_SK
#define WARPS_PER_BLOCK_SK   8 
#endif

#define WARP_SIZE   32


__global__ void matmul_small_k_optimized(const float * __restrict__ A,
                                const float * __restrict__ X,
                                float       * __restrict__ Y,
                                int mb, int nb, int k)
{
    extern __shared__ float sX[];  

    const int lane          = threadIdx.x;
    const int warp_in_block = threadIdx.y;
    const int row           = blockIdx.x * WARPS_PER_BLOCK_SK + warp_in_block;
    const int tid           = warp_in_block * WARP_SIZE + lane;
    const int block_threads = WARPS_PER_BLOCK_SK * WARP_SIZE;

    float acc[32];
    #pragma unroll
    for (int j = 0; j < 32; j++) acc[j] = 0.0f;

    for (int t = 0; t < nb; t += TILE_NB_SK) {
        const int tile_size = min(TILE_NB_SK, nb - t);

        for (int idx = tid; idx < tile_size * k; idx += block_threads) {
            const int l = idx / k;
            const int j = idx % k;
            sX[l * k + j] = __ldg(&X[(t + l) * k + j]);
        }
        __syncthreads();

        if (row < mb) {
            const float * __restrict__ a_row = A + row * nb + t;
            for (int l = lane; l < tile_size; l += WARP_SIZE) {
                const float a_val = __ldg(&a_row[l]);
                const float *sx_row = sX + l * k;
                for (int j = 0; j < k; j++)
                    acc[j] += a_val * sx_row[j];
            }
        }
        __syncthreads();
    }

    if (row < mb) {
        for (int j = 0; j < k; j++) {
            #pragma unroll
            for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
                acc[j] += __shfl_down_sync(0xffffffff, acc[j], offset);
            if (lane == 0)
                Y[row * k + j] = acc[j];
        }
    }
}