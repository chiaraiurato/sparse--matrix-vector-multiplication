#include <cuda_runtime.h>
#include <stdio.h>

/**
 * Mode 7: 2D Register Tiled Multivector Product.
 * 
 * Strategy:
 * - Each CTA handles a 32x32 tile of the output Y.
 * - Each thread handles a 4x4 sub-tile of Y in registers.
 * - Total threads per block: (32/4) * (32/4) = 8x8 = 64 threads.
 * - Matrix A and X are tiled into Shared Memory (8x32).
 * - Elements are then moved from Shared Memory to Registers for compute.
 */

#define BM_8 32
#define BN_8 32
#define BK_8 8
#define TM_8 4
#define TN_8 4

__global__ void matmul_register_tiled(const float * __restrict__ A,
                                      const float * __restrict__ X,
                                      float       * __restrict__ Y,
                                      int mb, int nb, int k)
{
    // Shared memory tiles: BK_8 x BM_8 for A, BK_8 x BN_8 for X
    __shared__ float sA[BK_8][BM_8];
    __shared__ float sX[BK_8][BN_8];

    // Register accumulation tile
    float acc[TM_8][TN_8];
    #pragma unroll
    for (int i = 0; i < TM_8; ++i) {
        for (int j = 0; j < TN_8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    int tid = threadIdx.y * (BN_8/TN_8) + threadIdx.x; // 0..63

    for (int t = 0; t < (nb + BK_8 - 1) / BK_8; t++) {
        
        // --- Load A into sA (BK_8 x BM_8) ---
        // Each of 64 threads loads (8*32)/64 = 4 elements
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int local_idx = tid * 4 + i;
            int l = local_idx / BM_8; // 0..7
            int m = local_idx % BM_8; // 0..31
            
            int global_m = blockIdx.y * BM_8 + m;
            int global_l = t * BK_8 + l;
            
            if (global_m < mb && global_l < nb)
                sA[l][m] = A[global_m * nb + global_l];
            else
                sA[l][m] = 0.0f;
        }

        // --- Load X into sX (BK_8 x BN_8) ---
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int local_idx = tid * 4 + i;
            int l = local_idx / BN_8; // 0..7
            int j = local_idx % BN_8; // 0..31
            
            int global_l = t * BK_8 + l;
            int global_j = blockIdx.x * BN_8 + j;
            
            if (global_l < nb && global_j < k)
                sX[l][j] = X[global_l * k + global_j];
            else
                sX[l][j] = 0.0f;
        }

        __syncthreads();

        // --- Compute on Registers ---
        #pragma unroll
        for (int l = 0; l < BK_8; ++l) {
            float regA[TM_8];
            float regX[TN_8];
            
            // Move shared memory to registers
            #pragma unroll
            for (int i = 0; i < TM_8; ++i)
                regA[i] = sA[l][threadIdx.y * TM_8 + i];
            
            #pragma unroll
            for (int j = 0; j < TN_8; ++j)
                regX[j] = sX[l][threadIdx.x * TN_8 + j];
                
            // Perform 4x4 outer product in registers
            #pragma unroll
            for (int i = 0; i < TM_8; ++i) {
                #pragma unroll
                for (int j = 0; j < TN_8; ++j) {
                    acc[i][j] += regA[i] * regX[j];
                }
            }
        }
        __syncthreads();
    }

    // --- Store result to Global Memory ---
    #pragma unroll
    for (int i = 0; i < TM_8; ++i) {
        int global_m = blockIdx.y * BM_8 + threadIdx.y * TM_8 + i;
        #pragma unroll
        for (int j = 0; j < TN_8; ++j) {
            int global_j = blockIdx.x * BN_8 + threadIdx.x * TN_8 + j;
            if (global_m < mb && global_j < k) {
                Y[global_m * k + global_j] = acc[i][j];
            }
        }
    }
}
