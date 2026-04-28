#include <cuda_runtime.h>
#include <stdio.h>


/**
 * Tiled matrix-multivector product using shared memory.
 *
 * - Matrix A is loaded into shared memory.
 * - Matrix X is transposed to improve access patterns.
 *
 */
__global__ void matmul_tiled_transpose(const float * __restrict__ A,
                                        const float * __restrict__ X,
                                        float * __restrict__ Y,
                                        int mb, int nb, int k)
{
    __shared__ float sA[TILE_M][TILE_N];
    __shared__ float sX[TILE_N][TILE_K+1]; // k+1 evitiamo il bank conflict 

    int global_i = blockIdx.y * TILE_M + threadIdx.y;  
    int global_j = blockIdx.x * TILE_K + threadIdx.x;  

    float acc = 0.0f;

    for (int t = 0; t < (nb + TILE_N - 1) / TILE_N; t++) {
        if (threadIdx.x < TILE_N) {

            int a_col = t * TILE_N + threadIdx.x;

            if (global_i < mb && a_col < nb)
                sA[threadIdx.y][threadIdx.x] =
                    A[global_i * nb + a_col];
            else
                sA[threadIdx.y][threadIdx.x] = 0.0f;
        }
    {
        /* 
        * X_T ha il layout X_T[j*nb+1]. Il tile da caricare è il rettangolo con 32 vettori x 16 elementi, 
        * cioè 512 valori, esattamente quanti sono i thread. 
        * Ogni thread carica un elemento, gli accessi sono effettuati in maniera coalescente, e non ci sono bank conflict grazie alla colonna extra.
         */

        int tid     = threadIdx.y * TILE_K + threadIdx.x;  // 0..511
        int l_local = tid / TILE_K;   // riga in sX   [0..TILE_N)  = [0..16)
        int j_local = tid % TILE_K;   // colonna in sX [0..TILE_K) = [0..32)

        int x_row   = t * TILE_N + l_local;               // indice lungo nb
        int x_col   = blockIdx.x * TILE_K + j_local;      // indice vettore

        sX[l_local][j_local] =
            (x_col < k && x_row < nb)
            ? X[x_col * nb + x_row]
            : 0.0f;

    }

        __syncthreads();
        #pragma unroll
        for (int l = 0; l < TILE_N; l++) {
            acc += sA[threadIdx.y][l] * sX[l][threadIdx.x];
        }

        __syncthreads();
    }

    if (global_i < mb && global_j < k) {
        Y[global_i * k + global_j] = acc;
    }
}