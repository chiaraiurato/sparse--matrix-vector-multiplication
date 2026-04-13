    #include <cuda_runtime.h>

    /**
     * Tiled matrix-multivector product (VERSIONE con X trasposta)
     *
     * Assunzione:
     *  A  : mb × nb (row-major)
     *  X  : k × nb  (TRASPOSTA rispetto all'originale nb × k)
     *  Y  : mb × k  (row-major)
     *
     * Accesso X ottimizzato: coalesced via trasposizione
     */

    __global__ void matmul_tiled_transpose(const float * __restrict__ A,
                                            const float * __restrict__ X,
                                            float * __restrict__ Y,
                                            int mb, int nb, int k)
    {
        __shared__ float sA[TILE_M][TILE_N];
        __shared__ float sX[TILE_N][TILE_K];

        int global_i = blockIdx.y * TILE_M + threadIdx.y;  // row Y
        int global_j = blockIdx.x * TILE_K + threadIdx.x;  // col Y

        float acc = 0.0f;

        // loop over reduction dimension nb
        for (int t = 0; t < (nb + TILE_N - 1) / TILE_N; t++) {

            // =========================
            // Load tile of A (unchanged)
            // =========================
            if (threadIdx.x < TILE_N) {

                int a_col = t * TILE_N + threadIdx.x;

                if (global_i < mb && a_col < nb)
                    sA[threadIdx.y][threadIdx.x] =
                        A[global_i * nb + a_col];
                else
                    sA[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // ======================================
            // Load tile of X (NOW TRANSPOSED VERSION)
            // X is stored as: X[k][nb]
            // ======================================
            {
                int x_col = t * TILE_N + threadIdx.y;  // column in original X
                int x_row = global_j;                  // k-dimension

                if (x_row < k && x_col < nb)
                    sX[threadIdx.y][threadIdx.x] =
                        X[x_row * nb + x_col];
                else
                    sX[threadIdx.y][threadIdx.x] = 0.0f;
            }

            __syncthreads();

            // =========================
            // Compute partial dot product
            // =========================
            #pragma unroll
            for (int l = 0; l < TILE_N; l++) {
                acc += sA[threadIdx.y][l] * sX[l][threadIdx.x];
            }

            __syncthreads();
        }

        // =========================
        // Write result
        // =========================
        if (global_i < mb && global_j < k) {
            Y[global_i * k + global_j] = acc;
        }
    }