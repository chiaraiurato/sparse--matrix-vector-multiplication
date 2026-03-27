/*
 * cuda_matmul.cu
 *
 * CUDA kernel for the local matrix-multivector product:
 *   partial_Y (mb x k) = local_A (mb x nb) * local_X (nb x k)
 *
 * Two kernels are provided and selected at runtime based on k:
 *   - matmul_rowwise : one thread per row of Y, best for small k (3, 6, 8)
 *   - matmul_tiled   : tiled 2D kernel with shared memory, best for k >= 20
 */

#include <cuda_runtime.h>
#include <stdio.h>

// Tile dimensions
// TILE_M : rows of A processed per block
// TILE_N : reduction depth (columns of A = rows of X) per step
// TILE_K : columns of X processed per block (must be >= k_max = 32)
#define TILE_M 16
#define TILE_N 16
#define TILE_K 32

#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t _e = (call);                                            \
        if (_e != cudaSuccess) {                                            \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                           \
                    __FILE__, __LINE__, cudaGetErrorString(_e));            \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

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

        // Load tile of A into shared memory (zero-pad out-of-bounds)
        sA[threadIdx.y][threadIdx.x] =
            (global_i < mb && a_col < nb) ? A[global_i * nb + a_col] : 0.0f;

        // Load tile of X into shared memory (zero-pad out-of-bounds)
        sX[threadIdx.y][threadIdx.x] =
            (x_row < nb && global_j < k)  ? X[x_row  *  k + global_j] : 0.0f;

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

/**
 * Row-wise matrix-multivector product.
 *
 * Each thread computes one full row of Y.
 * More efficient than the tiled kernel for small k (3, 6, 8) because
 * tile padding would waste most threads in a 2D block.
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


/* *** KERNEL 2 DA USARE PER IL VETTORE TRASPOSTO *** */

__global__ void matmul_rowwise(const float *A,
                               const float *X,
                               float *Y,
                               int mb, int nb, int k,
                               int transposed)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mb) return;

    for (int j = 0; j < k; j++) {

        float acc = 0.0f;

        for (int l = 0; l < nb; l++) {

            if (transposed)
                acc += A[i * nb + l] * X[j * nb + l];
            else
                acc += A[i * nb + l] * X[l * k + j];
        }

        Y[i * k + j] = acc;
    }
}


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


extern "C" void cuda_set_device(int rank)
{
    int num_gpus;
    cudaGetDeviceCount(&num_gpus);
    cudaSetDevice(rank % num_gpus);
}

/**
 * Wrapper that allocate device buffers, transfer data from HOST to DEVICE (H->D), run kernel,
 * transfer DEVICE->HOST (D->H), free device buffers.
 *
 * This function includes the transfer time + product time
 */
extern "C" void cuda_local_matmul(const float *local_A,
                                   const float *local_X,
                                   float       *partial_Y,
                                   int mb, int nb, int k)
{
    float *d_A = NULL, *d_X = NULL, *d_Y = NULL;

    // Allocate device buffers
    CUDA_CHECK(cudaMalloc(&d_A, mb * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_X, nb *  k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y, mb *  k * sizeof(float)));

    // Transfer inputs H->D and zero the output buffer
    CUDA_CHECK(cudaMemcpy(d_A, local_A, mb * nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X, local_X, nb *  k * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_Y, 0, mb * k * sizeof(float)));

    // Select kernel based on k
    if (k <= TILE_K / 2) {
        // Small k (3, 6, 8): one thread per row, 256 threads per block
        int threads = 256;
        int blocks  = (mb + threads - 1) / threads;
        //matmul_rowwise<<<blocks, threads>>>(d_A, d_X, d_Y, mb, nb, k);
        int transposed = 0;

        matmul_rowwise<<<blocks, threads>>>(d_A, d_X, d_Y, mb, nb, k,transposed);
    } else {
        // Larger k (20, 32): tiled 2D kernel, block = (TILE_K, TILE_M) = 512 threads
        dim3 block(TILE_K, TILE_M);
        dim3 grid((k  + TILE_K - 1) / TILE_K,
                  (mb + TILE_M - 1) / TILE_M);
        matmul_tiled<<<grid, block>>>(d_A, d_X, d_Y, mb, nb, k);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Transfer result D->H
    CUDA_CHECK(cudaMemcpy(partial_Y, d_Y, mb * k * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_A);
    cudaFree(d_X);
    cudaFree(d_Y);
}

typedef struct {
    float *d_A;
    float *d_X;
    float *d_Y;
    int device; 

     /* texture-mode fields (used only when mode == 1) */
    cudaTextureObject_t texX;
    cudaArray_t         cuArray;
    int                 tex_active;   /* 1 if texture object is live */
} CudaCtx;

/**
 * Allocates device buffers and transfers local_A and local_X to the device.
 * Must be called before cuda_exec_matmul.
 */

/* -----------------------------------------------------------
 * Transpose X (nb x k) -> X_T (k x nb)
 * Input  layout : X[l * k + j]
 * Output layout : X_T[j * nb + l]
 * ----------------------------------------------------------- */
static float* transpose_X(const float *X, int nb, int k)
{
    float *X_T = (float*) malloc(nb * k * sizeof(float));

    if (!X_T) {
        fprintf(stderr, "Error allocating X_T\n");
        exit(EXIT_FAILURE);
    }

    for (int l = 0; l < nb; l++) {
        for (int j = 0; j < k; j++) {
            X_T[j * nb + l] = X[l * k + j];
        }
    }

    return X_T;
}


extern "C" void cuda_alloc_and_transfer(CudaCtx     *ctx,
                                         const float *local_A,
                                         const float *local_X,
                                         int mb, int nb, int k,
                                         int mode)
{
    cudaGetDevice(&ctx->device);
    ctx->tex_active = 0;

    fprintf(stderr,
            "[CUDA] Allocating on device %d: mb=%d nb=%d k=%d mode=%d\n",
            ctx->device, mb, nb, k, mode);

    /* ── A and Y (same for both modes) ───────────────────────────────── */
    CUDA_CHECK(cudaMalloc(&ctx->d_A, mb * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->d_Y, mb *  k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(ctx->d_A, local_A,
                          mb * nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ctx->d_Y, 0, mb * k * sizeof(float)));

    if (mode == 1) {
        /* ── Texture mode: bind X to a 2D cudaArray ─────────────────── */

        /* Channel descriptor for single-precision float */
        cudaChannelFormatDesc channelDesc =
            cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);

        /* Allocate a CUDA array with dimensions (k columns, nb rows) */
        CUDA_CHECK(cudaMallocArray(&ctx->cuArray, &channelDesc, k, nb));

        /* Copy host X (row-major, nb*k floats) into the CUDA array.
         * cudaMemcpy2DToArray params:
         *   dst array, wOffset, hOffset,
         *   src ptr, src pitch (bytes per row),
         *   width (bytes per row to copy), height (rows),
         *   kind
         */
        CUDA_CHECK(cudaMemcpy2DToArray(
            ctx->cuArray, 0, 0,
            local_X,
            k * sizeof(float),   /* src pitch  */
            k * sizeof(float),   /* width      */
            nb,                  /* height     */
            cudaMemcpyHostToDevice));

        /* Build texture object */
        struct cudaResourceDesc resDesc;
        memset(&resDesc, 0, sizeof(resDesc));
        resDesc.resType         = cudaResourceTypeArray;
        resDesc.res.array.array = ctx->cuArray;

        struct cudaTextureDesc texDesc;
        memset(&texDesc, 0, sizeof(texDesc));
        texDesc.addressMode[0]   = cudaAddressModeClamp;
        texDesc.addressMode[1]   = cudaAddressModeClamp;
        texDesc.filterMode       = cudaFilterModePoint;
        texDesc.readMode         = cudaReadModeElementType;
        texDesc.normalizedCoords = 0;   /* use integer coordinates */

        CUDA_CHECK(cudaCreateTextureObject(&ctx->texX, &resDesc, &texDesc, NULL));
        ctx->tex_active = 1;

        /* d_X is not used in texture mode, but set to NULL for safety */
        ctx->d_X = NULL;

    } else {
        /* ── Default mode: flat device buffer for X ──────────────────── */
        // CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));
        // CUDA_CHECK(cudaMemcpy(ctx->d_X, local_X,
        //                       nb * k * sizeof(float), cudaMemcpyHostToDevice));
        // ctx->cuArray  = NULL;
        // ctx->texX     = 0;
        int use_transpose = (k <= TILE_K/2);   // stessa logica che usi nel kernel

    CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));

    if (use_transpose) {

        /* Create transposed version of X on host */
        float *X_T = transpose_X(local_X, nb, k);

        CUDA_CHECK(cudaMemcpy(ctx->d_X,
                              X_T,
                              nb * k * sizeof(float),
                              cudaMemcpyHostToDevice));

        free(X_T);

        fprintf(stderr, "[CUDA] Using TRANSPOSED X\n");

    } else {

        CUDA_CHECK(cudaMemcpy(ctx->d_X,
                              local_X,
                              nb * k * sizeof(float),
                              cudaMemcpyHostToDevice));

        fprintf(stderr, "[CUDA] Using NORMAL X\n");
    }

    ctx->cuArray  = NULL;
    ctx->texX     = 0;


    }
}

/**
 * Launches the appropriate CUDA kernel on the device buffers held in ctx.
 */
extern "C" void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k, int mode)
{
    CUDA_CHECK(cudaSetDevice(ctx->device));

    if (mode == 1) {
        /* ── Texture mode ───────────────────────────────────────────── */
        fprintf(stderr,
                "[CUDA] Executing matmul on device %d: mb=%d nb=%d k=%d kernel=texture\n",
                ctx->device, mb, nb, k);

        dim3 block(TILE_K, TILE_M);
        dim3 grid((k  + TILE_K - 1) / TILE_K,
                  (mb + TILE_M - 1) / TILE_M);
        matmul_texture<<<grid, block>>>(ctx->d_A, ctx->texX, ctx->d_Y,
                                        mb, nb, k);

    } else {
        /* ── Default mode ───────────────────────────────────────────── */
        const char *kname = (k <= TILE_K / 2) ? "rowwise" : "tiled";
        fprintf(stderr,
                "[CUDA] Executing matmul on device %d: mb=%d nb=%d k=%d kernel=%s\n",
                ctx->device, mb, nb, k, kname);

        if (k <= TILE_K / 2) {
            int threads    = 256;
            int blocks_1d  = (mb + threads - 1) / threads;
            int transposed = (k <= TILE_K/2) ? 1 : 0;
            matmul_rowwise<<<blocks_1d, threads>>>(
                ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k, transposed);
        } else {
            dim3 block(TILE_K, TILE_M);
            dim3 grid((k  + TILE_K - 1) / TILE_K,
                      (mb + TILE_M - 1) / TILE_M);
            matmul_tiled<<<grid, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y,
                                          mb, nb, k);
        }
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

/**
 * Copies the result from device to partial_Y on the host, then frees
 * all device buffers held in ctx.
 */
extern "C" void cuda_retrieve_and_free(CudaCtx *ctx,
                                        float   *partial_Y,
                                        int mb, int k,
                                        int mode)
{
    CUDA_CHECK(cudaSetDevice(ctx->device));

    CUDA_CHECK(cudaMemcpy(partial_Y, ctx->d_Y,
                          mb * k * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(ctx->d_A);
    cudaFree(ctx->d_Y);

    if (mode == 1 && ctx->tex_active) {
        cudaDestroyTextureObject(ctx->texX);
        cudaFreeArray(ctx->cuArray);
    } else {
        cudaFree(ctx->d_X);
    }
}
