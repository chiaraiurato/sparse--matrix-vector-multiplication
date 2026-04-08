#include <cuda_runtime.h>
#include <stdio.h>

// Tile dimensions
// TILE_M : rows of A processed per block
// TILE_N : reduction depth (columns of A = rows of X) per step
// TILE_K : columns of X processed per block (must be >= k_max = 32)
#define TILE_M 16
#define TILE_N 16
#define TILE_K 32

#include "cuda/kernel-rowwise.cuh"
#include "cuda/kernel-tiled.cuh"
#include "cuda/kernel-texture.cuh"


#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t _e = (call);                                            \
        if (_e != cudaSuccess) {                                            \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                           \
                    __FILE__, __LINE__, cudaGetErrorString(_e));            \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)


extern "C" void cuda_set_device(int rank)
{
    int num_gpus;
    cudaGetDeviceCount(&num_gpus);
    cudaSetDevice(rank % num_gpus);
    int actual;
    cudaGetDevice(&actual);
    //printf("[Rank %d] Assigned to GPU %d\n", rank, actual);
}


typedef struct {
    float *d_A;
    float *d_X;
    float *d_Y;
    int device; 

     /* texture-mode fields (used only when mode == 1) */
    cudaTextureObject_t texX;
    cudaArray_t         cuArray;
    int                 tex_active;  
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

    // fprintf(stderr,
    //         "[CUDA] Allocating on device %d: mb=%d nb=%d k=%d mode=%d\n",
    //         ctx->device, mb, nb, k, mode);

    /* ── A and Y (same for both modes) ───────────────────────────────── */
    CUDA_CHECK(cudaMalloc(&ctx->d_A, mb * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->d_Y, mb *  k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(ctx->d_A, local_A,
                          mb * nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ctx->d_Y, 0, mb * k * sizeof(float)));

    if (mode == 2) {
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
        /* ── Default mode: X normal ──────────────────── */
        CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx->d_X, 
                              local_X, 
                              nb * k * sizeof(float), 
                              cudaMemcpyHostToDevice));

        ctx->cuArray = NULL;
        ctx->texX    = 0;

        // CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));
        // float *X_T = transpose_X(local_X, nb, k);

        // CUDA_CHECK(cudaMemcpy(ctx->d_X,
        //                       X_T,
        //                       nb * k * sizeof(float),
        //                       cudaMemcpyHostToDevice));
        // free(X_T);

        // fprintf(stderr, "[CUDA] Using TRANSPOSED X (copied to device)\n");
        // ctx->cuArray  = NULL;
        // ctx->texX     = 0;

    }
}

/**
 * Launches the appropriate CUDA kernel on the device buffers held in ctx.
 */
extern "C" void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k, int mode)
{
    CUDA_CHECK(cudaSetDevice(ctx->device));

    //     /* ── Texture mode ───────────────────────────────────────────── */
    //     fprintf(stderr,
    //             "[CUDA] Executing matmul on device %d: mb=%d nb=%d k=%d kernel=texture\n",
    //             ctx->device, mb, nb, k);

    //     dim3 block(TILE_K, TILE_M);
    //     dim3 grid((k  + TILE_K - 1) / TILE_K,
    //               (mb + TILE_M - 1) / TILE_M);
    //     matmul_texture<<<grid, block>>>(ctx->d_A, ctx->texX, ctx->d_Y,
    //                                     mb, nb, k);
    //const char *kname = "rowwise";
    // fprintf(stderr,
    //         "[CUDA] Executing matmul on device %d: mb=%d nb=%d k=%d kernel=%s\n",
    //         ctx->device, mb, nb, k, kname);
    if (mode == 0) {
        int threads    = 256;
        int blocks_1d  = (mb + threads - 1) / threads;
        matmul_rowwise<<<blocks_1d, threads>>>(
            ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k);
    }else if(mode == 1){
        dim3 block(TILE_K, TILE_M);
        dim3 grid((k  + TILE_K - 1) / TILE_K,
                    (mb + TILE_M - 1) / TILE_M);
        matmul_tiled<<<grid, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y,
                                        mb, nb, k);
    }else if(mode == 2){
        printf("Texture mode not implemented yet\n");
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
