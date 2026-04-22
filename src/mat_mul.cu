#include <cuda_runtime.h>
#include <stdio.h>

// Tile dimensions
// TILE_M : rows of A processed per block
// TILE_N : reduction depth (columns of A = rows of X) per step
// TILE_K : columns of X processed per block (must be >= k_max = 32)
#define TILE_M 16
#define TILE_N 16
#define TILE_K 32

#include "cuda/kernel-00.cuh"
#include "cuda/kernel-01.cuh"
#include "cuda/kernel-02.cuh"
#include "cuda/kernel-03.cuh"
#include "cuda/kernel-04.cuh"
#include "cuda/kernel-05.cuh"
#include "cuda/kernel-06.cuh"

#define CUDA_CHECK(call)                                         \
    do                                                           \
    {                                                            \
        cudaError_t _e = (call);                                 \
        if (_e != cudaSuccess)                                   \
        {                                                        \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                \
                    __FILE__, __LINE__, cudaGetErrorString(_e)); \
            exit(EXIT_FAILURE);                                  \
        }                                                        \
    } while (0)


extern "C" void print_gpu_specs(int devId) {
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, devId);
    
    if (err != cudaSuccess) {
        printf("Error %d: %s\n", devId, cudaGetErrorString(err));
        return;
    }

    printf("\n--- CONFIG HARDWARE GPU %d: %s ---\n", devId, prop.name);
    printf("Compute Capability:      %d.%d\n", prop.major, prop.minor);
    printf("Global Memory:           %.2f GB\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("SM Count:                %d\n", prop.multiProcessorCount);
    printf("Shared Mem per SM:       %d KB\n", (int)(prop.sharedMemPerMultiprocessor / 1024));
    printf("Shared Mem per Block:    %d KB\n", (int)(prop.sharedMemPerBlock / 1024));
    printf("Max Threads per Block:   %d\n", prop.maxThreadsPerBlock);
    printf("Warp Size:               %d\n", prop.warpSize);
    printf("L2 Cache:                %d KB\n", prop.l2CacheSize / 1024);
    printf("------------------------------------------------------\n\n");
}

extern "C" int cuda_set_device(int rank)
{
    int num_gpus;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    
    int devId = rank % num_gpus;
    CUDA_CHECK(cudaSetDevice(devId));
    
    return devId;
}

typedef struct
{
    float *d_A;
    float *d_X;
    float *d_Y;
    int device;

    cudaTextureObject_t texX;
    cudaArray_t cuArray;
    int tex_active;
} CudaCtx;



/* -----------------------------------------------------------
 * Transpose X (nb x k) -> X_T (k x nb)
 * Input  : X  (nb × k)  row-major
 * Output : XT (k × nb)  row-major
 *
 * X[l][j]  ->  XT[j][l]
 * ----------------------------------------------------------- */

static void transpose_multivector(const float *X,
                                  float *XT,
                                  int nb,
                                  int k)
{
    for (int l = 0; l < nb; l++)
    {
        for (int j = 0; j < k; j++)
        {
            XT[j * nb + l] = X[l * k + j];
        }
    }
}

/**
 * Allocates device buffers and transfers local_A and local_X to the device.
 * Must be called before cuda_exec_matmul.
 */
extern "C" void cuda_alloc_and_transfer(CudaCtx *ctx,
                                        const float *local_A,
                                        const float *local_X,
                                        int mb, int nb, int k,
                                        int mode)
{
    cudaGetDevice(&ctx->device);
    ctx->tex_active = 0;

    ctx->d_X = NULL;
    ctx->cuArray = NULL;
    ctx->texX = 0;

    // fprintf(stderr,
    //         "[CUDA] Allocating on device %d: mb=%d nb=%d k=%d mode=%d\n",
    //         ctx->device, mb, nb, k, mode);

    CUDA_CHECK(cudaMalloc(&ctx->d_A, mb * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ctx->d_Y, mb * k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(ctx->d_A, local_A,
                          mb * nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ctx->d_Y, 0, mb * k * sizeof(float)));

    if (mode == 4)
    {
        /* ── Transpose mode: X_T ──────────────────── */
        float *X_T = (float *)malloc(nb * k * sizeof(float));
        if (!X_T)
        {
            fprintf(stderr, "Error allocating X_T\n");
            exit(EXIT_FAILURE);
        }

        transpose_multivector(local_X, X_T, nb, k);
        CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx->d_X,
                              X_T,
                              nb * k * sizeof(float),
                              cudaMemcpyHostToDevice));

        free(X_T);
        ctx->cuArray = NULL;
        ctx->texX = 0;
    }
    else if (mode == 5)
    {
        // --- Create CUDA array (2D) ---
        cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();

        CUDA_CHECK(cudaMallocArray(&ctx->cuArray,
                                   &channelDesc,
                                   k, // width  (columns)
                                   nb // height (rows)
                                   ));
        // Copy data (row-major)
        CUDA_CHECK(cudaMemcpy2DToArray(
            ctx->cuArray,
            0, 0,
            local_X,
            k * sizeof(float), // pitch
            k * sizeof(float),
            nb,
            cudaMemcpyHostToDevice));

        // --- Resource descriptor ---
        cudaResourceDesc resDesc = {};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = ctx->cuArray;

        // --- Texture descriptor ---
        cudaTextureDesc texDesc = {};
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.filterMode = cudaFilterModePoint;
        texDesc.readMode = cudaReadModeElementType;
        texDesc.normalizedCoords = 0;

        // --- Create texture object ---
        CUDA_CHECK(cudaCreateTextureObject(&ctx->texX,
                                           &resDesc,
                                           &texDesc,
                                           NULL));

        ctx->tex_active = 1;

        // d_X non serve più
        ctx->d_X = NULL;
    }
    else
    {
        /* ── Default mode: X normal ──────────────────── */
        CUDA_CHECK(cudaMalloc(&ctx->d_X, nb * k * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(ctx->d_X,
                              local_X,
                              nb * k * sizeof(float),
                              cudaMemcpyHostToDevice));

        ctx->cuArray = NULL;
        ctx->texX = 0;
    }
}

/**
 * Launches the appropriate CUDA kernel on the device buffers held in ctx.
 */
extern "C" void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k, int mode)
{
    CUDA_CHECK(cudaSetDevice(ctx->device));

    if (mode == 0)
    {
        dim3 block(32, 32);
        dim3 grid((mb + block.x - 1) / block.x, (k + block.y - 1) / block.y);
        matmul_naive<<<grid, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k);
    }
    else if (mode == 1)
    {
        dim3 block(32, 32);
        dim3 grid((k + block.x - 1) / block.x, (mb + block.y - 1) / block.y);
        matmul_naive_optimized<<<grid, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k);
    }
    else if (mode == 2)
    {
        int threads = 256;
        int blocks_1d = (mb + threads - 1) / threads;
        matmul_rowwise<<<blocks_1d, threads>>>(
            ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k);
    }
    else if (mode == 3)
    {
        dim3 block(TILE_K, TILE_M);
        dim3 grid((k + TILE_K - 1) / TILE_K,
                  (mb + TILE_M - 1) / TILE_M);
        matmul_tiled<<<grid, block>>>(ctx->d_A, ctx->d_X, ctx->d_Y,
                                      mb, nb, k);
    }
    else if (mode == 4)
    {
        dim3 block(TILE_K, TILE_M);
        dim3 grid((k + TILE_K - 1) / TILE_K,
                  (mb + TILE_M - 1) / TILE_M);

        matmul_tiled_transpose<<<grid, block>>>(
            ctx->d_A,
            ctx->d_X,
            ctx->d_Y,
            mb, nb, k);
    }
    else if (mode == 5)
    {
        dim3 block(TILE_K, TILE_M);
        dim3 grid((k + TILE_K - 1) / TILE_K,
                  (mb + TILE_M - 1) / TILE_M);

        matmul_texture<<<grid, block>>>(
            ctx->d_A,
            ctx->texX,
            ctx->d_Y,
            mb, nb, k);
    }
    else if (mode == 6)
    {
        dim3 block(WARP_SIZE, WARPS_PER_BLOCK_SK);
        dim3 grid((mb + WARPS_PER_BLOCK_SK - 1) / WARPS_PER_BLOCK_SK, 1);
        size_t shared_mem_size = TILE_NB_SK * k * sizeof(float);

        matmul_small_k_optimized<<<grid, block, shared_mem_size>>>(
            ctx->d_A, ctx->d_X, ctx->d_Y, mb, nb, k);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

/**
 * Copies the result from device to partial_Y on the host, then frees
 * all device buffers held in ctx.
 */
extern "C" void cuda_retrieve_and_free(CudaCtx *ctx,
                                       float *partial_Y,
                                       int mb, int k,
                                       int mode)
{
    CUDA_CHECK(cudaSetDevice(ctx->device));

    CUDA_CHECK(cudaMemcpy(partial_Y, ctx->d_Y,
                          mb * k * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(ctx->d_A);
    cudaFree(ctx->d_Y);

    if (mode == 5 && ctx->tex_active)
    {
        cudaDestroyTextureObject(ctx->texX);
        cudaFreeArray(ctx->cuArray);
    }
    else
    {
        cudaFree(ctx->d_X);
    }
}
