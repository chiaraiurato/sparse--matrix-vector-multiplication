/*
 * cuda_matmul.h
 *
 * Interfaccia C del modulo CUDA per il prodotto locale
 * partial_Y (mb×k) = local_A (mb×nb) * local_X (nb×k)
 *
 * Include questo header da mpi.c (C puro) per usare le funzioni CUDA.
 * 
 * Two execution modes are supported:
 *   mode = 0  -> default (X possibly transposed for small k, tiled kernel)
 *   mode = 1  -> texture memory (X bound as 2D cudaTextureObject_t)
 */
#ifndef CUDA_MATMUL_H
#define CUDA_MATMUL_H

#ifdef __cplusplus
#include <cuda_runtime.h>
#endif

void cuda_local_matmul(const float *local_A,
                       const float *local_X,
                       float       *partial_Y,
                       int mb, int nb, int k);

typedef struct {
    float *d_A;
    float *d_X;
    float *d_Y;
    int device;

#ifdef __cplusplus
    cudaTextureObject_t texX;      /* texture mode only */
    cudaArray_t         cuArray;   /* texture mode only */
#else
    /* C translation units see these as opaque 64-bit handles */
    unsigned long long  texX;
    void               *cuArray;
#endif
    int tex_active;                /* 1 if texture object is live */
} CudaCtx;

void cuda_alloc_and_transfer(CudaCtx     *ctx,
                              const float *local_A,
                              const float *local_X,
                              int mb, int nb, int k, int mode);

void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k, int mode);

void cuda_retrieve_and_free(CudaCtx *ctx,
                             float   *partial_Y,
                             int mb, int k, int mode);

int cuda_set_device(int rank);

void print_gpu_specs(int devId);

#endif /* CUDA_MATMUL_H */