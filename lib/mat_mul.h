/*
 * cuda_matmul.h
 *
 * Interfaccia C del modulo CUDA per il prodotto locale
 * partial_Y (mb×k) = local_A (mb×nb) * local_X (nb×k)
 *
 * Include questo header da mpi.c (C puro) per usare le funzioni CUDA.
 */

#ifndef CUDA_MATMUL_H
#define CUDA_MATMUL_H

#ifdef __cplusplus
extern "C" {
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
} CudaCtx;

void cuda_alloc_and_transfer(CudaCtx     *ctx,
                              const float *local_A,
                              const float *local_X,
                              int mb, int nb, int k);

void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k);

void cuda_retrieve_and_free(CudaCtx *ctx,
                             float   *partial_Y,
                             int mb, int k);

void cuda_set_device(int rank);

#ifdef __cplusplus
}
#endif

#endif /* CUDA_MATMUL_H */