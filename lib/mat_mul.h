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

void cuda_exec_matmul(CudaCtx *ctx, int mb, int nb, int k, int mode, int rank);

void cuda_retrieve_and_free(CudaCtx *ctx,
                             float   *partial_Y,
                             int mb, int k, int mode);

int cuda_set_device(int rank);

void print_gpu_specs(int devId);


#ifdef __cplusplus
extern "C" {
#endif

void matmul_openmp(const float *A, const float *X, float *Y, int mb, int nb, int k);

void matmul_openmp_opt(const float *A, const float *X, float *Y, int mb, int nb, int k);

#ifdef __cplusplus
}
#endif
#endif /* CUDA_MATMUL_H */