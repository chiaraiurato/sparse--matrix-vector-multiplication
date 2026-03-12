#ifndef SERIAL_H
#define SERIAL_H

/**
 * This functions implements a serial matrix-multivector multiplication where:
 * A: matrix M x N (stored row-major)
 * X: multivector N x k (stored row-major)
 * Y: multivector M x k (stored row-major)
 */
void matmul_serial(float *A, float *X, float *Y, int M, int N, int k);

#endif // SERIAL_H