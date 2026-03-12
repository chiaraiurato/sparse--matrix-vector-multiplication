#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#define RAND_LOWER_BOUND 0
#define RAND_UPPER_BOUND 100
#define TILE_SIZE 64

/*
 * Allocates and fills a (N x M) matrix with random doubles
 * in [RAND_LOWER_BOUND, RAND_UPPER_BOUND].
 * The caller is responsible for freeing the returned pointer.
 */
float *generate_matrix(int N, int M) {
    srand(123456789);
    float *matrix = (float *)malloc(N * M * sizeof(float));
    if (!matrix) {
        fprintf(stderr, "generate_matrix: allocation failed\n");
        return NULL;
    }
    for (int i = 0; i < N * M; i++) {
        matrix[i] = RAND_LOWER_BOUND +
                     ((double)rand() / RAND_MAX) * (RAND_UPPER_BOUND - RAND_LOWER_BOUND);
    }
    return matrix;
}

/*
 * Allocates and zero-initialises a (N x M) matrix.
 * The caller is responsible for freeing the returned pointer.
 */
float *generate_matrix_zero(int N, int M) {
    float *matrix = (float *)calloc(N * M, sizeof(float));
    if (!matrix) {
        fprintf(stderr, "generate_matrix_zero: allocation failed\n");
        return NULL;
    }
    return matrix;
}