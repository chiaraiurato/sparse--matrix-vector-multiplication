#ifndef MPI_H
#define MPI_H

#include <mpi.h>
#include "../lib/utils.h"

/* --------------------------------------------------------------------------
 * 2D process grid descriptor
 * --------------------------------------------------------------------------
 * The global matrix A (M x N) is distributed in a P x Q process grid.
 * Each process (grid_row, grid_col) owns a local block of A:
 *   local_rows = M / P   (assumed evenly divisible for now)
 *   local_cols = N / Q
 *
 * X (N x k) is owned by processes in grid column 0, then broadcast
 * along each process row so every process gets its X strip (local_cols x k).
 *
 * Y (M x k) partial results are reduced along each process row to column 0,
 * which then holds the full Y.
 * -------------------------------------------------------------------------- */
typedef struct {
    MPI_Comm cart_comm;   /* 2D cartesian communicator                  */
    MPI_Comm row_comm;    /* communicator across a row  (same grid_row)  */
    MPI_Comm col_comm;    /* communicator down a column (same grid_col)  */

    int rank;             /* rank in cart_comm                           */
    int grid_row;         /* this process's row in the grid              */
    int grid_col;         /* this process's col in the grid              */
    int P;                /* number of process rows                      */
    int Q;                /* number of process cols                      */

    int M, N, k;          /* global matrix dimensions                    */
    int local_rows;       /* M / P  rows owned by this process           */
    int local_cols;       /* N / Q  cols owned by this process           */
} Grid;

/* Initialise the 2D cartesian grid and sub-communicators.
 * Must be called after MPI_Init. */
int  grid_init(Grid *g, int P, int Q, int M, int N, int k);

/* Free communicators held inside g. */
void grid_free(Grid *g);

/* Scatter the global matrix A (M x N, row-major, on rank 0 of cart_comm)
 * to local blocks on every process.
 * local_A must be pre-allocated: local_rows * local_cols doubles. */
void scatter_A(const Grid *g, const double *A, double *local_A);

/* Distribute X (N x k, row-major, on rank 0 of cart_comm):
 *   1. Scatter strips (local_cols x k) to each process column.
 *   2. Broadcast each strip along its process row.
 * local_X must be pre-allocated: local_cols * k doubles. */
void distribute_X(const Grid *g, const double *X, double *local_X);

/* Reduce partial Y contributions along each process row to grid column 0.
 * On return, processes in column 0 hold the full Y (M x k).
 * local_Y (local_rows x k) is input; global_Y (M x k) is output (rank 0 only). */
void reduce_Y(const Grid *g, const double *local_Y, double *global_Y);

#endif /* MPI_H */// utils.c
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

double compute_gflops_dense(double duration, int M, int N, int k) {
    if (duration <= 0) return 0;
    return (2.0 * M * N * k) / (duration * 1e9);
}

void log_prog_usage(const char *prog) {
    fprintf(stderr, "Usage: %s <M> <N> <k> <log_path>\n", prog);
}

/* Returns current wall-clock time in seconds */
double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void mpi_test_product(float *A, float *X, float *Y,
                       int M, int N, int k, Bench *res, int mode);