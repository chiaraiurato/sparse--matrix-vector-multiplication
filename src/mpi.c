#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <mpi.h>
#include "../lib/utils.h"
#include "../lib/mat_mul.h"
#include "../lib/mat_mul_omp.h"

/*
 * mpi.c
 *
 * MPI parallelization over a 2D P×Q process grid.
 *
 * Data layout:
 *   - A (M×N) distributed in 2D blocks across all processes
 *   - X (N×k) distributed as horizontal strips per grid column,
 *     broadcast along COL_COMM
 *   - Y (M×k) collected via reduction along ROW_COMM -> column 0 -> rank 0
 *
 * Execution flow:
 *   1. Set up Cartesian communicator + ROW_COMM + COL_COMM
 *   2. scatter_matrix  -> each process receives its block of A
 *   3. distribute_X    -> each process receives its strip of X
 *   4a. [mode 0,1] cuda_exec_matmul -> partial_Y = local_A * local_X  (CUDA kernel)
 *   4b. [mode 2]   omp_matmul       -> partial_Y = local_A * local_X  (OpenMP CPU)
 *   5. reduce_Y        -> sum partial results, gather on rank 0
 *   6. Cleanup
 *
 * mode values:
 *   0 -> CUDA default (with optional transpose for small k)
 *   1 -> CUDA texture memory
 *   2 -> OpenMP CPU (no device transfer)
 */

#define NDIMS 2

static MPI_Comm WORLD_COMM;
static MPI_Comm CART_COMM;
static MPI_Comm ROW_COMM;
static MPI_Comm COL_COMM;

static int grid_row, grid_col;
static int my_rank_world;
static int dims[NDIMS];

/**
 * Computes in O(1) the block size and its offset in the global vector
 * for process i out of P, using a floor/ceil distribution.
 * The first (total % P) processes receive one extra element.
 *
 * total  : global dimension to split
 * P      : number of processes
 * i      : rank of this process
 * size   : [output] number of elements owned by process i
 * offset : [output] index of the first element owned by process i
 */
static void block_size_for(int total, int P, int i,
                            int *size, int *offset)
{
    int base = total / P;
    int r    = total % P;
    *size   = base + (i < r ? 1 : 0);
    *offset = i * base + (i < r ? i : r);
}

/**
 * Distributes the global matrix A across the 2D process grid.
 *
 * Rank 0 packs each block (pi, pj) from the global row-major matrix
 * into a contiguous buffer and sends it to the corresponding process.
 * Every process allocates and receives its own local block.
 *
 * global     : global matrix (only rank 0 holds it)
 * rows, cols : global dimensions
 * local      : [output] allocated local buffer
 * local_rows : [output] number of rows in the local block
 * local_cols : [output] number of columns in the local block
 */
static void scatter_matrix(const float *global, int rows, int cols,
                           float **local, int *local_rows, int *local_cols)
{
    int P = dims[0], Q = dims[1];

    int my_mb, my_nb, row_off, col_off;
    block_size_for(rows, P, grid_row, &my_mb, &row_off);
    block_size_for(cols, Q, grid_col, &my_nb, &col_off);

    *local_rows = my_mb;
    *local_cols = my_nb;
    *local = (float *)malloc(my_mb * my_nb * sizeof(float));

    /* *** VERSIONE P2P *** */
    if (my_rank_world == 0) {
        for (int pi = 0; pi < P; pi++) {
            int pmb, pr_off;
            block_size_for(rows, P, pi, &pmb, &pr_off);

            for (int pj = 0; pj < Q; pj++) {
                int pnb, pc_off;
                block_size_for(cols, Q, pj, &pnb, &pc_off);

                /* Pack block (pi, pj) into a contiguous row-major buffer */
                float *buf = (float *)malloc(pmb * pnb * sizeof(float));
                for (int r = 0; r < pmb; r++) {
                    memcpy(buf + r * pnb,
                           global + (pr_off + r) * cols + pc_off,
                           pnb * sizeof(float));
                }

                int dest_coords[2] = {pi, pj};
                int dest_rank;
                MPI_Cart_rank(CART_COMM, dest_coords, &dest_rank);

                if (dest_rank == 0)
                    memcpy(*local, buf, pmb * pnb * sizeof(float));
                else
                    MPI_Send(buf, pmb * pnb, MPI_FLOAT,
                             dest_rank, 10, CART_COMM);
                free(buf);
            }
        }
    } else {
        MPI_Recv(*local, my_mb * my_nb, MPI_FLOAT,
                 0, 10, CART_COMM, MPI_STATUS_IGNORE);
    }
}

/* *** FUNZIONE PER LA TRASPOSIZIONE DEL VETTORE X SOLO IN CASO DI K PICCOLO *** */
static float *transpose_matrix(const float *X, int rows, int cols)
{
    float *XT = (float *)malloc(rows * cols * sizeof(float));

    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            XT[j * rows + i] = X[i * cols + j];

    return XT;
}

/**
 * Distributes X (N×k) across the process grid columns.
 *
 * X is split into Q horizontal strips; grid column j receives the strip
 * X[ col_off(j) : col_off(j)+nb(j) ][0:k].
 *
 * Step 1: rank 0 sends each strip to the column head (0, j)
 * Step 2: MPI_Bcast along COL_COMM propagates it to all processes in the column
 *
 * X_global : global X matrix (only rank 0 holds it)
 * N, k     : global dimensions of X
 * local_X  : [output] allocated local strip
 * nb       : number of rows in this process's strip (from block_size_for)
 */

/* *** P2P version *** */
static void distribute_X(const float *X_global, int N, int k,
                          float **local_X, int nb)
{
    int strip = nb * k;
    *local_X = (float *)malloc(strip * sizeof(float));

    if (my_rank_world == 0) {
        for (int pj = 0; pj < dims[1]; pj++) {
            int pnb, pc_off;
            block_size_for(N, dims[1], pj, &pnb, &pc_off);

            int dest_coords[2] = {0, pj};
            int dest_rank;
            MPI_Cart_rank(CART_COMM, dest_coords, &dest_rank);

            if (dest_rank == 0) {
                for (int r = 0; r < pnb; r++)
                    memcpy(*local_X + r * k,
                           X_global + (pc_off + r) * k,
                           k * sizeof(float));
            } else {
                float *buf = (float *)malloc(pnb * k * sizeof(float));
                for (int r = 0; r < pnb; r++)
                    memcpy(buf + r * k,
                           X_global + (pc_off + r) * k,
                           k * sizeof(float));
                MPI_Send(buf, pnb * k, MPI_FLOAT,
                         dest_rank, 20, CART_COMM);
                free(buf);
            }
        }
    } else if (grid_row == 0) {
        MPI_Recv(*local_X, strip, MPI_FLOAT,
                 0, 20, CART_COMM, MPI_STATUS_IGNORE);
    }

    MPI_Bcast(*local_X, strip, MPI_FLOAT, 0, COL_COMM);
}

/**
 * Gathers the distributed result Y back onto rank 0.
 *
 * Step 1: MPI_Reduce along ROW_COMM sums partial_Y onto process (i, 0)
 * Step 2: each process (i, 0) sends its strip to rank 0,
 *         which writes it into Y_global at the correct row offset
 *
 * partial_Y : local partial result (mb×k)
 * Y_global  : global output matrix (only rank 0)
 * mb, k     : local block dimensions
 * M         : global number of rows
 */
static void reduce_Y(const float *partial_Y, float *Y_global,
                     int mb, int k, int M)
{
    int P     = dims[0];
    int block = mb * k;

    float *reduced = NULL;

    if (grid_col == 0)
       reduced = (float *)malloc(block * sizeof(float));

    MPI_Reduce(partial_Y, reduced, block, MPI_FLOAT,
              MPI_SUM, 0, ROW_COMM);

    /* *** VERSIONE P2P *** */
    if (grid_col == 0) {
        if (my_rank_world == 0) {
            memcpy(Y_global, reduced, block * sizeof(float));
            int off = block;
            for (int pi = 1; pi < P; pi++) {
                int pmb, dummy;
                block_size_for(M, P, pi, &pmb, &dummy);
                int src_coords[2] = {pi, 0};
                int src_rank;
                MPI_Cart_rank(CART_COMM, src_coords, &src_rank);
                MPI_Recv(Y_global + off, pmb * k, MPI_FLOAT,
                         src_rank, 30, CART_COMM, MPI_STATUS_IGNORE);
                off += pmb * k;
            }
        } else {
            MPI_Send(reduced, block, MPI_FLOAT, 0, 30, CART_COMM);
        }
        free(reduced);
    }
}

/**
 * Prints a local matrix block from every process in rank order.
 * MPI_Barrier ensures prints do not interleave across processes.
 */
static void debug_print_local_matrix(const float *mat, int rows, int cols,
                                      const char *name)
{
    int p;
    MPI_Comm_size(WORLD_COMM, &p);

    for (int r = 0; r < p; r++) {
        MPI_Barrier(WORLD_COMM);
        if (my_rank_world == r) {
            printf("[rank %d | grid(%d,%d)] %s (%d x %d):\n",
                   my_rank_world, grid_row, grid_col, name, rows, cols);
            for (int i = 0; i < rows; i++) {
                printf("  ");
                for (int j = 0; j < cols; j++)
                    printf("%7.2f ", mat[i * cols + j]);
                printf("\n");
            }
            fflush(stdout);
        }
    }
    MPI_Barrier(WORLD_COMM);
}

/**
 * Computes Y = A * X distributed over a P×Q process grid and records timings.
 *
 * A, X, Y are only allocated on rank 0; all other ranks pass NULL.
 * Timing results are written into *res only by rank 0.
 * The H<->D transfer time is measured separately and stored in res->transfer_time;
 * only the compute kernel time is stored in res->product_time and used for GFLOPS.
 *
 * A, X, Y : global matrices (rank 0 only)
 * M, N, k : global dimensions
 * res     : [output] benchmark results (rank 0 only)
 * mode    : 0 = CUDA default/transpose, 1 = CUDA texture, 2 = OpenMP CPU
 */
void mpi_test_product(float *A, float *X, float *Y,
                      int M, int N, int k, Bench *res, int mode)
{
    static int debug_print_done = 0;

    /* Set up communicators and Cartesian grid */
    MPI_Comm_dup(MPI_COMM_WORLD, &WORLD_COMM);
    MPI_Comm_rank(WORLD_COMM, &my_rank_world);

    /* Only assign CUDA device for CUDA modes */
    if (mode != 2) {
        cuda_set_device(my_rank_world);

        int assigned_device;
        cudaGetDevice(&assigned_device);
        /* fprintf(stderr, "[rank %d] using GPU %d\n", my_rank_world, assigned_device); */
    }

    int p;
    MPI_Comm_size(WORLD_COMM, &p);

    dims[0] = 0; dims[1] = 0;
    MPI_Dims_create(p, NDIMS, dims);

    int periods[NDIMS] = {0, 0};
    MPI_Cart_create(WORLD_COMM, NDIMS, dims, periods, 0, &CART_COMM);

    int coords[NDIMS];
    MPI_Cart_coords(CART_COMM, my_rank_world, NDIMS, coords);
    grid_row = coords[0];
    grid_col = coords[1];

    MPI_Comm_split(CART_COMM, grid_row, grid_col, &ROW_COMM);
    MPI_Comm_split(CART_COMM, grid_col, grid_row, &COL_COMM);

    MPI_Barrier(WORLD_COMM);

    /* ------------------------------------------------------------------
     * Scatter A and distribute X
     * ------------------------------------------------------------------ */
    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_scatter_start = MPI_Wtime();

    float *local_A = NULL, *local_X = NULL;
    int mb, nb;

    /* Transpose X only for CUDA mode 0 with small k */
    float *X_to_distribute = X;
    int did_transpose = 0;

    if (mode == 0 && my_rank_world == 0 && k <= 20) {
        X_to_distribute = transpose_matrix(X, N, k);
        did_transpose = 1;
    }

    scatter_matrix(A, M, N, &local_A, &mb, &nb);
    distribute_X(X_to_distribute, N, k, &local_X, nb);

    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_scatter_end = MPI_Wtime();

    if (!debug_print_done) {
        if (my_rank_world == 0)
            printf("\n=== after scatter ===\n");
        debug_print_local_matrix(local_A, mb, nb, "local_A");

        if (my_rank_world == 0)
            printf("\n--- local_X ---\n");
        if (mode == 0 && k <= 20)
            debug_print_local_matrix(local_X, k, nb, "local_X_T");
        else
            debug_print_local_matrix(local_X, nb, k, "local_X");
    }

    /* ------------------------------------------------------------------
     * Local matrix product: CUDA (mode 0,1) or OpenMP (mode 2)
     * ------------------------------------------------------------------ */
    float *partial_Y = (float *)malloc(mb * k * sizeof(float));
    memset(partial_Y, 0, mb * k * sizeof(float));

    double t_transfer_h2d_start, t_transfer_h2d_end;
    double t_transfer_d2h_start, t_transfer_d2h_end;
    double t_prod_start,         t_prod_end;

    if (mode == 2) {
        /* ---- OpenMP path: pure CPU, no device transfer ---- */
        if (res != NULL) MPI_Barrier(WORLD_COMM);

        t_transfer_h2d_start = MPI_Wtime();
        t_transfer_h2d_end   = t_transfer_h2d_start;   /* no transfer */

        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_prod_start = MPI_Wtime();

        omp_matmul(local_A, local_X, partial_Y, mb, nb, k);

        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_prod_end = MPI_Wtime();

        t_transfer_d2h_start = t_prod_end;
        t_transfer_d2h_end   = t_prod_end;              /* no transfer */

    } else {
        /* ---- CUDA path: mode 0 (default/transpose) or mode 1 (texture) ---- */
        CudaCtx cuda_ctx;

        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_transfer_h2d_start = MPI_Wtime();
        cuda_alloc_and_transfer(&cuda_ctx, local_A, local_X, mb, nb, k, mode);
        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_transfer_h2d_end = MPI_Wtime();

        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_prod_start = MPI_Wtime();
        cuda_exec_matmul(&cuda_ctx, mb, nb, k, mode);
        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_prod_end = MPI_Wtime();

        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_transfer_d2h_start = MPI_Wtime();
        cuda_retrieve_and_free(&cuda_ctx, partial_Y, mb, k, mode);
        if (res != NULL) MPI_Barrier(WORLD_COMM);
        t_transfer_d2h_end = MPI_Wtime();
    }

    if (!debug_print_done) {
        if (my_rank_world == 0)
            printf("\n=== after product (mode=%d) ===\n", mode);
        debug_print_local_matrix(partial_Y, mb, k, "partial_Y");
        debug_print_done = 1;
    }

    reduce_Y(partial_Y, Y, mb, k, M);

    /* ------------------------------------------------------------------
     * Store timing results (identical for all modes)
     * ------------------------------------------------------------------ */
    if (res != NULL && my_rank_world == 0) {
        res->scatter_time  = t_scatter_end - t_scatter_start;
        res->product_time  = t_prod_end    - t_prod_start;
        res->transfer_time = (t_transfer_h2d_end - t_transfer_h2d_start)
                           + (t_transfer_d2h_end - t_transfer_d2h_start);
        res->total_time    = res->scatter_time
                           + res->transfer_time
                           + res->product_time;
        res->gflops        = (2.0 * M * N * k) / (res->product_time * 1e9);
    }

    /* Cleanup */
    free(local_A);
    free(local_X);
    free(partial_Y);
    MPI_Comm_free(&ROW_COMM);
    MPI_Comm_free(&COL_COMM);
    MPI_Comm_free(&CART_COMM);
    MPI_Comm_free(&WORLD_COMM);

    if (my_rank_world == 0 && did_transpose)
        free(X_to_distribute);
}