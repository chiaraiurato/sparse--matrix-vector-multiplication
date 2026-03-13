#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <mpi.h>
#include "../lib/utils.h"

#define NDIMS 2
MPI_Comm WORLD_COMM ;
MPI_Comm CART_COMM ;
MPI_Comm *REDUCE_COMM_ARRAY ;

typedef struct ProcessInfo {
    int myRank ;
    int myCoords[2] ;
} ProcessInfo ;

ProcessInfo processInfo ;
// This is the 2D process grid dimensions (P x Q)
int dims[NDIMS] = {0} ;


// struttura dati do e salviamo tutti i valori di interesse, tempi e altro

void mpi_test_product(float *A, float *X, float *Y, int M, int N, int k, Bench *res){

    // P: dimensione blocco riga  
    // Q: dimensione blocco colonna

    int P = 1;
    int Q = 1;

    MPI_Comm_dup(MPI_COMM_WORLD, &WORLD_COMM);

    int p;
    MPI_Comm_rank(WORLD_COMM, &processInfo.myRank);
    MPI_Comm_size(WORLD_COMM, &p) ;

    int periods[NDIMS] = {0, 0} ;

    /*
    MPI_Cart_create(MPI_Comm comm_old, int dims, const int dims[], const int periods[], int reorder, MPI_Comm *comm_cart) ->
    1. comunicatorie; 2. dimensioni della griglia, 3. array con il numero di processi per dimensione, 4. specifica se i bordi si devono collegare, 5. reoder = 1  MPI riassegna i rank, default 0
    6. output, nuovo comunicatore cartesiam creato. Restituisce MPI_success se va tutto a buon fine. 
    */
    
    MPI_Dims_create(p, NDIMS, dims) ;
    MPI_Cart_create(WORLD_COMM, NDIMS, dims, periods, 0, &CART_COMM) ;

    MPI_Cart_coords(CART_COMM, processInfo.myRank, NDIMS, &processInfo.myCoords) ;

    if (res != NULL) {
        MPI_Barrier(WORLD_COMM) ;
    }

    double scatterStart = MPI_Wtime() ;
    scatter_matrix(A, m, k, mb, k, dims, 1, 0, &subA, &subm, &subk) ;
    scatter_matrix(B, k, n, k, nb, dims, 0, 1, &subB, &subk, &subn) ;
    scatter_matrix(C, m, n, mb, nb, dims, 0, 0, &subC, &subm, &subn) ;
    if (res != NULL) {
        MPI_Barrier(WORLD_COMM) ;
    }
    double scatterEnd = MPI_Wtime() ;

// /* -------------------------------------------------------------------------
//  * grid_init
//  * ------------------------------------------------------------------------- */
// int grid_init(Grid *g, int P, int Q, int M, int N, int k) {
//     g->P = P; g->Q = Q;
//     g->M = M; g->N = N; g->k = k;
//     g->local_rows = M / P;
//     g->local_cols = N / Q;

//     /* Create 2-D cartesian communicator (non-periodic) */
//     int dims[2]    = {P, Q};
//     int periods[2] = {0, 0};
//     MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &g->cart_comm);
//     MPI_Comm_rank(g->cart_comm, &g->rank);

//     int coords[2];
//     MPI_Cart_coords(g->cart_comm, g->rank, 2, coords);
//     g->grid_row = coords[0];
//     g->grid_col = coords[1];

//     /* Row communicator: fix grid_row, vary grid_col */
//     MPI_Comm_split(g->cart_comm, g->grid_row, g->grid_col, &g->row_comm);

//     /* Column communicator: fix grid_col, vary grid_row */
//     MPI_Comm_split(g->cart_comm, g->grid_col, g->grid_row, &g->col_comm);

//     return 0;
// }

// /* -------------------------------------------------------------------------
//  * grid_free
//  * ------------------------------------------------------------------------- */
// void grid_free(Grid *g) {
//     MPI_Comm_free(&g->row_comm);
//     MPI_Comm_free(&g->col_comm);
//     MPI_Comm_free(&g->cart_comm);
// }

// /* -------------------------------------------------------------------------
//  * scatter_A
//  *
//  * Global A is (M x N) row-major on rank 0.
//  * Each process (i,j) receives the block A[i*lr : (i+1)*lr][j*lc : (j+1)*lc]
//  * where lr = local_rows, lc = local_cols.
//  *
//  * Strategy: rank 0 packs each block into a contiguous send buffer, then
//  * sends it to the owning process (or copies it locally).
//  * ------------------------------------------------------------------------- */
void scatter_matrix(float *matrix, int N, int M,
                    int P, int Q,
                    int *dims, int row_owner, int col_owner,
                    float **local, int *local_rows, int *local_cols) {


                    }
// void scatter_A(const Grid *g, const double *A, double *local_A) {
//     int lr = g->local_rows;
//     int lc = g->local_cols;
//     int block = lr * lc;

//     if (g->rank == 0) {
//         /* Allocate a temporary pack buffer */
//         double *buf = (double *)malloc(block * sizeof(double));

//         for (int pi = 0; pi < g->P; pi++) {
//             for (int pj = 0; pj < g->Q; pj++) {
//                 /* Pack block (pi, pj) row by row */
//                 for (int r = 0; r < lr; r++) {
//                     int global_row = pi * lr + r;
//                     int global_col = pj * lc;
//                     memcpy(buf + r * lc,
//                            A + global_row * g->N + global_col,
//                            lc * sizeof(double));
//                 }

//                 int dest_coords[2] = {pi, pj};
//                 int dest_rank;
//                 MPI_Cart_rank(g->cart_comm, dest_coords, &dest_rank);

//                 if (dest_rank == 0) {
//                     memcpy(local_A, buf, block * sizeof(double));
//                 } else {
//                     MPI_Send(buf, block, MPI_DOUBLE, dest_rank, 0, g->cart_comm);
//                 }
//             }
//         }
//         free(buf);
//     } else {
//         MPI_Recv(local_A, block, MPI_DOUBLE, 0, 0, g->cart_comm, MPI_STATUS_IGNORE);
//     }
// }

// /* -------------------------------------------------------------------------
//  * distribute_X
//  *
//  * Global X is (N x k) row-major on rank 0.
//  * Process column j needs rows [j*lc : (j+1)*lc] of X  (a strip of lc x k).
//  *
//  * Step 1: rank 0 sends each strip to rank (0, j)  [first row of each col].
//  * Step 2: broadcast the strip down each column communicator.
//  * ------------------------------------------------------------------------- */
// void distribute_X(const Grid *g, const double *X, double *local_X) {
//     int lc    = g->local_cols;
//     int strip = lc * g->k;

//     if (g->rank == 0) {
//         /* Keep own strip */
//         memcpy(local_X, X, strip * sizeof(double));

//         /* Send strip j to process (0, j) for j > 0 */
//         for (int pj = 1; pj < g->Q; pj++) {
//             int dest_coords[2] = {0, pj};
//             int dest_rank;
//             MPI_Cart_rank(g->cart_comm, dest_coords, &dest_rank);
//             MPI_Send(X + pj * strip, strip, MPI_DOUBLE, dest_rank, 1, g->cart_comm);
//         }
//     } else if (g->grid_row == 0) {
//         /* First row, non-zero column: receive from rank 0 */
//         MPI_Recv(local_X, strip, MPI_DOUBLE, 0, 1, g->cart_comm, MPI_STATUS_IGNORE);
//     }

//     /* Broadcast down each column so every process gets its X strip */
//     MPI_Bcast(local_X, strip, MPI_DOUBLE, 0, g->col_comm);
// }

// /* -------------------------------------------------------------------------
//  * reduce_Y
//  *
//  * Each process holds local_Y (local_rows x k) = A_ij * X_j.
//  * Sum across the row communicator → column 0 accumulates full local_rows x k.
//  * Then rank 0 gathers from every process in column 0.
//  * ------------------------------------------------------------------------- */
// void reduce_Y(const Grid *g, const double *local_Y, double *global_Y) {
//     int lr    = g->local_rows;
//     int block = lr * g->k;

//     /* Allocate receive buffer for reduce (only col-0 processes need it) */
//     double *reduced = NULL;
//     if (g->grid_col == 0)
//         reduced = (double *)malloc(block * sizeof(double));

//     /* Sum partial Y contributions along each process row → col 0 */
//     MPI_Reduce(local_Y, reduced, block, MPI_DOUBLE,
//                MPI_SUM, 0, g->row_comm);

//     /* Gather strips from column-0 processes to rank 0 */
//     if (g->grid_col == 0) {
//         if (g->rank == 0) {
//             /* Copy own strip */
//             memcpy(global_Y, reduced, block * sizeof(double));

//             /* Receive from (pi, 0) for pi > 0 */
//             for (int pi = 1; pi < g->P; pi++) {
//                 int src_coords[2] = {pi, 0};
//                 int src_rank;
//                 MPI_Cart_rank(g->cart_comm, src_coords, &src_rank);
//                 MPI_Recv(global_Y + pi * block, block, MPI_DOUBLE,
//                          src_rank, 2, g->cart_comm, MPI_STATUS_IGNORE);
//             }
//         } else {
//             MPI_Send(reduced, block, MPI_DOUBLE, 0, 2, g->cart_comm);
//         }
//         free(reduced);
//     }
}