#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <mpi.h>
#include "../lib/utils.h"

/*
 * mpi.c
 *
 * Parallelizzazione MPI su griglia 2D P×Q di processi.
 *
 * Layout dati:
 *   - A (M×N) distribuita a blocchi 2D su tutti i processi
 *   - X (N×k) distribuita per strisce di righe per colonna di griglia,
 *     broadcast lungo COL_COMM
 *   - Y (M×k) raccolta per riduzione lungo ROW_COMM → colonna 0 → rank 0
 *
 * Flusso:
 *   1. setup griglia cartesiana + ROW_COMM + COL_COMM
 *   2. scatter_matrix  → ogni processo riceve il suo blocco di A
 *   3. distribute_X    → ogni processo riceve la sua striscia di X
 *   4. local_matmul    → partial_Y = local_A * local_X  (seriale per ora)
 *   5. reduce_Y        → somma parziali, raccoglie su rank 0
 *   6. cleanup
 */

#define NDIMS 2

static MPI_Comm WORLD_COMM;
static MPI_Comm CART_COMM;
static MPI_Comm ROW_COMM;
static MPI_Comm COL_COMM;

static int grid_row, grid_col;
static int my_rank_world;
static int dims[NDIMS];

/* -----------------------------------------------------------------------
 * block_size_for
 *
 * Calcola in O(1) la dimensione del blocco e il suo offset nel vettore
 * globale per il processo i su P totali, con distribuzione floor/ceil.
 * I primi (total % P) processi ricevono un elemento in più.
 * ----------------------------------------------------------------------- */
static void block_size_for(int total, int P, int i,
                            int *size, int *offset)
{
    int base = total / P;
    int r    = total % P;
    *size   = base + (i < r ? 1 : 0);
    *offset = i * base + (i < r ? i : r);
}

/* -----------------------------------------------------------------------
 * scatter_matrix
 *
 * rank 0 estrae ogni blocco (pi, pj) dalla matrice globale row-major
 * e lo invia al processo corrispondente nella griglia cartesiana.
 * Ogni processo alloca e riceve il proprio blocco locale.
 *
 * Parametri:
 *   global          - matrice globale (solo rank 0 la possiede)
 *   rows, cols      - dimensioni globali
 *   local           - [output] buffer locale allocato qui
 *   local_rows      - [output] righe del blocco locale
 *   local_cols      - [output] colonne del blocco locale
 * ----------------------------------------------------------------------- */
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

    if (my_rank_world == 0) {
        for (int pi = 0; pi < P; pi++) {
            int pmb, pr_off;
            block_size_for(rows, P, pi, &pmb, &pr_off);

            for (int pj = 0; pj < Q; pj++) {
                int pnb, pc_off;
                block_size_for(cols, Q, pj, &pnb, &pc_off);

                /* packing blocco (pi,pj) in buffer contiguo riga per riga */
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

/* -----------------------------------------------------------------------
 * distribute_X
 *
 * X (N×k) viene divisa in Q strisce orizzontali.
 * La colonna j della griglia riceve X[ col_off(j) : col_off(j)+nb(j) ][0:k].
 *
 * Passo 1: rank 0 invia ogni striscia alla testa della colonna (0, j)
 * Passo 2: MPI_Bcast lungo COL_COMM propaga a tutti nella colonna
 * ----------------------------------------------------------------------- */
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

/* -----------------------------------------------------------------------
 * local_matmul
 *
 * Prodotto locale: partial_Y (mb×k) = local_A (mb×nb) * local_X (nb×k)
 * Ordine cicli i→l→j per accesso sequenziale in cache.
 * OpenMP si aggiunge qui in seguito con una sola pragma.
 * ----------------------------------------------------------------------- */
static void local_matmul(const float *local_A, const float *local_X,
                         float *partial_Y, int mb, int nb, int k)
{
    memset(partial_Y, 0, mb * k * sizeof(float));
    for (int i = 0; i < mb; i++) {
        for (int l = 0; l < nb; l++) {
            float a_il = local_A[i * nb + l];
            for (int j = 0; j < k; j++) {
                partial_Y[i * k + j] += a_il * local_X[l * k + j];
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * reduce_Y
 *
 * Passo 1: MPI_Reduce lungo ROW_COMM → somma partial_Y sul processo (i,0)
 * Passo 2: ogni processo (i,0) invia la sua striscia a rank 0,
 *          che la scrive in Y_global all'offset corretto.
 * ----------------------------------------------------------------------- */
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


/* -----------------------------------------------------------------------
 * debug_print_local_matrix
 *
 * Ogni processo stampa il suo blocco locale in ordine di rank.
 * MPI_Barrier garantisce che le stampe non si sovrappongano.
 * ----------------------------------------------------------------------- */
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

/* -----------------------------------------------------------------------
 * debug_print_global_matrix
 *
 * Stampa una matrice globale row-major. Chiamata solo da rank 0.
 * ----------------------------------------------------------------------- */
static void debug_print_global_matrix(const float *mat, int rows, int cols,
                                       const char *name)
{
    printf("\n=== %s globale (%d x %d) ===\n", name, rows, cols);
    for (int i = 0; i < rows; i++) {
        printf("  ");
        for (int j = 0; j < cols; j++)
            printf("%7.2f ", mat[i * cols + j]);
        printf("\n");
    }
    fflush(stdout);
}

/* -----------------------------------------------------------------------
 * mpi_test_product  — chiamata da main_mpi.c
 *
 * Esegue Y = A*X distribuito su griglia P×Q e misura i tempi.
 * A, X, Y esistono solo su rank 0; gli altri passano NULL.
 * I tempi vengono scritti in *res solo da rank 0.
 * ----------------------------------------------------------------------- */
void mpi_test_product(float *A, float *X, float *Y,
                      int M, int N, int k, Bench *res)
{
    /* setup comunicatori */
    MPI_Comm_dup(MPI_COMM_WORLD, &WORLD_COMM);
    MPI_Comm_rank(WORLD_COMM, &my_rank_world);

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

    /* ---- STAMPA MATRICI ORIGINALI (solo rank 0) -------------------- */
    if (my_rank_world == 0) {
        debug_print_global_matrix(A, M, N, "A");
        debug_print_global_matrix(X, N, k, "X");
    }
    MPI_Barrier(WORLD_COMM);  /* aspetta che rank 0 finisca di stampare */
    /* ---------------------------------------------------------------- */

    /* --- scatter ---------------------------------------------------- */
    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_scatter_start = MPI_Wtime();

    float *local_A = NULL, *local_X = NULL;
    int mb, nb;
    scatter_matrix(A, M, N, &local_A, &mb, &nb);
    distribute_X(X, N, k, &local_X, nb);

    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_scatter_end = MPI_Wtime();


     /* ---- STAMPE DOPO SCATTER ---------------------------------------- */
    if (my_rank_world == 0)
        printf("\n=== dopo scatter ===\n");
    debug_print_local_matrix(local_A, mb, nb, "local_A");

    if (my_rank_world == 0)
        printf("\n--- local_X ---\n");
    debug_print_local_matrix(local_X, nb, k, "local_X");
    /* ------------------------------------------------------------------ */

    
    /* --- prodotto + riduzione --------------------------------------- */
    float *partial_Y = (float *)malloc(mb * k * sizeof(float));

    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_prod_start = MPI_Wtime();

    local_matmul(local_A, local_X, partial_Y, mb, nb, k);
    
     /* ---- STAMPE DOPO PRODOTTO LOCALE --------------------------------- */
    if (my_rank_world == 0)
        printf("\n=== dopo local_matmul ===\n");
    debug_print_local_matrix(partial_Y, mb, k, "partial_Y");
    /* ------------------------------------------------------------------ */

    
    reduce_Y(partial_Y, Y, mb, k, M);

    if (res != NULL) MPI_Barrier(WORLD_COMM);
    double t_prod_end = MPI_Wtime();

     /* ---- STAMPA RISULTATO FINALE su rank 0 --------------------------- */
    if (my_rank_world == 0 && Y != NULL) {
        printf("\n=== Y finale (rank 0) (%d x %d) ===\n", M, k);
        for (int i = 0; i < M; i++) {
            printf("  ");
            for (int j = 0; j < k; j++)
                printf("%7.2f ", Y[i * k + j]);
            printf("\n");
        }
        fflush(stdout);
    }
    /* ------------------------------------------------------------------ */

    /* --- salva risultati su rank 0 ---------------------------------- */
    if (res != NULL && my_rank_world == 0) {
        res->scatter_time = t_scatter_end - t_scatter_start;
        res->product_time = t_prod_end   - t_prod_start;
        res->total_time   = res->scatter_time + res->product_time;
        res->gflops       = (2.0 * M * N * k) / (res->product_time * 1e9);
    }

    /* --- cleanup ---------------------------------------------------- */
    free(local_A);
    free(local_X);
    free(partial_Y);
    MPI_Comm_free(&ROW_COMM);
    MPI_Comm_free(&COL_COMM);
    MPI_Comm_free(&CART_COMM);
    MPI_Comm_free(&WORLD_COMM);
}

