#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/matrix.h"
#include "../lib/mpi.h"

/*
 * main_mpi.c
 *
 * Punto di ingresso del benchmark MPI.
 * Si occupa di:
 *   - parsing degli argomenti
 *   - allocazione delle matrici su rank 0
 *   - chiamata ripetuta a mpi_test_product (definita in mpi.c)
 *   - stampa e log dei risultati
 */

static void usage(const char *prog) {
    fprintf(stderr,
        "Uso: mpirun -np <nprocs> %s <M> <N> <k> <log_path>\n"
        "  nprocs   : numero di processi MPI (P×Q scelto automaticamente)\n"
        "  M, N     : dimensioni della matrice A (M righe, N colonne)\n"
        "  k        : numero di colonne del multivettore X\n"
        "  log_path : percorso del file di log CSV\n",
        prog);
}

/* -----------------------------------------------------------------------
 * run_parallel_matmul
 *
 * Esegue NUM_INVOCATIONS volte mpi_test_product e restituisce
 * il tempo medio della sola fase di calcolo (scatter escluso).
 * Y viene azzerata prima di ogni invocazione su rank 0.
 * ----------------------------------------------------------------------- */
static double run_parallel_matmul(float *A, float *X, float *Y,
                                   int M, int N, int k)
{
    Bench res;
    double total = 0.0;
    memset(&res, 0, sizeof(res));

    int my_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    for (int i = 0; i < NUM_INVOCATIONS; i++) {
        if (my_rank == 0 && Y != NULL)
            memset(Y, 0, M * k * sizeof(float));

        mpi_test_product(A, X, Y, M, N, k, &res);
        total += res.product_time;
    }

    return total / NUM_INVOCATIONS;
}

/* -----------------------------------------------------------------------
 * main
 * ----------------------------------------------------------------------- */
int main(int argc, char **argv) {

    int my_rank, p;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 5) {
        if (my_rank == 0) usage(argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int M              = atoi(argv[1]);
    int N              = atoi(argv[2]);
    int k              = atoi(argv[3]);
    const char *log_path = argv[4];

    /* validazione: rank 0 controlla, MPI_Abort ferma tutti se errato */
    if (my_rank == 0) {
        if (M <= 0 || N <= 0 || k <= 0) {
            fprintf(stderr, "ERROR: M, N, k devono essere interi positivi\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        if (logger_init(log_path) != 0) {
            fprintf(stderr, "ERROR: impossibile aprire log '%s'\n", log_path);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* allocazione matrici solo su rank 0 */
    float *A = NULL, *X = NULL, *Y = NULL;
    if (my_rank == 0) {
        A = generate_matrix(M, N);
        X = generate_matrix(N, k);
        Y = generate_matrix_zero(M, k);
    }

    /* benchmark */
    double avg_time = run_parallel_matmul(A, X, Y, M, N, k);

    /* output solo su rank 0 */
    if (my_rank == 0) {
        double gflops = (2.0 * M * N * k) / (avg_time * 1e9);

        int grid_dims[2] = {0, 0};
        MPI_Dims_create(p, 2, grid_dims);

        printf("[MPI] P=%d Q=%d  M=%d N=%d k=%d  "
               "invocazioni=%d  avg=%.6f s  GFLOPS=%.4f\n",
               grid_dims[0], grid_dims[1],
               M, N, k,
               NUM_INVOCATIONS, avg_time, gflops);

        log_benchmark("MPI", M, N, k, avg_time, gflops);

        free(A);
        free(X);
        free(Y);
        logger_close();
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}