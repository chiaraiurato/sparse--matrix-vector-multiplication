#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/matrix.h"
#include "../lib/mpi_distribute.h"
#include "../lib/validation.h"

/*
 * main_mpi.c
 *
 * Entry point for the MPI+CUDA / MPI+OpenMP benchmark.
 * Responsibilities:
 *   - argument parsing
 *   - matrix allocation on rank 0
 *   - repeated calls to mpi_test_product (defined in mpi.c)
 *   - printing and logging results
 *
 * mode values:
 *   0 -> MPI + CUDA (default/transpose for small k)
 *   1 -> MPI + CUDA (texture memory)
 *   2 -> MPI + OpenMP (pure CPU, no CUDA)
 */

/**
 * Prints usage information to stderr.
 */
static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: mpirun -np <nprocs> %s <M> <N> <k> <log_path> [mode] [validate]\n"
            "  nprocs   : number of MPI processes (P×Q chosen automatically)\n"
            "  M, N     : dimensions of matrix A (M rows, N columns)\n"
            "  k        : number of columns in the multivector X\n"
            "  log_path : path to the CSV log file\n"
            "  mode     : 0 = CUDA default/transpose (default)\n"
            "             1 = CUDA texture memory\n"
            "             2 = OpenMP CPU\n"
            "  validate : 1 = check result against serial reference (default 0)\n",
            prog);
}

/**
 * Build the effective log path based on mode:
 *   mode 0  -> <log_path>           (unchanged)
 *   mode 1  -> insert "_texture"    before the last '.'
 *   mode 2  -> insert "_openmp"     before the last '.'
 * Appends the suffix when there is no file extension.
 * Caller must free() the returned string.
 */
static char *make_log_path(const char *base, int mode)
{
    const char *suffix = (mode == 1) ? "_texture"
                       : (mode == 2) ? "_openmp"
                       :               NULL;
 
    if (suffix == NULL) {
        char *p = (char *)malloc(strlen(base) + 1);
        strcpy(p, base);
        return p;
    }
 
    const char *dot = strrchr(base, '.');
 
    if (dot == NULL) {
        size_t len = strlen(base) + strlen(suffix) + 1;
        char *p = (char *)malloc(len);
        snprintf(p, len, "%s%s", base, suffix);
        return p;
    }
 
    size_t prefix_len = (size_t)(dot - base);
    size_t len        = prefix_len + strlen(suffix) + strlen(dot) + 1;
    char *p = (char *)malloc(len);
    snprintf(p, len, "%.*s%s%s", (int)prefix_len, base, suffix, dot);
    return p;
}

/**
 * Runs mpi_test_product NUM_INVOCATIONS times and returns a Bench struct
 * with all timing fields averaged across invocations.
 * Y is zeroed before each invocation on rank 0.
 */
static Bench run_parallel_matmul(float *A, float *X, float *Y,
                                  int M, int N, int k, int mode)
{
    Bench res, acc;
    memset(&res,  0, sizeof(res));
    memset(&acc,  0, sizeof(acc));

    int my_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    for (int i = 0; i < NUM_INVOCATIONS; i++) {
        if (my_rank == 0 && Y != NULL)
            memset(Y, 0, M * k * sizeof(float));

        mpi_test_product(A, X, Y, M, N, k, &res, mode);

        acc.scatter_time  += res.scatter_time;
        acc.transfer_time += res.transfer_time;
        acc.product_time  += res.product_time;
        acc.total_time    += res.total_time;
        acc.gflops        += res.gflops;
    }

    acc.scatter_time  /= NUM_INVOCATIONS;
    acc.transfer_time /= NUM_INVOCATIONS;
    acc.product_time  /= NUM_INVOCATIONS;
    acc.total_time    /= NUM_INVOCATIONS;
    acc.gflops        /= NUM_INVOCATIONS;

    return acc;
}

/**
 * Main entry point.
 */
int main(int argc, char **argv)
{
    int my_rank, p;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);

    if (argc < 5) {
        if (my_rank == 0) usage(argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int M                = atoi(argv[1]);
    int N                = atoi(argv[2]);
    int k                = atoi(argv[3]);
    const char *log_path = argv[4];
    int mode             = (argc >= 6) ? atoi(argv[5]) : 0;
    int do_validate      = (argc >= 7) ? atoi(argv[6]) : 0;

    if (mode < 0 || mode > 2) {
        if (my_rank == 0)
            fprintf(stderr, "ERROR: invalid mode %d (valid: 0=CUDA default, 1=CUDA texture, 2=OpenMP)\n", mode);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* Rank 0 validates and opens the log file */
    char *effective_log = NULL;
    if (my_rank == 0) {
        if (M <= 0 || N <= 0 || k <= 0) {
            fprintf(stderr, "ERROR: M, N, k must be positive integers\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }

        effective_log = make_log_path(log_path, mode);

        const char *mode_label = (mode == 0) ? "CUDA rowwise"
                               : (mode == 1) ? "CUDA texture memory"
                               :               "OpenMP CPU";

        printf("[MPI] mode=%d (%s)  log -> %s  validate=%d\n",
               mode, mode_label, effective_log, do_validate);

        if (logger_init(effective_log) != 0) {
            fprintf(stderr, "ERROR: could not open log file '%s'\n",
                    effective_log);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* Allocate matrices on rank 0 only */
    float *A = NULL, *X = NULL, *Y = NULL;
    if (my_rank == 0) {
        A = generate_matrix(M, N);
        X = generate_matrix(N, k);
        Y = generate_matrix_zero(M, k);
    }

    /* Run benchmark */
    Bench res = run_parallel_matmul(A, X, Y, M, N, k, mode);

    /* Print and log results on rank 0 only */
    if (my_rank == 0) {
        int grid_dims[2] = {0, 0};
        MPI_Dims_create(p, 2, grid_dims);

        const char *mode_str = (mode == 0) ? "MPI+CUDA (transpose)"
                             : (mode == 1) ? "MPI+CUDA (texture)"
                             :               "MPI+OpenMP";

        printf("[%s] P=%d Q=%d  M=%d N=%d k=%d  "
               "invocations=%d  avg_product=%.6f s  GFLOPS=%.4f\n",
               mode_str,
               grid_dims[0], grid_dims[1],
               M, N, k,
               NUM_INVOCATIONS, res.product_time, res.gflops);

        log_benchmark(mode_str, M, N, k,
                      res.scatter_time, res.transfer_time,
                      res.product_time, res.total_time, res.gflops);
        
        if (do_validate) {
            ValidationResult vr = validate_result(A, X, Y, M, N, k);
            print_validation(&vr);
            log_validation(effective_log, &vr, mode_str);
        }

        free(A);
        free(X);
        free(Y);
        free(effective_log);
        logger_close();
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}