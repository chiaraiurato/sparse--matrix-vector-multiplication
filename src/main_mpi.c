#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/matrix.h"
#include "../lib/mpi_distribute.h"
#include "../lib/validation.h"


static void usage(const char *prog)
{
    fprintf(stderr,
            "Usage: mpirun -np <nprocs> %s <M> <N> <k> <P> <Q> <log_path> [mode] [validate] [debug_mode]\n"
            "  nprocs     : number of MPI processes\n"
            "  M, N       : dimensions of matrix A (M rows, N columns)\n"
            "  k          : number of columns in the multivector X\n"
            "  P, Q       : dimensions of the 2D process grid (P*Q must be equal to nprocs)\n"
            "  log_path   : path to the CSV log file\n"
            "  mode       : 0 = CUDA naive\n"
            "               1 = CUDA optimized naive\n"
            "               2 = CUDA row-wise\n"
            "               3 = CUDA tiled\n"
            "               4 = CUDA texture memory in X\n"
            "               5 = CUDA optimized for small k\n"
            "               6 = CUDA register tiling\n"
            "               7 = OpenMP Naive (CPU)\n"
            "               8 = OpenMP optimized (CPU)\n"
            "               9 = OpenMP register blocking (CPU)\n"
            "  validate   : 1 = check result against serial reference\n"
            "  debug_mode : 1 = print local matrices after scatter and product\n",
            prog);
}

static char *make_log_path(const char *base, int mode)
{
    const char *suffix = (mode == 1) ? ""
                       : (mode == 2) ? ""
                       : (mode == 3) ? ""
                       : (mode == 4) ? ""
                       : (mode == 5) ?  ""
                       : (mode == 6) ? ""
                       : (mode == 7) ? "" 
                       : (mode == 8) ? ""
                       : (mode == 9) ? ""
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
                                   int M, int N, int k, int P, int Q, int mode, int debug_mode)
{
    Bench res, acc;
    memset(&res,  0, sizeof(res));
    memset(&acc,  0, sizeof(acc));

    int my_rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    for (int i = 0; i < NUM_INVOCATIONS; i++) {
        if (my_rank == 0 && Y != NULL)
            memset(Y, 0, M * k * sizeof(float));

        mpi_test_product(A, X, Y, M, N, k, P, Q, &res, mode, debug_mode);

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

    if (argc < 7) {
        if (my_rank == 0) usage(argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    int M                = atoi(argv[1]);
    int N                = atoi(argv[2]);
    int k                = atoi(argv[3]);
    int P                = atoi(argv[4]);
    int Q                = atoi(argv[5]);
    const char *log_path = argv[6];
    int mode             = (argc >= 8) ? atoi(argv[7]) : 0;
    int do_validate      = (argc >= 9) ? atoi(argv[8]) : 0;
    int debug_mode       = (argc >= 10) ? atoi(argv[9]) : 0;

    if (mode < 0 || mode > 9) {
        if (my_rank == 0)
            fprintf(stderr, "ERROR: invalid mode %d\n", mode);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    if (P * Q != p) {
        if (my_rank == 0)
            fprintf(stderr, "ERROR: P * Q (%d * %d = %d) must be equal to the number of processes (%d)\n",
                    P, Q, P * Q, p);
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

        const char *mode_label = (mode == 0) ? "CUDA naive"
                               : (mode == 1) ? "CUDA optimized naive"
                               : (mode == 2) ? "CUDA row-wise"
                               : (mode == 3) ? "CUDA tiled"
                               : (mode == 4) ? "CUDA texture memory"
                               : (mode == 5) ? "CUDA small k optimized"
                               : (mode == 6) ? "CUDA register tiling"
                               : (mode == 7) ? "OpenMP naive"
                               : (mode == 8) ? "OpenMP optimized"
                               : (mode == 9) ? "OpenMP register blocking"
                               :               "CUDA unknown";

        printf("[MPI] mode=%d (%s)  log -> %s  validate=%d  grid=%dx%d\n",
               mode, mode_label, effective_log, do_validate, P, Q);

        if (logger_init(effective_log) != 0) {
            fprintf(stderr, "ERROR: could not open log file '%s'\n",
                    effective_log);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* Allocate matrices on rank 0 only */
    float *A = NULL, *X = NULL, *Y = NULL;
    if (my_rank == 0) {
        srand(123456789);
        A = generate_matrix(M, N);
        X = generate_matrix(N, k);
        Y = generate_matrix_zero(M, k);
    }

    /* Run benchmark */
    Bench res = run_parallel_matmul(A, X, Y, M, N, k, P, Q, mode, debug_mode);

    /* Print and log results on rank 0 only */
    if (my_rank == 0) {

        if(debug_mode == 1)
            print_assignment(A, X, Y, M, N, k);

        const char *mode_str = (mode == 0) ? "MPI+CUDA (naive)"
                             : (mode == 1) ? "MPI+CUDA (optimized naive)"
                             : (mode == 2) ? "MPI+CUDA (row-wise)"
                             : (mode == 3) ? "MPI+CUDA (tiled)"
                             : (mode == 4) ? "MPI+CUDA (texture memory)"
                             : (mode == 5) ? "MPI+CUDA (small k optimized)"
                             : (mode == 6) ? "MPI+CUDA (register tiling)"
                             : (mode == 7) ? "MPI+OpenMP (naive)"
                             : (mode == 8) ? "MPI+OpenMP (optimized)"
                             : (mode == 9) ? "MPI+OpenMP (register blocking)"
                             :               "MPI (unknown)";

        printf("[%s] P=%d Q=%d  M=%d N=%d k=%d  "
               "invocations=%d  avg_product=%.6f s  GFLOPS=%.4f\n",
               mode_str,
               P, Q,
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