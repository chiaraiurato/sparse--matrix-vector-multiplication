#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mpi.h>
#include "../lib/logger.h"
#include "../lib/utils.h"
#include "../lib/matrix.h"
#include "../lib/mpi.h"

// my_rank =tipo di processo (root = 0, child = 1,2,...); p = numero totale di processi

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: mpirun -np <P*Q> %s <M> <N> <k> <P> <Q> <log_path>\n"
        "  P x Q must equal the number of MPI processes\n", prog);
}

double run_parallel_matmul(A, X, Y, M, N, k){
    Bench res;
    mpi_test_product(A, X, Y, M, N, k, &res);
    return res.product_time;
}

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

    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int k = atoi(argv[3]);
    const char *log_path = argv[4];

    // if (P * Q != p) {
    //     if (my_rank == 0)
    //         fprintf(stderr, "ERROR: P*Q=%d but np=%d\n", P * Q, p);
    //     MPI_Finalize();
    //     return EXIT_FAILURE;
    // }

    // if (M % P != 0 || N % Q != 0) {
    //     if (my_rank == 0)
    //         fprintf(stderr, "ERROR: M must be divisible by P, N by Q\n");
    //     MPI_Finalize();
    //     return EXIT_FAILURE;
    // }

    if (my_rank == 0) {
        if (logger_init(log_path) != 0) {
            fprintf(stderr, "ERROR: could not open log '%s'\n", log_path);
            MPI_Finalize();
            return EXIT_FAILURE;
        }
    }

    // Setup 2D grid                                                       
    // Grid g;
    // grid_init(&g, P, Q, M, N, k);

    // int lr = g.local_rows;   // M / P
    // int lc = g.local_cols;   // N / Q

    // Allocate and fill A and X on rank 0 only
    float *A = NULL, *X = NULL, *Y = NULL;
    if (my_rank == 0) {
        A = generate_matrix(M, N);
        X = generate_matrix(N, k);
        Y = generate_matrix_zero(M, k);
    }

    for (int inv = 0; inv < NUM_INVOCATIONS; inv++) { // NUM_INVOCATIONS = # test che eseguiamo
        run_parallel_matmul(A, X, Y, M, N, k);
    }

    // Local buffers for A, X, Y on each process
    // float *local_A = (float *)malloc(lr * lc * sizeof(float));
    // float *local_X = (float *)malloc(lc * k  * sizeof(float));
    // float *local_Y = (float *)calloc(lr * k,   sizeof(float));

    // // Distribute A and X to all processes
    // scatter_A(&g, A, local_A);
    // distribute_X(&g, X, local_X);

    // // Begin reductions and local matmuls
    // MPI_Barrier(g.cart_comm);
    // double start_t = now();

    // for (int inv = 0; inv < NUM_INVOCATIONS; inv++) {
    //     // Reset local_Y each invocation
    //     memset(local_Y, 0, lr * k * sizeof(float));

    //     // Local dense matmul: local_Y (lr x k) = local_A (lr x lc) * local_X (lc x k)
    //     //TODO: implement matmul_serial but optimized with index reordering and blocking for better cache performance
    //     //matmul_serial(local_A, local_X, local_Y, lr, lc, k);

    //     // Reduce partial Y along each process row to column 0
    //     reduce_Y(&g, local_Y, Y);
    // }

    // MPI_Barrier(g.cart_comm);
    // double end_t = now();

    // // Rank 0 computes average time and GFLOPS, logs result
    // if (my_rank == 0) {
    //     double avg_time = (end_t - start_t) / NUM_INVOCATIONS;
    //     double gflops   = compute_gflops_dense(avg_time, M, N, k);

    //     printf("[MPI] P=%d Q=%d M=%d N=%d k=%d -> Avg: %.6f s, GFLOPS: %.4f\n",
    //            P, Q, M, N, k, avg_time, gflops);
    //     log_dense_benchmark("MPI", M, N, k, avg_time, gflops);
    // }

    // Cleanup
    // free(local_A);
    // free(local_X);
    // free(local_Y);
    if (my_rank == 0) {
        free(A); free(X); free(Y);
        logger_close();
    }

    //grid_free(&g);
    MPI_Finalize();
    return EXIT_SUCCESS;
}