/*
 * validation.c
 *
 * Compute relative error for Y = A * X as:
 *
 *   RelativeError = ||Y_seq - Y_par||_inf / ||Y_seq||_inf
 *
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../lib/validation.h"
#include "../lib/main_serial.h"

ValidationResult validate_result(const float *A,
                                  const float *X,
                                  const float *Y_parallel,
                                  int M, int N, int k)
{
    ValidationResult vr;
    memset(&vr, 0, sizeof(vr));
    vr.M = M; vr.N = N; vr.k = k;

    float *Y_ref = (float *)malloc((size_t)M * k * sizeof(float));
    if (!Y_ref) {
        vr.pass = -1;
        return vr;
    }
    matmul_serial(A, X, Y_ref, M, N, k);

    double normNum = 0.0;
    double normDen = 0.0;

    for (int i = 0; i < M; i++) {
        double rowNormNum = 0.0;
        double rowNormDen = 0.0;
        
        for (int j = 0; j < k; j++) {
            int idx = i * k + j;
            rowNormNum += fabsf(Y_parallel[idx] - Y_ref[idx]);
            rowNormDen += fabsf(Y_ref[idx]);
        }

        if (normNum < rowNormNum) {
            normNum = rowNormNum;
        }
        if (normDen < rowNormDen) {
            normDen = rowNormDen;
        }
    }

    if (normDen < 1e-30) {
        vr.relative_error = normNum; 
    } else {
        vr.relative_error = normNum / normDen;
    }

    vr.pass = (vr.relative_error < VALIDATION_REL_TOL) ? 1 : 0;

    free(Y_ref);
    return vr;
}

void print_validation(const ValidationResult *vr)
{
    const char *status = (vr->pass ==  1) ? "PASS"
                       : (vr->pass ==  0) ? "FAIL"
                       :                    "ERROR";

    printf("[VALIDATION] M=%d N=%d k=%d  "
           "||diff||_inf=%.3e  ||ref||_inf=%.3e  "
           "rel_err=%.3e  tol=%.0e  -> %s\n",
           vr->M, vr->N, vr->k,
           vr->inf_norm_diff,
           vr->inf_norm_ref,
           vr->relative_error,
           (double)VALIDATION_REL_TOL,
           status);

    if (vr->pass == 0) {
        fprintf(stderr,
                "[VALIDATION] FAIL: relative error %.3e exceeds tolerance %.0e\n",
                vr->relative_error, (double)VALIDATION_REL_TOL);
    }
}

void log_validation(const char *log_path, const ValidationResult *vr,
                    const char *mode_str)
{
    if (!log_path) return;

    FILE *f = fopen(log_path, "a");
    if (!f) return;

    fprintf(f,
            "# VALIDATION,%s,M=%d,N=%d,k=%d,"
            "inf_norm_diff=%.6e,inf_norm_ref=%.6e,rel_err=%.6e,%s\n",
            mode_str,
            vr->M, vr->N, vr->k,
            vr->inf_norm_diff,
            vr->inf_norm_ref,
            vr->relative_error,
            vr->pass == 1 ? "PASS" : "FAIL");

    fclose(f);
}