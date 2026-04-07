#ifndef VALIDATION_H
#define VALIDATION_H

typedef struct {
    double inf_norm_diff;   /* ||Y_seq - Y_par||_inf                       */
    double inf_norm_ref;    /* ||Y_seq||_inf                               */
    double relative_error;  /* inf_norm_diff / inf_norm_ref                */
    int    pass;            /* 1 if relative_error < REL_TOL, 0 otherwise  */
    int    M, N, k;
} ValidationResult;


#define VALIDATION_REL_TOL 1e-4

ValidationResult validate_result(const float *A,
                                  const float *X,
                                  const float *Y_parallel,
                                  int M, int N, int k);

void print_validation(const ValidationResult *vr);

void log_validation(const char *log_path, const ValidationResult *vr,
                    const char *mode_str);

#endif /* VALIDATION_H */