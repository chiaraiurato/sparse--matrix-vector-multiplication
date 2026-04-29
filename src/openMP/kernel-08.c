#define TILE_I 64
#define TILE_J 64
#define TILE_L 32 // Tiling anche sulla dimensione interna

void matmul_openmp_opt(const float *A, const float *X, float *Y, int mb, int nb, int k) {
    #pragma omp parallel for collapse(2) schedule(static)
    for (int i0 = 0; i0 < mb; i0 += TILE_I) {
        for (int j0 = 0; j0 < k; j0 += TILE_J) {
            
            // Inizializziamo i limiti per evitare i ternary operator nei cicli caldi
            int i_max = (i0 + TILE_I > mb) ? mb : i0 + TILE_I;
            int j_max = (j0 + TILE_J > k) ? k : j0 + TILE_J;

            // Tiling sulla dimensione NB per mantenere i dati in L1
            for (int l0 = 0; l0 < nb; l0 += TILE_L) {
                int l_max = (l0 + TILE_L > nb) ? nb : l0 + TILE_L;

                for (int i = i0; i < i_max; i++) {
                    for (int l = l0; l < l_max; l++) {
                        float a_val = A[i * nb + l];
                        
                        // Il compilatore ora può vettorizzare questo molto meglio
                        #pragma omp simd
                        for (int j = j0; j < j_max; j++) {
                            Y[i * k + j] += a_val * X[l * k + j];
                        }
                    }
                }
            }
        }
    }
}