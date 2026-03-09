//logger.c

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../lib/err.h"
#include "../lib/logger.h"

static FILE *log = NULL;

int logger_init(const char *log_path) {
      if (log) {
            // already opened
            return 0;
      }
      log = fopen(log_path, "w");
      if (!log) {
            return -1;
      }
      // CSV header
      fprintf(log, "matrix,format,benchmark,rows,cols,nnz,"
                   "duration,gflops\n");
      fflush(log);
      return 0;
}

void logger_close(void) {
      if (log) {
            fflush(log);
            fclose(log);
            log = NULL;
      }
}

void log_dense_benchmark(const char* name, int M, int N, int k, double avg_time, double gflops) {
    if (!log) return;
    fprintf(log, "%s,DENSE,serial,%d,%d,%d,%f,%f\n", 
            name, M, N, k, avg_time, gflops);
    fflush(log);
}
