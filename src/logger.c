//logger.c

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../lib/err.h"
#include "../lib/logger.h"

static FILE *log = NULL;

int logger_init(const char *log_path) {
    if (log) return 0;

    // Check if file already exists and has content
    int write_header = 1;
    FILE *check = fopen(log_path, "r");
    if (check) {
        fseek(check, 0, SEEK_END);
        if (ftell(check) > 0) write_header = 0;  // file exists and is non-empty
        fclose(check);
    }

    log = fopen(log_path, "a");  // "a" instead of "w"
    if (!log) return -1;

    if (write_header) {
        fprintf(log, "benchmark,M,N,k,avg_time,gflops\n");
        fflush(log);
    }
    return 0;
}

void logger_close(void) {
      if (log) {
            fflush(log);
            fclose(log);
            log = NULL;
      }
}

void log_benchmark(const char* name, int M, int N, int k, double avg_time, double gflops) {
    if (!log) return;
    fprintf(log, "%s,%d,%d,%d,%f,%f\n", name, M, N, k, avg_time, gflops);
    fflush(log);
}
