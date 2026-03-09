cmake_minimum_required(VERSION 3.5)
project(parallel-matrix-vector-multiplication C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_FLAGS "-O3 -march=native")

include_directories(include)


add_library(utils_mod   src/utils.c)
add_library(vec_mod     src/vector.c)
add_library(log_mod     src/logger.c)
add_library(serial_mod     src/serial.c)

# The main executable
add_executable(parallel-matrix-vector-multiplication src/main.c)

target_link_libraries(parallel-matrix-vector-multiplication
    PRIVATE
      log_mod       # main → logger
      serial_mod    # main → serial
      vec_mod       # serial → vector
      utils_mod     # serial → utils
)