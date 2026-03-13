cmake_minimum_required(VERSION 3.5)
project(parallel-matrix-vector-multiplication C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_FLAGS "-O3 -march=native")

find_package(MPI REQUIRED)
include_directories(SYSTEM ${MPI_INCLUDE_PATH})


add_library(utils_mod   src/utils.c)
add_library(log_mod     src/logger.c)
add_library(matrix_mod  src/matrix.c)
add_library(mpi_mod     src/mpi.c)

target_include_directories(mpi_mod PRIVATE ${MPI_C_INCLUDE_DIRS})
target_link_libraries(mpi_mod PRIVATE MPI::MPI_C)

# The main executable
add_executable(main_serial src/main_serial.c)

target_link_libraries(main_serial
    PRIVATE
      log_mod       # main → logger
      utils_mod     # serial → utils
      matrix_mod    # main → matrix
)

add_executable(main_mpi src/main_mpi.c)
target_include_directories(main_mpi PRIVATE ${MPI_C_INCLUDE_DIRS})
target_link_libraries(main_mpi
    PRIVATE
        log_mod
        utils_mod
        matrix_mod
        mpi_mod
        MPI::MPI_C
)
