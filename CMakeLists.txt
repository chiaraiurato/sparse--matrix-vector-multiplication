#cmake_minimum_required(VERSION 3.5)
#project(parallel-matrix-vector-multiplication C CUDA)

cmake_minimum_required(VERSION 3.5)
set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability (e.g. 80 for sm_80)")
set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
project(parallel-matrix-vector-multiplication C CUDA)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_FLAGS "-O3 -march=native")  

find_package(MPI REQUIRED)
find_package(OpenMP REQUIRED)

include_directories(SYSTEM ${MPI_INCLUDE_PATH})

#set(CUDA_ARCH "75" CACHE STRING "CUDA compute capability (e.g. 80 for sm_80)")
#set(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH})
set(CMAKE_CUDA_FLAGS "-O3")


add_library(utils_mod   src/utils.c)
add_library(log_mod     src/logger.c)
add_library(matrix_mod  src/matrix.c)

# CUDA kernels
#add_library(cuda_mod   src/mat_mul.cu)
#set_target_properties(cuda_mod PROPERTIES
    #CUDA_SEPARABLE_COMPILATION ON
#)


# ------------------------------------------------------------
# OpenMP CPU kernel
# ------------------------------------------------------------
add_library(omp_mod src/mat_mul_omp.c)
target_compile_options(omp_mod PRIVATE ${OpenMP_C_FLAGS})
target_link_libraries(omp_mod PUBLIC OpenMP::OpenMP_C)


# CUDA kernels
add_library(cuda_mod STATIC src/mat_mul.cu)
set_target_properties(cuda_mod PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)


# # MPI parallelization 
# add_library(mpi_mod     src/mpi.c)
# target_include_directories(mpi_mod PRIVATE ${MPI_C_INCLUDE_DIRS} src)
# target_link_libraries(mpi_mod
#     PUBLIC
#         MPI::MPI_C
#         cuda_mod
# )
# target_include_directories(cuda_mod PUBLIC src) 

# ------------------------------------------------------------
# MPI parallelization layer (links both CUDA and OpenMP kernels)
# ------------------------------------------------------------
add_library(mpi_mod src/mpi.c)
target_include_directories(mpi_mod PRIVATE ${MPI_C_INCLUDE_DIRS} src)
target_link_libraries(mpi_mod
    PUBLIC
        MPI::MPI_C
        cuda_mod
        omp_mod
)
# Propagate -fopenmp to anything that links mpi_mod
target_compile_options(mpi_mod PUBLIC ${OpenMP_C_FLAGS})
 


# Serial execution
add_executable(main_serial src/main_serial.c)

target_link_libraries(main_serial
    PRIVATE
      log_mod       # main → logger
      utils_mod     # serial → utils
      matrix_mod    # main → matrix
)

#add_executable(main_mpi src/main_mpi.c)
#target_include_directories(main_mpi PRIVATE ${MPI_C_INCLUDE_DIRS})
#target_link_libraries(main_mpi
#    PRIVATE
#        log_mod
#        utils_mod
#        matrix_mod
#      mpi_mod
#       MPI::MPI_C
#)


# # MPI + CUDA execution
# add_executable(main_mpi 
#         src/main_mpi.c
#         #src/mat_mul.cu
# )
# set_target_properties(main_mpi PROPERTIES
#     CUDA_SEPARABLE_COMPILATION ON
#     CUDA_RESOLVE_DEVICE_SYMBOLS ON
# )

# target_include_directories(main_mpi PRIVATE ${MPI_C_INCLUDE_DIRS} src)
# target_link_libraries(main_mpi
#     PRIVATE
#         log_mod
#         utils_mod
#         matrix_mod
#         mpi_mod
#         cuda_mod
#         MPI::MPI_C
#         cudart        
# )

# ------------------------------------------------------------
# MPI + CUDA / MPI + OpenMP executable
# ------------------------------------------------------------
add_executable(main_mpi src/main_mpi.c)
set_target_properties(main_mpi PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
target_include_directories(main_mpi PRIVATE ${MPI_C_INCLUDE_DIRS} src)
target_link_libraries(main_mpi
    PRIVATE
        log_mod
        utils_mod
        matrix_mod
        mpi_mod
        cuda_mod
        omp_mod
        MPI::MPI_C
        OpenMP::OpenMP_C
        cudart
)
