#include <sidewinder/sgemm.cuh>
#include <cublas_v2.h>
#include <cstdio>

namespace sidewinder {

namespace {

cublasHandle_t get_shared_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        const cublasStatus_t st = cublasCreate(&handle);
        if (st != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "[cuBLAS ERROR] cublasCreate failed (%d)\n", static_cast<int>(st));
            handle = nullptr;
        }
    }
    return handle;
}

} // namespace

// Row-major C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N]
// cuBLAS expects column-major matrices, so we compute:
//   C^T[N, M] = alpha * B^T[N, K] * A^T[K, M] + beta * C^T[N, M]
// which writes the exact row-major C[M, N] layout in memory.
cudaError_t launch_cublas_sgemm(
    const SgemmParams& params,
    cudaStream_t stream
) {
    cublasHandle_t handle = get_shared_cublas_handle();
    if (handle == nullptr) {
        return cudaErrorInitializationError;
    }

    if (cublasSetStream(handle, stream) != CUBLAS_STATUS_SUCCESS) {
        return cudaErrorUnknown;
    }

    const cublasStatus_t st = cublasSgemm(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        params.n,
        params.m,
        params.k,
        &params.alpha,
        params.b_ptr, params.n,
        params.a_ptr, params.k,
        &params.beta,
        params.c_ptr, params.n
    );

    return (st == CUBLAS_STATUS_SUCCESS) ? cudaSuccess : cudaErrorUnknown;
}

} // namespace sidewinder
