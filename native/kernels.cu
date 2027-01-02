#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {
constexpr int threads = 256;

// All 256 threads participate, including lanes past the last sample.
__device__ double sum_block(double value, double* scratch) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    for (int d = 16; d; d >>= 1)
        value += __shfl_down_sync(0xffffffff, value, d);
    if (!lane) scratch[warp] = value;
    __syncthreads();
    if (!warp) {
        value = lane < threads / 32 ? scratch[lane] : 0.;
        for (int d = 16; d; d >>= 1)
            value += __shfl_down_sync(0xffffffff, value, d);
        if (!lane) scratch[0] = value;
    }
    __syncthreads();
    double result = scratch[0];
    __syncthreads();
    return result;
}

__device__ int dose(int code, bool flip) {
    // PLINK SNP-major BED. 01 is missing and is handled by the caller.
    int first = (code == 0) ? 2 : (code == 2);
    return flip ? 2 - first : first;
}

__global__ void unpack(const uint8_t* packed, double* output, int64_t n, bool flip) {
    __shared__ double scratch[threads/32];
    const int64_t stride = (n + 3) / 4;
    packed += blockIdx.x * stride;
    output += blockIdx.x * n;
    double sum = 0., observed = 0.;
    for (int64_t j = threadIdx.x; j < stride; j += threads) {
        unsigned byte = packed[j];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int code = (byte >> (2*k)) & 3;
            if (4*j+k < n && code != 1) {
                sum += dose(code, flip);
                observed += 1.;
            }
        }
    }
    const double total = sum_block(sum, scratch);
    const double count = sum_block(observed, scratch);
    const double mean = count ? total/count : 0.;
    // Read the small packed array twice to avoid materializing masks or indices.
    for (int64_t i = threadIdx.x; i < n; i += threads) {
        int code = (packed[i/4] >> (2*(i&3))) & 3;
        output[i] = code == 1 ? mean : dose(code, flip);
    }
}

template<bool weighted, bool normalize>
__global__ void moments(const double* input, const double* weights, double* result,
                        int64_t n, double df) {
    __shared__ double scratch[threads/32];
    const int64_t offset = blockIdx.x*n;
    double value = 0.;
    for (int64_t i=threadIdx.x; i<n; i+=threads) {
        double x = input[offset+i];
        value += (weighted ? weights[i] : 1.) * (x*x);
    }
    double ss = sum_block(value, scratch);
    if constexpr (normalize) {
        double divisor = fmax(sqrt(ss)/sqrt(df), 1.e-10);
        for (int64_t i=threadIdx.x; i<n; i+=threads)
            result[offset+i] = input[offset+i]/divisor;
    } else if (threadIdx.x == 0) result[blockIdx.x] = ss;
}
} // namespace

void unpack_cuda(const uint8_t* x, double* y, int64_t n, int m, bool flip, cudaStream_t stream) {
    unpack<<<m,threads,0,stream>>>(x,y,n,flip);
}
void normalize_cuda(double* x, int64_t n, int m, double df, cudaStream_t stream) {
    moments<false,true><<<m,threads,0,stream>>>(x,nullptr,x,n,df);
}
void ss_cuda(const double* x, const double* w, double* y, int64_t n, int m, cudaStream_t stream) {
    if (w) moments<true,false><<<m,threads,0,stream>>>(x,w,y,n,0.);
    else moments<false,false><<<m,threads,0,stream>>>(x,nullptr,y,n,0.);
}


#include "corrections.cuh"
