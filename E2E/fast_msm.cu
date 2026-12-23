// Streaming Pippenger on the artifact's Fr, G1 and signed-digit kernels.
// This TU keeps the artifact header's internal sort kernels local to E2E.
#include "PLONK/utils/mont/cuda/curve_def.cuh"
#include "PLONK/utils/zkp/cuda/ec/xyzz_t.hpp"
#include <cooperative_groups.h>
#include <cuda.h>
#include <cassert>
#include <iostream>
#include <vector>
#include <stdexcept>
namespace streaming {
#include "PLONK/utils/zkp/cuda/sppark_msm/pippenger.cuh"

using Bucket = xyzz_t<cuda::fq>;
using Stored = Bucket::mem_t;
using Point = Bucket::affine_t::mem_t;
static_assert(sizeof(Stored) == 192 && sizeof(Point) == 96);

// The breakdown kernel packs the sign in bit 31 and the absolute value
// modulo 2^(w-1) in the low bits. As in sppark, spread the partial high
// window over sub-buckets, which integrate() weights as a single digit.
__device__ inline unsigned bucket_id(unsigned v, unsigned i, int shift, int mask) {
    return (((v - 1) << shift) | (i & ((1u << shift) - 1))) & mask;
}

template <bool scatter>
__global__ void distribute(unsigned *counts, const unsigned *digits, unsigned *index, int m,
                           int rows, int shift) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    int win = blockIdx.y;
    unsigned v = digits[win * m + i];
    if (!v)
        return;
    int bucket = win * rows + bucket_id(v, i, win == gridDim.y - 1 ? shift : 0, rows - 1);
    unsigned pos = atomicAdd(counts + bucket, 1u);
    if (scatter)
        index[win * m + pos] = i | (v & 0x80000000u);
}

// Exclusive prefix per window. The scatter atomics turn the exclusive
// starts into inclusive ends, so no second prefix buffer is needed.
__global__ void starts(unsigned *hist, int rows) {
    __shared__ unsigned totals[32];
    unsigned *row = hist + blockIdx.x * rows;
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned carry = 0;
    for (int i = 0; i < rows; i += blockDim.x) {
        unsigned x = row[i + t], v = x;
        for (int d = 1; d < 32; d *= 2) {
            unsigned y = __shfl_up_sync(0xffffffff, v, d);
            if (lane >= d)
                v += y;
        }
        if (lane == 31)
            totals[warp] = v;
        __syncthreads();
        if (!warp) {
            unsigned a = totals[lane];
            for (int d = 1; d < 32; d *= 2) {
                unsigned b = __shfl_up_sync(0xffffffff, a, d);
                if (lane >= d)
                    a += b;
            }
            totals[lane] = a;
        }
        __syncthreads();
        row[i + t] = carry + v - x + (warp ? totals[warp - 1] : 0);
        carry += totals[31];
        __syncthreads();
    }
}

// Group buckets by their lengths so the threads of a warp finish together.
// Issue large buckets first to avoid a long tail in the last blocks.
template <bool scatter>
__global__ void rank_buckets(const unsigned *ends, unsigned *lengths, unsigned *order, int rows,
                             unsigned shards) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned len = ends[i] - ((i & (rows - 1)) ? ends[i - 1] : 0);
    // Spread equal lengths across independent counters to reduce contention.
    // Saturation only affects issue order. update() reads the full length.
    unsigned key = 1023 - min(len, 1024u / shards - 1) * shards - (i & (shards - 1));
    unsigned pos = atomicAdd(lengths + key, 1u);
    if (scatter)
        order[pos] = i;
}

__global__ void update(Stored *buckets, const Point *points, const unsigned *ids,
                       const unsigned *ends, int m, int rows, bool first, const unsigned *order) {
    int x = order[blockIdx.x * blockDim.x + threadIdx.x];
    unsigned start = (x & (rows - 1)) ? ends[x - 1] : 0, end = ends[x];
    if (start == end) {
        if (first)
            buckets[x].inf();
        return;
    }
    Bucket sum;
    if (first)
        sum.inf();
    else
        sum = buckets[x];
    ids += (x / rows) * m;
    for (unsigned i = start; i < end; i++) {
        unsigned digit = ids[i];
        Bucket::affine_t p = points[digit & 0x7fffffff];
        sum.add(p, digit >> 31);
    }
    buckets[x] = sum;
}
} // namespace streaming

static void check_async(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void stream_msm_tile(void *workspace, void *result, const void *srs, const void *scalars, int m,
                     int w, int sm, bool first, bool last, cudaStream_t s) {
    using namespace streaming;
    int nw = 254 / w + 1, rows = 1 << (w - 1), count = nw * rows;
    auto buckets = (Stored *)workspace;
    auto hist = (unsigned *)(buckets + count);
    auto digits = hist + count;
    auto ids = digits + nw * m;
    check_async(cudaMemsetAsync(hist, 0, 4ull * count, s));
    breakdown<cuda::fr>
        <<<sm * 2, 1024, 32768, s>>>(digits, (const cuda::fr *)scalars, m, m, nw, w, true);
    dim3 grid(m / 256, nw);
    distribute<false><<<grid, 256, 0, s>>>(hist, digits, ids, m, rows, nw * w - 255);
    starts<<<nw, 1024, 0, s>>>(hist, rows);
    distribute<true><<<grid, 256, 0, s>>>(hist, digits, ids, m, rows, nw * w - 255);
    auto lengths = ids + nw * m;
    auto order = lengths + 1024;
    check_async(cudaMemsetAsync(lengths, 0, 4096, s));
    unsigned shards = 16;
    while (shards > 1 && 4ull * m * shards >= 1024ull * rows)
        shards /= 2;
    rank_buckets<false><<<count / 256, 256, 0, s>>>(hist, lengths, order, rows, shards);
    starts<<<1, 1024, 0, s>>>(lengths, 1024);
    rank_buckets<true><<<count / 256, 256, 0, s>>>(hist, lengths, order, rows, shards);
    update<<<count / 128, 128, 0, s>>>(buckets, (const Point *)srs, ids, hist, m, rows, first,
                                       order);
    if (last) {
        integrate<Bucket><<<nw, 256, 256 * sizeof(Bucket), s>>>(buckets, nw, w, 255);
        check_async(cudaMemcpy2DAsync(result, 512 * sizeof(Bucket), buckets, rows * sizeof(Bucket),
                                      512 * sizeof(Bucket), nw, cudaMemcpyDeviceToDevice, s));
    }
}
