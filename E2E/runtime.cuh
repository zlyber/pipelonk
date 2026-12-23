#pragma once
#include "PLONK/utils/function.cuh"
template <class> struct NTTHyperParam;
#include "bls12_381.h"
#include <openssl/sha.h>
#include <chrono>
#include <array>
#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <cstring>
#include <omp.h>
#include <future>
#include <functional>

using F = cpu::fr;
using D = cuda::fr;
using Params = NTTHyperParam<D>;
using Clock = std::chrono::steady_clock;
using Stream = cudaStream_t;
constexpr size_t MiB = 1ull << 20, GiB = 1024 * MiB;
constexpr int threads = 256;
static_assert(sizeof(F) == 32 && sizeof(D) == 32);
inline int grid(size_t n) {
    return (n + threads - 1) / threads;
}
inline int lg(size_t x) {
    return __builtin_ctzll(x);
}
inline double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
inline void sync() {
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
inline void require(bool ok, const std::string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline F val(uint64_t n) {
    return cpu::bls12_381_fr_mont(n);
}
inline F power(F a, size_t e) {
    F r = val(1);
    while (e) {
        if (e & 1)
            r *= a;
        a *= a;
        e >>= 1;
    }
    return r;
}
inline F root(int l) {
    F r;
    memcpy(&r, Params::forward_roots_of_unity.data() + 8 * l, 32);
    return r;
}
inline SyncedMemory view(void *ptr, size_t bytes) {
    SyncedMemory a(bytes);
    a.set_gpu_data(ptr);
    return a;
}
inline void cp(void *dst, const void *src, size_t bytes, Stream s = 0) {
    if (dst != src)
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s));
}
inline F load1(D *p) {
    F x;
    CUDA_CHECK(cudaMemcpy(&x, p, 32, cudaMemcpyDeviceToHost));
    return x;
}
inline void put1(D *p, F x) {
    CUDA_CHECK(cudaMemcpy(p, &x, 32, cudaMemcpyHostToDevice));
}
struct Plan {
    int logn, gb, ntt, msm, lde1, lde2, quot;
};
// Segment sizes are MiB. Zero denotes an unsplit operator in Table 2.
constexpr Plan table[] = {{20, 24, 32, 0, 0, 0, 256},         {20, 16, 32, 0, 0, 0, 256},
                          {20, 8, 32, 0, 0, 0, 256},          {22, 48, 128, 0, 0, 0, 1024},
                          {22, 24, 128, 128, 1024, 256, 256}, {22, 16, 128, 16, 128, 128, 128},
                          {22, 8, 128, 16, 128, 64, 64},      {24, 80, 512, 0, 0, 0, 256},
                          {24, 48, 512, 512, 4096, 256, 256}, {24, 24, 512, 64, 512, 256, 256},
                          {24, 16, 512, 32, 256, 128, 128},   {24, 8, 16, 16, 128, 128, 128},
                          {26, 80, 512, 64, 512, 256, 256},   {26, 48, 512, 32, 256, 128, 128},
                          {26, 24, 16, 16, 128, 64, 64},      {26, 16, 16, 8, 64, 64, 64},
                          {26, 8, 16, 4, 32, 32, 32}};
struct Poly {
    D *p = nullptr;
    bool gpu = false;
};
struct Arena {
    size_t bytes, used = 0, host = 0, work;
    D *base = nullptr;
    std::vector<void *> pinned;
    Arena(size_t cap, size_t scratch, size_t useful) : work(scratch) {
        size_t free, total;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        // Leave room for the context, transform plans and operator-local reductions.
        size_t reserve = 1024 * MiB;
        require(std::min(free, cap) > scratch + reserve, "workspace exceeds device budget");
        bytes = std::min(useful + work, std::min(free, cap) - reserve);
        CUDA_CHECK(cudaMalloc(&base, bytes));
        used = work;
    }
    D *tmp(size_t offset, size_t count) {
        require((offset + count) * 32 <= work, "workspace slice out of bounds");
        return base + offset;
    }
    Poly alloc(size_t n) {
        size_t size = n * 32;
        if (used + size <= bytes) {
            D *p = base + used / 32;
            used += size;
            return {p, true};
        }
        D *p;
        CUDA_CHECK(cudaMallocHost(&p, size));
        pinned.push_back(p);
        host += size;
        return {p, false};
    }
    ~Arena() {
        for (auto p : pinned)
            cudaFreeHost(p);
        cudaFree(base);
    }
    Arena(const Arena &) = delete;
};
struct Streams {
    Stream lane[3];
    Streams() {
        for (auto &s : lane)
            CUDA_CHECK(cudaStreamCreate(&s));
    }
    ~Streams() {
        for (auto s : lane)
            cudaStreamDestroy(s);
    }
};
