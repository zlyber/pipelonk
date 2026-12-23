#pragma once
#include "runtime.cuh"

// Windowed powers for omega_(8N), the coset generator, and their inverses.
// Tables are read-only for all streams. Exponents here are < 2^29.
struct Pow {
    D *d;
    __device__ D get(unsigned i) const { return d[i & 32767] * d[32768 + (i >> 15)]; }
};
struct Domain {
    Pow w, wi, g, gi;
    D *small, *invSmall;
    int logn;
};
struct Roots {
    Domain dom{};
    D *mem;
    Roots(int logn) {
        constexpr int stride = 65536;
        std::vector<F> host(stride * 4 + 2048);
        F w = root(logn + 3), g = val(7);
        require(power(w, 8) == root(logn), "inconsistent roots");
        int j = 0;
        for (F x : std::array<F, 4>{w, F(1 / w), g, F(1 / g)}) {
            for (int u = 0; u < 2; u++) {
                F a = val(1);
                for (int i = 0; i < 32768; i++) {
                    host[j++] = a;
                    a *= x;
                }
                x = a;
            }
        }
        F a = val(1), b = val(1), r = root(10), ri = 1 / r;
        for (int i = 0; i < 1024; i++) {
            host[j + i] = a;
            host[j + 1024 + i] = b;
            a *= r;
            b *= ri;
        }
        CUDA_CHECK(cudaMalloc(&mem, host.size() * 32));
        CUDA_CHECK(cudaMemcpy(mem, host.data(), host.size() * 32, cudaMemcpyHostToDevice));
        dom = {
            {mem}, {mem + stride}, {mem + 2 * stride}, {mem + 3 * stride}, mem + j, mem + j + 1024,
            logn};
    }
    ~Roots() { cudaFree(mem); }
};
__device__ inline unsigned tid() {
    return blockIdx.x * blockDim.x + threadIdx.x;
}

// Split i = u*B+v, frequency = k+H*s. The column transform is H points.
// Each of the eight disjoint cosets of H_N needs only N elements.
__global__ void columns(D *dst, const D *src, int h, int b, Domain d, int coset) {
    unsigned i = tid(), u = i / b, v = i % b;
    D x = src[i];
    if (coset >= 0)
        x *= d.g.get(i) * d.w.get(i * coset);
    dst[v * h + u] = x;
}
__global__ void twist(D *out, const D *col, int h, int b, Domain d, bool coset) {
    unsigned i = tid(), k = i / b, v = i % b;
    D x = col[v * h + k];
    if (b > 1)
        x *= (coset ? d.w : d.wi).get(k * v * 8);
    out[i] = x;
}
// Independent short radix-2 transforms. A CTA handles multiple small rows.
template <bool inverse>
__global__ void rows_fft(D *out, const D *in, int logK, int rows, int start, Domain dom,
                         const D *scale, bool natural) {
    extern __shared__ uint4 storage[];
    D *sh = (D *)storage;
    int K = 1 << logK, width = K;
    int j = threadIdx.x, block = blockDim.x * 2;
    int offset = blockIdx.x * block;
    D *roots = inverse ? dom.invSmall : dom.small;
    for (int t = j; t < block; t += blockDim.x) {
        int row = (offset + t) >> logK, v = t & (K - 1);
        int rev = logK ? __brev((unsigned)v) >> (32 - logK) : 0;
        D x;
        x.zero();
        if (row < rows && v < width)
            x = in[row * width + v];
        sh[t - v + rev] = x;
    }
    __syncthreads();
    for (int m = 1; m < K; m *= 2) {
        int i = j + (j & -m);
        D a = sh[i], b = sh[i + m] * roots[(j & (m - 1)) * (512 / m)];
        sh[i] = a + b;
        sh[i + m] = a - b;
        __syncthreads();
    }
    for (int t = j; t < block; t += blockDim.x) {
        int row = (offset + t) >> logK, v = t & (K - 1);
        if (row >= rows)
            continue;
        D x = sh[t];
        if (inverse) {
            x *= *scale;
            if (!natural)
                x *= dom.wi.get(8 * (start + row) * v);
        }
        out[natural ? v * rows + row : offset + t] = x;
    }
}
__global__ void transpose_rows(D *dst, const D *src, int rows, int K) {
    unsigned i = tid();
    dst[(i % K) * rows + i / K] = src[i];
}
__global__ void finish_coset(D *dst, const D *src, int h, int b, int coset, Domain d) {
    unsigned i = tid(), u = i / b, v = i % b;
    dst[i] = src[v * h + u] * d.gi.get(i) * d.wi.get(i * coset);
}
struct Transforms {
    Ntt forward{32};
    Intt inverse{32};
    Roots roots;
    Domain dom;
    int n, B, H, K, baseB;
    D *scale;
    Transforms(Plan p) : roots(p.logn), dom(roots.dom), n(1 << p.logn) {
        B = p.lde1 ? std::max(1, int(n * 32ull / (p.lde1 * MiB))) : 1;
        H = n / B;
        K = B;
        baseB = int(n * 32ull / (p.ntt * MiB));
        require(K <= 1024 && H >= 1 << 18 && n / baseB >= 1 << 18, "unsupported split");
        CUDA_CHECK(cudaMalloc(&scale, 64));
        put1(scale, 1 / val(K));
        put1(scale + 1, 1 / val(baseB));
    }
    ~Transforms() { cudaFree(scale); }
    void fft(D *p, int len, bool inv, Stream s) {
        cuda::ntt_zkp_cuda_(view(p, 32ull * len), inv ? inverse.Params : forward.Params, inv, s);
    }
    template <bool inv>
    void short_fft(D *dst, D *src, int count, int start, Stream s, bool natural = false) {
        int k = natural ? baseB : K;
        int block = std::max(128, k / 2);
        rows_fft<inv><<<(count * k + 2 * block - 1) / (2 * block), block, block * 64, s>>>(
            dst, src, lg(k), count, start, dom, scale + int(natural), natural);
    }
    void interpolate(Poly in, Poly out, D *tmp, Stream s) {
        D *a = tmp, *b = tmp + n;
        cp(a, in.p, n * 32ull, s);
        if (baseB == 1)
            fft(a, n, true, s);
        else {
            int h = n / baseB;
            columns<<<grid(n), threads, 0, s>>>(b, a, h, baseB, dom, -1);
            for (int i = 0; i < baseB; i++)
                fft(b + i * h, h, true, s);
            twist<<<grid(n), threads, 0, s>>>(a, b, h, baseB, dom, false);
            short_fft<true>(b, a, h, 0, s, true);
            a = b;
        }
        cp(out.p, a, n * 32ull, s);
    }
    void first(Poly in, Poly out, D *tmp, Stream s, int coset) {
        D *a = tmp, *b = tmp + n;
        cp(a, in.p, n * 32ull, s);
        columns<<<grid(n), threads, 0, s>>>(b, a, H, B, dom, coset);
        for (int j = 0; j < B; j++)
            fft(b + j * H, H, false, s);
        twist<<<grid(n), threads, 0, s>>>(a, b, H, B, dom, true);
        cp(out.p, a, n * 32ull, s);
    }
    void recover(Poly intermediate, Poly out, D *tmp, Stream s, int coset) {
        cp(tmp, intermediate.p, 32ull * n, s);
        for (int j = 0; j < B; j++)
            fft(tmp + j * H, H, true, s);
        finish_coset<<<grid(n), threads, 0, s>>>(tmp + n, tmp, H, B, coset, dom);
        cp(out.p, tmp + n, 32ull * n, s);
    }
};
