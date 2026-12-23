#pragma once
#include "runtime.cuh"
// ABI of the bundled PLONK/blst/src/server.c. Coordinates are Montgomery Fp.
struct Point {
    uint64_t data[18];
};
struct Affine {
    uint64_t data[12];
};
extern "C" {
const Point *blst_p1_generator();
void blst_p1_double(Point *, const Point *);
void blst_p1_mult(Point *, const Point *, const unsigned char *, size_t);
void blst_p1_add_or_double(Point *, const Point *, const Point *);
void blst_p1s_to_affine(Affine *, const Point *const *, size_t);
void blst_p1_compress(unsigned char *, const Point *);
int blst_p1_is_equal(const Point *, const Point *);
int blst_p1_on_curve(const Point *);
}
inline Point mul(Point p, F s) {
    Point q;
    s.from();
    blst_p1_mult(&q, &p, (unsigned char *)&s, 255);
    return q;
}
inline Point add(Point p, Point q) {
    Point r;
    blst_p1_add_or_double(&r, &p, &q);
    return r;
}
inline Point G() {
    return *blst_p1_generator();
}
inline bool eq(Point p, Point q) {
    return blst_p1_is_equal(&p, &q);
}
inline std::array<unsigned char, 48> encode(Point p) {
    std::array<unsigned char, 48> b{};
    blst_p1_compress(b.data(), &p);
    return b;
}
// PUBLIC, deliberately insecure test SRS for reproducible timings only.
// Generate disjoint runs of consecutive doubles and batch-normalize off the clock.
inline void setup_srs(Affine *out, size_t n) {
    constexpr int span = 4096;
#pragma omp parallel for num_threads(16)
    for (size_t i = 0; i < n; i += span) {
        Point v[span];
        v[0] = mul(G(), power(val(2), i));
        for (int j = 1; j < span; j++)
            blst_p1_double(v + j, v + j - 1);
        const Point *first[] = {v, nullptr};
        blst_p1s_to_affine(out + i, first, span);
    }
}
struct Transcript {
    std::vector<unsigned char> data;
    void append(std::string key, const void *p, size_t n) {
        data.insert(data.end(), key.begin(), key.end());
        data.push_back(0);
        auto bytes = (const unsigned char *)p;
        data.insert(data.end(), bytes, bytes + n);
    }
    void append(std::string key, Point p) {
        auto b = encode(p);
        append(key, b.data(), b.size());
    }
    void append(std::string key, F s) {
        s.from();
        append(key, &s, 32);
    }
    F challenge(std::string key) {
        append("challenge", key.data(), key.size());
        unsigned char digest[64];
        SHA512(data.data(), data.size(), digest);
        F s;
        s.to(digest, 64);
        append(key, s);
        return s;
    }
};
__global__ void canonical(D *out, const D *in) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    D v = in[i];
    v.from();
    out[i] = v;
}
void stream_msm_tile(void *, void *, const void *, const void *, int, int, int, bool, bool, Stream);
struct MSM {
    int window;
    bool streaming;
    size_t m, outBytes, wsBytes;
    int sm, nwins;
    std::vector<xyzz_t<cpu::fq>> host;
    bool streamKey;
    Stream transfer{};
    // Multiple transfers can be queued without changing the size of a
    // single MSM. The two event arrays protect each slot from early reuse.
    static constexpr int maxDepth = 16;
    int depth = 1;
    cudaEvent_t ready[maxDepth]{}, consumed[maxDepth]{};
    MSM(size_t count, bool spill) : m(count), streamKey(spill) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
        // In Table 2, tiles above 64 MiB are whole columns handled by the original operator.
        streaming = m <= 64 * MiB / 32;
        window = streaming ? 15 : std::min(lg(m) - 8, 18);
        nwins = 254 / window + 1;
        size_t rows = size_t(nwins) << (window - 1);
        if (streaming) {
            require(m >= 1024 && m % 1024 == 0, "streamed MSM expects whole blocks");
            // One XYZZ, end and rank per bucket, two uint32 arrays of
            // signed digits / indices, and the histogram of bucket lengths.
            wsBytes = rows * 200 + nwins * m * 8 + 4096;
            outBytes = nwins * 512 * 192;
        } else {
            wsBytes = rows * 196 + sm * 8 * 192 + m * (32 + nwins * 4);
            outBytes = (nwins * 512 + sm * 8) * 192;
        }
        host.resize(outBytes / 192);
        depth = streamKey ? maxDepth : 2;
        CUDA_CHECK(cudaStreamCreate(&transfer));
        for (int i = 0; i < depth; i++) {
            CUDA_CHECK(cudaEventCreateWithFlags(ready + i, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(consumed + i, cudaEventDisableTiming));
        }
    }
    MSM(const MSM &) = delete;
    ~MSM() {
        for (int i = 0; i < depth; i++) {
            cudaEventDestroy(ready[i]);
            cudaEventDestroy(consumed[i]);
        }
        cudaStreamDestroy(transfer);
    }
    size_t scratch() const {
        // A host scalar tile can be canonicalized in place. Reserve point
        // staging only when the SRS does not reside on the GPU.
        size_t staging = (streamKey ? 4 : 1) * depth;
        return (wsBytes + 2 * outBytes + 31) / 32 + staging * m;
    }
    Point commit(Poly poly, Poly srs, size_t n, D *buf, Stream s = 0,
                 const std::function<void()> &launch = {}) {
        require(n && n % m == 0, "MSM expects complete tiles");
        require(streaming || n == m, "large MSM must fit in one tile");
        // Preserve the two output slots in the measured arena layout so the
        // same columns stay resident across runs with the same memory budget.
        D *sum = buf + wsBytes / 32;
        D *staging = sum + 2 * outBytes / 32;
        for (size_t i = 0; i < n; i += m) {
            // Only the transfer stream touches the next tile while the
            // current Pippenger pass owns its own points and scalars.
            int lane = (i / m) % depth;
            D *data = staging + lane * (streamKey ? 4 : 1) * m;
            if (i >= depth * m)
                CUDA_CHECK(cudaStreamWaitEvent(transfer, consumed[lane]));
            D *in = poly.p + i;
            D *key = srs.p + 3 * i;
            if (!poly.gpu) {
                cp(data, in, 32 * m, transfer);
                in = data;
            }
            if (!srs.gpu) {
                D *points = data + m;
                cp(points, key, 96 * m, transfer);
                key = points;
            }
            CUDA_CHECK(cudaEventRecord(ready[lane], transfer));
            CUDA_CHECK(cudaStreamWaitEvent(s, ready[lane]));
            if (streaming) {
                stream_msm_tile(buf, sum, key, in, m, window, sm, !i, i + m == n, s);
                CUDA_CHECK(cudaGetLastError());
            } else {
                canonical<<<grid(m), threads, 0, s>>>(data, in);
                cuda::msm_zkp_cuda_(view(key, 96 * m), view(data, 32 * m), view(buf, wsBytes),
                                    view(sum, outBytes), sm, s);
            }
            CUDA_CHECK(cudaEventRecord(consumed[lane], s));
            // Seed the compute queue before issuing long transform DMAs.
            // This is a host call during submission, not a CUDA host callback.
            if (launch && i / m + 1 == std::min(size_t(depth), n / m))
                launch();
        }
        cp(host.data(), sum, outBytes, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        using P = jacobian_t<cpu::fq>;
        using B = xyzz_t<cpu::fq>;
        static_assert(sizeof(B) == 192 && sizeof(P) == 144);
        collect_t<B, P, B::affine_t, F> collector(m);
        collector.wbits = window;
        collector.nwins = nwins;
        P rows[26];
#pragma omp parallel for num_threads(16)
        for (int j = 0; j < nwins; j++)
            rows[j] = collector.integrate_row(host.data() + 512 * j, j == nwins - 1
                                                                         ? 255 - j * collector.wbits
                                                                         : collector.wbits);
        P acc = rows[nwins - 1];
        for (int j = nwins - 2; j >= 0; j--) {
            for (unsigned k = 0; k < collector.wbits; k++)
                acc.dbl();
            acc.add(rows[j]);
        }
        if (!streaming) {
            P ones = sum_up(host.data() + nwins * 512, sm * 8);
            acc.add(ones);
        }
        Point r;
        memcpy(&r, &acc, 144);
        require(blst_p1_on_curve(&r), "MSM produced an invalid point");
        return r;
    }
};
