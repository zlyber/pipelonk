#pragma once

#include "PLONK/utils/zkp/cuda/zksnark_ntt/ntt_kernel/ntt.cuh"

namespace segmented {

struct Transform {
    explicit Transform(Ntt& ntt)
        : twiddles(static_cast<cuda::fr*>(ntt.Params.mutable_gpu_data())),
          powers(twiddles + WINDOW_NUM * WINDOW_SIZE),
          radix(powers + WINDOW_NUM * WINDOW_SIZE),
          middle(radix + 32 + 64 + 128 + 256 + 512),
          inverse(middle + 64 * 64 + 4096 * 64 + 128 * 128 + 256 * 256 + 512 * 512) {}

    cuda::fr* radix_table(int bits) const {
        assert(bits >= 6 && bits <= 10);
        return bits == 6 ? radix + 64 + 128 + 256 + 512 : radix + (1u << (bits - 1)) - 64;
    }

    void columns(void* data, uint64_t elems, int first, int second, cudaStream_t stream,
                 void* compact = nullptr, int lg_domain = 0, int lambda = 0, int chunk = 0) const {
        assert(elems && (elems & (elems - 1)) == 0);
        const int bits = __builtin_ctzll(elems);
        auto* dst = static_cast<cuda::fr*>(data);
        int stage = 0;
        if (compact) {
            assert(first >= 6 && first <= 8 && lambda > 0);
            const unsigned threads = 1u << (first - 1);
            cuda::_CT_NTT_without_rotate<0, cuda::fr, cuda::StageLayout::lde_input>
                <<<elems >> first, threads, threads * sizeof(cuda::fr), stream>>>(
                    first, lg_domain, 0, first, chunk, static_cast<cuda::fr*>(compact),
                    twiddles, radix_table(6), radix_table(first), nullptr, 0, false,
                    inverse + lg_domain, dst, powers, lambda);
            stage = first;
        } else {
            cuda::CTkernel(first, dst, twiddles, radix, middle, powers, inverse,
                           bits, false, &stage, stream);
        }
        if (second) {
            cuda::CTkernel(second, dst, twiddles, radix, middle, powers, inverse,
                           bits, false, &stage, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    void rows(void* src, void* dst, uint64_t elems, int lg_domain, int stage,
              int iterations, int chunk, cudaStream_t stream) const {
        assert(stage + iterations == lg_domain);
        const unsigned threads = 1u << (iterations - 1);
        cuda::_CT_NTT_without_rotate<1, cuda::fr, cuda::StageLayout::row_output>
            <<<elems >> iterations, threads, threads * sizeof(cuda::fr), stream>>>(
                iterations, lg_domain, stage, iterations, chunk, static_cast<cuda::fr*>(src),
                twiddles, radix_table(6), radix_table(iterations),
                nullptr, 0, false, inverse + lg_domain, static_cast<cuda::fr*>(dst));
        CUDA_CHECK(cudaGetLastError());
    }

    cuda::fr *twiddles, *powers, *radix, *middle, *inverse;
};

}
