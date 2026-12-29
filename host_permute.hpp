#pragma once

#include <cstdint>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace host {

template <typename Field>
inline void store_field(Field* dst, const Field* src) {
#if defined(__SSE2__)
    static_assert(sizeof(Field) == 32);
    auto* d = reinterpret_cast<__m128i*>(dst);
    const auto* s = reinterpret_cast<const __m128i*>(src);
    _mm_stream_si128(d, _mm_loadu_si128(s));
    _mm_stream_si128(d + 1, _mm_loadu_si128(s + 1));
#else
    *dst = *src;
#endif
}

inline void finish_stores() {
#if defined(__SSE2__)
    _mm_sfence();
#endif
}

template <typename Field, typename Pool>
void transpose_columns(Field* dst, const Field* src, uint64_t rows, uint64_t cols,
                       uint64_t width, Pool& pool, uint64_t dst_stride) {
    constexpr uint64_t tile = 8;
    constexpr uint64_t area = tile * tile;
    if (rows % tile || width % tile) {
        pool.parallel_for(width * rows, [&](uint64_t begin, uint64_t end) {
            for (uint64_t i = begin; i < end; ++i) {
                dst[(i / rows) * dst_stride + i % rows] = src[(i % rows) * cols + i / rows];
            }
        });
        return;
    }
    const uint64_t tiles_per_column = rows / tile;
    pool.parallel_for(width * rows, [&](uint64_t begin, uint64_t end) {
        for (uint64_t t = (begin + area - 1) / area; t * area < end; ++t) {
            const uint64_t col = (t / tiles_per_column) * tile;
            const uint64_t row = (t % tiles_per_column) * tile;
            for (uint64_t c = col; c < col + tile; ++c) {
                for (uint64_t r = row; r < row + tile; ++r) {
                    store_field(dst + c * dst_stride + r, src + r * cols + c);
                }
            }
        }
        finish_stores();
    });
}

}
