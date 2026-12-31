#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "humming_cpu_moe_shared.h"

static std::atomic<const uint16_t*> g_alt_x_bf16_host{nullptr};
static std::atomic<bool> g_alt_x_in_use{false};

namespace {

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float round_to_bf16_f32(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    bits = (bits + 0x7FFFu + ((bits >> 16) & 1u)) & 0xFFFF0000u;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static int parse_spin_ms_env(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr) return 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0) return 0;
    if (v > 60000) v = 60000;
    return static_cast<int>(v);
}

static inline int64_t monotonic_ns() {
    return static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

static bool parse_bool_env_default_true(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr) return true;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') ++s;
    size_t len = std::strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                       s[len - 1] == '\r' || s[len - 1] == '\n')) {
        --len;
    }
    if (len == 0) return true;
    std::string low(len, '\0');
    for (size_t i = 0; i < len; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        low[i] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a')
                                        : static_cast<char>(c);
    }
    if (low == "0" || low == "false" || low == "no" || low == "off") {
        return false;
    }
    return true;
}

constexpr int MAX_CCX = 16;
constexpr int MAX_TASKS = 128;

struct CpuMoeTask {
    int task_id;
    int miss_idx;
    int nt_beg;
    int nt_end;
};

// Fused single-pass chunk kernel. Phase A computes the exact Humming SM86
// MXFP4 w13 GEMM on N-tiles [nt_beg, nt_end) across all K-tiles, applies
// clamped_relu2, and writes h_blk. Phase B computes the w2 GEMM on the
// chunk's K-tiles [nt_beg*4, nt_end*4) reading activations straight from
// h_blk, so there is zero barrier between w13 and w2. Summing partial_Y
// over all chunks of an expert equals the exact full w2 output.
template <int M, bool USE_ADAPTIVE_SPARSE = true, bool USE_V2 = true>
static void humming_mxfp4_fused_chunk(
    const float* __restrict__ X,
    const int32_t* __restrict__ W13,
    const uint8_t* __restrict__ S13,
    const int32_t* __restrict__ W2,
    const uint8_t* __restrict__ S2,
    float* __restrict__ partial_Y,
    int N1, int K1,
    int nt_beg, int nt_end
) {
    const int nt_cnt = nt_end - nt_beg;
    const int k_tiles = K1 / 16;
    const int out_tiles = K1 / 64;
    constexpr bool V2_UNROLL = USE_V2 && (M <= 4);

    constexpr int NB = (M <= 1) ? 16 : ((M <= 4) ? 8 : 4);
    alignas(32) float h_blk[M * NB * 64];
    // Per-(nl,r) accumulators in [M,8] layout; sizes bound nb <= NB (h_blk,
    // acc_w13) and out_tiles <= 12 (K1 <= 768, acc_w2).
    alignas(32) float acc_w13[NB * 64 * M];
    alignas(32) float acc_w2[12 * 64 * M];
    std::memset(acc_w2, 0, sizeof(float) * size_t(out_tiles) * 64 * M);

    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut);
    const __m256i mask256 = _mm256_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m128i shuf_k0 = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_k1 = _mm_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_k0_256 = _mm256_broadcastsi128_si256(shuf_k0);
    const __m256i shuf_k1_256 = _mm256_broadcastsi128_si256(shuf_k1);

    // Process the chunk in NB-tile blocks so h_blk/acc_w13 stay cache-resident;
    // each block runs Phase A -> clamped_relu2 -> Phase B independently.
    for (int nl0 = 0; nl0 < nt_cnt; nl0 += NB) {
        const int nb = std::min(NB, nt_cnt - nl0);
        std::memset(acc_w13, 0, sizeof(float) * size_t(nb) * 64 * M);

        // Phase A: w13 on N-tiles [nt_beg + nl0, nt_beg + nl0 + nb),
        // kt = 0..K1/16-1.
        for (int kt = 0; kt < k_tiles; kt += 2) {
            const int k_grp = kt >> 1;
            const uint8_t* sc_row = S13 + size_t(k_grp) * N1;
            const int32_t* w_row0 = W13 + size_t(kt) * (2 * N1);
            const int32_t* w_row1 = W13 + size_t(kt + 1) * (2 * N1);
            const int k_off0 = kt * 16;
            const int k_off1 = (kt + 1) * 16;
            if constexpr (V2_UNROLL) {
                if (kt + 2 < k_tiles) {
                    const int nt_next = nt_beg + nl0;
                    _mm_prefetch(
                        reinterpret_cast<const char*>(
                            W13 + size_t(kt + 2) * (2 * N1) + nt_next * 128),
                        _MM_HINT_T0);
                    _mm_prefetch(
                        reinterpret_cast<const char*>(
                            W13 + size_t(kt + 3) * (2 * N1) + nt_next * 128),
                        _MM_HINT_T0);
                }
            }

            for (int nl = 0; nl < nb; ++nl) {
                const int nt = nt_beg + nl0 + nl;
                const uint8_t* sc_tile = sc_row + nt * 64;
                const int32_t* w0_tile = w_row0 + nt * 128;
                const int32_t* w1_tile = w_row1 + nt * 128;
                if constexpr (V2_UNROLL) {
                    if (nl + 1 < nb) {
                        _mm_prefetch(
                            reinterpret_cast<const char*>(w0_tile + 128),
                            _MM_HINT_T0);
                        _mm_prefetch(
                            reinterpret_cast<const char*>(w1_tile + 128),
                            _MM_HINT_T0);
                    }
                    // Bit-exact 2-row unroll + 256-bit vpshufb LUT (M <= 4).
                    // Exact same IEEE-754 FMA accumulation order per row r.
                    for (int r = 0; r < 8; r += 2) {
                        __m128i sb0 = _mm_loadl_epi64(
                            (const __m128i*)(sc_tile + r * 8));
                        __m128i sb1 = _mm_loadl_epi64(
                            (const __m128i*)(sc_tile + (r + 1) * 8));
                        __m256 vsc0 = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_cvtepu8_epi32(sb0), 23)));
                        __m256 vsc1 = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_cvtepu8_epi32(sb1), 23)));
                        __m256 gacc0[M], gacc1[M];
                        for (int m = 0; m < M; ++m) {
                            gacc0[m] = _mm256_setzero_ps();
                            gacc1[m] = _mm256_setzero_ps();
                        }
                        const int32_t* wt[2] = {w0_tile, w1_tile};
                        const int ko[2] = {k_off0, k_off1};
                        for (int sub = 0; sub < 2; ++sub) {
                            const int32_t* wp0 = wt[sub] + r * 16;
                            const int32_t* wp1 = wt[sub] + (r + 1) * 16;
                            for (int kp2 = 0; kp2 < 4; kp2 += 2) {
                                __m256i pk0 = _mm256_loadu_si256(
                                    (const __m256i*)(wp0 + kp2 * 4));
                                __m256i pk1 = _mm256_loadu_si256(
                                    (const __m256i*)(wp1 + kp2 * 4));
                                __m256i vl0 = _mm256_shuffle_epi8(
                                    lut256, _mm256_and_si256(pk0, mask256));
                                __m256i vh0 = _mm256_shuffle_epi8(
                                    lut256,
                                    _mm256_and_si256(
                                        _mm256_srli_epi16(pk0, 4), mask256));
                                __m256i vl1 = _mm256_shuffle_epi8(
                                    lut256, _mm256_and_si256(pk1, mask256));
                                __m256i vh1 = _mm256_shuffle_epi8(
                                    lut256,
                                    _mm256_and_si256(
                                        _mm256_srli_epi16(pk1, 4), mask256));
                                __m256i s0_k0 = _mm256_shuffle_epi8(
                                    vl0, shuf_k0_256);
                                __m256i s0_k1 = _mm256_shuffle_epi8(
                                    vl0, shuf_k1_256);
                                __m256i s0_k2 = _mm256_shuffle_epi8(
                                    vh0, shuf_k0_256);
                                __m256i s0_k3 = _mm256_shuffle_epi8(
                                    vh0, shuf_k1_256);
                                __m256i s1_k0 = _mm256_shuffle_epi8(
                                    vl1, shuf_k0_256);
                                __m256i s1_k1 = _mm256_shuffle_epi8(
                                    vl1, shuf_k1_256);
                                __m256i s1_k2 = _mm256_shuffle_epi8(
                                    vh1, shuf_k0_256);
                                __m256i s1_k3 = _mm256_shuffle_epi8(
                                    vh1, shuf_k1_256);
                                {
                                    const int kb = ko[sub] + kp2 * 2;
                                    __m256 w00 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k0)));
                                    __m256 w01 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k1)));
                                    __m256 w02 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k2)));
                                    __m256 w03 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k3)));
                                    __m256 w10 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k0)));
                                    __m256 w11 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k1)));
                                    __m256 w12 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k2)));
                                    __m256 w13 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k3)));
                                    for (int m = 0; m < M; ++m) {
                                        const float* xm = X + m * K1 + kb;
                                        __m256 x0 = _mm256_broadcast_ss(xm + 0);
                                        __m256 x1 = _mm256_broadcast_ss(xm + 1);
                                        __m256 x2 = _mm256_broadcast_ss(xm + 8);
                                        __m256 x3 = _mm256_broadcast_ss(xm + 9);
                                        __m256 a0 = gacc0[m], a1 = gacc1[m];
                                        a0 = _mm256_fmadd_ps(w00, x0, a0);
                                        a1 = _mm256_fmadd_ps(w10, x0, a1);
                                        a0 = _mm256_fmadd_ps(w01, x1, a0);
                                        a1 = _mm256_fmadd_ps(w11, x1, a1);
                                        a0 = _mm256_fmadd_ps(w02, x2, a0);
                                        a1 = _mm256_fmadd_ps(w12, x2, a1);
                                        a0 = _mm256_fmadd_ps(w03, x3, a0);
                                        a1 = _mm256_fmadd_ps(w13, x3, a1);
                                        gacc0[m] = a0;
                                        gacc1[m] = a1;
                                    }
                                }
                                {
                                    const int kb = ko[sub] + (kp2 + 1) * 2;
                                    __m256 w00 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k0, 1)));
                                    __m256 w01 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k1, 1)));
                                    __m256 w02 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k2, 1)));
                                    __m256 w03 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k3, 1)));
                                    __m256 w10 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k0, 1)));
                                    __m256 w11 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k1, 1)));
                                    __m256 w12 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k2, 1)));
                                    __m256 w13 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k3, 1)));
                                    for (int m = 0; m < M; ++m) {
                                        const float* xm = X + m * K1 + kb;
                                        __m256 x0 = _mm256_broadcast_ss(xm + 0);
                                        __m256 x1 = _mm256_broadcast_ss(xm + 1);
                                        __m256 x2 = _mm256_broadcast_ss(xm + 8);
                                        __m256 x3 = _mm256_broadcast_ss(xm + 9);
                                        __m256 a0 = gacc0[m], a1 = gacc1[m];
                                        a0 = _mm256_fmadd_ps(w00, x0, a0);
                                        a1 = _mm256_fmadd_ps(w10, x0, a1);
                                        a0 = _mm256_fmadd_ps(w01, x1, a0);
                                        a1 = _mm256_fmadd_ps(w11, x1, a1);
                                        a0 = _mm256_fmadd_ps(w02, x2, a0);
                                        a1 = _mm256_fmadd_ps(w12, x2, a1);
                                        a0 = _mm256_fmadd_ps(w03, x3, a0);
                                        a1 = _mm256_fmadd_ps(w13, x3, a1);
                                        gacc0[m] = a0;
                                        gacc1[m] = a1;
                                    }
                                }
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float* ar0 =
                                acc_w13 + (size_t(nl) * 64 + r * 8) * M + m * 8;
                            float* ar1 = acc_w13 +
                                (size_t(nl) * 64 + (r + 1) * 8) * M + m * 8;
                            _mm256_store_ps(
                                ar0, _mm256_fmadd_ps(gacc0[m], vsc0,
                                                     _mm256_load_ps(ar0)));
                            _mm256_store_ps(
                                ar1, _mm256_fmadd_ps(gacc1[m], vsc1,
                                                     _mm256_load_ps(ar1)));
                        }
                    }
                } else {
                    for (int r = 0; r < 8; ++r) {
                        __m128i sb = _mm_loadl_epi64((const __m128i*)(sc_tile + r * 8));
                        __m256 vsc = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(sb), 23))
                        );

                        __m256 gacc[M];
                        for (int m = 0; m < M; ++m) gacc[m] = _mm256_setzero_ps();

                        const int32_t* wp[2] = {w0_tile + r * 16, w1_tile + r * 16};
                        const int ko[2] = {k_off0, k_off1};
                        for (int sub = 0; sub < 2; ++sub) {
                            for (int kp = 0; kp < 4; ++kp) {
                                __m128i pk = _mm_loadu_si128((const __m128i*)(wp[sub] + kp * 4));
                                __m128i vl = _mm_shuffle_epi8(lut, _mm_and_si128(pk, mask));
                                __m128i vh = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(pk, 4), mask));
                                __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(vl, shuf_k0)));
                                __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(vl, shuf_k1)));
                                __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(vh, shuf_k0)));
                                __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_shuffle_epi8(vh, shuf_k1)));
                                const int kb = ko[sub] + kp * 2;
                                for (int m = 0; m < M; ++m) {
                                    const float* xm = X + m * K1 + kb;
                                    __m256 a = gacc[m];
                                    a = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(xm + 0), a);
                                    a = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(xm + 1), a);
                                    a = _mm256_fmadd_ps(w2, _mm256_broadcast_ss(xm + 8), a);
                                    a = _mm256_fmadd_ps(w3, _mm256_broadcast_ss(xm + 9), a);
                                    gacc[m] = a;
                                }
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float* ar = acc_w13 + (size_t(nl) * 64 + r * 8) * M + m * 8;
                            _mm256_store_ps(ar, _mm256_fmadd_ps(gacc[m], vsc, _mm256_load_ps(ar)));
                        }
                    }
                }
            }
        }

        // Transpose acc_w13 into h_blk, applying the exact clamped_relu2
        // epilogue with round-to-bf16 once per element.
        for (int nl = 0; nl < nb; ++nl) {
            const float* abase = acc_w13 + size_t(nl) * 64 * M;
            for (int i = 0; i < 8; ++i) {
                for (int r = 0; r < 8; ++r) {
                    const float* ar = abase + (r * 8) * M + i;
                    for (int m = 0; m < M; ++m) {
                        const float u = ar[m * 8];
                        float v = 0.0f;
                        if (u > 0.0f) {
                            const float clamped = round_to_bf16_f32(16.0f * tanhf(u * 0.0625f));
                            v = round_to_bf16_f32(clamped * clamped);
                        }
                        h_blk[m * (nb * 64) + nl * 64 + i * 8 + r] = v;
                    }
                }
            }
        }

        // Phase B: w2 on K-tiles [(nt_beg+nl0)*4, (nt_beg+nl0+nb)*4)
        // step 2 across all output tiles of K1. When USE_ADAPTIVE_SPARSE is
        // enabled, scan the 32 activations per kt with 4 AVX2 comparisons into
        // a 32-bit mask: skip all-zero kt completely, use sparse ActiveQuad
        // when active lanes < 20 (or always for M == 1), and fall back to dense
        // when heavily active (>= 20/32). Bit-for-bit identical to dense
        // IEEE-754 accumulation for all valid finite E8M0 scales.
        const int kt0 = (nt_beg + nl0) * 4;
        const int kt1 = (nt_beg + nl0 + nb) * 4;
        auto run_dense_w2_kt = [&](const uint8_t* sc_row,
                                   const int32_t* w_row0,
                                   const int32_t* w_row1,
                                   int lk_base) {
            for (int nt2 = 0; nt2 < out_tiles; ++nt2) {
                const uint8_t* sc_tile = sc_row + nt2 * 64;
                const int32_t* w0_tile = w_row0 + nt2 * 128;
                const int32_t* w1_tile = w_row1 + nt2 * 128;
                if constexpr (V2_UNROLL) {
                    if (nt2 + 1 < out_tiles) {
                        _mm_prefetch(
                            reinterpret_cast<const char*>(w0_tile + 128),
                            _MM_HINT_T0);
                        _mm_prefetch(
                            reinterpret_cast<const char*>(w1_tile + 128),
                            _MM_HINT_T0);
                    }
                    for (int r = 0; r < 8; r += 2) {
                        __m128i sb0 = _mm_loadl_epi64(
                            (const __m128i*)(sc_tile + r * 8));
                        __m128i sb1 = _mm_loadl_epi64(
                            (const __m128i*)(sc_tile + (r + 1) * 8));
                        __m256 vsc0 = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_cvtepu8_epi32(sb0), 23)));
                        __m256 vsc1 = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_cvtepu8_epi32(sb1), 23)));
                        __m256 gacc0[M], gacc1[M];
                        for (int m = 0; m < M; ++m) {
                            gacc0[m] = _mm256_setzero_ps();
                            gacc1[m] = _mm256_setzero_ps();
                        }
                        const int32_t* wt[2] = {w0_tile, w1_tile};
                        for (int sub = 0; sub < 2; ++sub) {
                            const int32_t* wp0 = wt[sub] + r * 16;
                            const int32_t* wp1 = wt[sub] + (r + 1) * 16;
                            for (int kp2 = 0; kp2 < 4; kp2 += 2) {
                                __m256i pk0 = _mm256_loadu_si256(
                                    (const __m256i*)(wp0 + kp2 * 4));
                                __m256i pk1 = _mm256_loadu_si256(
                                    (const __m256i*)(wp1 + kp2 * 4));
                                __m256i vl0 = _mm256_shuffle_epi8(
                                    lut256, _mm256_and_si256(pk0, mask256));
                                __m256i vh0 = _mm256_shuffle_epi8(
                                    lut256,
                                    _mm256_and_si256(
                                        _mm256_srli_epi16(pk0, 4), mask256));
                                __m256i vl1 = _mm256_shuffle_epi8(
                                    lut256, _mm256_and_si256(pk1, mask256));
                                __m256i vh1 = _mm256_shuffle_epi8(
                                    lut256,
                                    _mm256_and_si256(
                                        _mm256_srli_epi16(pk1, 4), mask256));
                                __m256i s0_k0 = _mm256_shuffle_epi8(
                                    vl0, shuf_k0_256);
                                __m256i s0_k1 = _mm256_shuffle_epi8(
                                    vl0, shuf_k1_256);
                                __m256i s0_k2 = _mm256_shuffle_epi8(
                                    vh0, shuf_k0_256);
                                __m256i s0_k3 = _mm256_shuffle_epi8(
                                    vh0, shuf_k1_256);
                                __m256i s1_k0 = _mm256_shuffle_epi8(
                                    vl1, shuf_k0_256);
                                __m256i s1_k1 = _mm256_shuffle_epi8(
                                    vl1, shuf_k1_256);
                                __m256i s1_k2 = _mm256_shuffle_epi8(
                                    vh1, shuf_k0_256);
                                __m256i s1_k3 = _mm256_shuffle_epi8(
                                    vh1, shuf_k1_256);
                                {
                                    const int lk =
                                        lk_base + sub * 16 + kp2 * 2;
                                    __m256 w00 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k0)));
                                    __m256 w01 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k1)));
                                    __m256 w02 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k2)));
                                    __m256 w03 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s0_k3)));
                                    __m256 w10 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k0)));
                                    __m256 w11 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k1)));
                                    __m256 w12 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k2)));
                                    __m256 w13 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_castsi256_si128(s1_k3)));
                                    for (int m = 0; m < M; ++m) {
                                        const float* xm =
                                            h_blk + m * (nb * 64) + lk;
                                        __m256 x0 = _mm256_broadcast_ss(xm + 0);
                                        __m256 x1 = _mm256_broadcast_ss(xm + 1);
                                        __m256 x2 = _mm256_broadcast_ss(xm + 8);
                                        __m256 x3 = _mm256_broadcast_ss(xm + 9);
                                        __m256 a0 = gacc0[m], a1 = gacc1[m];
                                        a0 = _mm256_fmadd_ps(w00, x0, a0);
                                        a1 = _mm256_fmadd_ps(w10, x0, a1);
                                        a0 = _mm256_fmadd_ps(w01, x1, a0);
                                        a1 = _mm256_fmadd_ps(w11, x1, a1);
                                        a0 = _mm256_fmadd_ps(w02, x2, a0);
                                        a1 = _mm256_fmadd_ps(w12, x2, a1);
                                        a0 = _mm256_fmadd_ps(w03, x3, a0);
                                        a1 = _mm256_fmadd_ps(w13, x3, a1);
                                        gacc0[m] = a0;
                                        gacc1[m] = a1;
                                    }
                                }
                                {
                                    const int lk =
                                        lk_base + sub * 16 + (kp2 + 1) * 2;
                                    __m256 w00 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k0, 1)));
                                    __m256 w01 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k1, 1)));
                                    __m256 w02 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k2, 1)));
                                    __m256 w03 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s0_k3, 1)));
                                    __m256 w10 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k0, 1)));
                                    __m256 w11 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k1, 1)));
                                    __m256 w12 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k2, 1)));
                                    __m256 w13 = _mm256_cvtepi32_ps(
                                        _mm256_cvtepi8_epi32(
                                            _mm256_extracti128_si256(
                                                s1_k3, 1)));
                                    for (int m = 0; m < M; ++m) {
                                        const float* xm =
                                            h_blk + m * (nb * 64) + lk;
                                        __m256 x0 = _mm256_broadcast_ss(xm + 0);
                                        __m256 x1 = _mm256_broadcast_ss(xm + 1);
                                        __m256 x2 = _mm256_broadcast_ss(xm + 8);
                                        __m256 x3 = _mm256_broadcast_ss(xm + 9);
                                        __m256 a0 = gacc0[m], a1 = gacc1[m];
                                        a0 = _mm256_fmadd_ps(w00, x0, a0);
                                        a1 = _mm256_fmadd_ps(w10, x0, a1);
                                        a0 = _mm256_fmadd_ps(w01, x1, a0);
                                        a1 = _mm256_fmadd_ps(w11, x1, a1);
                                        a0 = _mm256_fmadd_ps(w02, x2, a0);
                                        a1 = _mm256_fmadd_ps(w12, x2, a1);
                                        a0 = _mm256_fmadd_ps(w03, x3, a0);
                                        a1 = _mm256_fmadd_ps(w13, x3, a1);
                                        gacc0[m] = a0;
                                        gacc1[m] = a1;
                                    }
                                }
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float* ar0 = acc_w2 +
                                (size_t(nt2) * 64 + r * 8) * M + m * 8;
                            float* ar1 = acc_w2 +
                                (size_t(nt2) * 64 + (r + 1) * 8) * M + m * 8;
                            _mm256_store_ps(
                                ar0,
                                _mm256_fmadd_ps(
                                    gacc0[m], vsc0, _mm256_load_ps(ar0)));
                            _mm256_store_ps(
                                ar1,
                                _mm256_fmadd_ps(
                                    gacc1[m], vsc1, _mm256_load_ps(ar1)));
                        }
                    }
                } else {
                    for (int r = 0; r < 8; ++r) {
                        __m128i sb = _mm_loadl_epi64(
                            (const __m128i*)(sc_tile + r * 8));
                        __m256 vsc = _mm256_mul_ps(
                            half,
                            _mm256_castsi256_ps(_mm256_slli_epi32(
                                _mm256_cvtepu8_epi32(sb), 23)));
                        __m256 gacc[M];
                        for (int m = 0; m < M; ++m) {
                            gacc[m] = _mm256_setzero_ps();
                        }
                        const int32_t* wp[2] = {
                            w0_tile + r * 16, w1_tile + r * 16};
                        for (int sub = 0; sub < 2; ++sub) {
                            for (int kp = 0; kp < 4; ++kp) {
                                __m128i pk = _mm_loadu_si128(
                                    (const __m128i*)(wp[sub] + kp * 4));
                                __m128i vl = _mm_shuffle_epi8(
                                    lut, _mm_and_si128(pk, mask));
                                __m128i vh = _mm_shuffle_epi8(
                                    lut, _mm_and_si128(
                                        _mm_srli_epi16(pk, 4), mask));
                                __m256 w0 = _mm256_cvtepi32_ps(
                                    _mm256_cvtepi8_epi32(
                                        _mm_shuffle_epi8(vl, shuf_k0)));
                                __m256 w1 = _mm256_cvtepi32_ps(
                                    _mm256_cvtepi8_epi32(
                                        _mm_shuffle_epi8(vl, shuf_k1)));
                                __m256 w2 = _mm256_cvtepi32_ps(
                                    _mm256_cvtepi8_epi32(
                                        _mm_shuffle_epi8(vh, shuf_k0)));
                                __m256 w3 = _mm256_cvtepi32_ps(
                                    _mm256_cvtepi8_epi32(
                                        _mm_shuffle_epi8(vh, shuf_k1)));
                                const int lk = lk_base + sub * 16 + kp * 2;
                                for (int m = 0; m < M; ++m) {
                                    const float* xm =
                                        h_blk + m * (nb * 64) + lk;
                                    __m256 a = gacc[m];
                                    a = _mm256_fmadd_ps(
                                        w0, _mm256_broadcast_ss(xm + 0), a);
                                    a = _mm256_fmadd_ps(
                                        w1, _mm256_broadcast_ss(xm + 1), a);
                                    a = _mm256_fmadd_ps(
                                        w2, _mm256_broadcast_ss(xm + 8), a);
                                    a = _mm256_fmadd_ps(
                                        w3, _mm256_broadcast_ss(xm + 9), a);
                                    gacc[m] = a;
                                }
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float* ar = acc_w2 +
                                (size_t(nt2) * 64 + r * 8) * M + m * 8;
                            _mm256_store_ps(
                                ar,
                                _mm256_fmadd_ps(
                                    gacc[m], vsc, _mm256_load_ps(ar)));
                        }
                    }
                }
            }
        };

        if constexpr (!USE_ADAPTIVE_SPARSE) {
            for (int kt = kt0; kt < kt1; kt += 2) {
                const int k_grp = kt >> 1;
                run_dense_w2_kt(
                    S2 + size_t(k_grp) * K1,
                    W2 + size_t(kt) * (2 * K1),
                    W2 + size_t(kt + 1) * (2 * K1),
                    (kt - kt0) * 16);
            }
        } else {
            struct ActiveQuad {
                uint8_t sub, kp, nz4;
                uint16_t lk;
            };
            const __m256 z = _mm256_setzero_ps();
            for (int kt = kt0; kt < kt1; kt += 2) {
                const int k_grp = kt >> 1;
                const uint8_t* sc_row = S2 + size_t(k_grp) * K1;
                const int32_t* w_row0 = W2 + size_t(kt) * (2 * K1);
                const int32_t* w_row1 = W2 + size_t(kt + 1) * (2 * K1);
                const int lk_base = (kt - kt0) * 16;

                // Vectorized AVX2 nonzero bitmask across all M rows (_CMP_NEQ_UQ
                // matches IEEE-754 `x != 0.0f` even on NaN).
                __m256 o0 = z, o1 = z, o2 = z, o3 = z;
                for (int m = 0; m < M; ++m) {
                    const float* base = h_blk + m * (nb * 64) + lk_base;
                    o0 = _mm256_or_ps(
                        o0, _mm256_cmp_ps(_mm256_loadu_ps(base + 0), z,
                                          _CMP_NEQ_UQ));
                    o1 = _mm256_or_ps(
                        o1, _mm256_cmp_ps(_mm256_loadu_ps(base + 8), z,
                                          _CMP_NEQ_UQ));
                    o2 = _mm256_or_ps(
                        o2, _mm256_cmp_ps(_mm256_loadu_ps(base + 16), z,
                                          _CMP_NEQ_UQ));
                    o3 = _mm256_or_ps(
                        o3, _mm256_cmp_ps(_mm256_loadu_ps(base + 24), z,
                                          _CMP_NEQ_UQ));
                }
                const uint32_t m32 =
                    uint32_t(_mm256_movemask_ps(o0))
                    | (uint32_t(_mm256_movemask_ps(o1)) << 8)
                    | (uint32_t(_mm256_movemask_ps(o2)) << 16)
                    | (uint32_t(_mm256_movemask_ps(o3)) << 24);
                if (m32 == 0) continue;

                if constexpr (M >= 2) {
                    if (__builtin_popcount(m32) >= 20) {
                        run_dense_w2_kt(sc_row, w_row0, w_row1, lk_base);
                        continue;
                    }
                }

                ActiveQuad act[8];
                int n_act = 0;
                for (int sub = 0; sub < 2; ++sub) {
                    const uint32_t s16 = m32 >> (sub * 16);
                    if ((s16 & 0xFFFFu) == 0) continue;
                    for (int kp = 0; kp < 4; ++kp) {
                        const uint8_t nz4 = uint8_t(
                            ((s16 >> (kp * 2)) & 3u)
                            | (((s16 >> (8 + kp * 2)) & 3u) << 2));
                        if (nz4) {
                            act[n_act].sub = uint8_t(sub);
                            act[n_act].kp = uint8_t(kp);
                            act[n_act].nz4 = nz4;
                            act[n_act].lk =
                                uint16_t(lk_base + sub * 16 + kp * 2);
                            ++n_act;
                        }
                    }
                }

                for (int nt2 = 0; nt2 < out_tiles; ++nt2) {
                    const uint8_t* sc_tile = sc_row + nt2 * 64;
                    const int32_t* w0_tile = w_row0 + nt2 * 128;
                    const int32_t* w1_tile = w_row1 + nt2 * 128;

                    if constexpr (V2_UNROLL) {
                        if (nt2 + 1 < out_tiles) {
                            _mm_prefetch(
                                reinterpret_cast<const char*>(w0_tile + 128),
                                _MM_HINT_T0);
                            _mm_prefetch(
                                reinterpret_cast<const char*>(w1_tile + 128),
                                _MM_HINT_T0);
                        }
                        for (int r = 0; r < 8; r += 2) {
                            __m128i sb0 = _mm_loadl_epi64(
                                (const __m128i*)(sc_tile + r * 8));
                            __m128i sb1 = _mm_loadl_epi64(
                                (const __m128i*)(sc_tile + (r + 1) * 8));
                            __m256 vsc0 = _mm256_mul_ps(
                                half,
                                _mm256_castsi256_ps(_mm256_slli_epi32(
                                    _mm256_cvtepu8_epi32(sb0), 23)));
                            __m256 vsc1 = _mm256_mul_ps(
                                half,
                                _mm256_castsi256_ps(_mm256_slli_epi32(
                                    _mm256_cvtepu8_epi32(sb1), 23)));
                            __m256 gacc0[M], gacc1[M];
                            for (int m = 0; m < M; ++m) {
                                gacc0[m] = _mm256_setzero_ps();
                                gacc1[m] = _mm256_setzero_ps();
                            }
                            for (int a = 0; a < n_act; ++a) {
                                const ActiveQuad& q = act[a];
                                const int32_t* wt =
                                    (q.sub == 0 ? w0_tile : w1_tile) +
                                    q.kp * 4;
                                __m128i lo = _mm_loadu_si128(
                                    (const __m128i*)(wt + r * 16));
                                __m128i hi = _mm_loadu_si128(
                                    (const __m128i*)(wt + (r + 1) * 16));
                                __m256i pk = _mm256_inserti128_si256(
                                    _mm256_castsi128_si256(lo), hi, 1);
                                if (q.nz4 & 3) {
                                    __m256i vl = _mm256_shuffle_epi8(
                                        lut256,
                                        _mm256_and_si256(pk, mask256));
                                    if (q.nz4 & 1) {
                                        __m256i s = _mm256_shuffle_epi8(
                                            vl, shuf_k0_256);
                                        __m256 w0 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_castsi256_si128(s)));
                                        __m256 w1 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_extracti128_si256(
                                                    s, 1)));
                                        for (int m = 0; m < M; ++m) {
                                            __m256 xv = _mm256_broadcast_ss(
                                                h_blk + m * (nb * 64) +
                                                q.lk + 0);
                                            gacc0[m] = _mm256_fmadd_ps(
                                                w0, xv, gacc0[m]);
                                            gacc1[m] = _mm256_fmadd_ps(
                                                w1, xv, gacc1[m]);
                                        }
                                    }
                                    if (q.nz4 & 2) {
                                        __m256i s = _mm256_shuffle_epi8(
                                            vl, shuf_k1_256);
                                        __m256 w0 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_castsi256_si128(s)));
                                        __m256 w1 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_extracti128_si256(
                                                    s, 1)));
                                        for (int m = 0; m < M; ++m) {
                                            __m256 xv = _mm256_broadcast_ss(
                                                h_blk + m * (nb * 64) +
                                                q.lk + 1);
                                            gacc0[m] = _mm256_fmadd_ps(
                                                w0, xv, gacc0[m]);
                                            gacc1[m] = _mm256_fmadd_ps(
                                                w1, xv, gacc1[m]);
                                        }
                                    }
                                }
                                if (q.nz4 & 12) {
                                    __m256i vh = _mm256_shuffle_epi8(
                                        lut256,
                                        _mm256_and_si256(
                                            _mm256_srli_epi16(pk, 4),
                                            mask256));
                                    if (q.nz4 & 4) {
                                        __m256i s = _mm256_shuffle_epi8(
                                            vh, shuf_k0_256);
                                        __m256 w0 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_castsi256_si128(s)));
                                        __m256 w1 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_extracti128_si256(
                                                    s, 1)));
                                        for (int m = 0; m < M; ++m) {
                                            __m256 xv = _mm256_broadcast_ss(
                                                h_blk + m * (nb * 64) +
                                                q.lk + 8);
                                            gacc0[m] = _mm256_fmadd_ps(
                                                w0, xv, gacc0[m]);
                                            gacc1[m] = _mm256_fmadd_ps(
                                                w1, xv, gacc1[m]);
                                        }
                                    }
                                    if (q.nz4 & 8) {
                                        __m256i s = _mm256_shuffle_epi8(
                                            vh, shuf_k1_256);
                                        __m256 w0 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_castsi256_si128(s)));
                                        __m256 w1 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm256_extracti128_si256(
                                                    s, 1)));
                                        for (int m = 0; m < M; ++m) {
                                            __m256 xv = _mm256_broadcast_ss(
                                                h_blk + m * (nb * 64) +
                                                q.lk + 9);
                                            gacc0[m] = _mm256_fmadd_ps(
                                                w0, xv, gacc0[m]);
                                            gacc1[m] = _mm256_fmadd_ps(
                                                w1, xv, gacc1[m]);
                                        }
                                    }
                                }
                            }
                            for (int m = 0; m < M; ++m) {
                                float* ar0 = acc_w2 +
                                    (size_t(nt2) * 64 + r * 8) * M + m * 8;
                                float* ar1 = acc_w2 +
                                    (size_t(nt2) * 64 + (r + 1) * 8) * M +
                                    m * 8;
                                _mm256_store_ps(
                                    ar0,
                                    _mm256_fmadd_ps(
                                        gacc0[m], vsc0, _mm256_load_ps(ar0)));
                                _mm256_store_ps(
                                    ar1,
                                    _mm256_fmadd_ps(
                                        gacc1[m], vsc1, _mm256_load_ps(ar1)));
                            }
                        }
                    } else {
                        for (int r = 0; r < 8; ++r) {
                            __m128i sb = _mm_loadl_epi64(
                                (const __m128i*)(sc_tile + r * 8));
                            __m256 vsc = _mm256_mul_ps(
                                half,
                                _mm256_castsi256_ps(_mm256_slli_epi32(
                                    _mm256_cvtepu8_epi32(sb), 23)));

                            __m256 gacc[M];
                            for (int m = 0; m < M; ++m) {
                                gacc[m] = _mm256_setzero_ps();
                            }

                            const int32_t* wp[2] = {
                                w0_tile + r * 16, w1_tile + r * 16};
                            for (int a = 0; a < n_act; ++a) {
                                const ActiveQuad& q = act[a];
                                __m128i pk = _mm_loadu_si128(
                                    (const __m128i*)(wp[q.sub] + q.kp * 4));
                                if (q.nz4 & 3) {
                                    __m128i vl = _mm_shuffle_epi8(
                                        lut, _mm_and_si128(pk, mask));
                                    if (q.nz4 & 1) {
                                        __m256 w0 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm_shuffle_epi8(vl, shuf_k0)));
                                        for (int m = 0; m < M; ++m) {
                                            const float* xm =
                                                h_blk + m * (nb * 64) + q.lk;
                                            gacc[m] = _mm256_fmadd_ps(
                                                w0, _mm256_broadcast_ss(xm + 0),
                                                gacc[m]);
                                        }
                                    }
                                    if (q.nz4 & 2) {
                                        __m256 w1 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm_shuffle_epi8(vl, shuf_k1)));
                                        for (int m = 0; m < M; ++m) {
                                            const float* xm =
                                                h_blk + m * (nb * 64) + q.lk;
                                            gacc[m] = _mm256_fmadd_ps(
                                                w1, _mm256_broadcast_ss(xm + 1),
                                                gacc[m]);
                                        }
                                    }
                                }
                                if (q.nz4 & 12) {
                                    __m128i vh = _mm_shuffle_epi8(
                                        lut, _mm_and_si128(
                                            _mm_srli_epi16(pk, 4), mask));
                                    if (q.nz4 & 4) {
                                        __m256 w2 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm_shuffle_epi8(vh, shuf_k0)));
                                        for (int m = 0; m < M; ++m) {
                                            const float* xm =
                                                h_blk + m * (nb * 64) + q.lk;
                                            gacc[m] = _mm256_fmadd_ps(
                                                w2, _mm256_broadcast_ss(xm + 8),
                                                gacc[m]);
                                        }
                                    }
                                    if (q.nz4 & 8) {
                                        __m256 w3 = _mm256_cvtepi32_ps(
                                            _mm256_cvtepi8_epi32(
                                                _mm_shuffle_epi8(vh, shuf_k1)));
                                        for (int m = 0; m < M; ++m) {
                                            const float* xm =
                                                h_blk + m * (nb * 64) + q.lk;
                                            gacc[m] = _mm256_fmadd_ps(
                                                w3, _mm256_broadcast_ss(xm + 9),
                                                gacc[m]);
                                        }
                                    }
                                }
                            }
                            for (int m = 0; m < M; ++m) {
                                float* ar = acc_w2 +
                                    (size_t(nt2) * 64 + r * 8) * M + m * 8;
                                _mm256_store_ps(
                                    ar,
                                    _mm256_fmadd_ps(
                                        gacc[m], vsc, _mm256_load_ps(ar)));
                            }
                        }
                    }
                }
            }
        }
    }

    // Transpose acc_w2 into partial_Y, overwriting it completely.
    for (int nt2 = 0; nt2 < out_tiles; ++nt2) {
        const float* abase = acc_w2 + size_t(nt2) * 64 * M;
        for (int i = 0; i < 8; ++i) {
            for (int r = 0; r < 8; ++r) {
                const float* ar = abase + (r * 8) * M + i;
                for (int m = 0; m < M; ++m) {
                    partial_Y[m * K1 + nt2 * 64 + i * 8 + r] = ar[m * 8];
                }
            }
        }
    }
}

template <bool USE_V2>
static void dispatch_fused_chunk_impl(
    int m_pad, const float* X, const int32_t* W13, const uint8_t* S13,
    const int32_t* W2, const uint8_t* S2, float* partial_Y,
    int N1, int K1, int nt_beg, int nt_end, bool sparse_m2,
    bool allow_m1_dense
) {
    if (sparse_m2) {
        switch (m_pad) {
            case 1:
                humming_mxfp4_fused_chunk<1, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 2:
                humming_mxfp4_fused_chunk<2, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 3:
                humming_mxfp4_fused_chunk<3, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 4:
                humming_mxfp4_fused_chunk<4, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 5:
                humming_mxfp4_fused_chunk<5, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 6:
                humming_mxfp4_fused_chunk<6, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 7:
                humming_mxfp4_fused_chunk<7, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            default:
                humming_mxfp4_fused_chunk<8, true, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
        }
    } else {
        switch (m_pad) {
            case 1:
                if (allow_m1_dense) {
                    humming_mxfp4_fused_chunk<1, false, USE_V2>(
                        X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                } else {
                    humming_mxfp4_fused_chunk<1, true, USE_V2>(
                        X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                }
                break;
            case 2:
                humming_mxfp4_fused_chunk<2, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 3:
                humming_mxfp4_fused_chunk<3, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 4:
                humming_mxfp4_fused_chunk<4, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 5:
                humming_mxfp4_fused_chunk<5, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 6:
                humming_mxfp4_fused_chunk<6, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            case 7:
                humming_mxfp4_fused_chunk<7, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
            default:
                humming_mxfp4_fused_chunk<8, false, USE_V2>(
                    X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end);
                break;
        }
    }
}

static void dispatch_fused_chunk(
    int m_pad, const float* X, const int32_t* W13, const uint8_t* S13,
    const int32_t* W2, const uint8_t* S2, float* partial_Y,
    int N1, int K1, int nt_beg, int nt_end, bool sparse_m2,
    bool allow_m1_dense = false, bool use_v2 = true
) {
    if (use_v2) {
        dispatch_fused_chunk_impl<true>(
            m_pad, X, W13, S13, W2, S2, partial_Y,
            N1, K1, nt_beg, nt_end, sparse_m2, allow_m1_dense);
    } else {
        dispatch_fused_chunk_impl<false>(
            m_pad, X, W13, S13, W2, S2, partial_Y,
            N1, K1, nt_beg, nt_end, sparse_m2, allow_m1_dense);
    }
}

// Parse a sysfs CPU list like "0-3,8-11" into individual CPU ids.
static std::vector<int> parse_cpu_list(const std::string& s) {
    std::vector<int> out;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == ',')) ++i;
        if (i >= s.size()) break;
        int a = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            a = a * 10 + int(s[i] - '0');
            ++i;
        }
        int b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            b = 0;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
                b = b * 10 + int(s[i] - '0');
                ++i;
            }
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
    }
    return out;
}

// Discover physical cores (lowest CPU id per thread-sibling set) and group
// them by L3 cache (CCX) via sysfs. Also records the full shared_cpu_list
// per CCX (all physical cores plus their SMT siblings). Returns false when
// sysfs is unavailable.
static bool discover_topology(std::vector<int>& cores,
                              std::vector<std::vector<int>>& ccx_groups,
                              std::vector<std::vector<int>>& ccx_all_cpus) {
    std::vector<int> cpus;
    DIR* dir = opendir("/sys/devices/system/cpu");
    if (!dir) return false;
    struct dirent* de;
    while ((de = readdir(dir)) != nullptr) {
        if (std::strncmp(de->d_name, "cpu", 3) != 0) continue;
        int cpu = 0;
        bool ok = false;
        for (const char* p = de->d_name + 3; *p >= '0' && *p <= '9'; ++p) {
            cpu = cpu * 10 + (*p - '0');
            ok = true;
        }
        if (!ok) continue;
        cpus.push_back(cpu);
    }
    closedir(dir);
    std::sort(cpus.begin(), cpus.end());

    std::vector<std::vector<int>> siblings;
    for (int cpu : cpus) {
        char path[256];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        std::ifstream f(path);
        if (!f.is_open()) continue;
        std::string s;
        std::getline(f, s);
        std::vector<int> v = parse_cpu_list(s);
        if (v.empty()) continue;
        bool dup = false;
        for (const auto& set : siblings) {
            if (set[0] == v[0]) { dup = true; break; }
        }
        if (!dup) siblings.push_back(v);
    }
    if (siblings.empty()) return false;
    std::sort(siblings.begin(), siblings.end(),
              [](const std::vector<int>& a, const std::vector<int>& b) { return a[0] < b[0]; });

    std::map<int, std::vector<int>> groups;
    std::map<int, std::vector<int>> all_cpus;
    for (const auto& set : siblings) {
        char path[256];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/cache/index3/shared_cpu_list", set[0]);
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::string s;
        std::getline(f, s);
        std::vector<int> v = parse_cpu_list(s);
        if (v.empty()) return false;
        groups[v[0]].push_back(set[0]);
        // shared_cpu_list is identical for every core in the same L3.
        all_cpus[v[0]] = std::move(v);
    }
    ccx_groups.clear();
    ccx_all_cpus.clear();
    for (auto& kv : groups) {
        std::sort(kv.second.begin(), kv.second.end());
        ccx_groups.push_back(std::move(kv.second));
        ccx_all_cpus.push_back(std::move(all_cpus[kv.first]));
    }
    cores.clear();
    for (const auto& g : ccx_groups) {
        for (int c : g) cores.push_back(c);
    }
    return true;
}

struct CpuMoePoolState {
    CpuMoeMailbox* mb = nullptr;
    std::vector<CpuMoeLayerDesc> layers;
    int num_threads = 12;
    int spin_ms = 0;
    bool sparse_w2_m2 = true;
    bool lpt_sched = true;
    bool avx2_v2 = true;
    std::atomic<int64_t> last_doorbell_ns{0};
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cur_epoch{0};
    int cur_n_miss = 0;
    int num_ccx = 1;
    std::vector<int> physical_cores;
    std::vector<int> thread_ccx;
    std::vector<std::vector<int>> ccx_groups;
    std::vector<std::vector<int>> ccx_all_cpus;
    alignas(64) float x_f32[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) float partial_y[MAX_TASKS][CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    CpuMoeTask cur_tasks[MAX_TASKS];
    CpuMoeTask ccx_tasks[2][MAX_CCX][MAX_TASKS];
    int ccx_count[2][MAX_CCX];
    std::atomic<uint64_t> ccx_cursor[MAX_CCX];
    std::atomic<int> completed_tasks{0};
    std::vector<std::thread> threads;

    // Pin this thread to its entire L3 CCX CPU mask (all CPUs sharing that
    // L3, i.e. physical cores plus their SMT siblings). A foreign process
    // briefly using one core of the CCX therefore cannot preempt this
    // thread, avoiding 10-15ms CFS tail spikes while keeping 100% CCX
    // locality. Falls back to a single physical core if the mask is empty.
    void pin_thread(int tid) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        const std::vector<int>& ccx_cpus = ccx_all_cpus[thread_ccx[tid]];
        if (ccx_cpus.empty()) {
            CPU_SET(physical_cores[tid % physical_cores.size()], &cpuset);
        } else {
            for (int cpu : ccx_cpus) CPU_SET(cpu, &cpuset);
        }
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    // Run one chunk task: w13 on [nt_beg, nt_end) fused with w2 on
    // [nt_beg*4, nt_end*4), accumulating into partial_y[task_id].
    void run_task(const CpuMoeTask& task, float* x_loc) {
        const CpuMoeLayerDesc& L = layers[mb->layer_idx];
        const int K1 = L.K1;
        const int N1 = L.N1;
        const size_t w13_stride = size_t(K1 / 16) * (2 * N1);
        const size_t s13_stride = size_t(K1 / 32) * N1;
        const size_t w2_stride = size_t(N1 / 16) * (2 * K1);
        const size_t s2_stride = size_t(N1 / 32) * K1;

        const int e = mb->miss_eids[task.miss_idx];
        const int nt = std::min(mb->miss_ntoks[task.miss_idx], CPU_MOE_MAX_M);
        if (nt <= 0) {
            completed_tasks.fetch_add(1, std::memory_order_release);
            return;
        }
        const float* x_in = x_loc;
        if (avx2_v2) {
            const int tok0 = mb->miss_toks[task.miss_idx][0];
            bool contiguous = (tok0 >= 0 && tok0 + nt <= CPU_MOE_MAX_M);
            if (contiguous) {
                for (int t = 1; t < nt; ++t) {
                    if (mb->miss_toks[task.miss_idx][t] != tok0 + t) {
                        contiguous = false;
                        break;
                    }
                }
            }
            if (contiguous) {
                x_in = x_f32 + size_t(tok0) * K1;
            } else {
                for (int t = 0; t < nt; ++t) {
                    const int tok = mb->miss_toks[task.miss_idx][t];
                    std::memcpy(x_loc + size_t(t) * K1,
                                x_f32 + size_t(tok) * K1, sizeof(float) * K1);
                }
            }
        } else {
            for (int t = 0; t < nt; ++t) {
                const int tok = mb->miss_toks[task.miss_idx][t];
                std::memcpy(x_loc + size_t(t) * K1,
                            x_f32 + size_t(tok) * K1, sizeof(float) * K1);
            }
        }
        dispatch_fused_chunk(nt, x_in,
                             L.w13 + size_t(e) * w13_stride,
                             L.s13 + size_t(e) * s13_stride,
                             L.w2 + size_t(e) * w2_stride,
                             L.s2 + size_t(e) * s2_stride,
                             partial_y[task.task_id], N1, K1,
                             task.nt_beg, task.nt_end, sparse_w2_m2,
                             /*allow_m1_dense=*/false, avx2_v2);
        completed_tasks.fetch_add(1, std::memory_order_release);
    }

    // Lock-free claim from per-CCX queues: own CCX first, then steal from
    // (my_ccx + d) % num_ccx for d = 1..num_ccx-1. The cursor packs
    // (epoch << 32) | local_idx, so a stale-epoch claim fails the CAS.
    bool try_claim_task(int tid, float* x_loc) {
        const int my_ccx = thread_ccx[tid];
        const uint64_t epoch = cur_epoch.load(std::memory_order_acquire);
        if (epoch == 0) return false;
        const int bank = static_cast<int>(epoch & 1);
        for (int d = 0; d < num_ccx; ++d) {
            const int c = (my_ccx + d) % num_ccx;
            for (;;) {
                uint64_t cur = ccx_cursor[c].load(std::memory_order_acquire);
                const uint32_t ep = static_cast<uint32_t>(cur >> 32);
                const uint32_t idx = static_cast<uint32_t>(cur & 0xFFFFFFFFu);
                if (ep != static_cast<uint32_t>(epoch)) break;
                if (idx >= static_cast<uint32_t>(ccx_count[bank][c])) break;
                const uint64_t next = (epoch << 32) | (uint64_t(idx) + 1);
                if (!ccx_cursor[c].compare_exchange_weak(cur, next, std::memory_order_acquire,
                                                         std::memory_order_relaxed)) {
                    continue;
                }
                run_task(ccx_tasks[bank][c][idx], x_loc);
                return true;
            }
        }
        return false;
    }

    void worker_loop(int tid) {
        pin_thread(tid);
        alignas(64) float x_loc[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
        int idle_spins = 0;
        // Post-work holdout: spin while the master's doorbell timestamp is
        // recent (clock checked every 64 pauses); no clock calls when off.
        bool spinning = false;
        int spin_pauses = 0;
        const int64_t spin_ns = int64_t(spin_ms) * 1000000;
        while (!stop.load(std::memory_order_relaxed)) {
            if (try_claim_task(tid, x_loc)) {
                idle_spins = 0;
                spinning = true;
                spin_pauses = 0;
                continue;
            }
            if (spin_ms > 0) {
                if (spinning) {
                    if (++spin_pauses < 64) {
                        _mm_pause();
                        continue;
                    }
                    spin_pauses = 0;
                    const int64_t ts =
                        last_doorbell_ns.load(std::memory_order_relaxed);
                    if (ts != 0 && monotonic_ns() - ts < spin_ns) {
                        _mm_pause();
                        continue;
                    }
                    spinning = false;
                }
                const int64_t ts =
                    last_doorbell_ns.load(std::memory_order_relaxed);
                if (ts != 0 && monotonic_ns() - ts < spin_ns) {
                    spinning = true;
                    spin_pauses = 0;
                    continue;
                }
                usleep(50);
                continue;
            }
            if (++idle_spins < 200000) {
                _mm_pause();
            } else {
                usleep(50);
            }
        }
    }

    void master_loop() {
        pin_thread(0);
        alignas(64) float x_loc[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
        alignas(64) float y_acc[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
        uint32_t last_seq = 0;
        int idle_spins = 0;
        // Post-doorbell holdout: spin while the doorbell timestamp is recent
        // (clock checked every 64 pauses); no clock calls when off.
        bool spinning = false;
        int spin_pauses = 0;
        const int64_t spin_ns = int64_t(spin_ms) * 1000000;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t seq = __atomic_load_n(&mb->doorbell, __ATOMIC_ACQUIRE);
            if (seq == last_seq) {
                if (spin_ms > 0) {
                    if (spinning) {
                        if (++spin_pauses < 64) {
                            _mm_pause();
                            continue;
                        }
                        spin_pauses = 0;
                        const int64_t ts =
                            last_doorbell_ns.load(std::memory_order_relaxed);
                        if (ts != 0 && monotonic_ns() - ts < spin_ns) {
                            _mm_pause();
                            continue;
                        }
                        spinning = false;
                    }
                    const int64_t ts =
                        last_doorbell_ns.load(std::memory_order_relaxed);
                    if (ts != 0 && monotonic_ns() - ts < spin_ns) {
                        spinning = true;
                        spin_pauses = 0;
                        continue;
                    }
                    usleep(50);
                    continue;
                }
                if (++idle_spins < 400000) {
                    _mm_pause();
                } else {
                    usleep(50);
                }
                continue;
            }
            idle_spins = 0;
            last_seq = seq;
            if (spin_ms > 0) {
                last_doorbell_ns.store(monotonic_ns(),
                                       std::memory_order_relaxed);
                spinning = true;
                spin_pauses = 0;
            }

            const int M = mb->M;
            const CpuMoeLayerDesc& L = layers[mb->layer_idx];
            const int K1 = L.K1;
            const int N1 = L.N1;
            const int total_x = M * K1;

            cur_n_miss = std::min(mb->n_miss_experts, CPU_MOE_MAX_MISS);
            if (cur_n_miss <= 0) {
                std::memset(mb->y_f32, 0, sizeof(float) * total_x);
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&mb->done, seq, __ATOMIC_RELEASE);
                continue;
            }
            const uint32_t valid_m_mask =
                (M >= 32) ? 0xFFFFFFFFu
                          : ((M > 0) ? ((1u << M) - 1u) : 0u);
            const bool gpu_masked =
                avx2_v2 && ((mb->miss_row_mask & valid_m_mask) != 0u);
            uint32_t row_mask = 0u;
            if (avx2_v2) {
                if (gpu_masked) {
                    row_mask = mb->miss_row_mask & valid_m_mask;
                } else {
                    for (int e = 0; e < cur_n_miss; ++e) {
                        const int nt =
                            std::min(mb->miss_ntoks[e], CPU_MOE_MAX_M);
                        for (int t = 0; t < nt; ++t) {
                            const int tok = mb->miss_toks[e][t];
                            if (tok >= 0 && tok < M) {
                                row_mask |= (1u << tok);
                            }
                        }
                    }
                }
                uint32_t bits = row_mask;
                const uint32_t alt_mask = mb->alt_x_row_mask;
                g_alt_x_in_use.store(true, std::memory_order_seq_cst);
                const uint16_t* alt_x =
                    g_alt_x_bf16_host.load(std::memory_order_seq_cst);
                while (bits) {
                    const int m = __builtin_ctz(bits);
                    bits &= bits - 1u;
                    const uint16_t* src =
                        ((alt_mask & (1u << m)) && alt_x != nullptr)
                            ? (alt_x + size_t(m) * K1)
                            : (mb->x_bf16 + size_t(m) * K1);
                    float* dst = x_f32 + size_t(m) * K1;
                    int d = 0;
                    for (; d + 8 <= K1; d += 8) {
                        __m128i h = _mm_loadu_si128(
                            reinterpret_cast<const __m128i*>(src + d));
                        __m256i i32 =
                            _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
                        _mm256_storeu_ps(dst + d, _mm256_castsi256_ps(i32));
                    }
                    for (; d < K1; ++d) dst[d] = bf16_to_f32(src[d]);
                }
                g_alt_x_in_use.store(false, std::memory_order_release);
            } else {
                const uint32_t alt_mask = mb->alt_x_row_mask;
                g_alt_x_in_use.store(true, std::memory_order_seq_cst);
                const uint16_t* alt_x =
                    g_alt_x_bf16_host.load(std::memory_order_seq_cst);
                for (int m = 0; m < M; ++m) {
                    const uint16_t* src =
                        ((alt_mask & (1u << m)) && alt_x != nullptr)
                            ? (alt_x + size_t(m) * K1)
                            : (mb->x_bf16 + size_t(m) * K1);
                    float* dst = x_f32 + size_t(m) * K1;
                    for (int d = 0; d < K1; ++d) dst[d] = bf16_to_f32(src[d]);
                }
                g_alt_x_in_use.store(false, std::memory_order_release);
            }

            // Adaptive chunking: keep per-expert parallelism inside the home
            // CCX when many experts are in flight; fan out across all CCXs
            // when a few experts need every core. With LPT enabled, allocate
            // chunks proportionally to per-expert work (1 + miss_ntoks) and
            // enqueue heavy experts first so mixed-M batches avoid stragglers
            // while keeping deterministic (e, c) accumulation order.
            const int total_nt = N1 / 64;
            const uint64_t next_epoch = cur_epoch.load(std::memory_order_relaxed) + 1;
            const int bank = static_cast<int>(next_epoch & 1);
            for (int c = 0; c < num_ccx; ++c) {
                ccx_count[bank][c] = 0;
            }
            int total_tasks = 0;
            if (lpt_sched && total_nt > 0 && cur_n_miss >= 2) {
                const int cores_per_ccx =
                    std::max(1, num_threads / std::max(1, num_ccx));
                int e_chunks[CPU_MOE_MAX_MISS];
                int sum_chunks = 0;
                if (avx2_v2 && cur_n_miss <= num_threads) {
                    // Wave-aligned D'Hondt apportionment: fill exactly one wave
                    // of num_threads tasks (eliminating 1..3-task straggler
                    // waves on 9 threads) weighted by per-expert work (1 + nt).
                    int e_w[CPU_MOE_MAX_MISS];
                    for (int e = 0; e < cur_n_miss; ++e) {
                        const int nt = std::max(
                            0, std::min(mb->miss_ntoks[e], CPU_MOE_MAX_M));
                        e_w[e] = 1 + nt;
                        e_chunks[e] = 1;
                    }
                    sum_chunks = cur_n_miss;
                    const int wave_target = std::min(
                        MAX_TASKS,
                        std::min(num_threads, cur_n_miss * total_nt));
                    while (sum_chunks < wave_target) {
                        int best = -1;
                        for (int e = 0; e < cur_n_miss; ++e) {
                            if (e_chunks[e] >= total_nt) continue;
                            if (best < 0 ||
                                e_w[e] * e_chunks[best] >
                                    e_w[best] * e_chunks[e]) {
                                best = e;
                            }
                        }
                        if (best < 0) break;
                        ++e_chunks[best];
                        ++sum_chunks;
                    }
                } else {
                    int total_w = 0;
                    for (int e = 0; e < cur_n_miss; ++e) {
                        const int nt = std::max(
                            0, std::min(mb->miss_ntoks[e], CPU_MOE_MAX_M));
                        total_w += (1 + nt);
                    }
                    const int target_tasks = std::min(
                        MAX_TASKS,
                        (cur_n_miss == 2)
                            ? std::max(num_threads + cores_per_ccx, 2)
                            : (cur_n_miss <= 12)
                                  ? std::max(num_threads + cores_per_ccx,
                                             cur_n_miss + cores_per_ccx)
                                  : std::max(num_threads + cores_per_ccx,
                                             cur_n_miss));
                    for (int e = 0; e < cur_n_miss; ++e) {
                        const int nt = std::max(
                            0, std::min(mb->miss_ntoks[e], CPU_MOE_MAX_M));
                        const int w = 1 + nt;
                        // Keep non-dominant experts inside one L3 CCX (<= cores_per_ccx)
                        // to avoid cross-CCX thrashing and excessive serial partial_y
                        // reduction; only experts exceeding one CCX's share fan out.
                        const int ch_cap = (w * num_ccx > total_w)
                                               ? std::min(total_nt, num_threads)
                                               : std::min(total_nt, cores_per_ccx);
                        int ch = (w * target_tasks + total_w / 2) /
                                 std::max(1, total_w);
                        if (ch < 1) ch = 1;
                        if (ch > ch_cap) ch = ch_cap;
                        e_chunks[e] = ch;
                        sum_chunks += ch;
                    }
                    while (sum_chunks > MAX_TASKS) {
                        int best = -1;
                        for (int e = 0; e < cur_n_miss; ++e) {
                            if (e_chunks[e] > 1 &&
                                (best < 0 || e_chunks[e] > e_chunks[best])) {
                                best = e;
                            }
                        }
                        if (best < 0) break;
                        --e_chunks[best];
                        --sum_chunks;
                    }
                }
                int e_base_tid[CPU_MOE_MAX_MISS];
                for (int e = 0; e < cur_n_miss; ++e) {
                    e_base_tid[e] = total_tasks;
                    const int ch = e_chunks[e];
                    for (int c = 0; c < ch; ++c) {
                        CpuMoeTask task;
                        task.task_id = total_tasks;
                        task.miss_idx = e;
                        task.nt_beg = c * total_nt / ch;
                        task.nt_end = (c + 1) * total_nt / ch;
                        cur_tasks[total_tasks] = task;
                        ++total_tasks;
                    }
                }
                int order[CPU_MOE_MAX_MISS];
                for (int e = 0; e < cur_n_miss; ++e) order[e] = e;
                std::stable_sort(order, order + cur_n_miss, [&](int a, int b) {
                    return mb->miss_ntoks[a] > mb->miss_ntoks[b];
                });
                int ccx_work[MAX_CCX];
                for (int c = 0; c < num_ccx; ++c) ccx_work[c] = 0;
                for (int idx_o = 0; idx_o < cur_n_miss; ++idx_o) {
                    const int e = order[idx_o];
                    const int ch = e_chunks[e];
                    const int nt = std::max(
                        0, std::min(mb->miss_ntoks[e], CPU_MOE_MAX_M));
                    const int w_e = (1 + nt) * 8;
                    int home = (size_t(mb->layer_idx) * 512 +
                                size_t(mb->miss_eids[e])) %
                               size_t(num_ccx);
                    if (ch > cores_per_ccx) {
                        const int w_chunk = std::max(1, w_e / ch);
                        int ccx = home;
                        for (int c = 0; c < ch; ++c) {
                            const int q = ccx_count[bank][ccx];
                            ccx_tasks[bank][ccx][q] =
                                cur_tasks[e_base_tid[e] + c];
                            ccx_count[bank][ccx] = q + 1;
                            ccx_work[ccx] += w_chunk;
                            ccx = (ccx + 1) % num_ccx;
                        }
                    } else {
                        // Prefer home CCX unless another CCX has strictly less
                        // queued work (keeps expert L3-local & CCXs balanced).
                        int best_ccx = home;
                        for (int d = 1; d < num_ccx; ++d) {
                            const int cand = (home + d) % num_ccx;
                            if (ccx_work[cand] < ccx_work[best_ccx]) {
                                best_ccx = cand;
                            }
                        }
                        for (int c = 0; c < ch; ++c) {
                            const int q = ccx_count[bank][best_ccx];
                            ccx_tasks[bank][best_ccx][q] =
                                cur_tasks[e_base_tid[e] + c];
                            ccx_count[bank][best_ccx] = q + 1;
                        }
                        ccx_work[best_ccx] += w_e;
                    }
                }
            } else {
                int chunks;
                if (cur_n_miss <= 10) {
                    int g = num_threads;
                    int n = cur_n_miss;
                    while (n != 0) {
                        const int t = g % n;
                        g = n;
                        n = t;
                    }
                    chunks = std::min(total_nt, std::max(1, num_threads / g));
                } else if (cur_n_miss <= 24) {
                    chunks = 2;
                } else {
                    chunks = 1;
                }
                chunks = std::min(chunks, MAX_TASKS / cur_n_miss);
                if (chunks < 1) chunks = 1;
                const bool round_robin =
                    chunks > (num_threads / std::max(1, num_ccx));
                for (int e = 0; e < cur_n_miss; ++e) {
                    int ccx = (size_t(mb->layer_idx) * 512 +
                               size_t(mb->miss_eids[e])) %
                              size_t(num_ccx);
                    for (int c = 0; c < chunks; ++c) {
                        CpuMoeTask task;
                        task.task_id = total_tasks;
                        task.miss_idx = e;
                        task.nt_beg = c * total_nt / chunks;
                        task.nt_end = (c + 1) * total_nt / chunks;
                        const int q = ccx_count[bank][ccx];
                        ccx_tasks[bank][ccx][q] = task;
                        cur_tasks[total_tasks] = task;
                        ccx_count[bank][ccx] = q + 1;
                        ++total_tasks;
                        if (round_robin) ccx = (ccx + 1) % num_ccx;
                    }
                }
            }
            completed_tasks.store(0, std::memory_order_relaxed);
            const uint64_t epoch_hi = next_epoch << 32;
            for (int c = 0; c < num_ccx; ++c) {
                ccx_cursor[c].store(epoch_hi, std::memory_order_release);
            }
            cur_epoch.store(next_epoch, std::memory_order_release);

            // The master helps as a worker, then waits for all tasks.
            while (try_claim_task(0, x_loc)) {}
            while (completed_tasks.load(std::memory_order_acquire) < total_tasks) {
                _mm_pause();
            }

            // Accumulate every task's partial_y, weighted by miss_weights.
            float* out = mb->y_f32;
            if (avx2_v2) {
                uint32_t bits = row_mask;
                while (bits) {
                    const int m = __builtin_ctz(bits);
                    bits &= bits - 1u;
                    std::memset(y_acc + size_t(m) * K1, 0, sizeof(float) * K1);
                }
                for (int task_id = 0; task_id < total_tasks; ++task_id) {
                    const CpuMoeTask& task = cur_tasks[task_id];
                    const int nt =
                        std::min(mb->miss_ntoks[task.miss_idx], CPU_MOE_MAX_M);
                    for (int t = 0; t < nt; ++t) {
                        const float* src = partial_y[task_id] + size_t(t) * K1;
                        const int tok = mb->miss_toks[task.miss_idx][t];
                        float* dst = y_acc + size_t(tok) * K1;
                        const __m256 vw =
                            _mm256_set1_ps(mb->miss_weights[task.miss_idx][t]);
                        for (int d = 0; d < K1; d += 8) {
                            __m256 a = _mm256_loadu_ps(dst + d);
                            _mm256_storeu_ps(
                                dst + d,
                                _mm256_fmadd_ps(
                                    _mm256_loadu_ps(src + d), vw, a));
                        }
                    }
                }
                if (gpu_masked) {
                    uint32_t wbits = row_mask;
                    while (wbits) {
                        const int m = __builtin_ctz(wbits);
                        wbits &= wbits - 1u;
                        std::memcpy(out + size_t(m) * K1,
                                    y_acc + size_t(m) * K1,
                                    sizeof(float) * K1);
                    }
                } else {
                    for (int m = 0; m < M; ++m) {
                        if (row_mask & (1u << m)) {
                            std::memcpy(out + size_t(m) * K1,
                                        y_acc + size_t(m) * K1,
                                        sizeof(float) * K1);
                        } else {
                            std::memset(out + size_t(m) * K1, 0,
                                        sizeof(float) * K1);
                        }
                    }
                }
            } else {
                std::memset(out, 0, sizeof(float) * total_x);
                for (int task_id = 0; task_id < total_tasks; ++task_id) {
                    const CpuMoeTask& task = cur_tasks[task_id];
                    const int nt =
                        std::min(mb->miss_ntoks[task.miss_idx], CPU_MOE_MAX_M);
                    for (int t = 0; t < nt; ++t) {
                        const float* src = partial_y[task_id] + t * K1;
                        const int tok = mb->miss_toks[task.miss_idx][t];
                        float* dst = out + tok * K1;
                        const __m256 vw =
                            _mm256_set1_ps(mb->miss_weights[task.miss_idx][t]);
                        for (int d = 0; d < K1; d += 8) {
                            __m256 a = _mm256_loadu_ps(dst + d);
                            _mm256_storeu_ps(
                                dst + d,
                                _mm256_fmadd_ps(
                                    _mm256_loadu_ps(src + d), vw, a));
                        }
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&mb->done, seq, __ATOMIC_RELEASE);
        }
    }
};

static CpuMoePoolState* g_pool = nullptr;

extern "C" void cpu_moe_set_vault_x_ptr(const void* vmb_host_ptr) {
    if (vmb_host_ptr != nullptr) {
        const auto* vmb =
            static_cast<const RemoteVaultMailbox*>(vmb_host_ptr);
        g_alt_x_bf16_host.store(vmb->x_bf16, std::memory_order_seq_cst);
    } else {
        g_alt_x_bf16_host.store(nullptr, std::memory_order_seq_cst);
        while (g_alt_x_in_use.load(std::memory_order_acquire)) {
            _mm_pause();
        }
    }
}


// Strip reserved physical cores (plus SMT siblings) and cores outside the
// process CPU mask from every pool, keeping every pool non-empty.
static void filter_cpu_pools(
    std::vector<std::vector<int>>& ccx_all_cpus,
    std::vector<std::vector<int>>& ccx_groups,
    std::vector<int>& physical_cores,
    const std::set<int>& excluded,
    const std::vector<int>& affinity) {
    const bool affinity_ok = !affinity.empty();
    auto keep = [&](int cpu) {
        if (excluded.count(cpu)) return false;
        if (affinity_ok &&
            !std::binary_search(affinity.begin(), affinity.end(), cpu)) {
            return false;
        }
        return true;
    };
    for (auto& group : ccx_all_cpus) {
        std::vector<int> kept;
        for (int cpu : group) {
            if (keep(cpu)) kept.push_back(cpu);
        }
        if (!kept.empty()) group = std::move(kept);
    }
    for (auto& group : ccx_groups) {
        std::vector<int> kept;
        for (int cpu : group) {
            if (keep(cpu)) kept.push_back(cpu);
        }
        if (!kept.empty()) group = std::move(kept);
    }
    std::vector<int> kept_phys;
    for (int cpu : physical_cores) {
        if (keep(cpu)) kept_phys.push_back(cpu);
    }
    if (!kept_phys.empty()) physical_cores = std::move(kept_phys);
}

// Exclude the process's own housekeeping cores (first CPU_CORE_OFFSET
// physical cores plus optional VAULT_CPU) and cores outside the process
// affinity mask from every worker pool; pools stay non-empty.
static void reserve_cpu_cores(CpuMoePoolState& pool) {
    std::vector<int> excluded;
    const char* core_offset_env =
        std::getenv("VLLM_HUMMING_CPU_CORE_OFFSET");
    int core_offset = 1;
    if (core_offset_env != nullptr) {
        char* end = nullptr;
        long parsed = std::strtol(core_offset_env, &end, 10);
        if (end != core_offset_env && *end == '\0' && parsed >= 0
            && parsed <= INT_MAX) {
            core_offset = static_cast<int>(parsed);
        }
    }
    int max_excluded = std::min(core_offset,
                                static_cast<int>(pool.physical_cores.size()));
    for (int i = 0; i < max_excluded; ++i) {
        excluded.push_back(pool.physical_cores[i]);
    }
    const char* vault_cpu_env = std::getenv("VLLM_HUMMING_VAULT_CPU");
    if (vault_cpu_env != nullptr && *vault_cpu_env != '\0') {
        char* end = nullptr;
        long parsed = std::strtol(vault_cpu_env, &end, 10);
        if (end != vault_cpu_env && *end == '\0' && parsed >= 0
            && parsed <= INT_MAX && parsed < CPU_SETSIZE) {
            excluded.push_back(static_cast<int>(parsed));
        }
    }
    std::set<int> excluded_all;
    for (int cpu : excluded) {
        std::vector<int> siblings;
        char path[256];
        std::snprintf(path, sizeof(path),
                      "/sys/devices/system/cpu/cpu%d/topology/"
                      "thread_siblings_list",
                      cpu);
        std::ifstream f(path);
        std::string line;
        if (f.is_open() && std::getline(f, line)) {
            siblings = parse_cpu_list(line);
        }
        if (siblings.empty()) siblings.push_back(cpu);
        for (int sib : siblings) excluded_all.insert(sib);
    }
    std::vector<int> affinity;
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(cpu_set_t), &allowed) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) affinity.push_back(cpu);
        }
    } else {
        for (int cpu : pool.physical_cores) affinity.push_back(cpu);
    }
    std::sort(affinity.begin(), affinity.end());
    filter_cpu_pools(pool.ccx_all_cpus, pool.ccx_groups,
                     pool.physical_cores, excluded_all, affinity);
}

} // namespace

extern "C" {

void cpu_moe_pool_start(CpuMoeMailbox* mb, const CpuMoeLayerDesc* layers, int num_layers, int num_threads) {
    if (g_pool != nullptr) return;
    g_pool = new CpuMoePoolState();
    g_pool->mb = mb;
    g_pool->layers.assign(layers, layers + num_layers);
    g_pool->num_threads = num_threads > 0 ? num_threads : 12;

    // Optional post-work holdout (ms) for the CPU MoE threads;
    // 0/unset keeps the exact legacy idle behavior.
    g_pool->spin_ms = parse_spin_ms_env("VLLM_HUMMING_CPU_SPIN_MS");
    g_pool->sparse_w2_m2 =
        parse_bool_env_default_true("VLLM_HUMMING_CPU_SPARSE_W2");
    g_pool->lpt_sched =
        parse_bool_env_default_true("VLLM_HUMMING_CPU_LPT");
    g_pool->avx2_v2 =
        parse_bool_env_default_true("VLLM_HUMMING_CPU_AVX2_V2");

    // Physical-core / L3-CCX discovery via sysfs; fall back to linear
    // 0..num_threads-1 with a single CCX when sysfs is unavailable.
    if (!discover_topology(g_pool->physical_cores, g_pool->ccx_groups,
                           g_pool->ccx_all_cpus)) {
        g_pool->physical_cores.clear();
        for (int t = 0; t < g_pool->num_threads; ++t) g_pool->physical_cores.push_back(t);
        g_pool->ccx_groups.clear();
        g_pool->ccx_groups.push_back(g_pool->physical_cores);
        g_pool->ccx_all_cpus.clear();
        g_pool->ccx_all_cpus.push_back(g_pool->physical_cores);
    }
    // Reserve the driver/vault housekeeping cores (with SMT siblings) and
    // intersect every pool with the process CPU mask; pools never get empty.
    reserve_cpu_cores(*g_pool);

    g_pool->num_ccx = static_cast<int>(g_pool->ccx_groups.size());
    if (g_pool->num_ccx > MAX_CCX) {
        g_pool->ccx_groups.resize(MAX_CCX);
        g_pool->ccx_all_cpus.resize(MAX_CCX);
        g_pool->num_ccx = MAX_CCX;
    }
    if (g_pool->num_ccx < 1) g_pool->num_ccx = 1;
    g_pool->thread_ccx.resize(g_pool->num_threads);
    for (int t = 0; t < g_pool->num_threads; ++t) {
        const int core = g_pool->physical_cores[t % g_pool->physical_cores.size()];
        int ccx = 0;
        for (int c = 0; c < g_pool->num_ccx; ++c) {
            if (std::find(g_pool->ccx_groups[c].begin(), g_pool->ccx_groups[c].end(), core)
                    != g_pool->ccx_groups[c].end()) {
                ccx = c;
                break;
            }
        }
        g_pool->thread_ccx[t] = ccx;
    }
    for (int c = 0; c < MAX_CCX; ++c) {
        g_pool->ccx_count[0][c] = 0;
        g_pool->ccx_count[1][c] = 0;
        g_pool->ccx_cursor[c].store(0, std::memory_order_relaxed);
    }

    g_pool->threads.reserve(g_pool->num_threads);
    g_pool->threads.emplace_back(&CpuMoePoolState::master_loop, g_pool);
    for (int t = 1; t < g_pool->num_threads; ++t) {
        g_pool->threads.emplace_back(&CpuMoePoolState::worker_loop, g_pool, t);
    }
}

void cpu_moe_test_fused_chunk(
    int m_pad, int sparse_m2,
    const float* X, const int32_t* W13, const uint8_t* S13,
    const int32_t* W2, const uint8_t* S2, float* partial_Y,
    int N1, int K1, int nt_beg, int nt_end
) {
    dispatch_fused_chunk(
        m_pad, X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end,
        sparse_m2 != 0, /*allow_m1_dense=*/true, /*use_v2=*/true);
}

void cpu_moe_test_fused_chunk_v2(
    int m_pad, int sparse_m2, int use_v2,
    const float* X, const int32_t* W13, const uint8_t* S13,
    const int32_t* W2, const uint8_t* S2, float* partial_Y,
    int N1, int K1, int nt_beg, int nt_end
) {
    dispatch_fused_chunk(
        m_pad, X, W13, S13, W2, S2, partial_Y, N1, K1, nt_beg, nt_end,
        sparse_m2 != 0, /*allow_m1_dense=*/true, use_v2 != 0);
}

void cpu_moe_pool_stop() {
    g_alt_x_bf16_host.store(nullptr, std::memory_order_release);
    if (g_pool == nullptr) return;
    g_pool->stop.store(true, std::memory_order_release);
    for (auto& th : g_pool->threads) {
        if (th.joinable()) th.join();
    }
    delete g_pool;
    g_pool = nullptr;
}

} // extern C
