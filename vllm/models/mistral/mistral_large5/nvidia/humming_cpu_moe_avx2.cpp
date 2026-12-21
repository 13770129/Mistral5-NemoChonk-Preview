#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "humming_cpu_moe_shared.h"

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

// Verified bit-exact (max_abs_diff=0.0) sequential K-outer Humming SM86 MXFP4 AVX2 GEMM.
// Reads directly from Humming's repacked UVA host bank (0 GiB extra RAM).
// W_hm: [K/16, 2*N] int32; S_hm: [K/32, N] uint8.
template <int M>
static void humming_mxfp4_gemm_seq(
    const float* __restrict__ X,
    const int32_t* __restrict__ W_hm,
    const uint8_t* __restrict__ S_hm,
    float* __restrict__ Y,
    int N, int K,
    bool apply_clamped_relu2
) {
    const int n_tiles = N / 64;
    const int k_tiles = K / 16;
    const int out_stride = 2 * N;

    alignas(32) float acc_buf[4096 * M];
    std::memset(acc_buf, 0, sizeof(float) * size_t(N) * M);

    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m128i shuf_k0 = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i shuf_k1 = _mm_setr_epi8(2, 3, 6, 7, 10, 11, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1);

    for (int kt = 0; kt < k_tiles; kt += 2) {
        const int k_grp = kt >> 1;
        const uint8_t* sc_row = S_hm + size_t(k_grp) * N;
        const int32_t* w_row0 = W_hm + size_t(kt) * out_stride;
        const int32_t* w_row1 = W_hm + size_t(kt + 1) * out_stride;
        const int k_off0 = kt * 16;
        const int k_off1 = (kt + 1) * 16;

        for (int nt = 0; nt < n_tiles; ++nt) {
            const uint8_t* sc_tile = sc_row + nt * 64;
            const int32_t* w0_tile = w_row0 + nt * 128;
            const int32_t* w1_tile = w_row1 + nt * 128;
            float* acc_tile = acc_buf + nt * 64 * M;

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
                            const float* xm = X + m * K + kb;
                            __m256 a = gacc[m];
                            a = _mm256_fmadd_ps(w0, _mm256_broadcast_ss(xm + 0), a);
                            a = _mm256_fmadd_ps(w1, _mm256_broadcast_ss(xm + 1), a);
                            a = _mm256_fmadd_ps(w2, _mm256_broadcast_ss(xm + 8), a);
                            a = _mm256_fmadd_ps(w3, _mm256_broadcast_ss(xm + 9), a);
                            gacc[m] = a;
                        }
                    }
                }
                float* ar = acc_tile + r * 8 * M;
                for (int m = 0; m < M; ++m) {
                    __m256 cur = _mm256_load_ps(ar + m * 8);
                    _mm256_store_ps(ar + m * 8, _mm256_fmadd_ps(gacc[m], vsc, cur));
                }
            }
        }
    }

    for (int nt = 0; nt < n_tiles; ++nt) {
        const float* acc_tile = acc_buf + nt * 64 * M;
        for (int m = 0; m < M; ++m) {
            float* ym = Y + m * N + nt * 64;
            for (int r = 0; r < 8; ++r) {
                const float* ar = acc_tile + r * 8 * M + m * 8;
                if (apply_clamped_relu2) {
                    for (int i = 0; i < 8; ++i) {
                        float u = ar[i];
                        if (u > 0.0f) {
                            float clamped = round_to_bf16_f32(16.0f * tanhf(u * 0.0625f));
                            ym[i * 8 + r] = round_to_bf16_f32(clamped * clamped);
                        } else {
                            ym[i * 8 + r] = 0.0f;
                        }
                    }
                } else {
                    for (int i = 0; i < 8; ++i) ym[i * 8 + r] = ar[i];
                }
            }
        }
    }
}

static void dispatch_gemm(
    int M_eff, const float* X, const int32_t* W, const uint8_t* S,
    float* Y, int N, int K, bool relu2
) {
    if (M_eff == 1) humming_mxfp4_gemm_seq<1>(X, W, S, Y, N, K, relu2);
    else if (M_eff == 2) humming_mxfp4_gemm_seq<2>(X, W, S, Y, N, K, relu2);
    else if (M_eff <= 4) humming_mxfp4_gemm_seq<4>(X, W, S, Y, N, K, relu2);
    else humming_mxfp4_gemm_seq<8>(X, W, S, Y, N, K, relu2);
}

struct CpuMoePoolState {
    CpuMoeMailbox* mb = nullptr;
    std::vector<CpuMoeLayerDesc> layers;
    int num_threads = 12;
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> work_cursor{0};
    std::atomic<int> completed_experts{0};
    uint64_t cur_epoch = 0;
    int cur_n_miss = 0;
    alignas(64) float x_f32[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) float expert_y[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    std::vector<std::thread> threads;

    // Pin this thread to one physical core, cycling across all 12.
    void pin_thread(int tid) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(tid % 12, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    // Lock-free claim: work_cursor packs (epoch << 32) | idx. Returns false
    // when no claimable work remains; otherwise runs that expert's GEMMs.
    bool try_claim_and_run_one(uint64_t expected_ep, bool any_epoch,
                               float* x_loc, float* h_loc) {
        for (;;) {
            uint64_t cur = work_cursor.load(std::memory_order_acquire);
            const uint32_t ep = static_cast<uint32_t>(cur >> 32);
            const uint32_t idx = static_cast<uint32_t>(cur & 0xFFFFFFFFu);
            if (ep == 0 || idx >= static_cast<uint32_t>(cur_n_miss)) return false;
            if (!any_epoch && ep != static_cast<uint32_t>(expected_ep)) return false;
            if (!work_cursor.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
                continue;
            }

            const CpuMoeLayerDesc& L = layers[mb->layer_idx];
            const int K1 = L.K1;
            const int N1 = L.N1;
            const size_t w13_stride = size_t(K1 / 16) * (2 * N1);
            const size_t s13_stride = size_t(K1 / 32) * N1;
            const size_t w2_stride = size_t(N1 / 16) * (2 * K1);
            const size_t s2_stride = size_t(N1 / 32) * K1;

            const int e = mb->miss_eids[idx];
            const int nt = mb->miss_ntoks[idx];
            if (nt > 0) {
                const int m_pad = (nt == 1) ? 1 : (nt == 2 ? 2 : (nt <= 4 ? 4 : 8));
                if (m_pad > nt) std::memset(x_loc + nt * K1, 0, sizeof(float) * (m_pad - nt) * K1);
                for (int t = 0; t < nt; ++t) {
                    const int tok = mb->miss_toks[idx][t];
                    std::memcpy(x_loc + t * K1, x_f32 + tok * K1, sizeof(float) * K1);
                }
                dispatch_gemm(m_pad, x_loc, L.w13 + size_t(e) * w13_stride,
                              L.s13 + size_t(e) * s13_stride, h_loc, N1, K1, true);
                dispatch_gemm(m_pad, h_loc, L.w2 + size_t(e) * w2_stride,
                              L.s2 + size_t(e) * s2_stride, expert_y[idx], K1, N1, false);
            }
            completed_experts.fetch_add(1, std::memory_order_release);
            return true;
        }
    }

    void worker_loop(int tid) {
        pin_thread(tid);
        alignas(32) float x_loc[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
        alignas(32) float h_loc[CPU_MOE_MAX_M * 4096];
        int idle_spins = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (try_claim_and_run_one(0, true, x_loc, h_loc)) {
                idle_spins = 0;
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
        alignas(32) float x_loc[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
        alignas(32) float h_loc[CPU_MOE_MAX_M * 4096];
        uint32_t last_seq = 0;
        int idle_spins = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t seq = __atomic_load_n(&mb->doorbell, __ATOMIC_ACQUIRE);
            if (seq == last_seq) {
                if (++idle_spins < 400000) {
                    _mm_pause();
                } else {
                    usleep(50);
                }
                continue;
            }
            idle_spins = 0;
            last_seq = seq;

            const int M = mb->M;
            const int K1 = layers[mb->layer_idx].K1;
            const int total_x = M * K1;
            for (int i = 0; i < total_x; ++i) x_f32[i] = bf16_to_f32(mb->x_bf16[i]);

            cur_n_miss = mb->n_miss_experts;
            completed_experts.store(0, std::memory_order_relaxed);
            ++cur_epoch;
            work_cursor.store(cur_epoch << 32, std::memory_order_release);

            while (try_claim_and_run_one(cur_epoch, false, x_loc, h_loc)) {}
            while (completed_experts.load(std::memory_order_acquire) < cur_n_miss) {
                _mm_pause();
            }

            float* out = mb->y_f32;
            std::memset(out, 0, sizeof(float) * total_x);
            for (int idx = 0; idx < cur_n_miss; ++idx) {
                const int nt = mb->miss_ntoks[idx];
                for (int t = 0; t < nt; ++t) {
                    const int tok = mb->miss_toks[idx][t];
                    const float* src = expert_y[idx] + t * K1;
                    float* dst = out + tok * K1;
                    const __m256 vw = _mm256_set1_ps(mb->miss_weights[idx][t]);
                    for (int d = 0; d < K1; d += 8) {
                        __m256 a = _mm256_loadu_ps(dst + d);
                        _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(_mm256_loadu_ps(src + d), vw, a));
                    }
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            __atomic_store_n(&mb->done, seq, __ATOMIC_RELEASE);
        }
    }
};

static CpuMoePoolState* g_pool = nullptr;

} // namespace

extern "C" {

void cpu_moe_pool_start(CpuMoeMailbox* mb, const CpuMoeLayerDesc* layers, int num_layers, int num_threads) {
    if (g_pool != nullptr) return;
    g_pool = new CpuMoePoolState();
    g_pool->mb = mb;
    g_pool->layers.assign(layers, layers + num_layers);
    g_pool->num_threads = num_threads > 0 ? num_threads : 12;
    g_pool->threads.reserve(g_pool->num_threads);
    g_pool->threads.emplace_back(&CpuMoePoolState::master_loop, g_pool);
    for (int t = 1; t < g_pool->num_threads; ++t) {
        g_pool->threads.emplace_back(&CpuMoePoolState::worker_loop, g_pool, t);
    }
}

void cpu_moe_pool_stop() {
    if (g_pool == nullptr) return;
    g_pool->stop.store(true, std::memory_order_release);
    for (auto& th : g_pool->threads) {
        if (th.joinable()) th.join();
    }
    delete g_pool;
    g_pool = nullptr;
}

} // extern C
