#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {

static bool use_gemv_v2() {
    const char* env = std::getenv("VLLM_SM86_GEMV_V2");
    if (!env || env[0] == '\0') {
        return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
}

static bool use_gemv_v3() {
    if (!use_gemv_v2()) {
        return false;
    }
    const char* env = std::getenv("VLLM_SM86_GEMV_V3");
    if (!env || env[0] == '\0') {
        return true;
    }
    return !(env[0] == '0' && env[1] == '\0');
}

__device__ __forceinline__ bool has_nibble_15(uint32_t w) {
    uint32_t t = w & (w >> 1);
    return ((t & (t >> 2)) & 0x11111111u) != 0u;
}

__device__ __forceinline__ uint32_t decode2_bf16x2_noesc(
    uint32_t sm_2bytes_packed, uint32_t nib2_lo, uint32_t base_pair) {
    const uint32_t sign = (sm_2bytes_packed & 0x00800080u) << 8;
    const uint32_t mant = (sm_2bytes_packed & 0x007F007Fu);
    const uint32_t exp_add =
        ((nib2_lo & 0x0Fu) << 7) | ((nib2_lo & 0xF0u) << 19);
    return sign | mant | (base_pair + exp_add);
}

__device__ __forceinline__ uint32_t decode2_bf16x2_esc(
    uint32_t sm_2bytes_packed, uint32_t nib2_lo, uint32_t base_pair) {
    const uint32_t n0 = nib2_lo & 0x0Fu;
    const uint32_t n1 = (nib2_lo >> 4) & 0x0Fu;
    const uint32_t safe_n0 = (n0 == 15u) ? 0u : n0;
    const uint32_t safe_n1 = (n1 == 15u) ? 0u : n1;
    const uint32_t sign = (sm_2bytes_packed & 0x00800080u) << 8;
    const uint32_t mant = (sm_2bytes_packed & 0x007F007Fu);
    const uint32_t exp_add = (safe_n0 << 7) | (safe_n1 << 23);
    uint32_t pair = sign | mant | (base_pair + exp_add);
    if (n0 == 15u) {
        pair &= 0xFFFF0000u;
    }
    if (n1 == 15u) {
        pair &= 0x0000FFFFu;
    }
    return pair;
}

__device__ __forceinline__ float2 decode2_f32_noesc(
    uint32_t sm_2bytes_packed, uint32_t nib2_lo, uint32_t base_pair) {
    const uint32_t pair =
        decode2_bf16x2_noesc(sm_2bytes_packed, nib2_lo, base_pair);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
}

__device__ __forceinline__ float2 decode2_f32_esc(
    uint32_t sm_2bytes_packed, uint32_t nib2_lo, uint32_t base_pair) {
    const uint32_t pair =
        decode2_bf16x2_esc(sm_2bytes_packed, nib2_lo, base_pair);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pair));
}

__device__ __forceinline__ void decode16_contig_f32_v3(
    uint4 sm4, uint2 nib2, uint32_t base_pair, float2 wf[8]) {
    const uint32_t sw[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
    if (!has_nibble_15(nib2.x) && !has_nibble_15(nib2.y)) {
        const uint32_t nx = nib2.x;
        const uint32_t ny = nib2.y;
        wf[0] = decode2_f32_noesc(
            __byte_perm(sw[0], 0u, 0x4140u), nx & 0xFFu, base_pair);
        wf[1] = decode2_f32_noesc(
            __byte_perm(sw[0], 0u, 0x4342u), (nx >> 8) & 0xFFu, base_pair);
        wf[2] = decode2_f32_noesc(
            __byte_perm(sw[1], 0u, 0x4140u), (nx >> 16) & 0xFFu, base_pair);
        wf[3] = decode2_f32_noesc(
            __byte_perm(sw[1], 0u, 0x4342u), nx >> 24, base_pair);
        wf[4] = decode2_f32_noesc(
            __byte_perm(sw[2], 0u, 0x4140u), ny & 0xFFu, base_pair);
        wf[5] = decode2_f32_noesc(
            __byte_perm(sw[2], 0u, 0x4342u), (ny >> 8) & 0xFFu, base_pair);
        wf[6] = decode2_f32_noesc(
            __byte_perm(sw[3], 0u, 0x4140u), (ny >> 16) & 0xFFu, base_pair);
        wf[7] = decode2_f32_noesc(
            __byte_perm(sw[3], 0u, 0x4342u), ny >> 24, base_pair);
    } else {
        const uint32_t nx = nib2.x;
        const uint32_t ny = nib2.y;
        wf[0] = decode2_f32_esc(
            __byte_perm(sw[0], 0u, 0x4140u), nx & 0xFFu, base_pair);
        wf[1] = decode2_f32_esc(
            __byte_perm(sw[0], 0u, 0x4342u), (nx >> 8) & 0xFFu, base_pair);
        wf[2] = decode2_f32_esc(
            __byte_perm(sw[1], 0u, 0x4140u), (nx >> 16) & 0xFFu, base_pair);
        wf[3] = decode2_f32_esc(
            __byte_perm(sw[1], 0u, 0x4342u), nx >> 24, base_pair);
        wf[4] = decode2_f32_esc(
            __byte_perm(sw[2], 0u, 0x4140u), ny & 0xFFu, base_pair);
        wf[5] = decode2_f32_esc(
            __byte_perm(sw[2], 0u, 0x4342u), (ny >> 8) & 0xFFu, base_pair);
        wf[6] = decode2_f32_esc(
            __byte_perm(sw[3], 0u, 0x4140u), (ny >> 16) & 0xFFu, base_pair);
        wf[7] = decode2_f32_esc(
            __byte_perm(sw[3], 0u, 0x4342u), ny >> 24, base_pair);
    }
}

__device__ __forceinline__ uint4 load_cs_u4(const void* ptr) {
#if __CUDA_ARCH__ >= 700
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 load_cs_u2(const void* ptr) {
#if __CUDA_ARCH__ >= 700
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t load_cs_u32(const void* ptr) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ float4 load_cs_f4(const void* ptr) {
#if __CUDA_ARCH__ >= 700
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const float4*>(ptr);
#endif
}

__device__ __forceinline__ float2 u32_to_bf16x2_f2(uint32_t u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// DF12 decode helpers (matching sm86_df12_kernels.cu).
__device__ __forceinline__ float df12_to_f32(uint8_t sm, uint8_t exp8) {
    uint32_t bits16 = ((static_cast<uint32_t>(sm & 0x80u)) << 8) |
                      (static_cast<uint32_t>(exp8) << 7) |
                      static_cast<uint32_t>(sm & 0x7Fu);
    return __uint_as_float(bits16 << 16);
}

__device__ __forceinline__ float df12_contig_fast_f32(
    uint32_t sm_b, uint32_t nib, uint32_t base_shifted) {
    const uint32_t bits = ((sm_b & 0x80u) << 24) | ((sm_b & 0x7Fu) << 16) |
                          (base_shifted + (nib << 23));
    return (nib == 15u) ? 0.0f : __uint_as_float(bits);
}

__device__ __forceinline__ void decode8_contig_f32(
    uint2 sm2, uint32_t nib4, uint32_t base_shifted, float w[8]) {
    const uint32_t sw[2] = {sm2.x, sm2.y};
    const uint32_t nw[2] = {nib4 & 0xFFFFu, nib4 >> 16};
#pragma unroll
    for (int g = 0; g < 2; ++g) {
        const uint32_t s = sw[g];
        const uint32_t n = nw[g];
        w[g * 4 + 0] = df12_contig_fast_f32(s & 0xFFu, n & 0xFu, base_shifted);
        w[g * 4 + 1] = df12_contig_fast_f32(
            (s >> 8) & 0xFFu, (n >> 4) & 0xFu, base_shifted);
        w[g * 4 + 2] = df12_contig_fast_f32(
            (s >> 16) & 0xFFu, (n >> 8) & 0xFu, base_shifted);
        w[g * 4 + 3] = df12_contig_fast_f32(
            s >> 24, (n >> 12) & 0xFu, base_shifted);
    }
}

__device__ __forceinline__ void decode16_contig_f32(
    uint4 sm4, uint2 nib2, uint32_t base_shifted, float w[16]) {
    const uint32_t sw[4] = {sm4.x, sm4.y, sm4.z, sm4.w};
    const uint32_t nw[4] = {nib2.x & 0xFFFFu, nib2.x >> 16,
                            nib2.y & 0xFFFFu, nib2.y >> 16};
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t s = sw[g];
        const uint32_t n = nw[g];
        w[g * 4 + 0] = df12_contig_fast_f32(s & 0xFFu, n & 0xFu, base_shifted);
        w[g * 4 + 1] = df12_contig_fast_f32(
            (s >> 8) & 0xFFu, (n >> 4) & 0xFu, base_shifted);
        w[g * 4 + 2] = df12_contig_fast_f32(
            (s >> 16) & 0xFFu, (n >> 8) & 0xFu, base_shifted);
        w[g * 4 + 3] = df12_contig_fast_f32(
            s >> 24, (n >> 12) & 0xFu, base_shifted);
    }
}

__device__ __forceinline__ float warp_sum_all(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Decode a contiguous-window DF12 chunk of 8 columns and accumulate into
// acc[m] in the same fmaf order as the bf16/fp32 existing kernels.
template <int M>
__device__ __forceinline__ void df12_accum_chunk(
    float* acc, const __nv_bfloat16* sx, const uint8_t* sm_row,
    const uint8_t* exp_row, int k, int K, int base_exp) {
    const uint64_t smv =
        __ldg(reinterpret_cast<const uint64_t*>(sm_row + k));
    const uint32_t nibv =
        __ldg(reinterpret_cast<const uint32_t*>(exp_row + (k >> 1)));
    float wb[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t sm_b = static_cast<uint8_t>(smv >> (8 * i));
        const uint8_t nib_byte =
            static_cast<uint8_t>(nibv >> (8 * (i >> 1)));
        const uint8_t nib =
            (i & 1) ? static_cast<uint8_t>(nib_byte >> 4)
                    : static_cast<uint8_t>(nib_byte & 0xF);
        const uint8_t exp8 = static_cast<uint8_t>(base_exp + nib);
        wb[i] = (nib == 15) ? 0.0f : df12_to_f32(sm_b, exp8);
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        uint4 xv = *reinterpret_cast<const uint4*>(sx + m * K + k);
        float2 x0 = u32_to_bf16x2_f2(xv.x);
        float2 x1 = u32_to_bf16x2_f2(xv.y);
        float2 x2 = u32_to_bf16x2_f2(xv.z);
        float2 x3 = u32_to_bf16x2_f2(xv.w);
        acc[m] = fmaf(wb[0], x0.x, fmaf(wb[1], x0.y, acc[m]));
        acc[m] = fmaf(wb[2], x1.x, fmaf(wb[3], x1.y, acc[m]));
        acc[m] = fmaf(wb[4], x2.x, fmaf(wb[5], x2.y, acc[m]));
        acc[m] = fmaf(wb[6], x3.x, fmaf(wb[7], x3.y, acc[m]));
    }
}

// Post-loop lane-strided escape accumulation, matching
// sm86_df12_gemv_kernel_contig.
template <int M>
__device__ __forceinline__ void df12_accum_escapes(
    float* acc, const __nv_bfloat16* sx, const uint8_t* sm_row,
    const uint16_t* esc_col_idx, const uint8_t* esc_exp_u8,
    int esc_lo, int esc_hi, int lane, int K) {
    for (int e = esc_lo + lane; e < esc_hi; e += 32) {
        const int col = esc_col_idx[e];
        const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
    #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] += w * __bfloat162float(sx[m * K + col]);
        }
    }
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int M>
__global__ void sm86_fused_routed_prologue_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_down,
    const float* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_gate,
    int K, int N_down, int N_gate) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int total_u4 = (M * K) >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < total_u4; i += blockDim.x) {
        sx_u4[i] = x_u4[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    if (row < N_down) {
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        const __nv_bfloat16* w_row = w_down + static_cast<size_t>(row) * K;
        for (int k = lane * 8; k < K; k += 256) {
            uint4 wv = load_cs_u4(w_row + k);
            float2 w0 = u32_to_bf16x2_f2(wv.x);
            float2 w1 = u32_to_bf16x2_f2(wv.y);
            float2 w2 = u32_to_bf16x2_f2(wv.z);
            float2 w3 = u32_to_bf16x2_f2(wv.w);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                uint4 xv = *reinterpret_cast<const uint4*>(s_x + m * K + k);
                float2 x0 = u32_to_bf16x2_f2(xv.x);
                float2 x1 = u32_to_bf16x2_f2(xv.y);
                float2 x2 = u32_to_bf16x2_f2(xv.z);
                float2 x3 = u32_to_bf16x2_f2(xv.w);
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[m]));
                acc[m] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[m]));
                acc[m] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[m]));
                acc[m] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[m]));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = warp_sum(acc[m]);
            if (lane == 0) out_down[m * N_down + row] = __float2bfloat16(s);
        }
    } else {
        const int g_row = row - N_down;
        if (g_row < N_gate) {
            float acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            const float* w_row = w_gate + static_cast<size_t>(g_row) * K;
            for (int k = lane * 4; k < K; k += 128) {
                float4 wv = load_cs_f4(w_row + k);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    uint2 xv = *reinterpret_cast<const uint2*>(s_x + m * K + k);
                    float2 x0 = u32_to_bf16x2_f2(xv.x);
                    float2 x1 = u32_to_bf16x2_f2(xv.y);
                    acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, acc[m]));
                    acc[m] = fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = warp_sum(acc[m]);
                if (lane == 0) out_gate[m * N_gate + g_row] = s;
            }
        }
    }
}

template <int M>
__global__ void sm86_fused_rmsnorm_up_proj_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_norm,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ out_up,
    int K, int N_up, float eps) {
    extern __shared__ __nv_bfloat16 s_xf[];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float sq = 0.0f;
        const __nv_bfloat16* xm = x + m * K;
        for (int k = tid; k < K; k += blockDim.x) {
            float v = __bfloat162float(xm[k]);
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float total = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv_rms = rsqrtf(total / static_cast<float>(K) + eps);
        for (int k = tid; k < K; k += blockDim.x) {
            float v = __bfloat162float(xm[k]) * inv_rms *
                      __bfloat162float(w_norm[k]);
            s_xf[m * K + k] = __float2bfloat16(v);
        }
        __syncthreads();
    }

    const int row = blockIdx.x * 8 + warp;
    if (row >= N_up) return;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const __nv_bfloat16* w_row = w_up + static_cast<size_t>(row) * K;
    for (int k = lane * 8; k < K; k += 256) {
        uint4 wv = load_cs_u4(w_row + k);
        float2 w0 = u32_to_bf16x2_f2(wv.x);
        float2 w1 = u32_to_bf16x2_f2(wv.y);
        float2 w2 = u32_to_bf16x2_f2(wv.z);
        float2 w3 = u32_to_bf16x2_f2(wv.w);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            uint4 xv = *reinterpret_cast<const uint4*>(s_xf + m * K + k);
            float2 x0 = u32_to_bf16x2_f2(xv.x);
            float2 x1 = u32_to_bf16x2_f2(xv.y);
            float2 x2 = u32_to_bf16x2_f2(xv.z);
            float2 x3 = u32_to_bf16x2_f2(xv.w);
            acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, acc[m]));
            acc[m] = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, acc[m]));
            acc[m] = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, acc[m]));
            acc[m] = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[m]));
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) out_up[m * N_up + row] = __float2bfloat16(s);
    }
}

template <int M>
inline void launch_prologue_m(cudaStream_t st, const void* x,
                              const void* w_down, const void* w_gate,
                              void* out_down, void* out_gate,
                              int K, int N_down, int N_gate) {
    const int grid = (N_down + N_gate + 7) / 8;
    const size_t smem = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(sm86_fused_routed_prologue_kernel<M>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem));
    }
    sm86_fused_routed_prologue_kernel<M><<<grid, 256, smem, st>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w_down),
        static_cast<const float*>(w_gate),
        static_cast<__nv_bfloat16*>(out_down),
        static_cast<float*>(out_gate), K, N_down, N_gate);
}

template <int M>
inline void launch_up_m(cudaStream_t st, const void* x, const void* w_norm,
                        const void* w_up, void* out_up,
                        int K, int N_up, float eps) {
    const int grid = (N_up + 7) / 8;
    const size_t smem = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
    sm86_fused_rmsnorm_up_proj_kernel<M><<<grid, 256, smem, st>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w_norm),
        static_cast<const __nv_bfloat16*>(w_up),
        static_cast<__nv_bfloat16*>(out_up), K, N_up, eps);
}

template <int M, bool GATE_BF16>
__global__ void sm86_fused_routed_prologue_df12_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    const void* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_gate,
    int K, int N_down, int N_gate, int base_exp) {
    extern __shared__ __nv_bfloat16 s_x[];
    const int tid = threadIdx.x;
    const int total_u4 = (M * K) >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    uint4* sx_u4 = reinterpret_cast<uint4*>(s_x);
    for (int i = tid; i < total_u4; i += blockDim.x) {
        sx_u4[i] = x_u4[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp;

    if (row < N_down) {
        float acc[M];
    #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        const uint8_t* sm_row = sm_u8 + static_cast<size_t>(row) * K;
        const uint8_t* exp_row =
            exp_nib + static_cast<size_t>(row) * (K >> 1);
        const int esc_lo = esc_row_ptr[row];
        const int esc_hi = esc_row_ptr[row + 1];

        for (int k = lane * 8; k < K; k += 256) {
            df12_accum_chunk<M>(acc, s_x, sm_row, exp_row, k, K,
                                 base_exp);
        }
        df12_accum_escapes<M>(acc, s_x, sm_row, esc_col_idx,
                               esc_exp_u8, esc_lo, esc_hi, lane, K);
    #pragma unroll
        for (int m = 0; m < M; ++m) {
            float s = warp_sum(acc[m]);
            if (lane == 0) out_down[m * N_down + row] =
                __float2bfloat16(s);
        }
    } else {
        const int g_row = row - N_down;
        if (g_row < N_gate) {
            float acc[M];
        #pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = 0.0f;
            if constexpr (GATE_BF16) {
                const __nv_bfloat16* w_row =
                    static_cast<const __nv_bfloat16*>(w_gate) +
                    static_cast<size_t>(g_row) * K;
                for (int k = lane * 4; k < K; k += 128) {
                    uint2 wv =
                        __ldg(reinterpret_cast<const uint2*>(w_row + k));
                    float2 w0 = u32_to_bf16x2_f2(wv.x);
                    float2 w1 = u32_to_bf16x2_f2(wv.y);
                #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint2 xv = *reinterpret_cast<const uint2*>(
                            s_x + m * K + k);
                        float2 x0 = u32_to_bf16x2_f2(xv.x);
                        float2 x1 = u32_to_bf16x2_f2(xv.y);
                        acc[m] = fmaf(w0.x, x0.x,
                                      fmaf(w0.y, x0.y, acc[m]));
                        acc[m] = fmaf(w1.x, x1.x,
                                      fmaf(w1.y, x1.y, acc[m]));
                    }
                }
            } else {
                const float* w_row =
                    static_cast<const float*>(w_gate) +
                    static_cast<size_t>(g_row) * K;
                for (int k = lane * 4; k < K; k += 128) {
                    float4 wv = load_cs_f4(w_row + k);
                #pragma unroll
                    for (int m = 0; m < M; ++m) {
                        uint2 xv = *reinterpret_cast<const uint2*>(
                            s_x + m * K + k);
                        float2 x0 = u32_to_bf16x2_f2(xv.x);
                        float2 x1 = u32_to_bf16x2_f2(xv.y);
                        acc[m] = fmaf(wv.x, x0.x,
                                      fmaf(wv.y, x0.y, acc[m]));
                        acc[m] = fmaf(wv.z, x1.x,
                                      fmaf(wv.w, x1.y, acc[m]));
                    }
                }
            }
        #pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = warp_sum(acc[m]);
                if (lane == 0) out_gate[m * N_gate + g_row] = s;
            }
        }
    }
}

// W10-6 fast SMEM-free 2-rows/warp streaming-load (__ldcs) routed prologue:
// eliminates 24-48 KiB dynamic SMEM (raising SM86 occupancy to 4-5 CTAs/SM),
// uses 16-col uint4 __ldcs DF12 decode for w_down and 8-col uint4 __ldcs for
// BF16 w_gate (2x wider loads + zero L2 cache pollution).
template <int M, bool GATE_BF16>
__global__ void __launch_bounds__(128) sm86_fused_routed_prologue_df12_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    const void* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_gate,
    int K, int N_down, int N_gate, int base_exp, int down_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (static_cast<int>(blockIdx.x) < down_blocks) {
        const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
        if (row0 >= N_down) return;
        const int row1 = row0 + 1;
        const bool has1 = (row1 < N_down);
        const uint32_t base_shifted = static_cast<uint32_t>(base_exp) << 23;

        float acc0[M];
        float acc1[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        const uint8_t* sm0 = sm_u8 + static_cast<size_t>(row0) * K;
        const uint8_t* ex0 = exp_nib + static_cast<size_t>(row0) * (K >> 1);
        const uint8_t* sm1 =
            has1 ? (sm_u8 + static_cast<size_t>(row1) * K) : sm0;
        const uint8_t* ex1 =
            has1 ? (exp_nib + static_cast<size_t>(row1) * (K >> 1)) : ex0;

        for (int c = lane * 16; c < K; c += 512) {
            const uint4 s0 = load_cs_u4(sm0 + c);
            const uint2 n0 = load_cs_u2(ex0 + (c >> 1));
            const uint4 s1 = load_cs_u4(sm1 + c);
            const uint2 n1 = load_cs_u2(ex1 + (c >> 1));
            float w0[16];
            float w1[16];
            decode16_contig_f32(s0, n0, base_shifted, w0);
            decode16_contig_f32(s1, n1, base_shifted, w1);

#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16* x_row =
                    x + static_cast<size_t>(m) * K + c;
                const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
                const uint4 ay =
                    __ldg(reinterpret_cast<const uint4*>(x_row + 8));
                const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                        ay.x, ay.y, ay.z, ay.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = u32_to_bf16x2_f2(xv[i]);
                    const float2 f1 = u32_to_bf16x2_f2(xv[4 + i]);
                    acc0[m] = fmaf(w0[2 * i], f0.x, acc0[m]);
                    acc0[m] = fmaf(w0[8 + 2 * i], f1.x, acc0[m]);
                    acc0[m] = fmaf(w0[2 * i + 1], f0.y, acc0[m]);
                    acc0[m] = fmaf(w0[8 + 2 * i + 1], f1.y, acc0[m]);
                    acc1[m] = fmaf(w1[2 * i], f0.x, acc1[m]);
                    acc1[m] = fmaf(w1[8 + 2 * i], f1.x, acc1[m]);
                    acc1[m] = fmaf(w1[2 * i + 1], f0.y, acc1[m]);
                    acc1[m] = fmaf(w1[8 + 2 * i + 1], f1.y, acc1[m]);
                }
            }
        }

        const int esc0_lo = esc_row_ptr[row0];
        const int esc0_hi = esc_row_ptr[row0 + 1];
        for (int e = esc0_lo + lane; e < esc0_hi; e += 32) {
            const int col = esc_col_idx[e];
            const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc0[m] += w * __bfloat162float(
                                   __ldg(x + static_cast<size_t>(m) * K + col));
            }
        }
        if (has1) {
            const int esc1_lo = esc_row_ptr[row1];
            const int esc1_hi = esc_row_ptr[row1 + 1];
            for (int e = esc1_lo + lane; e < esc1_hi; e += 32) {
                const int col = esc_col_idx[e];
                const float w = df12_to_f32(__ldg(sm1 + col), esc_exp_u8[e]);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    acc1[m] += w * __bfloat162float(
                                       __ldg(x + static_cast<size_t>(m) * K + col));
                }
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s0 = warp_sum(acc0[m]);
            const float s1 = warp_sum(acc1[m]);
            if (lane == 0) {
                out_down[static_cast<size_t>(m) * N_down + row0] =
                    __float2bfloat16(s0);
                if (has1) {
                    out_down[static_cast<size_t>(m) * N_down + row1] =
                        __float2bfloat16(s1);
                }
            }
        }
    } else {
        const int g_row0 =
            ((static_cast<int>(blockIdx.x) - down_blocks) * 4 + warp) * 2;
        if (g_row0 >= N_gate) return;
        const int g_row1 = g_row0 + 1;
        const bool has1 = (g_row1 < N_gate);

        float acc0[M];
        float acc1[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if constexpr (GATE_BF16) {
            const __nv_bfloat16* w0_ptr =
                static_cast<const __nv_bfloat16*>(w_gate) +
                static_cast<size_t>(g_row0) * K;
            const __nv_bfloat16* w1_ptr =
                has1 ? (static_cast<const __nv_bfloat16*>(w_gate) +
                        static_cast<size_t>(g_row1) * K)
                     : w0_ptr;
            for (int k = lane * 8; k < K; k += 256) {
                const uint4 wv0 = load_cs_u4(w0_ptr + k);
                const uint4 wv1 = load_cs_u4(w1_ptr + k);
                const float2 a0 = u32_to_bf16x2_f2(wv0.x);
                const float2 a1 = u32_to_bf16x2_f2(wv0.y);
                const float2 a2 = u32_to_bf16x2_f2(wv0.z);
                const float2 a3 = u32_to_bf16x2_f2(wv0.w);
                const float2 b0 = u32_to_bf16x2_f2(wv1.x);
                const float2 b1 = u32_to_bf16x2_f2(wv1.y);
                const float2 b2 = u32_to_bf16x2_f2(wv1.z);
                const float2 b3 = u32_to_bf16x2_f2(wv1.w);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<size_t>(m) * K + k));
                    const float2 x0 = u32_to_bf16x2_f2(xv.x);
                    const float2 x1 = u32_to_bf16x2_f2(xv.y);
                    const float2 x2 = u32_to_bf16x2_f2(xv.z);
                    const float2 x3 = u32_to_bf16x2_f2(xv.w);
                    acc0[m] = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, acc0[m]));
                    acc0[m] = fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, acc0[m]));
                    acc0[m] = fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, acc0[m]));
                    acc0[m] = fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc0[m]));
                    acc1[m] = fmaf(b0.x, x0.x, fmaf(b0.y, x0.y, acc1[m]));
                    acc1[m] = fmaf(b1.x, x1.x, fmaf(b1.y, x1.y, acc1[m]));
                    acc1[m] = fmaf(b2.x, x2.x, fmaf(b2.y, x2.y, acc1[m]));
                    acc1[m] = fmaf(b3.x, x3.x, fmaf(b3.y, x3.y, acc1[m]));
                }
            }
        } else {
            const float* w0_ptr = static_cast<const float*>(w_gate) +
                                  static_cast<size_t>(g_row0) * K;
            const float* w1_ptr =
                has1 ? (static_cast<const float*>(w_gate) +
                        static_cast<size_t>(g_row1) * K)
                     : w0_ptr;
            for (int k = lane * 4; k < K; k += 128) {
                const float4 wv0 = load_cs_f4(w0_ptr + k);
                const float4 wv1 = load_cs_f4(w1_ptr + k);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
                        x + static_cast<size_t>(m) * K + k));
                    const float2 x0 = u32_to_bf16x2_f2(xv.x);
                    const float2 x1 = u32_to_bf16x2_f2(xv.y);
                    acc0[m] = fmaf(wv0.x, x0.x, fmaf(wv0.y, x0.y, acc0[m]));
                    acc0[m] = fmaf(wv0.z, x1.x, fmaf(wv0.w, x1.y, acc0[m]));
                    acc1[m] = fmaf(wv1.x, x0.x, fmaf(wv1.y, x0.y, acc1[m]));
                    acc1[m] = fmaf(wv1.z, x1.x, fmaf(wv1.w, x1.y, acc1[m]));
                }
            }
        }

#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s0 = warp_sum(acc0[m]);
            const float s1 = warp_sum(acc1[m]);
            if (lane == 0) {
                out_gate[static_cast<size_t>(m) * N_gate + g_row0] = s0;
                if (has1) {
                    out_gate[static_cast<size_t>(m) * N_gate + g_row1] = s1;
                }
            }
        }
    }
}

// W10-6 fast SMEM-free 1-row/warp streaming-load (__ldcs) routed prologue for
// M >= 5: doubles CTA count (320 CTAs vs 160) and lowers per-thread register
// pressure (56-72 regs vs 86, 0 spills), yielding higher SM86 occupancy at M=5..8.
template <int M, bool GATE_BF16>
__global__ void __launch_bounds__(128)
sm86_fused_routed_prologue_df12_v2_1r_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    const void* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_gate,
    int K, int N_down, int N_gate, int base_exp, int down_blocks) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    if (static_cast<int>(blockIdx.x) < down_blocks) {
        const int row = static_cast<int>(blockIdx.x) * 4 + warp;
        if (row >= N_down) return;
        const uint32_t base_shifted = static_cast<uint32_t>(base_exp) << 23;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        const uint8_t* sm0 = sm_u8 + static_cast<size_t>(row) * K;
        const uint8_t* ex0 = exp_nib + static_cast<size_t>(row) * (K >> 1);
        for (int c = lane * 16; c < K; c += 512) {
            const uint4 s0 = load_cs_u4(sm0 + c);
            const uint2 n0 = load_cs_u2(ex0 + (c >> 1));
            float w0[16];
            decode16_contig_f32(s0, n0, base_shifted, w0);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __nv_bfloat16* x_row =
                    x + static_cast<size_t>(m) * K + c;
                const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
                const uint4 ay =
                    __ldg(reinterpret_cast<const uint4*>(x_row + 8));
                const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                        ay.x, ay.y, ay.z, ay.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f0 = u32_to_bf16x2_f2(xv[i]);
                    const float2 f1 = u32_to_bf16x2_f2(xv[4 + i]);
                    acc[m] = fmaf(w0[2 * i], f0.x, acc[m]);
                    acc[m] = fmaf(w0[8 + 2 * i], f1.x, acc[m]);
                    acc[m] = fmaf(w0[2 * i + 1], f0.y, acc[m]);
                    acc[m] = fmaf(w0[8 + 2 * i + 1], f1.y, acc[m]);
                }
            }
        }
        const int esc_lo = esc_row_ptr[row];
        const int esc_hi = esc_row_ptr[row + 1];
        for (int e = esc_lo + lane; e < esc_hi; e += 32) {
            const int col = esc_col_idx[e];
            const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] += w * __bfloat162float(
                                  __ldg(x + static_cast<size_t>(m) * K + col));
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = warp_sum(acc[m]);
            if (lane == 0) {
                out_down[static_cast<size_t>(m) * N_down + row] =
                    __float2bfloat16(s);
            }
        }
    } else {
        const int g_row =
            (static_cast<int>(blockIdx.x) - down_blocks) * 4 + warp;
        if (g_row >= N_gate) return;

        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        if constexpr (GATE_BF16) {
            const __nv_bfloat16* w_ptr =
                static_cast<const __nv_bfloat16*>(w_gate) +
                static_cast<size_t>(g_row) * K;
            for (int k = lane * 8; k < K; k += 256) {
                const uint4 wv = load_cs_u4(w_ptr + k);
                const float2 a0 = u32_to_bf16x2_f2(wv.x);
                const float2 a1 = u32_to_bf16x2_f2(wv.y);
                const float2 a2 = u32_to_bf16x2_f2(wv.z);
                const float2 a3 = u32_to_bf16x2_f2(wv.w);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                        x + static_cast<size_t>(m) * K + k));
                    const float2 x0 = u32_to_bf16x2_f2(xv.x);
                    const float2 x1 = u32_to_bf16x2_f2(xv.y);
                    const float2 x2 = u32_to_bf16x2_f2(xv.z);
                    const float2 x3 = u32_to_bf16x2_f2(xv.w);
                    acc[m] = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, acc[m]));
                    acc[m] = fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, acc[m]));
                    acc[m] = fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, acc[m]));
                    acc[m] = fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc[m]));
                }
            }
        } else {
            const float* w_ptr = static_cast<const float*>(w_gate) +
                                 static_cast<size_t>(g_row) * K;
            for (int k = lane * 4; k < K; k += 128) {
                const float4 wv = load_cs_f4(w_ptr + k);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
                        x + static_cast<size_t>(m) * K + k));
                    const float2 x0 = u32_to_bf16x2_f2(xv.x);
                    const float2 x1 = u32_to_bf16x2_f2(xv.y);
                    acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, acc[m]));
                    acc[m] = fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]));
                }
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = warp_sum(acc[m]);
            if (lane == 0) {
                out_gate[static_cast<size_t>(m) * N_gate + g_row] = s;
            }
        }
    }
}

// W10-18 V3 2-warps/row (64 lanes/row, 2 rows/CTA) fused routed prologue:
// ports W10-16's __byte_perm + !has_nibble_15 DF12 V3 decode and 2wpr geometry
// to BOTH down_proj [768 x 3072] (384 CTAs) and gate [512 x 3072] (256 CTAs).
// Odd-N safe: all 128 threads always reach __syncthreads().
template <int M, bool GATE_BF16>
__global__ void __launch_bounds__(128)
sm86_fused_routed_prologue_df12_v3_2wpr_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    const void* __restrict__ w_gate,
    __nv_bfloat16* __restrict__ out_down,
    float* __restrict__ out_gate,
    int K, int N_down, int N_gate, int base_exp, int down_blocks) {
    __shared__ float s_red[2][M];
    const int local_row = threadIdx.x >> 6;
    const int sub_warp = (threadIdx.x >> 5) & 1;
    const int lane = threadIdx.x & 31;
    const int tid64 = threadIdx.x & 63;

    if (static_cast<int>(blockIdx.x) < down_blocks) {
        const int row = static_cast<int>(blockIdx.x) * 2 + local_row;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        if (row < N_down) {
            const uint32_t base_pair =
                (static_cast<uint32_t>(base_exp) << 7) |
                (static_cast<uint32_t>(base_exp) << 23);
            const uint8_t* sm0 = sm_u8 + static_cast<size_t>(row) * K;
            const uint8_t* ex0 =
                exp_nib + static_cast<size_t>(row) * (K >> 1);
            for (int c = tid64 * 16; c < K; c += 1024) {
                const uint4 s0 = load_cs_u4(sm0 + c);
                const uint2 n0 = load_cs_u2(ex0 + (c >> 1));
                float2 wf[8];
                decode16_contig_f32_v3(s0, n0, base_pair, wf);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const __nv_bfloat16* x_row =
                        x + static_cast<size_t>(m) * K + c;
                    const uint4 ax =
                        __ldg(reinterpret_cast<const uint4*>(x_row));
                    const uint4 ay =
                        __ldg(reinterpret_cast<const uint4*>(x_row + 8));
                    const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                            ay.x, ay.y, ay.z, ay.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float2 f0 = u32_to_bf16x2_f2(xv[i]);
                        const float2 f1 = u32_to_bf16x2_f2(xv[4 + i]);
                        acc[m] = fmaf(wf[i].x, f0.x, acc[m]);
                        acc[m] = fmaf(wf[4 + i].x, f1.x, acc[m]);
                        acc[m] = fmaf(wf[i].y, f0.y, acc[m]);
                        acc[m] = fmaf(wf[4 + i].y, f1.y, acc[m]);
                    }
                }
            }
            const int esc_lo = esc_row_ptr[row];
            const int esc_hi = esc_row_ptr[row + 1];
            for (int e = esc_lo + tid64; e < esc_hi; e += 64) {
                const int col = esc_col_idx[e];
                const float w =
                    df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    acc[m] +=
                        w * __bfloat162float(
                                __ldg(x + static_cast<size_t>(m) * K + col));
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = warp_sum(acc[m]);
            }
            if (lane == 0 && sub_warp == 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    s_red[local_row][m] = acc[m];
                }
            }
        }
        __syncthreads();
        if (row < N_down && lane == 0 && sub_warp == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                out_down[static_cast<size_t>(m) * N_down + row] =
                    __float2bfloat16(acc[m] + s_red[local_row][m]);
            }
        }
    } else {
        const int g_row =
            (static_cast<int>(blockIdx.x) - down_blocks) * 2 + local_row;
        float acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        if (g_row < N_gate) {
            if constexpr (GATE_BF16) {
                const __nv_bfloat16* w_ptr =
                    static_cast<const __nv_bfloat16*>(w_gate) +
                    static_cast<size_t>(g_row) * K;
                for (int k = tid64 * 8; k < K; k += 512) {
                    const uint4 wv = load_cs_u4(w_ptr + k);
                    const float2 a0 = u32_to_bf16x2_f2(wv.x);
                    const float2 a1 = u32_to_bf16x2_f2(wv.y);
                    const float2 a2 = u32_to_bf16x2_f2(wv.z);
                    const float2 a3 = u32_to_bf16x2_f2(wv.w);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                            x + static_cast<size_t>(m) * K + k));
                        const float2 x0 = u32_to_bf16x2_f2(xv.x);
                        const float2 x1 = u32_to_bf16x2_f2(xv.y);
                        const float2 x2 = u32_to_bf16x2_f2(xv.z);
                        const float2 x3 = u32_to_bf16x2_f2(xv.w);
                        acc[m] =
                            fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, acc[m]));
                        acc[m] =
                            fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, acc[m]));
                        acc[m] =
                            fmaf(a2.x, x2.x, fmaf(a2.y, x2.y, acc[m]));
                        acc[m] =
                            fmaf(a3.x, x3.x, fmaf(a3.y, x3.y, acc[m]));
                    }
                }
            } else {
                const float* w_ptr = static_cast<const float*>(w_gate) +
                                     static_cast<size_t>(g_row) * K;
                for (int k = tid64 * 4; k < K; k += 256) {
                    const float4 wv = load_cs_f4(w_ptr + k);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const uint2 xv = __ldg(reinterpret_cast<const uint2*>(
                            x + static_cast<size_t>(m) * K + k));
                        const float2 x0 = u32_to_bf16x2_f2(xv.x);
                        const float2 x1 = u32_to_bf16x2_f2(xv.y);
                        acc[m] =
                            fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, acc[m]));
                        acc[m] =
                            fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]));
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = warp_sum(acc[m]);
            }
            if (lane == 0 && sub_warp == 1) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    s_red[local_row][m] = acc[m];
                }
            }
        }
        __syncthreads();
        if (g_row < N_gate && lane == 0 && sub_warp == 0) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                out_gate[static_cast<size_t>(m) * N_gate + g_row] =
                    acc[m] + s_red[local_row][m];
            }
        }
    }
}

template <int M, bool GATE_BF16>
inline void launch_prologue_m_df12(
    cudaStream_t st, const void* x, const void* sm, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, const void* w_gate,
    void* out_down, void* out_gate, int K, int N_down, int N_gate) {
    if (use_gemv_v3() && (K & 15) == 0 && K >= 2048 && exp_base >= 0 &&
        exp_base <= 241) {
        const int down_blocks = (N_down + 1) / 2;
        const int gate_blocks = (N_gate + 1) / 2;
        const int grid = down_blocks + gate_blocks;
        if (grid > 0) {
            sm86_fused_routed_prologue_df12_v3_2wpr_kernel<M, GATE_BF16>
                <<<grid, 128, 0, st>>>(
                    static_cast<const __nv_bfloat16*>(x),
                    static_cast<const uint8_t*>(sm),
                    static_cast<const uint8_t*>(exp_nib),
                    static_cast<const int32_t*>(esc_row_ptr),
                    static_cast<const uint16_t*>(esc_col_idx),
                    static_cast<const uint8_t*>(esc_exp_u8), w_gate,
                    static_cast<__nv_bfloat16*>(out_down),
                    static_cast<float*>(out_gate), K, N_down, N_gate,
                    exp_base, down_blocks);
        }
        return;
    }
    if (use_gemv_v2() && (K & 15) == 0 && exp_base >= 0 && exp_base <= 241) {
        if constexpr (M <= 4) {
            const int down_blocks = (N_down + 7) / 8;
            const int gate_blocks = (N_gate + 7) / 8;
            const int grid = down_blocks + gate_blocks;
            if (grid > 0) {
                sm86_fused_routed_prologue_df12_v2_kernel<M, GATE_BF16>
                    <<<grid, 128, 0, st>>>(
                        static_cast<const __nv_bfloat16*>(x),
                        static_cast<const uint8_t*>(sm),
                        static_cast<const uint8_t*>(exp_nib),
                        static_cast<const int32_t*>(esc_row_ptr),
                        static_cast<const uint16_t*>(esc_col_idx),
                        static_cast<const uint8_t*>(esc_exp_u8), w_gate,
                        static_cast<__nv_bfloat16*>(out_down),
                        static_cast<float*>(out_gate), K, N_down, N_gate,
                        exp_base, down_blocks);
            }
        } else {
            const int down_blocks = (N_down + 3) / 4;
            const int gate_blocks = (N_gate + 3) / 4;
            const int grid = down_blocks + gate_blocks;
            if (grid > 0) {
                sm86_fused_routed_prologue_df12_v2_1r_kernel<M, GATE_BF16>
                    <<<grid, 128, 0, st>>>(
                        static_cast<const __nv_bfloat16*>(x),
                        static_cast<const uint8_t*>(sm),
                        static_cast<const uint8_t*>(exp_nib),
                        static_cast<const int32_t*>(esc_row_ptr),
                        static_cast<const uint16_t*>(esc_col_idx),
                        static_cast<const uint8_t*>(esc_exp_u8), w_gate,
                        static_cast<__nv_bfloat16*>(out_down),
                        static_cast<float*>(out_gate), K, N_down, N_gate,
                        exp_base, down_blocks);
            }
        }
        return;
    }
    const int grid = (N_down + N_gate + 7) / 8;
    const size_t smem = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(
            sm86_fused_routed_prologue_df12_kernel<M, GATE_BF16>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem));
    }
    sm86_fused_routed_prologue_df12_kernel<M, GATE_BF16>
        <<<grid, 256, smem, st>>>(
            static_cast<const __nv_bfloat16*>(x),
            static_cast<const uint8_t*>(sm),
            static_cast<const uint8_t*>(exp_nib),
            static_cast<const int32_t*>(esc_row_ptr),
            static_cast<const uint16_t*>(esc_col_idx),
            static_cast<const uint8_t*>(esc_exp_u8), w_gate,
            static_cast<__nv_bfloat16*>(out_down),
            static_cast<float*>(out_gate), K, N_down, N_gate, exp_base);
}

template <int M>
inline void launch_prologue_gate_df12(
    cudaStream_t st, const void* x, const void* sm, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, const void* w_gate,
    int gate_bf16, void* out_down, void* out_gate, int K, int N_down,
    int N_gate) {
    if (gate_bf16) {
        launch_prologue_m_df12<M, true>(
            st, x, sm, exp_nib, esc_row_ptr, esc_col_idx, esc_exp_u8,
            exp_base, w_gate, out_down, out_gate, K, N_down, N_gate);
    } else {
        launch_prologue_m_df12<M, false>(
            st, x, sm, exp_nib, esc_row_ptr, esc_col_idx, esc_exp_u8,
            exp_base, w_gate, out_down, out_gate, K, N_down, N_gate);
    }
}

template <int M>
__global__ void sm86_fused_rmsnorm_up_proj_df12_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_norm,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_up,
    int K, int N_up, float eps, int base_exp) {
    extern __shared__ __nv_bfloat16 s_xf[];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

#pragma unroll
    for (int m = 0; m < M; ++m) {
        float sq = 0.0f;
        const __nv_bfloat16* xm = x + m * K;
        for (int k = tid; k < K; k += blockDim.x) {
            float v = __bfloat162float(xm[k]);
            sq = fmaf(v, v, sq);
        }
        sq = warp_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float total = s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                      s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float inv_rms = rsqrtf(total / static_cast<float>(K) + eps);
        for (int k = tid; k < K; k += blockDim.x) {
            float v = __bfloat162float(xm[k]) * inv_rms *
                      __bfloat162float(w_norm[k]);
            s_xf[m * K + k] = __float2bfloat16(v);
        }
        __syncthreads();
    }

    const int row = blockIdx.x * 8 + warp;
    if (row >= N_up) return;

    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const uint8_t* sm_row = sm_u8 + static_cast<size_t>(row) * K;
    const uint8_t* exp_row =
        exp_nib + static_cast<size_t>(row) * (K >> 1);
    const int esc_lo = esc_row_ptr[row];
    const int esc_hi = esc_row_ptr[row + 1];

    for (int k = lane * 8; k < K; k += 256) {
        df12_accum_chunk<M>(acc, s_xf, sm_row, exp_row, k, K, base_exp);
    }
    df12_accum_escapes<M>(acc, s_xf, sm_row, esc_col_idx, esc_exp_u8,
                           esc_lo, esc_hi, lane, K);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) out_up[m * N_up + row] = __float2bfloat16(s);
    }
}

// W10-6 fast 1-barrier parallel RMSNorm + 2-rows/warp __ldcs DF12 up_proj:
// BLOCK_WARPS = 4 (128 thr, 8 rows/CTA, 384 CTAs -> minimal wave tail) for
// M <= 4, and BLOCK_WARPS = 8 (256 thr, 16 rows/CTA -> 1-pass RMSNorm across
// all 8 rows) for M >= 5.
template <int M, int BLOCK_WARPS>
__global__ void __launch_bounds__(BLOCK_WARPS * 32)
sm86_fused_rmsnorm_up_proj_df12_v2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_norm,
    const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib,
    const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_up,
    int K, int N_up, float eps, int base_exp) {
    extern __shared__ __nv_bfloat16 s_xf[];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int m = warp; m < M; m += BLOCK_WARPS) {
        const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K;
        __nv_bfloat16* dst = s_xf + static_cast<size_t>(m) * K;
        float sq = 0.0f;
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xm + k));
            const float2 f0 = u32_to_bf16x2_f2(xv.x);
            const float2 f1 = u32_to_bf16x2_f2(xv.y);
            const float2 f2 = u32_to_bf16x2_f2(xv.z);
            const float2 f3 = u32_to_bf16x2_f2(xv.w);
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, sq));
            sq = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq));
            sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, sq));
            sq = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq));
        }
        const float total = warp_sum_all(sq);
        const float inv_rms = rsqrtf(total / static_cast<float>(K) + eps);
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xm + k));
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_norm + k));
            const float2 x0 = u32_to_bf16x2_f2(xv.x);
            const float2 x1 = u32_to_bf16x2_f2(xv.y);
            const float2 x2 = u32_to_bf16x2_f2(xv.z);
            const float2 x3 = u32_to_bf16x2_f2(xv.w);
            const float2 w0 = u32_to_bf16x2_f2(wv.x);
            const float2 w1 = u32_to_bf16x2_f2(wv.y);
            const float2 w2 = u32_to_bf16x2_f2(wv.z);
            const float2 w3 = u32_to_bf16x2_f2(wv.w);
            uint4 ov;
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(
                x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(
                x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(
                x2.x * inv_rms * w2.x, x2.y * inv_rms * w2.y);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(
                x3.x * inv_rms * w3.x, x3.y * inv_rms * w3.y);
            ov.x = *reinterpret_cast<const uint32_t*>(&o0);
            ov.y = *reinterpret_cast<const uint32_t*>(&o1);
            ov.z = *reinterpret_cast<const uint32_t*>(&o2);
            ov.w = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint4*>(dst + k) = ov;
        }
    }
    __syncthreads();

    const int row0 = (static_cast<int>(blockIdx.x) * BLOCK_WARPS + warp) * 2;
    if (row0 >= N_up) return;
    const int row1 = row0 + 1;
    const bool has1 = (row1 < N_up);
    const uint32_t base_shifted = static_cast<uint32_t>(base_exp) << 23;

    float acc0[M];
    float acc1[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const uint8_t* sm0 = sm_u8 + static_cast<size_t>(row0) * K;
    const uint8_t* ex0 = exp_nib + static_cast<size_t>(row0) * (K >> 1);
    const uint8_t* sm1 = has1 ? (sm_u8 + static_cast<size_t>(row1) * K) : sm0;
    const uint8_t* ex1 =
        has1 ? (exp_nib + static_cast<size_t>(row1) * (K >> 1)) : ex0;

    for (int k = lane * 8; k < K; k += 256) {
        const uint2 s0 = load_cs_u2(sm0 + k);
        const uint32_t n0 = load_cs_u32(ex0 + (k >> 1));
        const uint2 s1 = load_cs_u2(sm1 + k);
        const uint32_t n1 = load_cs_u32(ex1 + (k >> 1));
        float w0[8];
        float w1[8];
        decode8_contig_f32(s0, n0, base_shifted, w0);
        decode8_contig_f32(s1, n1, base_shifted, w1);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = *reinterpret_cast<const uint4*>(
                s_xf + static_cast<size_t>(m) * K + k);
            const float2 x0 = u32_to_bf16x2_f2(xv.x);
            const float2 x1 = u32_to_bf16x2_f2(xv.y);
            const float2 x2 = u32_to_bf16x2_f2(xv.z);
            const float2 x3 = u32_to_bf16x2_f2(xv.w);
            acc0[m] = fmaf(w0[0], x0.x, fmaf(w0[1], x0.y, acc0[m]));
            acc0[m] = fmaf(w0[2], x1.x, fmaf(w0[3], x1.y, acc0[m]));
            acc0[m] = fmaf(w0[4], x2.x, fmaf(w0[5], x2.y, acc0[m]));
            acc0[m] = fmaf(w0[6], x3.x, fmaf(w0[7], x3.y, acc0[m]));
            acc1[m] = fmaf(w1[0], x0.x, fmaf(w1[1], x0.y, acc1[m]));
            acc1[m] = fmaf(w1[2], x1.x, fmaf(w1[3], x1.y, acc1[m]));
            acc1[m] = fmaf(w1[4], x2.x, fmaf(w1[5], x2.y, acc1[m]));
            acc1[m] = fmaf(w1[6], x3.x, fmaf(w1[7], x3.y, acc1[m]));
        }
    }

    const int esc0_lo = esc_row_ptr[row0];
    const int esc0_hi = esc_row_ptr[row0 + 1];
    df12_accum_escapes<M>(acc0, s_xf, sm0, esc_col_idx, esc_exp_u8, esc0_lo,
                          esc0_hi, lane, K);
    if (has1) {
        const int esc1_lo = esc_row_ptr[row1];
        const int esc1_hi = esc_row_ptr[row1 + 1];
        df12_accum_escapes<M>(acc1, s_xf, sm1, esc_col_idx, esc_exp_u8, esc1_lo,
                              esc1_hi, lane, K);
    }

#pragma unroll
    for (int m = 0; m < M; ++m) {
        const float s0 = warp_sum(acc0[m]);
        const float s1 = warp_sum(acc1[m]);
        if (lane == 0) {
            out_up[static_cast<size_t>(m) * N_up + row0] =
                __float2bfloat16(s0);
            if (has1) {
                out_up[static_cast<size_t>(m) * N_up + row1] =
                    __float2bfloat16(s1);
            }
        }
    }
}

template <int M>
inline void launch_up_m_df12(
    cudaStream_t st, const void* x, const void* w_norm, const void* sm,
    const void* exp_nib, const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, void* out_up, int K, int N_up,
    float eps) {
    const size_t smem = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
    if (use_gemv_v2() && (K & 7) == 0 && exp_base >= 0 && exp_base <= 241 &&
        smem <= 48 * 1024) {
        constexpr int BLOCK_WARPS = (M <= 4) ? 4 : 8;
        constexpr int ROWS_PER_CTA = BLOCK_WARPS * 2;
        const int grid = (N_up + ROWS_PER_CTA - 1) / ROWS_PER_CTA;
        if (grid > 0) {
            sm86_fused_rmsnorm_up_proj_df12_v2_kernel<M, BLOCK_WARPS>
                <<<grid, BLOCK_WARPS * 32, smem, st>>>(
                    static_cast<const __nv_bfloat16*>(x),
                    static_cast<const __nv_bfloat16*>(w_norm),
                    static_cast<const uint8_t*>(sm),
                    static_cast<const uint8_t*>(exp_nib),
                    static_cast<const int32_t*>(esc_row_ptr),
                    static_cast<const uint16_t*>(esc_col_idx),
                    static_cast<const uint8_t*>(esc_exp_u8),
                    static_cast<__nv_bfloat16*>(out_up), K, N_up, eps,
                    exp_base);
        }
        return;
    }
    const int grid = (N_up + 7) / 8;
    sm86_fused_rmsnorm_up_proj_df12_kernel<M><<<grid, 256, smem, st>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w_norm),
        static_cast<const uint8_t*>(sm),
        static_cast<const uint8_t*>(exp_nib),
        static_cast<const int32_t*>(esc_row_ptr),
        static_cast<const uint16_t*>(esc_col_idx),
        static_cast<const uint8_t*>(esc_exp_u8),
        static_cast<__nv_bfloat16*>(out_up), K, N_up, eps, exp_base);
}

}  // namespace

extern "C" {

void sm86_launch_fused_routed_prologue(
    void* stream, const void* x, const void* w_down, const void* w_gate,
    void* out_down, void* out_gate, int M, int K, int N_down, int N_gate) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (M) {
        case 1: launch_prologue_m<1>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 2: launch_prologue_m<2>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 3: launch_prologue_m<3>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 4: launch_prologue_m<4>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 5: launch_prologue_m<5>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 6: launch_prologue_m<6>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 7: launch_prologue_m<7>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        case 8: launch_prologue_m<8>(st, x, w_down, w_gate, out_down, out_gate, K, N_down, N_gate); break;
        default: break;
    }
}

void sm86_launch_fused_rmsnorm_up_proj(
    void* stream, const void* x, const void* w_norm, const void* w_up,
    void* out_up, int M, int K, int N_up, float eps) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (M) {
        case 1: launch_up_m<1>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 2: launch_up_m<2>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 3: launch_up_m<3>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 4: launch_up_m<4>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 5: launch_up_m<5>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 6: launch_up_m<6>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 7: launch_up_m<7>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        case 8: launch_up_m<8>(st, x, w_norm, w_up, out_up, K, N_up, eps); break;
        default: break;
    }
}

void sm86_launch_fused_routed_prologue_df12(
    void* stream, const void* x, const void* sm, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, const void* w_gate,
    int gate_bf16, void* out_down, void* out_gate, int M, int K,
    int N_down, int N_gate) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (M) {
        case 1:
            launch_prologue_gate_df12<1>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 2:
            launch_prologue_gate_df12<2>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 3:
            launch_prologue_gate_df12<3>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 4:
            launch_prologue_gate_df12<4>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 5:
            launch_prologue_gate_df12<5>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 6:
            launch_prologue_gate_df12<6>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 7:
            launch_prologue_gate_df12<7>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        case 8:
            launch_prologue_gate_df12<8>(
                st, x, sm, exp_nib, esc_row_ptr, esc_col_idx,
                esc_exp_u8, exp_base, w_gate, gate_bf16, out_down,
                out_gate, K, N_down, N_gate);
            break;
        default:
            break;
    }
}

void sm86_launch_fused_rmsnorm_up_proj_df12(
    void* stream, const void* x, const void* w_norm, const void* sm,
    const void* exp_nib, const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, void* out_up, int M, int K,
    int N_up, float eps) {
    auto st = static_cast<cudaStream_t>(stream);
    switch (M) {
        case 1:
            launch_up_m_df12<1>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 2:
            launch_up_m_df12<2>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 3:
            launch_up_m_df12<3>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 4:
            launch_up_m_df12<4>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 5:
            launch_up_m_df12<5>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 6:
            launch_up_m_df12<6>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 7:
            launch_up_m_df12<7>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        case 8:
            launch_up_m_df12<8>(st, x, w_norm, sm, exp_nib, esc_row_ptr,
                                 esc_col_idx, esc_exp_u8, exp_base,
                                 out_up, K, N_up, eps);
            break;
        default:
            break;
    }
}

}  // extern "C"
