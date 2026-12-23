#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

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

// DF12 decode helpers (copied from sm86_df12_kernels.cu).
__device__ __forceinline__ float df12_to_f32(uint8_t sm, uint8_t exp8) {
    uint32_t bits16 = ((static_cast<uint32_t>(sm & 0x80u)) << 8) |
                      (static_cast<uint32_t>(exp8) << 7) |
                      static_cast<uint32_t>(sm & 0x7Fu);
    return __uint_as_float(bits16 << 16);
}

__device__ __forceinline__ uint16_t df12_to_bf16_bits(uint8_t sm,
                                                       uint8_t exp8) {
    return static_cast<uint16_t>(
        ((static_cast<uint32_t>(sm & 0x80u)) << 8) |
        (static_cast<uint32_t>(exp8) << 7) |
        static_cast<uint32_t>(sm & 0x7Fu));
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

template <int M, bool GATE_BF16>
inline void launch_prologue_m_df12(
    cudaStream_t st, const void* x, const void* sm, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, const void* w_gate,
    void* out_down, void* out_gate, int K, int N_down, int N_gate) {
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

template <int M>
inline void launch_up_m_df12(
    cudaStream_t st, const void* x, const void* w_norm, const void* sm,
    const void* exp_nib, const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, int exp_base, void* out_up, int K, int N_up,
    float eps) {
    const int grid = (N_up + 7) / 8;
    const size_t smem = static_cast<size_t>(M) * K * sizeof(__nv_bfloat16);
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
