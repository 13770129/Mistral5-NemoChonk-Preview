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

}  // extern "C"
