// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Native SM86 warp-per-V-column fused Gated DeltaProduct (GDP) decode kernel.
// Eliminates Triton register spills (4 floats/lane vs 128 floats/thread) and
// saturates all 82 RTX 3090 SMs via coalesced float4 ssm_state loads/stores
// and 4-warp parallel {q, k0, k1, k2} SMEM normalization.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr int GDP_K = 128;
constexpr int GDP_V = 64;
constexpr int GDP_U = 3;

__device__ __forceinline__ float to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ float to_f32(__half x) {
    return __half2float(x);
}

template <typename IO_T>
__device__ __forceinline__ IO_T from_f32(float x);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ __half from_f32<__half>(float x) {
    return __float2half(x);
}

// dtype_code: 0 = fp32, 1 = bf16, 2 = fp16
__device__ __forceinline__ float load_scalar_f32(const void* ptr, int64_t idx,
                                                 int dtype_code) {
    if (dtype_code == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    }
    if (dtype_code == 1) {
        return __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
}

// idx_i64: 0 = int32, 1 = int64
__device__ __forceinline__ int64_t load_index_i64(const void* ptr, int64_t idx,
                                                  int idx_i64) {
    if (idx_i64 != 0) {
        return reinterpret_cast<const int64_t*>(ptr)[idx];
    }
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float warp_sum_f32(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <typename IO_T>
__device__ __forceinline__ float4 load_vec4_f32(const IO_T* ptr) {
    // 4 x 16-bit elements = 8 bytes (guaranteed 8B aligned when K=128 and
    // row pointer is 8B aligned, falling back cleanly if only 2B aligned).
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        const IO_T* e = reinterpret_cast<const IO_T*>(&raw);
        return make_float4(to_f32(e[0]), to_f32(e[1]), to_f32(e[2]),
                           to_f32(e[3]));
    }
    return make_float4(to_f32(ptr[0]), to_f32(ptr[1]), to_f32(ptr[2]),
                       to_f32(ptr[3]));
}

template <typename IO_T>
__device__ __forceinline__ float2 load_vec2_f32(const IO_T* ptr) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(ptr);
        IO_T e[2];
        std::memcpy(e, &raw, sizeof(raw));
        return make_float2(to_f32(e[0]), to_f32(e[1]));
    }
    return make_float2(to_f32(ptr[0]), to_f32(ptr[1]));
}

template <typename IO_T>
__device__ __forceinline__ void store_vec2_f32(IO_T* ptr, float a, float b) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        IO_T e[2] = {from_f32<IO_T>(a), from_f32<IO_T>(b)};
        uint32_t raw;
        std::memcpy(&raw, e, sizeof(raw));
        *reinterpret_cast<uint32_t*>(ptr) = raw;
    } else {
        ptr[0] = from_f32<IO_T>(a);
        ptr[1] = from_f32<IO_T>(b);
    }
}

// 1 warp (32 threads) per (row, group) for group_size == 64 (2 elems/lane).
// Matches FLA layernorm_guard rmsnorm_fn (activation="silu", bias=None)
// without allocating/writing unused training rstd.
template <typename IO_T, bool NORM_BEFORE_GATE>
__global__ void rmsnorm_gated_g64_kernel(
    const IO_T* __restrict__ X,
    const IO_T* __restrict__ Z,
    const IO_T* __restrict__ W,
    IO_T* __restrict__ Y,
    int64_t stride_x_row,
    int64_t stride_z_row,
    int64_t stride_y_row,
    int64_t stride_w_group,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t grp = static_cast<int64_t>(blockIdx.y);
    const int lane2 = static_cast<int>(threadIdx.x) << 1;
    const int64_t col = grp * 64 + lane2;

    const float2 xv = load_vec2_f32(X + row * stride_x_row + col);
    const float2 zv = load_vec2_f32(Z + row * stride_z_row + col);
    const float2 wv = load_vec2_f32(W + grp * stride_w_group + lane2);

    const float s0 = zv.x * __fdiv_rn(1.0f, 1.0f + expf(-zv.x));
    const float s1 = zv.y * __fdiv_rn(1.0f, 1.0f + expf(-zv.y));

    float x0 = xv.x;
    float x1 = xv.y;
    if constexpr (!NORM_BEFORE_GATE) {
        x0 *= s0;
        x1 *= s1;
    }

    const float sum_sq = warp_sum_f32(x0 * x0 + x1 * x1);
    const float rstd = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);

    float y0 = (x0 * rstd) * wv.x;
    float y1 = (x1 * rstd) * wv.y;
    if constexpr (NORM_BEFORE_GATE) {
        y0 *= s0;
        y1 *= s1;
    }

    store_vec2_f32(Y + row * stride_y_row + col, y0, y1);
}

template <typename IO_T, int V_PER_CTA, bool IS_SPEC, bool HAS_LOWER_BOUND>
__global__ void gdp_decode_warp_kernel(
    const IO_T* __restrict__ mixed_qkv,
    const void* __restrict__ decay,
    const void* __restrict__ beta_logits,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    IO_T* __restrict__ output,
    float* __restrict__ ssm_state,
    const void* __restrict__ state_indices,
    const void* __restrict__ query_start_loc,
    const void* __restrict__ num_accepted_tokens,
    float lower_bound,
    float scale,
    int64_t stride_mixed_tok,
    int64_t stride_decay_tok,
    int64_t stride_beta_tok,
    int64_t stride_out_tok,
    int64_t stride_state_slot,
    int64_t stride_indices_seq,
    int64_t stride_indices_tok,
    int H,
    int decay_dtype,
    int beta_dtype,
    int alog_dtype,
    int dtbias_dtype,
    int state_idx_i64,
    int qsl_i64,
    int nat_i64
) {
    static_assert(V_PER_CTA >= 4 && (GDP_V % V_PER_CTA) == 0,
                  "V_PER_CTA must be >= 4 and divide GDP_V");

    const int i_v_cta = static_cast<int>(blockIdx.x);
    const int i_h = static_cast<int>(blockIdx.y);
    const int i_n = static_cast<int>(blockIdx.z);
    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int v_col = i_v_cta * V_PER_CTA + warp_id;

    const int64_t tok_start = load_index_i64(query_start_loc, i_n, qsl_i64);
    const int64_t tok_end = load_index_i64(query_start_loc, i_n + 1, qsl_i64);
    if (tok_end <= tok_start) return;

    int64_t i_t = 0;
    if constexpr (IS_SPEC) {
        i_t = load_index_i64(num_accepted_tokens, i_n, nat_i64) - 1;
    }
    const int64_t state_idx = load_index_i64(
        state_indices, i_n * stride_indices_seq + i_t * stride_indices_tok,
        state_idx_i64);
    if (state_idx <= 0) return;

    const int64_t head_v_off =
        (static_cast<int64_t>(i_h) * GDP_V + v_col) * GDP_K + (lane << 2);
    float4 h_reg = *reinterpret_cast<const float4*>(
        ssm_state + state_idx * stride_state_slot + head_v_off);

    const float a_log_val = load_scalar_f32(a_log, i_h, alog_dtype);
    const float dt_bias_val = load_scalar_f32(dt_bias, i_h, dtbias_dtype);
    const float neg_exp_alog = -expf(a_log_val);

    // Shared memory: 4 normalized float4[32] vectors = {q, k0, k1, k2} (2 KiB)
    // + 4 scalar metadata values {decay_mul, beta0, beta1, beta2}.
    __shared__ float4 s_qk[4][32];
    __shared__ float s_meta[4];

    const int64_t q_base_off = static_cast<int64_t>(i_h) * GDP_K;
    const int64_t k_base_off =
        static_cast<int64_t>(H) * GDP_K +
        static_cast<int64_t>(i_h) * GDP_U * GDP_K;
    const int64_t v_base_off =
        static_cast<int64_t>(H) * GDP_K +
        static_cast<int64_t>(H) * GDP_U * GDP_K +
        static_cast<int64_t>(i_h) * GDP_U * GDP_V;

    for (int64_t tok = tok_start; tok < tok_end; ++tok) {
        const IO_T* p_mixed = mixed_qkv + tok * stride_mixed_tok;

        // Warps 0..3 load and L2-normalize {q, k0, k1, k2} + {decay, beta0..2}
        // completely in parallel with a single CTA barrier.
        if (warp_id < 4) {
            const int64_t vec_off =
                (warp_id == 0)
                    ? (q_base_off + (lane << 2))
                    : (k_base_off +
                       static_cast<int64_t>(warp_id - 1) * GDP_K + (lane << 2));
            float4 vec = load_vec4_f32(p_mixed + vec_off);
            const float sq = vec.x * vec.x + vec.y * vec.y + vec.z * vec.z +
                             vec.w * vec.w;
            const float norm_sq = warp_sum_f32(sq);
            const float denom = sqrtf(norm_sq + 1e-6f);
            const float inv = __fdiv_rn(1.0f, denom);
            const float mul = (warp_id == 0) ? (inv * scale) : inv;
            s_qk[warp_id][lane] =
                make_float4(vec.x * mul, vec.y * mul, vec.z * mul, vec.w * mul);

            if (lane == 0) {
                if (warp_id == 0) {
                    const float x =
                        load_scalar_f32(decay, tok * stride_decay_tok + i_h,
                                        decay_dtype) +
                        dt_bias_val;
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    float g = neg_exp_alog * sp;
                    if constexpr (HAS_LOWER_BOUND) {
                        g = fmaxf(g, lower_bound);
                    }
                    s_meta[0] = expf(g);
                } else {
                    const int u = warp_id - 1;
                    const float b_logit = load_scalar_f32(
                        beta_logits,
                        tok * stride_beta_tok +
                            static_cast<int64_t>(i_h) * GDP_U + u,
                        beta_dtype);
                    s_meta[warp_id] =
                        __fdiv_rn(1.0f, 1.0f + expf(-b_logit));
                }
            }
        }
        __syncthreads();

        const float decay_mul = s_meta[0];
        h_reg.x *= decay_mul;
        h_reg.y *= decay_mul;
        h_reg.z *= decay_mul;
        h_reg.w *= decay_mul;

#pragma unroll
        for (int u = 0; u < GDP_U; ++u) {
            const float4 k_reg = s_qk[u + 1][lane];
            const float dot = warp_sum_f32(
                h_reg.x * k_reg.x + h_reg.y * k_reg.y +
                h_reg.z * k_reg.z + h_reg.w * k_reg.w);
            const float v_val =
                to_f32(p_mixed[v_base_off + u * GDP_V + v_col]);
            const float v_upd = (v_val - dot) * s_meta[u + 1];
            h_reg.x = fmaf(v_upd, k_reg.x, h_reg.x);
            h_reg.y = fmaf(v_upd, k_reg.y, h_reg.y);
            h_reg.z = fmaf(v_upd, k_reg.z, h_reg.z);
            h_reg.w = fmaf(v_upd, k_reg.w, h_reg.w);
        }

        const float4 q_reg = s_qk[0][lane];
        const float out_val = warp_sum_f32(
            h_reg.x * q_reg.x + h_reg.y * q_reg.y +
            h_reg.z * q_reg.z + h_reg.w * q_reg.w);
        if (lane == 0) {
            output[tok * stride_out_tok +
                   static_cast<int64_t>(i_h) * GDP_V + v_col] =
                from_f32<IO_T>(out_val);
        }

        const int64_t dst = load_index_i64(
            state_indices,
            i_n * stride_indices_seq + (tok - tok_start) * stride_indices_tok,
            state_idx_i64);
        if (dst > 0) {
            *reinterpret_cast<float4*>(
                ssm_state + dst * stride_state_slot + head_v_off) = h_reg;
        }
        // Ensure all warps finish reading s_qk/s_meta before next token
        // overwrites them.
        if (tok + 1 < tok_end) {
            __syncthreads();
        }
    }
}

template <typename IO_T, int V_PER_CTA>
static int dispatch_flags(
    const void* mixed_qkv,
    const void* decay,
    const void* beta_logits,
    const void* a_log,
    const void* dt_bias,
    void* output,
    void* ssm_state,
    const void* state_indices,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    float lower_bound,
    float scale,
    int64_t stride_mixed_tok,
    int64_t stride_decay_tok,
    int64_t stride_beta_tok,
    int64_t stride_out_tok,
    int64_t stride_state_slot,
    int64_t stride_indices_seq,
    int64_t stride_indices_tok,
    int H,
    int num_sequences,
    int is_spec,
    int has_lower_bound,
    int decay_dtype,
    int beta_dtype,
    int alog_dtype,
    int dtbias_dtype,
    int state_idx_i64,
    int qsl_i64,
    int nat_i64,
    cudaStream_t stream
) {
    dim3 grid(GDP_V / V_PER_CTA, H, num_sequences);
    dim3 block(V_PER_CTA * 32);
    auto launch = [&](auto spec_tag, auto lb_tag) {
        constexpr bool kSpec = decltype(spec_tag)::value;
        constexpr bool kLB = decltype(lb_tag)::value;
        gdp_decode_warp_kernel<IO_T, V_PER_CTA, kSpec, kLB>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<const IO_T*>(mixed_qkv), decay, beta_logits,
                a_log, dt_bias, reinterpret_cast<IO_T*>(output),
                reinterpret_cast<float*>(ssm_state), state_indices,
                query_start_loc, num_accepted_tokens, lower_bound, scale,
                stride_mixed_tok, stride_decay_tok, stride_beta_tok,
                stride_out_tok, stride_state_slot, stride_indices_seq,
                stride_indices_tok, H, decay_dtype, beta_dtype, alog_dtype,
                dtbias_dtype, state_idx_i64, qsl_i64, nat_i64);
    };
    if (is_spec) {
        if (has_lower_bound) {
            launch(std::true_type{}, std::true_type{});
        } else {
            launch(std::true_type{}, std::false_type{});
        }
    } else {
        if (has_lower_bound) {
            launch(std::false_type{}, std::true_type{});
        } else {
            launch(std::false_type{}, std::false_type{});
        }
    }
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// io_dtype: 1 = bf16, 2 = fp16. v_per_cta: 4 or 8 (default 8).
int sm86_gdp_decode_launch(
    const void* mixed_qkv,
    const void* decay,
    const void* beta_logits,
    const void* a_log,
    const void* dt_bias,
    void* output,
    void* ssm_state,
    const void* state_indices,
    const void* query_start_loc,
    const void* num_accepted_tokens,
    float lower_bound,
    float scale,
    int64_t stride_mixed_tok,
    int64_t stride_decay_tok,
    int64_t stride_beta_tok,
    int64_t stride_out_tok,
    int64_t stride_state_slot,
    int64_t stride_indices_seq,
    int64_t stride_indices_tok,
    int H,
    int num_sequences,
    int is_spec,
    int has_lower_bound,
    int io_dtype,
    int decay_dtype,
    int beta_dtype,
    int alog_dtype,
    int dtbias_dtype,
    int state_idx_i64,
    int qsl_i64,
    int nat_i64,
    int v_per_cta,
    void* cuda_stream
) {
    if (H <= 0 || num_sequences <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    if (io_dtype == 1) {
        if (v_per_cta == 4) {
            return dispatch_flags<__nv_bfloat16, 4>(
                mixed_qkv, decay, beta_logits, a_log, dt_bias, output,
                ssm_state, state_indices, query_start_loc, num_accepted_tokens,
                lower_bound, scale, stride_mixed_tok, stride_decay_tok,
                stride_beta_tok, stride_out_tok, stride_state_slot,
                stride_indices_seq, stride_indices_tok, H, num_sequences,
                is_spec, has_lower_bound, decay_dtype, beta_dtype, alog_dtype,
                dtbias_dtype, state_idx_i64, qsl_i64, nat_i64, stream);
        }
        return dispatch_flags<__nv_bfloat16, 8>(
            mixed_qkv, decay, beta_logits, a_log, dt_bias, output, ssm_state,
            state_indices, query_start_loc, num_accepted_tokens, lower_bound,
            scale, stride_mixed_tok, stride_decay_tok, stride_beta_tok,
            stride_out_tok, stride_state_slot, stride_indices_seq,
            stride_indices_tok, H, num_sequences, is_spec, has_lower_bound,
            decay_dtype, beta_dtype, alog_dtype, dtbias_dtype, state_idx_i64,
            qsl_i64, nat_i64, stream);
    }
    if (io_dtype == 2) {
        if (v_per_cta == 4) {
            return dispatch_flags<__half, 4>(
                mixed_qkv, decay, beta_logits, a_log, dt_bias, output,
                ssm_state, state_indices, query_start_loc, num_accepted_tokens,
                lower_bound, scale, stride_mixed_tok, stride_decay_tok,
                stride_beta_tok, stride_out_tok, stride_state_slot,
                stride_indices_seq, stride_indices_tok, H, num_sequences,
                is_spec, has_lower_bound, decay_dtype, beta_dtype, alog_dtype,
                dtbias_dtype, state_idx_i64, qsl_i64, nat_i64, stream);
        }
        return dispatch_flags<__half, 8>(
            mixed_qkv, decay, beta_logits, a_log, dt_bias, output, ssm_state,
            state_indices, query_start_loc, num_accepted_tokens, lower_bound,
            scale, stride_mixed_tok, stride_decay_tok, stride_beta_tok,
            stride_out_tok, stride_state_slot, stride_indices_seq,
            stride_indices_tok, H, num_sequences, is_spec, has_lower_bound,
            decay_dtype, beta_dtype, alog_dtype, dtbias_dtype, state_idx_i64,
            qsl_i64, nat_i64, stream);
    }
    return -1;
}

int sm86_rmsnorm_gated_g64_launch(
    const void* X,
    const void* Z,
    const void* W,
    void* Y,
    int64_t stride_x_row,
    int64_t stride_z_row,
    int64_t stride_y_row,
    int64_t stride_w_group,
    int M,
    int ngroups,
    float eps,
    int io_dtype,
    int norm_before_gate,
    void* cuda_stream
) {
    if (M <= 0 || ngroups <= 0) return 0;
    const dim3 grid(static_cast<unsigned int>(M),
                    static_cast<unsigned int>(ngroups), 1u);
    const dim3 block(32u, 1u, 1u);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    if (io_dtype == 1) {
        if (norm_before_gate != 0) {
            rmsnorm_gated_g64_kernel<__nv_bfloat16, true>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X),
                    reinterpret_cast<const __nv_bfloat16*>(Z),
                    reinterpret_cast<const __nv_bfloat16*>(W),
                    reinterpret_cast<__nv_bfloat16*>(Y), stride_x_row,
                    stride_z_row, stride_y_row, stride_w_group, eps);
        } else {
            rmsnorm_gated_g64_kernel<__nv_bfloat16, false>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(X),
                    reinterpret_cast<const __nv_bfloat16*>(Z),
                    reinterpret_cast<const __nv_bfloat16*>(W),
                    reinterpret_cast<__nv_bfloat16*>(Y), stride_x_row,
                    stride_z_row, stride_y_row, stride_w_group, eps);
        }
    } else if (io_dtype == 2) {
        if (norm_before_gate != 0) {
            rmsnorm_gated_g64_kernel<__half, true><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(X),
                reinterpret_cast<const __half*>(Z),
                reinterpret_cast<const __half*>(W),
                reinterpret_cast<__half*>(Y), stride_x_row, stride_z_row,
                stride_y_row, stride_w_group, eps);
        } else {
            rmsnorm_gated_g64_kernel<__half, false><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(X),
                reinterpret_cast<const __half*>(Z),
                reinterpret_cast<const __half*>(W),
                reinterpret_cast<__half*>(Y), stride_x_row, stride_z_row,
                stride_y_row, stride_w_group, eps);
        }
    } else {
        return -1;
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
