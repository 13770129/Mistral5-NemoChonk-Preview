// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM86 (RTX 3090) Draft-Only Symmetric INT4-g128 GEMV Kernels for Mistral-5
// MTP lm_head (W7-3B).
//
// Weight layout:
//   qweight: [N, K / 8] uint32_t, 8 unsigned offset-8 4-bit nibbles per word
//            (col c in nibble (c & 7), LSB-first; stored value = q_s4 + 8 in
//            [1..15], where 8 == 0.0f).
//   scales:  [N, K / 128] __half (fp16), one scale per contiguous 128-col group.
//
// Target verification NEVER calls this kernel (always uses bit-exact 262K
// SplitDF12LMHead); this kernel accelerates draft-only logits over [0..131072)
// in ~198 MiB GPU0 VRAM with zero register spills.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint2 ldcs_u2(const uint32_t* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

// Exact branchless IEEE-754 decode of unsigned offset-8 4-bit nibble [0..15]
// to float32 [-8.0f .. +7.0f] without hitting the I2F pipe.
// 0x4B400000 = 1.5 * 2^23 = 12582912.0f -> 12582912 + nib - 12582920 = nib - 8.
__device__ __forceinline__ float nib_to_f32(uint32_t nib) {
  return __uint_as_float(0x4B400000u | nib) - 12582920.0f;
}

__device__ __forceinline__ float dot8_word_bf16(uint32_t qword,
                                                const uint4 ax) {
  const float2 f0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.x));
  const float2 f1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.y));
  const float2 f2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.z));
  const float2 f3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.w));
  float dot = nib_to_f32(qword & 0xFu) * f0.x;
  dot = fmaf(nib_to_f32((qword >> 4) & 0xFu), f0.y, dot);
  dot = fmaf(nib_to_f32((qword >> 8) & 0xFu), f1.x, dot);
  dot = fmaf(nib_to_f32((qword >> 12) & 0xFu), f1.y, dot);
  dot = fmaf(nib_to_f32((qword >> 16) & 0xFu), f2.x, dot);
  dot = fmaf(nib_to_f32((qword >> 20) & 0xFu), f2.y, dot);
  dot = fmaf(nib_to_f32((qword >> 24) & 0xFu), f3.x, dot);
  dot = fmaf(nib_to_f32((qword >> 28) & 0xFu), f3.y, dot);
  return dot;
}

__device__ __forceinline__ int32_t f32_to_ordered_i32(float f) {
  if (isnan(f)) {
    return 0x7FC00000;
  }
  const int32_t bits = __float_as_int(f);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}

// 2-rows/warp streaming-load (__ldcs) INT4-g128 GEMV for BM in {1, 2, 4}.
// Every 16-col lane chunk [c, c+16) sits inside a single group-128 (g = c >> 7).
// When HAS_ROW_MAX is true, computes the bit-exact BF16-rounded per-row maximum
// across N in ordered-int32 form without early-returning before __syncthreads.
template <int BM, bool HAS_ROW_MAX>
__global__ void __launch_bounds__(128) sm86_int4_g128_gemv_2r_cs(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16, int32_t* __restrict__ row_max_ord,
    int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int row0 = (blockIdx.x * 4 + warp) * 2;
  const bool has0 = (row0 < N);
  if (!HAS_ROW_MAX && !has0) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);
  const int lane = threadIdx.x & 31;

  __shared__ int32_t smem_ord[BM][4];

  float acc0[BM] = {0.0f};
  float acc1[BM] = {0.0f};

  if (has0) {
    const int q_stride = K >> 3;
    const int s_stride = K >> 7;
    const uint32_t* qrow0 = qweight + (int64_t)row0 * q_stride;
    const __half* srow0 = scales + (int64_t)row0 * s_stride;
    const uint32_t* qrow1 = has1 ? (qweight + (int64_t)row1 * q_stride) : qrow0;
    const __half* srow1 = has1 ? (scales + (int64_t)row1 * s_stride) : srow0;

    for (int c = lane * 16; c < K; c += 512) {
      const int qw_off = c >> 3;
      const int g = c >> 7;
      const uint2 q0 = ldcs_u2(qrow0 + qw_off);
      const float s0 = __half2float(__ldg(srow0 + g));
      const uint2 q1 = ldcs_u2(qrow1 + qw_off);
      const float s1 = __half2float(__ldg(srow1 + g));

#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
          const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
          const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
          const float d0 = dot8_word_bf16(q0.x, ax) + dot8_word_bf16(q0.y, ay);
          const float d1 = dot8_word_bf16(q1.x, ax) + dot8_word_bf16(q1.y, ay);
          acc0[m] = fmaf(d0, s0, acc0[m]);
          acc1[m] = fmaf(d1, s1, acc1[m]);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc0[m] += __shfl_down_sync(0xffffffff, acc0[m], off);
        acc1[m] += __shfl_down_sync(0xffffffff, acc1[m], off);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        if (has0) {
          const __nv_bfloat16 b0 = __float2bfloat16(acc0[m]);
          out_bf16[(int64_t)m * N + row0] = b0;
          int32_t wmax = HAS_ROW_MAX ? f32_to_ordered_i32(__bfloat162float(b0)) : 0;
          if (has1) {
            const __nv_bfloat16 b1 = __float2bfloat16(acc1[m]);
            out_bf16[(int64_t)m * N + row1] = b1;
            if (HAS_ROW_MAX) {
              const int32_t o1 = f32_to_ordered_i32(__bfloat162float(b1));
              wmax = o1 > wmax ? o1 : wmax;
            }
          }
          if (HAS_ROW_MAX) {
            smem_ord[m][warp] = wmax;
          }
        } else if (HAS_ROW_MAX) {
          smem_ord[m][warp] = static_cast<int32_t>(0x807FFFFFu);
        }
      }
    }
  }

  if (HAS_ROW_MAX) {
    __syncthreads();
    if (warp == 0 && lane < M) {
      int32_t a = smem_ord[lane][0];
      const int32_t b = smem_ord[lane][1];
      const int32_t c = smem_ord[lane][2];
      const int32_t d = smem_ord[lane][3];
      if (b > a) a = b;
      if (c > a) a = c;
      if (d > a) a = d;
      // Read-check avoids >99.9% of L2 atomic writes across 16K blocks.
      if (a > row_max_ord[lane]) {
        atomicMax(row_max_ord + lane, a);
      }
    }
  }
}

// 1-row/warp streaming-load (__ldcs) INT4-g128 GEMV for BM == 8.
template <int BM, bool HAS_ROW_MAX>
__global__ void __launch_bounds__(128) sm86_int4_g128_gemv_1r_cs(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16, int32_t* __restrict__ row_max_ord,
    int M, int N, int K) {
  const int warp = threadIdx.x >> 5;
  const int row = blockIdx.x * 4 + warp;
  const bool has0 = (row < N);
  if (!HAS_ROW_MAX && !has0) {
    return;
  }
  const int lane = threadIdx.x & 31;

  __shared__ int32_t smem_ord[BM][4];

  float acc[BM] = {0.0f};

  if (has0) {
    const int q_stride = K >> 3;
    const int s_stride = K >> 7;
    const uint32_t* qrow = qweight + (int64_t)row * q_stride;
    const __half* srow = scales + (int64_t)row * s_stride;

    for (int c = lane * 16; c < K; c += 512) {
      const uint2 q = ldcs_u2(qrow + (c >> 3));
      const float s = __half2float(__ldg(srow + (c >> 7)));

#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
          const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
          const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
          const float d = dot8_word_bf16(q.x, ax) + dot8_word_bf16(q.y, ay);
          acc[m] = fmaf(d, s, acc[m]);
        }
      }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        if (has0) {
          const __nv_bfloat16 b0 = __float2bfloat16(acc[m]);
          out_bf16[(int64_t)m * N + row] = b0;
          if (HAS_ROW_MAX) {
            smem_ord[m][warp] = f32_to_ordered_i32(__bfloat162float(b0));
          }
        } else if (HAS_ROW_MAX) {
          smem_ord[m][warp] = static_cast<int32_t>(0x807FFFFFu);
        }
      }
    }
  }

  if (HAS_ROW_MAX) {
    __syncthreads();
    if (warp == 0 && lane < M) {
      int32_t a = smem_ord[lane][0];
      const int32_t b = smem_ord[lane][1];
      const int32_t c = smem_ord[lane][2];
      const int32_t d = smem_ord[lane][3];
      if (b > a) a = b;
      if (c > a) a = c;
      if (d > a) a = d;
      if (a > row_max_ord[lane]) {
        atomicMax(row_max_ord + lane, a);
      }
    }
  }
}

template <bool HAS_ROW_MAX>
int launch_int4_g128_gemv(const __nv_bfloat16* x, const uint32_t* qw,
                          const __half* sc, __nv_bfloat16* out,
                          int32_t* row_max_ord, int M, int N, int K,
                          cudaStream_t st) {
  if (HAS_ROW_MAX) {
    // 0x80808080 decodes to -3.3961513e+38f < -3.3895314e+38f (most negative
    // finite BF16), so every finite BF16 value strictly beats it.
    if (cudaMemsetAsync(row_max_ord, 0x80, (size_t)M * sizeof(int32_t), st) !=
        cudaSuccess) {
      return -2;
    }
  }

  int row_off = 0;
  while (row_off < M) {
    const int rem = M - row_off;
    const __nv_bfloat16* xm = x + (int64_t)row_off * K;
    __nv_bfloat16* om = out + (int64_t)row_off * N;
    int32_t* rm = HAS_ROW_MAX ? (row_max_ord + row_off) : nullptr;
    int step = 0;
    if (rem == 1) {
      step = 1;
      sm86_int4_g128_gemv_2r_cs<1, HAS_ROW_MAX><<<(N + 7) / 8, 128, 0, st>>>(
          xm, qw, sc, om, rm, 1, N, K);
    } else if (rem == 2) {
      step = 2;
      sm86_int4_g128_gemv_2r_cs<2, HAS_ROW_MAX><<<(N + 7) / 8, 128, 0, st>>>(
          xm, qw, sc, om, rm, 2, N, K);
    } else if (rem <= 4) {
      step = rem;
      sm86_int4_g128_gemv_2r_cs<4, HAS_ROW_MAX><<<(N + 7) / 8, 128, 0, st>>>(
          xm, qw, sc, om, rm, rem, N, K);
    } else {
      step = rem < 8 ? rem : 8;
      sm86_int4_g128_gemv_1r_cs<8, HAS_ROW_MAX><<<(N + 3) / 4, 128, 0, st>>>(
          xm, qw, sc, om, rm, step, N, K);
    }
    if (cudaGetLastError() != cudaSuccess) {
      return -2;
    }
    row_off += step;
  }
  return 0;
}

}  // namespace

// C entrypoint: computes out_bf16[M, N] = x_bf16[M, K] @ dequant(qweight, scales)^T.
// Returns 0 on success, -1 on invalid arguments, -2 on CUDA launch failure.
extern "C" int sm86_int4_g128_gemv(const void* x_bf16, const void* qweight,
                                   const void* scales, void* out_bf16, int M,
                                   int N, int K, void* stream) {
  if (!x_bf16 || !qweight || !scales || !out_bf16 || M <= 0 || N <= 0 ||
      K <= 0 || (K & 127) != 0) {
    return -1;
  }
  return launch_int4_g128_gemv<false>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const uint32_t*>(qweight),
      static_cast<const __half*>(scales),
      static_cast<__nv_bfloat16*>(out_bf16), nullptr, M, N, K,
      static_cast<cudaStream_t>(stream));
}

// C entrypoint with fused BF16-exact per-row maximum written in ordered int32
// form to row_max_ord[M]. Eliminates the separate logits.max(dim=-1) pass.
extern "C" int sm86_int4_g128_gemv_rowmax(const void* x_bf16,
                                          const void* qweight,
                                          const void* scales, void* out_bf16,
                                          void* row_max_ord, int M, int N,
                                          int K, void* stream) {
  if (!x_bf16 || !qweight || !scales || !out_bf16 || !row_max_ord || M <= 0 ||
      N <= 0 || K <= 0 || (K & 127) != 0) {
    return -1;
  }
  return launch_int4_g128_gemv<true>(
      static_cast<const __nv_bfloat16*>(x_bf16),
      static_cast<const uint32_t*>(qweight),
      static_cast<const __half*>(scales),
      static_cast<__nv_bfloat16*>(out_bf16),
      static_cast<int32_t*>(row_max_ord), M, N, K,
      static_cast<cudaStream_t>(stream));
}
