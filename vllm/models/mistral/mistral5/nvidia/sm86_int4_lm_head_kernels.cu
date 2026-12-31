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
#include <stdlib.h>

namespace {

__device__ __forceinline__ uint4 ldcs_u4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// Exact branchless IEEE-754 decode of unsigned offset-8 4-bit nibble [0..15]
// to float32 [-8.0f .. +7.0f] without hitting the I2F pipe.
// 0x4B400000 = 1.5 * 2^23 = 12582912.0f -> 12582912 + nib - 12582920 = nib - 8.
__device__ __forceinline__ float nib_to_f32(uint32_t nib) {
  return __uint_as_float(0x4B400000u | nib) - 12582920.0f;
}

__device__ __forceinline__ void decode8_word(uint32_t qword, float w[8]) {
  w[0] = nib_to_f32(qword & 0xFu);
  w[1] = nib_to_f32((qword >> 4) & 0xFu);
  w[2] = nib_to_f32((qword >> 8) & 0xFu);
  w[3] = nib_to_f32((qword >> 12) & 0xFu);
  w[4] = nib_to_f32((qword >> 16) & 0xFu);
  w[5] = nib_to_f32((qword >> 20) & 0xFu);
  w[6] = nib_to_f32((qword >> 24) & 0xFu);
  w[7] = nib_to_f32((qword >> 28) & 0xFu);
}

__device__ __forceinline__ void dot8_decoded_bf16_pair(
    const float w0[8], const float w1[8], const uint4 ax, float& acc0,
    float& acc1) {
  const float2 f0 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.x));
  const float2 f1 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.y));
  const float2 f2 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.z));
  const float2 f3 =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ax.w));
  float d0 = w0[0] * f0.x;
  float d1 = w1[0] * f0.x;
  d0 = fmaf(w0[1], f0.y, d0);
  d1 = fmaf(w1[1], f0.y, d1);
  d0 = fmaf(w0[2], f1.x, d0);
  d1 = fmaf(w1[2], f1.x, d1);
  d0 = fmaf(w0[3], f1.y, d0);
  d1 = fmaf(w1[3], f1.y, d1);
  d0 = fmaf(w0[4], f2.x, d0);
  d1 = fmaf(w1[4], f2.x, d1);
  d0 = fmaf(w0[5], f2.y, d0);
  d1 = fmaf(w1[5], f2.y, d1);
  d0 = fmaf(w0[6], f3.x, d0);
  d1 = fmaf(w1[6], f3.x, d1);
  d0 = fmaf(w0[7], f3.y, d0);
  d1 = fmaf(w1[7], f3.y, d1);
  acc0 += d0;
  acc1 += d1;
}

__device__ __forceinline__ int32_t f32_to_ordered_i32(float f) {
  if (isnan(f)) {
    return 0x7FC00000;
  }
  const int32_t bits = __float_as_int(f);
  return bits ^ ((bits >> 31) & 0x7FFFFFFF);
}

__device__ __forceinline__ int32_t ldcg_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Exact INT4 offset-8 nibble pair [0..15] -> BF16x2 [-8.0 .. +7.0]:
// 0x4300 | nib = bf16(128 + nib), then sub.bf16x2(136.0) = exact bf16(nib - 8).
__device__ __forceinline__ uint32_t unpack2_bf16_s4(uint32_t q_low8) {
  const uint32_t p =
      0x43004300u | (q_low8 & 0x000Fu) | ((q_low8 & 0x00F0u) << 12);
  const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&p);
  const uint32_t c136 = 0x43084308u;
  const __nv_bfloat162 sub =
      __hsub2(v, *reinterpret_cast<const __nv_bfloat162*>(&c136));
  return *reinterpret_cast<const uint32_t*>(&sub);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1,
    uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// W10-42: 4-warp BF16 Tensor Core (mma.sync.m16n8k16) INT4-g128 GEMM for M in
// [2..8]. Uses 100% 128-byte coalesced warp loads across 2 adjacent 128-col
// groups (256 cols = 128B/row) into per-warp padded SMEM (zero __syncthreads
// in K-loop), L1-cached __ldg on x_bf16, and exact sub.bf16x2 dequantization
// with zero weight repacking, zero extra VRAM, and zero register spills.
template <bool HAS_ROW_MAX>
__global__ void __launch_bounds__(128) sm86_int4_g128_tc_gemm_4w(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint32_t* __restrict__ qweight, const __half* __restrict__ scales,
    __nv_bfloat16* __restrict__ out_bf16, int32_t* __restrict__ row_max_ord,
    int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NWARPS = 4;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;  // 0..7
  const int t = lane & 3;     // 0..3

  const int row_base = (blockIdx.x * NWARPS + warp) * 16;
  const int r0 = row_base + gid;
  const int r1 = row_base + gid + 8;
  const bool has0 = (r0 < N);
  const bool has1 = (r1 < N);
  if (!HAS_ROW_MAX && row_base >= N) {
    return;
  }

  // Per-warp SMEM for 16 rows x 2 groups (32 uint32_t = 128B/row), padded by
  // +4 uint32_t (16B) per row to eliminate 4-way bank conflicts on uint4 reads.
  __shared__ __align__(16) uint32_t q_smem[NWARPS][16][36];
  __shared__ int32_t smem_ord[8][NWARPS];

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int m0 = 2 * t;
  const int m1 = 2 * t + 1;

  if (row_base < N) {
    const int q_stride = K >> 3;
    const int s_stride = K >> 7;
    const bool has_x = (gid < M);
    const uint4* x_row_u4 =
        has_x ? reinterpret_cast<const uint4*>(x_bf16 + (int64_t)gid * K)
              : nullptr;
    const __half* srow0 = scales + (int64_t)(has0 ? r0 : (N - 1)) * s_stride;
    const __half* srow1 = scales + (int64_t)(has1 ? r1 : (N - 1)) * s_stride;

    const int lr_sub = lane >> 3;  // 0..3 (4 rows per burst)
    const int lc = lane & 7;       // 0..7 (8 x 16B = 128B full cache line)

    const int num_groups = K >> 7;
    int g = 0;
    for (; g + 1 < num_groups; g += 2) {
      const int g_word_off = (g << 4) + (lc << 2);
#pragma unroll
      for (int rb = 0; rb < 16; rb += 4) {
        const int rr = row_base + rb + lr_sub;
        const int safe_rr = (rr < N) ? rr : (N - 1);
        const uint4 qv =
            ldcs_u4(qweight + (int64_t)safe_rr * q_stride + g_word_off);
        *reinterpret_cast<uint4*>(&q_smem[warp][rb + lr_sub][lc << 2]) = qv;
      }
      // Scalar __ldg avoids 4B alignment faults when s_stride = K/128 is odd.
      const float s0a = __half2float(__ldg(srow0 + g));
      const float s0b = __half2float(__ldg(srow0 + g + 1));
      const float s1a = __half2float(__ldg(srow1 + g));
      const float s1b = __half2float(__ldg(srow1 + g + 1));
      __syncwarp();

      // Group g
      {
        const uint4 q0 =
            *reinterpret_cast<const uint4*>(&q_smem[warp][gid][t << 2]);
        const uint4 q1 =
            *reinterpret_cast<const uint4*>(&q_smem[warp][gid + 8][t << 2]);
        const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
        const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
        const int x_base = (g << 4) + (t << 2);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint4 xv =
              has_x ? __ldg(x_row_u4 + x_base + p) : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t qw0 = w0[p];
          const uint32_t qw1 = w1[p];
          mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0),
                            unpack2_bf16_s4(qw1), unpack2_bf16_s4(qw0 >> 8),
                            unpack2_bf16_s4(qw1 >> 8), xv.x, xv.y);
          mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0 >> 16),
                            unpack2_bf16_s4(qw1 >> 16),
                            unpack2_bf16_s4(qw0 >> 24),
                            unpack2_bf16_s4(qw1 >> 24), xv.z, xv.w);
        }
        acc[0] = fmaf(d0, s0a, acc[0]);
        acc[1] = fmaf(d1, s0a, acc[1]);
        acc[2] = fmaf(d2, s1a, acc[2]);
        acc[3] = fmaf(d3, s1a, acc[3]);
      }

      // Group g+1
      {
        const uint4 q0 =
            *reinterpret_cast<const uint4*>(&q_smem[warp][gid][16 + (t << 2)]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(
            &q_smem[warp][gid + 8][16 + (t << 2)]);
        const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
        const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
        const int x_base = ((g + 1) << 4) + (t << 2);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const uint4 xv =
              has_x ? __ldg(x_row_u4 + x_base + p) : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t qw0 = w0[p];
          const uint32_t qw1 = w1[p];
          mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0),
                            unpack2_bf16_s4(qw1), unpack2_bf16_s4(qw0 >> 8),
                            unpack2_bf16_s4(qw1 >> 8), xv.x, xv.y);
          mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0 >> 16),
                            unpack2_bf16_s4(qw1 >> 16),
                            unpack2_bf16_s4(qw0 >> 24),
                            unpack2_bf16_s4(qw1 >> 24), xv.z, xv.w);
        }
        acc[0] = fmaf(d0, s0b, acc[0]);
        acc[1] = fmaf(d1, s0b, acc[1]);
        acc[2] = fmaf(d2, s1b, acc[2]);
        acc[3] = fmaf(d3, s1b, acc[3]);
      }
      __syncwarp();
    }

    // Odd-group tail (when K / 128 is odd).
    for (; g < num_groups; ++g) {
      const int qw_off = (g << 4) + (t << 2);
      const uint4 q0 =
          ldcs_u4(qweight + (int64_t)(has0 ? r0 : (N - 1)) * q_stride + qw_off);
      const uint4 q1 =
          ldcs_u4(qweight + (int64_t)(has1 ? r1 : (N - 1)) * q_stride + qw_off);
      const float s0 = __half2float(__ldg(srow0 + g));
      const float s1 = __half2float(__ldg(srow1 + g));
      const uint32_t w0[4] = {q0.x, q0.y, q0.z, q0.w};
      const uint32_t w1[4] = {q1.x, q1.y, q1.z, q1.w};
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint4 xv =
            has_x ? __ldg(x_row_u4 + qw_off + p) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t qw0 = w0[p];
        const uint32_t qw1 = w1[p];
        mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0),
                          unpack2_bf16_s4(qw1), unpack2_bf16_s4(qw0 >> 8),
                          unpack2_bf16_s4(qw1 >> 8), xv.x, xv.y);
        mma_m16n8k16_bf16(d0, d1, d2, d3, unpack2_bf16_s4(qw0 >> 16),
                          unpack2_bf16_s4(qw1 >> 16),
                          unpack2_bf16_s4(qw0 >> 24),
                          unpack2_bf16_s4(qw1 >> 24), xv.z, xv.w);
      }
      acc[0] = fmaf(d0, s0, acc[0]);
      acc[1] = fmaf(d1, s0, acc[1]);
      acc[2] = fmaf(d2, s1, acc[2]);
      acc[3] = fmaf(d3, s1, acc[3]);
    }
  }

  int32_t max_m0 = static_cast<int32_t>(0x807FFFFFu);
  int32_t max_m1 = static_cast<int32_t>(0x807FFFFFu);
  if (has0) {
    if (m0 < M) {
      const __nv_bfloat16 b = __float2bfloat16(acc[0]);
      out_bf16[(int64_t)m0 * N + r0] = b;
      if constexpr (HAS_ROW_MAX) {
        max_m0 = f32_to_ordered_i32(__bfloat162float(b));
      }
    }
    if (m1 < M) {
      const __nv_bfloat16 b = __float2bfloat16(acc[1]);
      out_bf16[(int64_t)m1 * N + r0] = b;
      if constexpr (HAS_ROW_MAX) {
        max_m1 = f32_to_ordered_i32(__bfloat162float(b));
      }
    }
  }
  if (has1) {
    if (m0 < M) {
      const __nv_bfloat16 b = __float2bfloat16(acc[2]);
      out_bf16[(int64_t)m0 * N + r1] = b;
      if constexpr (HAS_ROW_MAX) {
        const int32_t o = f32_to_ordered_i32(__bfloat162float(b));
        if (o > max_m0) max_m0 = o;
      }
    }
    if (m1 < M) {
      const __nv_bfloat16 b = __float2bfloat16(acc[3]);
      out_bf16[(int64_t)m1 * N + r1] = b;
      if constexpr (HAS_ROW_MAX) {
        const int32_t o = f32_to_ordered_i32(__bfloat162float(b));
        if (o > max_m1) max_m1 = o;
      }
    }
  }

  if constexpr (HAS_ROW_MAX) {
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
      const int32_t o0 = __shfl_down_sync(0xffffffff, max_m0, off);
      const int32_t o1 = __shfl_down_sync(0xffffffff, max_m1, off);
      if (o0 > max_m0) max_m0 = o0;
      if (o1 > max_m1) max_m1 = o1;
    }
    if (gid == 0) {
      smem_ord[m0][warp] = max_m0;
      smem_ord[m1][warp] = max_m1;
    }
    __syncthreads();
    if (warp == 0 && lane < M) {
      int32_t a = smem_ord[lane][0];
      const int32_t b = smem_ord[lane][1];
      const int32_t c = smem_ord[lane][2];
      const int32_t d = smem_ord[lane][3];
      if (b > a) a = b;
      if (c > a) a = c;
      if (d > a) a = d;
      if (a > ldcg_i32(row_max_ord + lane)) {
        atomicMax(row_max_ord + lane, a);
      }
    }
  }
#else
  (void)x_bf16;
  (void)qweight;
  (void)scales;
  (void)out_bf16;
  (void)row_max_ord;
  (void)M;
  (void)N;
  (void)K;
#endif
}

static bool tc_gemm_enabled() {
  const char* env = getenv("VLLM_SM86_INT4_TC_GEMM");
  if (!env || !env[0]) {
    return true;
  }
  return !(env[0] == '0' && env[1] == '\0');
}

// 2-rows/warp 128-bit streaming-load (__ldcs) INT4-g128 GEMV for BM in {1, 2, 4, 8}.
// Every 32-col lane chunk [c, c+32) sits inside a single group-128 (g = c >> 7),
// halving K-loop iterations, weight loads, and scale loads vs 64-bit ldcs_u2.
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

    for (int c = lane * 32; c < K; c += 1024) {
      const int qw_off = c >> 3;
      const int g = c >> 7;
      const uint4 q0 = ldcs_u4(qrow0 + qw_off);
      const float s0 = __half2float(__ldg(srow0 + g));
      const uint4 q1 = ldcs_u4(qrow1 + qw_off);
      const float s1 = __half2float(__ldg(srow1 + g));
      const uint32_t qw0[4] = {q0.x, q0.y, q0.z, q0.w};
      const uint32_t qw1[4] = {q1.x, q1.y, q1.z, q1.w};
      float d0[BM] = {0.0f};
      float d1[BM] = {0.0f};

#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float w0[8];
        float w1[8];
        decode8_word(qw0[p], w0);
        decode8_word(qw1[p], w1);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M) {
            const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c + p * 8;
            const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
            dot8_decoded_bf16_pair(w0, w1, ax, d0[m], d1[m]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          acc0[m] = fmaf(d0[m], s0, acc0[m]);
          acc1[m] = fmaf(d1[m], s1, acc1[m]);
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
      // L2-coherent read-check avoids >99.9% of L2 atomic writes across blocks.
      if (a > ldcg_i32(row_max_ord + lane)) {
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

  const bool use_tc = tc_gemm_enabled();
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
    } else if (use_tc) {
      step = rem < 8 ? rem : 8;
      sm86_int4_g128_tc_gemm_4w<HAS_ROW_MAX><<<(N + 63) / 64, 128, 0, st>>>(
          xm, qw, sc, om, rm, step, N, K);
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
      sm86_int4_g128_gemv_2r_cs<8, HAS_ROW_MAX><<<(N + 7) / 8, 128, 0, st>>>(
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
      K <= 0 || (K & 127) != 0 ||
      ((reinterpret_cast<uintptr_t>(qweight) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0)) {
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
      N <= 0 || K <= 0 || (K & 127) != 0 ||
      ((reinterpret_cast<uintptr_t>(qweight) & 15u) != 0) ||
      ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) != 0)) {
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
