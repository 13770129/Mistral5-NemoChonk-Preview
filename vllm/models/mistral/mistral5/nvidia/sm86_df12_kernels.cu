// sm86_df12_kernels.cu
//
// CUDA kernels for DF12 weights: 1-bit sign, 8-bit exponent, 7-bit
// mantissa, with a 16-entry exponent LUT (nibble 15 = sparse-escape
// sentinel). Target: sm_86. This file is compiled standalone into a
// shared library:
//
//   nvcc -O3 -arch=sm_86 -std=c++17 --compiler-options -fPIC -shared
//       -o libsm86_df12.so sm86_df12_kernels.cu
//
// Tensor layout (all row-major):
//   sm_u8[N, K]        sign+mantissa byte per weight
//   exp_nib[N, K/2]    two packed 4-bit exponent-LUT indices per byte
//   exp_lut[16]        exponent table (indices 0..14; 15 = escape)
//   esc_row_ptr[N+1]   CSR row pointers (int32) into the escape arrays
//   esc_col_idx[]      escape column indices (uint16), sorted per row
//   esc_exp_u8[]       true exponent of each escape
//
// Kernels launch 4 warps per CTA; each warp owns one output row. Escape
// lookups only run for 16-column chunks containing at least one nibble
// equal to 15.
//
// Determinism note (W8-5 Track-5): every Exact-ZE / min_p temperature
// division uses IEEE-754 round-to-nearest `__fdiv_rn` (never fast-approx
// `__fdividef`), so `logprobs=False` (this CUDA path) is bit-exact with
// `logprobs=True` (Triton `_exact_ze_target_argmax_kernel`, IEEE `/`) at
// any temperature, at 0.00 ms/rd cost (memory-bound GEMV).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {

__device__ __forceinline__ uint4 ldcs_u4(const void* ptr) {
#if __CUDA_ARCH__ >= 700
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ uint2 ldcs_u2(const void* ptr) {
#if __CUDA_ARCH__ >= 700
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
#else
  return __ldg(reinterpret_cast<const uint2*>(ptr));
#endif
}

// Fast contiguous-window DF12 decode directly into FP32 bits.
// Caller guarantees 0 <= base_exp <= 241 (base_shifted = base_exp << 23),
// so for nib in [0, 14], base_exp + nib <= 255 fits cleanly in bits [30:23].
__device__ __forceinline__ float df12_contig_fast_f32(
    uint32_t sm_b, uint32_t nib, uint32_t base_shifted) {
  const uint32_t bits = ((sm_b & 0x80u) << 24) | ((sm_b & 0x7Fu) << 16) |
                        (base_shifted + (nib << 23));
  return (nib == 15u) ? 0.0f : __uint_as_float(bits);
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
    w[g * 4 + 1] =
        df12_contig_fast_f32((s >> 8) & 0xFFu, (n >> 4) & 0xFu, base_shifted);
    w[g * 4 + 2] =
        df12_contig_fast_f32((s >> 16) & 0xFFu, (n >> 8) & 0xFu, base_shifted);
    w[g * 4 + 3] = df12_contig_fast_f32(s >> 24, (n >> 12) & 0xFu, base_shifted);
  }
}

static bool use_df12_fast_gemv() {
  const char* env = std::getenv("VLLM_SM86_DF12_V2");
  if (!env || env[0] == '\0') {
    return true;
  }
  return !(env[0] == '0' && env[1] == '\0');
}

static bool use_df12_v3_gemv() {
  if (!use_df12_fast_gemv()) {
    return false;
  }
  const char* env = std::getenv("VLLM_SM86_DF12_V3");
  if (!env || env[0] == '\0') {
    return true;
  }
  return !(env[0] == '0' && env[1] == '\0');
}

static bool use_df12_masked_2r() {
  const char* env = std::getenv("VLLM_SM86_DF12_MASKED_2R");
  if (!env || env[0] == '\0') {
    return true;
  }
  const char c = env[0];
  if (c == '0' || c == 'f' || c == 'F' || c == 'n' || c == 'N') {
    return false;
  }
  if ((c == 'o' || c == 'O') && (env[1] == 'f' || env[1] == 'F')) {
    return false;
  }
  return true;
}

// True iff any of the eight 4-bit nibbles in w equals 15 (0xF).
__device__ __forceinline__ bool has_nibble_15(uint32_t w) {
  uint32_t t = w & (w >> 1);
  return ((t & (t >> 2)) & 0x11111111u) != 0u;
}

// Packed 2-weight contiguous-window DF12 -> bf16x2 (uint32_t) decode using
// __byte_perm. Caller guarantees 0 <= base_exp <= 241 and no nibble == 15.
__device__ __forceinline__ uint32_t decode2_bf16x2_noesc(
    uint32_t sm_2bytes_packed, uint32_t nib2_lo, uint32_t base_pair) {
  const uint32_t sign = (sm_2bytes_packed & 0x00800080u) << 8;
  const uint32_t mant = (sm_2bytes_packed & 0x007F007Fu);
  const uint32_t exp_add =
      ((nib2_lo & 0x0Fu) << 7) | ((nib2_lo & 0xF0u) << 19);
  return sign | mant | (base_pair + exp_add);
}

// Escape-safe packed 2-weight decode: zeroes escaped lanes cleanly before
// exponent addition so base_exp == 241 + nib == 15 never overflows into sign.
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
  const uint32_t nw[4] = {nib2.x & 0xFFFFu, nib2.x >> 16,
                          nib2.y & 0xFFFFu, nib2.y >> 16};
  if (!(has_nibble_15(nib2.x) || has_nibble_15(nib2.y))) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      wf[2 * g] = decode2_f32_noesc(
          __byte_perm(sw[g], 0u, 0x4140u), nw[g], base_pair);
      wf[2 * g + 1] = decode2_f32_noesc(
          __byte_perm(sw[g], 0u, 0x4342u), nw[g] >> 8, base_pair);
    }
  } else {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      wf[2 * g] = decode2_f32_esc(
          __byte_perm(sw[g], 0u, 0x4140u), nw[g], base_pair);
      wf[2 * g + 1] = decode2_f32_esc(
          __byte_perm(sw[g], 0u, 0x4342u), nw[g] >> 8, base_pair);
    }
  }
}

// Recombine sign+mantissa byte and exponent into a float (BF16 -> FP32:
// the 16-bit pattern is placed in the high half of the FP32 word).
__device__ __forceinline__ float df12_to_f32(uint8_t sm, uint8_t exp8) {
  uint32_t bits16 = ((static_cast<uint32_t>(sm & 0x80u)) << 8) |
                    (static_cast<uint32_t>(exp8) << 7) |
                    static_cast<uint32_t>(sm & 0x7Fu);
  return __uint_as_float(bits16 << 16);
}

// Same recombination, returned as the raw BF16 bit pattern.
__device__ __forceinline__ uint16_t df12_to_bf16_bits(uint8_t sm,
                                                       uint8_t exp8) {
  return static_cast<uint16_t>(
      ((static_cast<uint32_t>(sm & 0x80u)) << 8) |
      (static_cast<uint32_t>(exp8) << 7) |
      static_cast<uint32_t>(sm & 0x7Fu));
}

// Binary search for col in esc_col[lo, hi); returns the matching exponent.
__device__ __forceinline__ uint8_t lookup_escape(const uint16_t* esc_col,
                                                 const uint8_t* esc_exp,
                                                 int lo, int hi,
                                                 uint16_t col) {
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (esc_col[mid] == col) {
      return esc_exp[mid];
    }
    if (esc_col[mid] < col) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return 0;
}

}  // namespace

// Dequantize N x K DF12 rows into BF16. 128 threads (4 warps) per CTA,
// one warp per row, each lane handles 16 consecutive columns per iteration.
__global__ void sm86_df12_dequant_kernel(
    const uint8_t* sm_u8, const uint8_t* exp_nib,
    const uint8_t* exp_lut, const int32_t* esc_row_ptr,
    const uint16_t* esc_col_idx, const uint8_t* esc_exp_u8,
    uint16_t* out_bf16, int N, int K) {
  __shared__ uint8_t s_lut[16];
  if (threadIdx.x < 16) {
    s_lut[threadIdx.x] = exp_lut[threadIdx.x];
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];

  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);
  uint16_t* out_row = out_bf16 + (int64_t)row * K;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = __ldg(reinterpret_cast<const uint4*>(sm_row + c));
    const uint2 nib2 =
        __ldg(reinterpret_cast<const uint2*>(exp_row + (c >> 1)));

    const bool has_esc = has_nibble_15(nib2.x) || has_nibble_15(nib2.y);

    uint16_t v16[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t sm_b = reinterpret_cast<const uint8_t*>(&sm4)[i];
      const uint32_t nib_word = (i < 8) ? nib2.x : nib2.y;
      const uint8_t nib_byte =
          static_cast<uint8_t>(nib_word >> (8 * ((i >> 1) & 3)));
      const uint8_t nib = (i & 1)
                               ? static_cast<uint8_t>(nib_byte >> 4)
                               : static_cast<uint8_t>(nib_byte & 0xF);
      const uint8_t exp8 =
          (has_esc && nib == 15)
              ? lookup_escape(esc_col_idx, esc_exp_u8, esc_lo, esc_hi,
                              static_cast<uint16_t>(c + i))
              : s_lut[nib];
      v16[i] = df12_to_bf16_bits(sm_b, exp8);
    }

    uint4* out4 = reinterpret_cast<uint4*>(out_row + c);
    out4[0] = make_uint4(
        (uint32_t)v16[0] | ((uint32_t)v16[1] << 16),
        (uint32_t)v16[2] | ((uint32_t)v16[3] << 16),
        (uint32_t)v16[4] | ((uint32_t)v16[5] << 16),
        (uint32_t)v16[6] | ((uint32_t)v16[7] << 16));
    out4[1] = make_uint4(
        (uint32_t)v16[8] | ((uint32_t)v16[9] << 16),
        (uint32_t)v16[10] | ((uint32_t)v16[11] << 16),
        (uint32_t)v16[12] | ((uint32_t)v16[13] << 16),
        (uint32_t)v16[14] | ((uint32_t)v16[15] << 16));
  }
}

// Contiguous-window fast path: the top-15 exponents form a run
// [base_exp, base_exp+15), so nibble->exponent is a single add and no
// shared LUT or in-loop escape search is needed. Escape columns are
// patched after the main loop.
__global__ void __launch_bounds__(128) sm86_df12_dequant_kernel_contig(
    const uint8_t* __restrict__ sm_u8, const uint8_t* __restrict__ exp_nib,
    const uint8_t* __restrict__ exp_lut, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8, uint16_t* __restrict__ out_bf16,
    int N, int K, int base_exp) {
  (void)exp_lut;
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];

  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);
  uint16_t* out_row = out_bf16 + (int64_t)row * K;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
    uint4 o0, o1;
    if (!(has_nibble_15(nib2.x) || has_nibble_15(nib2.y))) {
      o0.x = decode2_bf16x2_noesc(
          __byte_perm(sm4.x, 0u, 0x4140u), nib2.x, base_pair);
      o0.y = decode2_bf16x2_noesc(
          __byte_perm(sm4.x, 0u, 0x4342u), nib2.x >> 8, base_pair);
      o0.z = decode2_bf16x2_noesc(
          __byte_perm(sm4.y, 0u, 0x4140u), nib2.x >> 16, base_pair);
      o0.w = decode2_bf16x2_noesc(
          __byte_perm(sm4.y, 0u, 0x4342u), nib2.x >> 24, base_pair);
      o1.x = decode2_bf16x2_noesc(
          __byte_perm(sm4.z, 0u, 0x4140u), nib2.y, base_pair);
      o1.y = decode2_bf16x2_noesc(
          __byte_perm(sm4.z, 0u, 0x4342u), nib2.y >> 8, base_pair);
      o1.z = decode2_bf16x2_noesc(
          __byte_perm(sm4.w, 0u, 0x4140u), nib2.y >> 16, base_pair);
      o1.w = decode2_bf16x2_noesc(
          __byte_perm(sm4.w, 0u, 0x4342u), nib2.y >> 24, base_pair);
    } else {
      o0.x = decode2_bf16x2_esc(
          __byte_perm(sm4.x, 0u, 0x4140u), nib2.x, base_pair);
      o0.y = decode2_bf16x2_esc(
          __byte_perm(sm4.x, 0u, 0x4342u), nib2.x >> 8, base_pair);
      o0.z = decode2_bf16x2_esc(
          __byte_perm(sm4.y, 0u, 0x4140u), nib2.x >> 16, base_pair);
      o0.w = decode2_bf16x2_esc(
          __byte_perm(sm4.y, 0u, 0x4342u), nib2.x >> 24, base_pair);
      o1.x = decode2_bf16x2_esc(
          __byte_perm(sm4.z, 0u, 0x4140u), nib2.y, base_pair);
      o1.y = decode2_bf16x2_esc(
          __byte_perm(sm4.z, 0u, 0x4342u), nib2.y >> 8, base_pair);
      o1.z = decode2_bf16x2_esc(
          __byte_perm(sm4.w, 0u, 0x4140u), nib2.y >> 16, base_pair);
      o1.w = decode2_bf16x2_esc(
          __byte_perm(sm4.w, 0u, 0x4342u), nib2.y >> 24, base_pair);
    }
    uint4* out4 = reinterpret_cast<uint4*>(out_row + c);
    out4[0] = o0;
    out4[1] = o1;
  }
  __syncwarp();

  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    out_row[col] = df12_to_bf16_bits(sm_row[col], esc_exp_u8[e]);
  }
}

// GEMV: out[m, row] = sum_c x[m, c] * W[row, c], m in [0, M), with W in
// DF12 format. One warp per output row; BM output rows are processed per
// block row. Escape lookups are skipped unless a chunk contains a nibble
// equal to 15; the m < M guards allow the caller to launch BM > M for the
// last (partial) tile.
template <int BM>
__global__ void sm86_df12_gemv_kernel(
    const __nv_bfloat16* x_bf16, const uint8_t* sm_u8,
    const uint8_t* exp_nib, const uint8_t* exp_lut,
    const int32_t* esc_row_ptr, const uint16_t* esc_col_idx,
    const uint8_t* esc_exp_u8, __nv_bfloat16* out_bf16, int M, int N,
    int K) {
  __shared__ uint8_t s_lut[16];
  if (threadIdx.x < 16) {
    s_lut[threadIdx.x] = exp_lut[threadIdx.x];
  }
  __syncthreads();

  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];

  float acc[BM] = {0.0f};

  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = __ldg(reinterpret_cast<const uint4*>(sm_row + c));
    const uint2 nib2 =
        __ldg(reinterpret_cast<const uint2*>(exp_row + (c >> 1)));

    const bool has_esc = has_nibble_15(nib2.x) || has_nibble_15(nib2.y);

    float wf[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t sm_b = reinterpret_cast<const uint8_t*>(&sm4)[i];
      const uint32_t nib_word = (i < 8) ? nib2.x : nib2.y;
      const uint8_t nib_byte =
          static_cast<uint8_t>(nib_word >> (8 * ((i >> 1) & 3)));
      const uint8_t nib = (i & 1)
                               ? static_cast<uint8_t>(nib_byte >> 4)
                               : static_cast<uint8_t>(nib_byte & 0xF);
      const uint8_t exp8 =
          (has_esc && nib == 15)
              ? lookup_escape(esc_col_idx, esc_exp_u8, esc_lo, esc_hi,
                              static_cast<uint16_t>(c + i))
              : s_lut[nib];
      wf[i] = df12_to_f32(sm_b, exp8);
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint16_t* ax16 = reinterpret_cast<const uint16_t*>(&ax);
        const uint16_t* ay16 = reinterpret_cast<const uint16_t*>(&ay);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[m] += wf[i] * __uint_as_float((uint32_t)ax16[i] << 16);
          acc[m] += wf[8 + i] * __uint_as_float((uint32_t)ay16[i] << 16);
        }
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// Contiguous-window fast path for GEMV: same geometry and accumulation
// order as the LUT kernel, but exponent decoding is a single add; escape
// columns are applied after the main K loop and before the warp
// reduction so each lane's escaped columns feed its partial sum.
template <int BM>
__global__ void sm86_df12_gemv_kernel_contig(
    const __nv_bfloat16* x_bf16, const uint8_t* sm_u8,
    const uint8_t* exp_nib, const uint8_t* exp_lut,
    const int32_t* esc_row_ptr, const uint16_t* esc_col_idx,
    const uint8_t* esc_exp_u8, __nv_bfloat16* out_bf16, int M, int N,
    int K, int base_exp) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];

  float acc[BM] = {0.0f};

  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = __ldg(reinterpret_cast<const uint4*>(sm_row + c));
    const uint2 nib2 =
        __ldg(reinterpret_cast<const uint2*>(exp_row + (c >> 1)));

    uint16_t wb[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t sm_b = reinterpret_cast<const uint8_t*>(&sm4)[i];
      const uint32_t nib_word = (i < 8) ? nib2.x : nib2.y;
      const uint8_t nib_byte =
          static_cast<uint8_t>(nib_word >> (8 * ((i >> 1) & 3)));
      const uint8_t nib = (i & 1)
                               ? static_cast<uint8_t>(nib_byte >> 4)
                               : static_cast<uint8_t>(nib_byte & 0xF);
      const uint8_t exp8 = static_cast<uint8_t>(base_exp + nib);
      wb[i] = (nib == 15) ? 0 : df12_to_bf16_bits(sm_b, exp8);
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay =
            __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint16_t* ax16 = reinterpret_cast<const uint16_t*>(&ax);
        const uint16_t* ay16 = reinterpret_cast<const uint16_t*>(&ay);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[m] += __uint_as_float((uint32_t)wb[i] << 16) *
                    __uint_as_float((uint32_t)ax16[i] << 16);
          acc[m] += __uint_as_float((uint32_t)wb[8 + i] << 16) *
                    __uint_as_float((uint32_t)ay16[i] << 16);
        }
      }
    }
  }

  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<
                              const uint16_t*>(xp))
                          << 16);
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// Fast 1-row/warp streaming-load (__ldcs) contiguous-window GEMV.
// Bit-for-bit identical FMA order to sm86_df12_gemv_kernel_contig; keeps x
// resident in L1/L2 while streaming weights evict-first and pre-decoding into
// FP32 registers once across all BM tokens.
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_1r_cs(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_shifted = static_cast<uint32_t>(base_exp) << 23;

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];

  float acc[BM] = {0.0f};

  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));

    float wf[16];
    decode16_contig_f32(sm4, nib2, base_shifted, wf);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc[m] += wf[2 * i] * f0.x;
          acc[m] += wf[8 + 2 * i] * f1.x;
          acc[m] += wf[2 * i + 1] * f0.y;
          acc[m] += wf[8 + 2 * i + 1] * f1.y;
        }
      }
    }
  }

  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                          << 16);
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// Fast 2-rows/warp streaming-load (__ldcs) contiguous-window GEMV for large N
// (N >= 1536, BM <= 8): halves x_bf16 loads and doubles per-warp weight MLP
// with zero spills and bit-identical accumulation order.
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_2r_cs(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  const int warp = threadIdx.x >> 5;
  const int row0 = (blockIdx.x * 4 + warp) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);
  const int lane = threadIdx.x & 31;
  const uint32_t base_shifted = static_cast<uint32_t>(base_exp) << 23;

  float acc0[BM] = {0.0f};
  float acc1[BM] = {0.0f};

  const uint8_t* sm0 = sm_u8 + (int64_t)row0 * K;
  const uint8_t* ex0 = exp_nib + (int64_t)row0 * (K >> 1);
  const uint8_t* sm1 = has1 ? (sm_u8 + (int64_t)row1 * K) : sm0;
  const uint8_t* ex1 = has1 ? (exp_nib + (int64_t)row1 * (K >> 1)) : ex0;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 s0 = ldcs_u4(sm0 + c);
    const uint2 n0 = ldcs_u2(ex0 + (c >> 1));
    const uint4 s1 = ldcs_u4(sm1 + c);
    const uint2 n1 = ldcs_u2(ex1 + (c >> 1));

    float w0[16];
    float w1[16];
    decode16_contig_f32(s0, n0, base_shifted, w0);
    decode16_contig_f32(s1, n1, base_shifted, w1);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc0[m] += w0[2 * i] * f0.x;
          acc0[m] += w0[8 + 2 * i] * f1.x;
          acc0[m] += w0[2 * i + 1] * f0.y;
          acc0[m] += w0[8 + 2 * i + 1] * f1.y;
          acc1[m] += w1[2 * i] * f0.x;
          acc1[m] += w1[8 + 2 * i] * f1.x;
          acc1[m] += w1[2 * i + 1] * f0.y;
          acc1[m] += w1[8 + 2 * i + 1] * f1.y;
        }
      }
    }
  }

  const int esc0_lo = esc_row_ptr[row0];
  const int esc0_hi = esc_row_ptr[row0 + 1];
  for (int e = esc0_lo + lane; e < esc0_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc0[m] += w * __uint_as_float(
                           (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                           << 16);
      }
    }
  }
  if (has1) {
    const int esc1_lo = esc_row_ptr[row1];
    const int esc1_hi = esc_row_ptr[row1 + 1];
    for (int e = esc1_lo + lane; e < esc1_hi; e += 32) {
      const int col = esc_col_idx[e];
      const float w = df12_to_f32(__ldg(sm1 + col), esc_exp_u8[e]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
          acc1[m] += w * __uint_as_float(
                             (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                             << 16);
        }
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row0] = __float2bfloat16(acc0[m]);
        if (has1) {
          out_bf16[(int64_t)m * N + row1] = __float2bfloat16(acc1[m]);
        }
      }
    }
  }
}

// V3 2-rows/warp (__byte_perm + zero-escape fast path) sharing each x_row
// load and BF16->FP32 conversion across row0/row1 (0 spills, 2x weight MLP,
// bit-for-bit identical FMA order). Dispatched for BM=4 (N >= 65536) and
// BM=8 (N >= 1536 with M >= 6, N >= 32768, or K <= 1536).
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_v3_2r(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  float acc0[BM] = {0.0f};
  float acc1[BM] = {0.0f};
  const uint8_t* sm0 = sm_u8 + (int64_t)row0 * K;
  const uint8_t* ex0 = exp_nib + (int64_t)row0 * (K >> 1);
  const uint8_t* sm1 = has1 ? (sm_u8 + (int64_t)row1 * K) : sm0;
  const uint8_t* ex1 = has1 ? (exp_nib + (int64_t)row1 * (K >> 1)) : ex0;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 s0 = ldcs_u4(sm0 + c);
    const uint2 n0 = ldcs_u2(ex0 + (c >> 1));
    const uint4 s1 = ldcs_u4(sm1 + c);
    const uint2 n1 = ldcs_u2(ex1 + (c >> 1));

    float2 wf0[8];
    float2 wf1[8];
    decode16_contig_f32_v3(s0, n0, base_pair, wf0);
    decode16_contig_f32_v3(s1, n1, base_pair, wf1);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc0[m] += wf0[i].x * f0.x;
          acc0[m] += wf0[4 + i].x * f1.x;
          acc0[m] += wf0[i].y * f0.y;
          acc0[m] += wf0[4 + i].y * f1.y;
          acc1[m] += wf1[i].x * f0.x;
          acc1[m] += wf1[4 + i].x * f1.x;
          acc1[m] += wf1[i].y * f0.y;
          acc1[m] += wf1[4 + i].y * f1.y;
        }
      }
    }
  }

  const int esc0_lo = esc_row_ptr[row0];
  const int esc0_hi = esc_row_ptr[row0 + 1];
  for (int e = esc0_lo + lane; e < esc0_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc0[m] += w * __uint_as_float(
                           (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                           << 16);
      }
    }
  }
  if (has1) {
    const int esc1_lo = esc_row_ptr[row1];
    const int esc1_hi = esc_row_ptr[row1 + 1];
    for (int e = esc1_lo + lane; e < esc1_hi; e += 32) {
      const int col = esc_col_idx[e];
      const float w = df12_to_f32(__ldg(sm1 + col), esc_exp_u8[e]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
          acc1[m] += w * __uint_as_float(
                             (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                             << 16);
        }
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row0] = __float2bfloat16(acc0[m]);
        if (has1) {
          out_bf16[(int64_t)m * N + row1] = __float2bfloat16(acc1[m]);
        }
      }
    }
  }
}

// V3 1-row/warp (__byte_perm + zero-escape fast path, 38-48 regs, 0 spills).
// Bit-for-bit identical FMA accumulation order to sm86_df12_gemv_kernel_contig.
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_v3_1r(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  float acc[BM] = {0.0f};
  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
    float2 wf[8];
    decode16_contig_f32_v3(sm4, nib2, base_pair, wf);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc[m] += wf[i].x * f0.x;
          acc[m] += wf[4 + i].x * f1.x;
          acc[m] += wf[i].y * f0.y;
          acc[m] += wf[4 + i].y * f1.y;
        }
      }
    }
  }

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];
  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                          << 16);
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

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// V3 half-warp (16 lanes/row, 8 rows/CTA) for short K (K <= 1024, K % 256 == 0,
// e.g. latent up_proj K=768): 100% lane utilization across 3 full K-iterations
// instead of 50% dead lanes on iteration 2 of a 32-lane warp.
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_v3_hw(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 4);
  if (row >= N) {
    return;
  }
  const int lane = threadIdx.x & 15;
  const unsigned hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  float acc[BM] = {0.0f};
  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 256) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
    float2 wf[8];
    decode16_contig_f32_v3(sm4, nib2, base_pair, wf);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc[m] += wf[i].x * f0.x;
          acc[m] += wf[4 + i].x * f1.x;
          acc[m] += wf[i].y * f0.y;
          acc[m] += wf[4 + i].y * f1.y;
        }
      }
    }
  }

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];
  for (int e = esc_lo + lane; e < esc_hi; e += 16) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                          << 16);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      acc[m] += __shfl_down_sync(hw_mask, acc[m], off, 16);
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] = __float2bfloat16(acc[m]);
      }
    }
  }
}

// V3 2-warps/row (64 lanes/row, 2 rows/CTA) for narrow-N, wide-K matrices
// (N <= 1024, K >= 2048, e.g. latent down_proj [768 x 3072]): doubles CTA grid
// across 82 SMs and halves K-loop iterations with exact FP32 partial reduction.
// Safe for odd N: all 128 threads always reach __syncthreads().
template <int BM>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_v3_2wpr(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int M, int N, int K, int base_exp) {
  __shared__ float s_red[2][BM];
  const int local_row = threadIdx.x >> 6;
  const int sub_warp = (threadIdx.x >> 5) & 1;
  const int row = blockIdx.x * 2 + local_row;
  const int lane = threadIdx.x & 31;
  const int tid64 = threadIdx.x & 63;

  float acc[BM] = {0.0f};
  if (row < N) {
    const uint32_t base_pair =
        (static_cast<uint32_t>(base_exp) << 7) |
        (static_cast<uint32_t>(base_exp) << 23);
    const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
    const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

    for (int c = tid64 * 16; c < K; c += 1024) {
      const uint4 sm4 = ldcs_u4(sm_row + c);
      const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
      float2 wf[8];
      decode16_contig_f32_v3(sm4, nib2, base_pair, wf);

#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
          const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
          const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
          const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                  ay.x, ay.y, ay.z, ay.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f0 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
            const float2 f1 = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
            acc[m] += wf[i].x * f0.x;
            acc[m] += wf[4 + i].x * f1.x;
            acc[m] += wf[i].y * f0.y;
            acc[m] += wf[4 + i].y * f1.y;
          }
        }
      }
    }

    const int esc_lo = esc_row_ptr[row];
    const int esc_hi = esc_row_ptr[row + 1];
    for (int e = esc_lo + tid64; e < esc_hi; e += 64) {
      const int col = esc_col_idx[e];
      const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
          acc[m] += w * __uint_as_float(
                            (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                            << 16);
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
    if (lane == 0 && sub_warp == 1) {
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        s_red[local_row][m] = acc[m];
      }
    }
  }
  __syncthreads();
  if (row < N && lane == 0 && sub_warp == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M) {
        out_bf16[(int64_t)m * N + row] =
            __float2bfloat16(acc[m] + s_red[local_row][m]);
      }
    }
  }
}

template <int BM>
static int launch_gemv_tile(cudaStream_t st, int grid,
                            const __nv_bfloat16* x, const uint8_t* sm,
                            const uint8_t* nib, const uint8_t* lut,
                            const int32_t* esc_ptr,
                            const uint16_t* esc_col,
                            const uint8_t* esc_exp,
                            __nv_bfloat16* out, int M, int N, int K,
                            int exp_base) {
  if (exp_base >= 0) {
    if (use_df12_v3_gemv()) {
      if (N <= 1024 && K >= 2048) {
        const int grid_2wpr = (N + 1) / 2;
        sm86_df12_gemv_kernel_contig_v3_2wpr<BM><<<grid_2wpr, 128, 0, st>>>(
            x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
      }
      if (K <= 1024 && (K & 255) == 0) {
        const int grid_hw = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_hw<BM><<<grid_hw, 128, 0, st>>>(
            x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
      }
      if constexpr (BM <= 2) {
        sm86_df12_gemv_kernel_contig_v3_1r<BM><<<grid, 128, 0, st>>>(
            x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
        return cudaGetLastError() == cudaSuccess ? 0 : -2;
      } else if constexpr (BM == 4) {
        if (N >= 65536) {
          const int grid2 = (N + 7) / 8;
          sm86_df12_gemv_kernel_contig_v3_2r<4><<<grid2, 128, 0, st>>>(
              x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
          return cudaGetLastError() == cudaSuccess ? 0 : -2;
        }
        sm86_df12_gemv_kernel_contig_v3_1r<4><<<grid, 128, 0, st>>>(
            x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
      } else {
        if (N >= 1536 && (M >= 6 || N >= 32768 || K <= 1536)) {
          const int grid2 = (N + 7) / 8;
          sm86_df12_gemv_kernel_contig_v3_2r<BM><<<grid2, 128, 0, st>>>(
              x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
          return cudaGetLastError() == cudaSuccess ? 0 : -2;
        }
        sm86_df12_gemv_kernel_contig_v3_1r<BM><<<grid, 128, 0, st>>>(
            x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
      }
    } else if (use_df12_fast_gemv()) {
      if constexpr (BM <= 8) {
        if (N >= 1536) {
          const int grid2 = (N + 7) / 8;
          sm86_df12_gemv_kernel_contig_2r_cs<BM><<<grid2, 128, 0, st>>>(
              x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
          return cudaGetLastError() == cudaSuccess ? 0 : -2;
        }
      }
      sm86_df12_gemv_kernel_contig_1r_cs<BM><<<grid, 128, 0, st>>>(
          x, sm, nib, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
    } else {
      sm86_df12_gemv_kernel_contig<BM><<<grid, 128, 0, st>>>(
          x, sm, nib, lut, esc_ptr, esc_col, esc_exp, out, M, N, K, exp_base);
    }
  } else {
    sm86_df12_gemv_kernel<BM><<<grid, 128, 0, st>>>(
        x, sm, nib, lut, esc_ptr, esc_col, esc_exp, out, M, N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

// C wrapper for sm86_df12_dequant_kernel.
// Returns 0 on success, -1 on invalid arguments, -2 on a CUDA launch error.
extern "C" int sm86_df12_dequant(
    const void* sm_u8, const void* exp_nib, const void* exp_lut,
    const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, void* out_bf16, int N, int K, int exp_base,
    void* stream) {
  if (!sm_u8 || !exp_nib || !exp_lut || !esc_row_ptr || !esc_col_idx ||
      !esc_exp_u8 || !out_bf16 || N <= 0 || K <= 0 || (K & 15) != 0 ||
      exp_base < -1 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (exp_base >= 0) {
    sm86_df12_dequant_kernel_contig<<<(N + 3) / 4, 128, 0, st>>>(
        static_cast<const uint8_t*>(sm_u8),
        static_cast<const uint8_t*>(exp_nib),
        static_cast<const uint8_t*>(exp_lut),
        static_cast<const int32_t*>(esc_row_ptr),
        static_cast<const uint16_t*>(esc_col_idx),
        static_cast<const uint8_t*>(esc_exp_u8),
        static_cast<uint16_t*>(out_bf16), N, K, exp_base);
  } else {
    sm86_df12_dequant_kernel<<<(N + 3) / 4, 128, 0, st>>>(
        static_cast<const uint8_t*>(sm_u8),
        static_cast<const uint8_t*>(exp_nib),
        static_cast<const uint8_t*>(exp_lut),
        static_cast<const int32_t*>(esc_row_ptr),
        static_cast<const uint16_t*>(esc_col_idx),
        static_cast<const uint8_t*>(esc_exp_u8),
        static_cast<uint16_t*>(out_bf16), N, K);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

// C wrapper for sm86_df12_gemv_kernel. Processes M in tiles whose height
// is the largest of {1, 2, 4, 8} not exceeding the remaining rows, so the
// last tile may run with BM > M (guarded by the m < M checks in the
// kernel).
extern "C" int sm86_df12_gemv(
    const void* x_bf16, const void* sm_u8, const void* exp_nib,
    const void* exp_lut, const void* esc_row_ptr, const void* esc_col_idx,
    const void* esc_exp_u8, void* out_bf16, int M, int N, int K,
    int exp_base, void* stream) {
  if (!x_bf16 || !sm_u8 || !exp_nib || !exp_lut || !esc_row_ptr ||
      !esc_col_idx || !esc_exp_u8 || !out_bf16 || M <= 0 || N <= 0 ||
      K <= 0 || (K & 15) != 0 || exp_base < -1 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int grid = (N + 3) / 4;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
  __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);
  const uint8_t* sm = static_cast<const uint8_t*>(sm_u8);
  const uint8_t* nib = static_cast<const uint8_t*>(exp_nib);
  const uint8_t* lut = static_cast<const uint8_t*>(exp_lut);
  const int32_t* esc_ptr = static_cast<const int32_t*>(esc_row_ptr);
  const uint16_t* esc_col = static_cast<const uint16_t*>(esc_col_idx);
  const uint8_t* esc_exp = static_cast<const uint8_t*>(esc_exp_u8);

  int base = 0;
  while (base < M) {
    const int rem = M - base;
    int BM = 8;
    if (rem == 1) {
      BM = 1;
    } else if (rem == 2) {
      BM = 2;
    } else if (rem <= 4) {
      BM = 4;
    }
    const int tile = (rem < 8) ? rem : 8;
    const __nv_bfloat16* xt = x + (int64_t)base * K;
    __nv_bfloat16* ot = out + (int64_t)base * N;

    int rc;
    if (BM == 1) {
      rc = launch_gemv_tile<1>(st, grid, xt, sm, nib, lut, esc_ptr,
                                esc_col, esc_exp, ot, tile, N, K,
                                exp_base);
    } else if (BM == 2) {
      rc = launch_gemv_tile<2>(st, grid, xt, sm, nib, lut, esc_ptr,
                                esc_col, esc_exp, ot, tile, N, K,
                                exp_base);
    } else if (BM == 4) {
      rc = launch_gemv_tile<4>(st, grid, xt, sm, nib, lut, esc_ptr,
                                esc_col, esc_exp, ot, tile, N, K,
                                exp_base);
    } else {
      rc = launch_gemv_tile<8>(st, grid, xt, sm, nib, lut, esc_ptr,
                                esc_col, esc_exp, ot, tile, N, K,
                                exp_base);
    }
    if (rc != 0) {
      return rc;
    }
    base += tile;
  }
  return 0;
}

// ============================================================================
// W10-17: Fused SplitDF12LMHead V2 kernels (bit-exact to legacy Triton path)
// ============================================================================

static constexpr int32_t kOrderedNegInf = static_cast<int32_t>(0x807FFFFFu);

__device__ __forceinline__ int32_t float_to_ordered_int(float f) {
  if (f == 0.0f) {
    f = 0.0f;
  }
  int32_t i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int32_t ord) {
  int32_t i = (ord >= 0) ? ord : (ord ^ 0x7FFFFFFF);
  return __int_as_float(i);
}

__device__ __forceinline__ uint32_t float_to_uord(float f) {
  return static_cast<uint32_t>(float_to_ordered_int(f)) ^ 0x80000000u;
}

__device__ __forceinline__ float uord_to_float(uint32_t uord) {
  return ordered_int_to_float(static_cast<int32_t>(uord ^ 0x80000000u));
}

__device__ __forceinline__ uint64_t pack_score_tok_key(float score,
                                                       uint32_t tok) {
  if (score != score) {
    score = -INFINITY;
  }
  return (static_cast<uint64_t>(float_to_uord(score)) << 32) |
         static_cast<uint64_t>(0xFFFFFFFFu - tok);
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
  return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = murmur3_rotl32(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = murmur3_rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_hash32(int64_t seed, int64_t pos,
                                                   uint32_t offset) {
  uint32_t h = 0u;
  h = murmur3_mix(
      h, static_cast<uint32_t>(static_cast<uint64_t>(seed) & 0xFFFFFFFFULL));
  h = murmur3_mix(h, static_cast<uint32_t>(
                         (static_cast<uint64_t>(seed) >> 32) & 0xFFFFFFFFULL));
  h = murmur3_mix(
      h, static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xFFFFFFFFULL));
  h = murmur3_mix(h, offset);
  return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ float murmur3_uniform32(int64_t seed, int64_t pos,
                                                   uint32_t offset) {
  const uint32_t r = murmur3_hash32(seed, pos, offset);
  const float hi16 = static_cast<float>(static_cast<int32_t>(r >> 16));
  const float lo16 = static_cast<float>(static_cast<int32_t>(r & 0xFFFFu));
  return hi16 * 1.52587890625e-05f +
         (lo16 + 0.5f) * 2.3283064365386963e-10f;
}

__device__ __forceinline__ float log1p_neg_stable(float v) {
  float p = 1.0f / 8.0f;
  p = (1.0f / 7.0f) + v * p;
  p = (1.0f / 6.0f) + v * p;
  p = (1.0f / 5.0f) + v * p;
  p = (1.0f / 4.0f) + v * p;
  p = (1.0f / 3.0f) + v * p;
  p = (1.0f / 2.0f) + v * p;
  p = 1.0f + v * p;
  const float series = -v * p;
  const float direct = logf(fmaxf(1.0f - v, 5.960464477539063e-08f));
  return (v < 0.25f) ? series : direct;
}

__device__ __forceinline__ float murmur3_gumbel32(int64_t seed, int64_t pos,
                                                  uint32_t offset) {
  const float u = murmur3_uniform32(seed, pos, offset);
  return -logf(-log1p_neg_stable(u));
}

// Pack all SplitDF12LMHead inputs into contiguous byte buffer + initialize
// GPU0/GPU1 row_max_i32 and best_key_u64 accumulators in a single launch.
__global__ void __launch_bounds__(256) sm86_split_pack_inputs_kernel(
    const float* __restrict__ temp_src, int temp_len,
    const int64_t* __restrict__ seeds_src, int seeds_len,
    const float* __restrict__ minp_src, int minp_len,
    const void* __restrict__ exp_src, int exp_is_i64,
    const void* __restrict__ pos_src, int pos_is_i64,
    const __nv_bfloat16* __restrict__ hidden_src, int M, int K,
    uint8_t* __restrict__ in_buf, int off_temp, int off_seeds, int off_minp,
    int off_exp, int off_pos, int off_rm_init, int off_key_init,
    int off_hidden, int32_t* __restrict__ row_max0_i32,
    uint64_t* __restrict__ best_key0_u64) {
  const int tid = threadIdx.x;
  float* temp_dst = reinterpret_cast<float*>(in_buf + off_temp);
  int64_t* seeds_dst = reinterpret_cast<int64_t*>(in_buf + off_seeds);
  float* minp_dst = reinterpret_cast<float*>(in_buf + off_minp);
  int32_t* exp_dst = reinterpret_cast<int32_t*>(in_buf + off_exp);
  int32_t* pos_dst = reinterpret_cast<int32_t*>(in_buf + off_pos);
  int32_t* rm_init_dst = reinterpret_cast<int32_t*>(in_buf + off_rm_init);
  uint64_t* key_init_dst = reinterpret_cast<uint64_t*>(in_buf + off_key_init);

  for (int i = tid; i < temp_len; i += blockDim.x) {
    temp_dst[i] = temp_src[i];
  }
  for (int i = tid; i < seeds_len; i += blockDim.x) {
    seeds_dst[i] = seeds_src[i];
  }
  if (minp_src && minp_len > 0) {
    for (int i = tid; i < minp_len; i += blockDim.x) {
      minp_dst[i] = minp_src[i];
    }
  }
  for (int i = tid; i < M; i += blockDim.x) {
    exp_dst[i] = exp_is_i64
                     ? static_cast<int32_t>(
                           static_cast<const int64_t*>(exp_src)[i])
                     : static_cast<const int32_t*>(exp_src)[i];
    pos_dst[i] = pos_is_i64
                     ? static_cast<int32_t>(
                           static_cast<const int64_t*>(pos_src)[i])
                     : static_cast<const int32_t*>(pos_src)[i];
    rm_init_dst[i] = kOrderedNegInf;
    key_init_dst[i] = 0ULL;
    if (row_max0_i32) {
      row_max0_i32[i] = kOrderedNegInf;
    }
    if (best_key0_u64) {
      best_key0_u64[i] = 0ULL;
    }
  }

  const int total_elems = M * K;
  const uintptr_t src_addr = reinterpret_cast<uintptr_t>(hidden_src);
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(in_buf + off_hidden);
  if (((src_addr | dst_addr) & 15u) == 0u && (total_elems & 7) == 0) {
    const uint4* h_src4 = reinterpret_cast<const uint4*>(hidden_src);
    uint4* h_dst4 = reinterpret_cast<uint4*>(in_buf + off_hidden);
    const int n4 = total_elems >> 3;
    for (int i = tid; i < n4; i += blockDim.x) {
      h_dst4[i] = h_src4[i];
    }
  } else {
    const uint16_t* h_src2 = reinterpret_cast<const uint16_t*>(hidden_src);
    uint16_t* h_dst2 = reinterpret_cast<uint16_t*>(in_buf + off_hidden);
    for (int i = tid; i < total_elems; i += blockDim.x) {
      h_dst2[i] = h_src2[i];
    }
  }
}

// Fused DF12 V3 GEMV + ordered-int32 row_max (0 smem, 0 barriers; writes BF16
// logits AND updates row_max_i32 bit-exactly to _row_max_partial/_reduce).
// When HAS_MASK=true, warps whose vocab row is masked out across all M active
// rows exit before loading any DF12 weights, and inner loops/epilogue skip
// masked m slots.
template <int BM, bool HAS_MASK = false>
__global__ void __launch_bounds__(128) sm86_df12_gemv_kernel_contig_v3_rowmax(
    const __nv_bfloat16* __restrict__ x_bf16, const uint8_t* __restrict__ sm_u8,
    const uint8_t* __restrict__ exp_nib, const int32_t* __restrict__ esc_row_ptr,
    const uint16_t* __restrict__ esc_col_idx,
    const uint8_t* __restrict__ esc_exp_u8,
    __nv_bfloat16* __restrict__ out_bf16, int32_t* __restrict__ row_max_i32,
    int M, int N, int K, int base_exp,
    const int32_t* __restrict__ mask_words = nullptr, int mask_stride = 0) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  uint32_t active_mask = 0xFFFFFFFFu;
  if constexpr (HAS_MASK) {
    active_mask = 0u;
    const int w_idx = row >> 5;
    if (w_idx < mask_stride) {
      const uint32_t bit = 1u << (row & 31);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint32_t w = static_cast<uint32_t>(
              __ldg(&mask_words[(int64_t)m * mask_stride + w_idx]));
          if (w & bit) {
            active_mask |= (1u << m);
          }
        }
      }
    }
    if (active_mask == 0u) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  float acc[BM] = {0.0f};
  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
    float2 wf[8];
    decode16_contig_f32_v3(sm4, nib2, base_pair, wf);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_mask >> m) & 1u))) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc[m] += wf[i].x * f0.x;
          acc[m] += wf[4 + i].x * f1.x;
          acc[m] += wf[i].y * f0.y;
          acc[m] += wf[4 + i].y * f1.y;
        }
      }
    }
  }

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];
  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_mask >> m) & 1u))) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                          << 16);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_mask >> m) & 1u)) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_mask >> m) & 1u))) {
        const __nv_bfloat16 bf = __float2bfloat16(acc[m]);
        out_bf16[(int64_t)m * N + row] = bf;
        const float vf = __bfloat162float(bf);
        if (vf == vf) {
          const int32_t ord = float_to_ordered_int(vf);
          if (ord > __ldcg(&row_max_i32[m])) {
            atomicMax(&row_max_i32[m], ord);
          }
        }
      }
    }
  }
}

// Fused DF12 V3 GEMV + exact-ZE Murmur3 Gumbel argmax (0 smem, 0 barriers,
// ZERO logits HBM write, ZERO post-GEMV Triton launches). Bit-exact to
// df12_gemv + _exact_ze_target_argmax_kernel + _reduce_half_best_kernel for
// has_min_p=False, use_fp64=False (both unconstrained and grammar-masked when
// HAS_MASK=true).
template <int BM, bool HAS_MASK = false>
__global__ void __launch_bounds__(128)
    sm86_df12_gemv_kernel_contig_v3_ze_argmax(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint8_t* __restrict__ sm_u8, const uint8_t* __restrict__ exp_nib,
        const int32_t* __restrict__ esc_row_ptr,
        const uint16_t* __restrict__ esc_col_idx,
        const uint8_t* __restrict__ esc_exp_u8,
        const int32_t* __restrict__ exp_idx,
        const float* __restrict__ temp_ptr,
        const int64_t* __restrict__ seeds_ptr,
        const int32_t* __restrict__ pos_ptr,
        uint64_t* __restrict__ best_key_u64, int M, int N, int K, int base_exp,
        uint32_t vocab_offset,
        const int32_t* __restrict__ mask_words = nullptr,
        int mask_stride = 0) {
  const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (row >= N) {
    return;
  }
  uint32_t active_mask = 0xFFFFFFFFu;
  if constexpr (HAS_MASK) {
    active_mask = 0u;
    const int w_idx = row >> 5;
    if (w_idx < mask_stride) {
      const uint32_t bit = 1u << (row & 31);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint32_t w = static_cast<uint32_t>(
              __ldg(&mask_words[(int64_t)m * mask_stride + w_idx]));
          if (w & bit) {
            active_mask |= (1u << m);
          }
        }
      }
    }
    if (active_mask == 0u) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  float acc[BM] = {0.0f};
  const uint8_t* sm_row = sm_u8 + (int64_t)row * K;
  const uint8_t* exp_row = exp_nib + (int64_t)row * (K >> 1);

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 sm4 = ldcs_u4(sm_row + c);
    const uint2 nib2 = ldcs_u2(exp_row + (c >> 1));
    float2 wf[8];
    decode16_contig_f32_v3(sm4, nib2, base_pair, wf);

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_mask >> m) & 1u))) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          acc[m] += wf[i].x * f0.x;
          acc[m] += wf[4 + i].x * f1.x;
          acc[m] += wf[i].y * f0.y;
          acc[m] += wf[4 + i].y * f1.y;
        }
      }
    }
  }

  const int esc_lo = esc_row_ptr[row];
  const int esc_hi = esc_row_ptr[row + 1];
  for (int e = esc_lo + lane; e < esc_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm_row + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_mask >> m) & 1u))) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc[m] += w * __uint_as_float(
                          (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                          << 16);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_mask >> m) & 1u)) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
      }
    }
  }

  float my_acc = 0.0f;
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_mask >> m) & 1u)) {
      const float v = __shfl_sync(0xffffffff, acc[m], 0);
      if (lane == m) {
        my_acc = v;
      }
    }
  }

  if (lane < M && (!HAS_MASK || ((active_mask >> lane) & 1u))) {
    const uint32_t global_tok = vocab_offset + static_cast<uint32_t>(row);
    float logit = __bfloat162float(__float2bfloat16(my_acc));
    const int32_t req_idx = exp_idx[lane];
    const bool valid = (req_idx >= 0);
    const float temp = valid ? temp_ptr[req_idx] : 0.0f;
    float score = logit;
    if (temp != 0.0f) {
      if (temp != 1.0f) {
        // IEEE-exact: bit-exact with Triton '/' (was fast-approx __fdividef)
        score = __fdiv_rn(score, temp);
      }
      const int64_t seed = valid ? seeds_ptr[req_idx] : 0LL;
      const int64_t pos = static_cast<int64_t>(pos_ptr[lane]);
      score += murmur3_gumbel32(seed, pos, global_tok);
    }
    const uint64_t key = pack_score_tok_key(score, global_tok);
    if (key > __ldcg(&best_key_u64[lane])) {
      atomicMax(reinterpret_cast<unsigned long long*>(&best_key_u64[lane]),
                static_cast<unsigned long long>(key));
    }
  }
}

// V3 2-rows/warp fused DF12 GEMV + ordered-int32 row_max (0 smem, 0 barriers,
// halves x_row loads + atomicMax traffic and doubles weight MLP for M=3..8).
// Uses decode16_contig_f32_v3 (0 spills, 72 regs @ BM=4 / 80 regs @ BM=8).
// When HAS_MASK=true (W10-40), uses a 3-way warp-uniform branch over
// (active0, active1): 0-active returns with 0 weight loads, 1-active loads only
// the active row, and 2-active runs the full 2-row loop.
template <int BM, bool HAS_MASK = false>
__global__ void __launch_bounds__(128)
    sm86_df12_gemv_kernel_contig_v3_2r_rowmax(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint8_t* __restrict__ sm_u8, const uint8_t* __restrict__ exp_nib,
        const int32_t* __restrict__ esc_row_ptr,
        const uint16_t* __restrict__ esc_col_idx,
        const uint8_t* __restrict__ esc_exp_u8,
        __nv_bfloat16* __restrict__ out_bf16, int32_t* __restrict__ row_max_i32,
        int M, int N, int K, int base_exp,
        const int32_t* __restrict__ mask_words = nullptr, int mask_stride = 0) {
  const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);
  uint32_t active0 = 0xFFFFFFFFu;
  uint32_t active1 = has1 ? 0xFFFFFFFFu : 0u;
  if constexpr (HAS_MASK) {
    active0 = 0u;
    active1 = 0u;
    const int w_idx = row0 >> 5;
    if (w_idx < mask_stride) {
      // row0 is even -> row0 & 31 is in {0, 2, ..., 30}, so row0 and row1
      // always live in the exact same 32-bit mask word.
      const uint32_t bit0 = 1u << (row0 & 31);
      const uint32_t bit1 = has1 ? (bit0 << 1) : 0u;
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint32_t w = static_cast<uint32_t>(
              __ldg(&mask_words[(int64_t)m * mask_stride + w_idx]));
          if (w & bit0) {
            active0 |= (1u << m);
          }
          if (w & bit1) {
            active1 |= (1u << m);
          }
        }
      }
    }
    if ((active0 | active1) == 0u) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  if constexpr (HAS_MASK) {
    if (active0 == 0u || active1 == 0u) {
      const int srow = (active0 != 0u) ? row0 : row1;
      const uint32_t smask = (active0 != 0u) ? active0 : active1;
      float acc[BM] = {0.0f};
      const uint8_t* sm_s = sm_u8 + (int64_t)srow * K;
      const uint8_t* ex_s = exp_nib + (int64_t)srow * (K >> 1);
      for (int c = lane * 16; c < K; c += 512) {
        const uint4 sm4 = ldcs_u4(sm_s + c);
        const uint2 nib2 = ldcs_u2(ex_s + (c >> 1));
        float2 wf[8];
        decode16_contig_f32_v3(sm4, nib2, base_pair, wf);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M && ((smask >> m) & 1u)) {
            const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
            const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
            const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
            const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                    ay.x, ay.y, ay.z, ay.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f0 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
              const float2 f1 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
              acc[m] += wf[i].x * f0.x;
              acc[m] += wf[4 + i].x * f1.x;
              acc[m] += wf[i].y * f0.y;
              acc[m] += wf[4 + i].y * f1.y;
            }
          }
        }
      }
      const int esc_lo = esc_row_ptr[srow];
      const int esc_hi = esc_row_ptr[srow + 1];
      for (int e = esc_lo + lane; e < esc_hi; e += 32) {
        const int col = esc_col_idx[e];
        const float w = df12_to_f32(__ldg(sm_s + col), esc_exp_u8[e]);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M && ((smask >> m) & 1u)) {
            const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
            acc[m] += w * __uint_as_float(
                              (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                              << 16);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if ((smask >> m) & 1u) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
          }
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M && ((smask >> m) & 1u)) {
            const __nv_bfloat16 bf = __float2bfloat16(acc[m]);
            out_bf16[(int64_t)m * N + srow] = bf;
            const float vf = __bfloat162float(bf);
            if (vf == vf) {
              const int32_t ord = float_to_ordered_int(vf);
              if (ord > __ldcg(&row_max_i32[m])) {
                atomicMax(&row_max_i32[m], ord);
              }
            }
          }
        }
      }
      return;
    }
  }

  float acc0[BM] = {0.0f};
  float acc1[BM] = {0.0f};
  const uint8_t* sm0 = sm_u8 + (int64_t)row0 * K;
  const uint8_t* ex0 = exp_nib + (int64_t)row0 * (K >> 1);
  const uint8_t* sm1 = has1 ? (sm_u8 + (int64_t)row1 * K) : sm0;
  const uint8_t* ex1 = has1 ? (exp_nib + (int64_t)row1 * (K >> 1)) : ex0;
  const uint32_t active_any = active0 | active1;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 s0 = ldcs_u4(sm0 + c);
    const uint2 n0 = ldcs_u2(ex0 + (c >> 1));
    const uint4 s1 = ldcs_u4(sm1 + c);
    const uint2 n1 = ldcs_u2(ex1 + (c >> 1));
    float2 wf0[8];
    float2 wf1[8];
    decode16_contig_f32_v3(s0, n0, base_pair, wf0);
    decode16_contig_f32_v3(s1, n1, base_pair, wf1);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_any >> m) & 1u))) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
        const bool m0 = !HAS_MASK || ((active0 >> m) & 1u);
        const bool m1 = !HAS_MASK || ((active1 >> m) & 1u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          if (m0) {
            acc0[m] += wf0[i].x * f0.x;
            acc0[m] += wf0[4 + i].x * f1.x;
            acc0[m] += wf0[i].y * f0.y;
            acc0[m] += wf0[4 + i].y * f1.y;
          }
          if (m1) {
            acc1[m] += wf1[i].x * f0.x;
            acc1[m] += wf1[4 + i].x * f1.x;
            acc1[m] += wf1[i].y * f0.y;
            acc1[m] += wf1[4 + i].y * f1.y;
          }
        }
      }
    }
  }

  const int esc0_lo = esc_row_ptr[row0];
  const int esc0_hi = esc_row_ptr[row0 + 1];
  for (int e = esc0_lo + lane; e < esc0_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active0 >> m) & 1u))) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc0[m] += w * __uint_as_float(
                           (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                           << 16);
      }
    }
  }
  if (has1) {
    const int esc1_lo = esc_row_ptr[row1];
    const int esc1_hi = esc_row_ptr[row1 + 1];
    for (int e = esc1_lo + lane; e < esc1_hi; e += 32) {
      const int col = esc_col_idx[e];
      const float w = df12_to_f32(__ldg(sm1 + col), esc_exp_u8[e]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M && (!HAS_MASK || ((active1 >> m) & 1u))) {
          const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
          acc1[m] += w * __uint_as_float(
                             (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                             << 16);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_any >> m) & 1u)) {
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
      if (m < M && (!HAS_MASK || ((active_any >> m) & 1u))) {
        bool has_ord = false;
        int32_t best_ord = kOrderedNegInf;
        if (!HAS_MASK || ((active0 >> m) & 1u)) {
          const __nv_bfloat16 bf0 = __float2bfloat16(acc0[m]);
          out_bf16[(int64_t)m * N + row0] = bf0;
          const float vf0 = __bfloat162float(bf0);
          if (vf0 == vf0) {
            best_ord = float_to_ordered_int(vf0);
            has_ord = true;
          }
        }
        if (has1 && (!HAS_MASK || ((active1 >> m) & 1u))) {
          const __nv_bfloat16 bf1 = __float2bfloat16(acc1[m]);
          out_bf16[(int64_t)m * N + row1] = bf1;
          const float vf1 = __bfloat162float(bf1);
          if (vf1 == vf1) {
            const int32_t o1 = float_to_ordered_int(vf1);
            if (!has_ord || o1 > best_ord) {
              best_ord = o1;
              has_ord = true;
            }
          }
        }
        if (has_ord && best_ord > __ldcg(&row_max_i32[m])) {
          atomicMax(&row_max_i32[m], best_ord);
        }
      }
    }
  }
}

// V3 2-rows/warp fused DF12 GEMV + exact-ZE Murmur3 Gumbel argmax (0 smem,
// 0 barriers, ZERO logits HBM write; scores row0 on lanes 0..BM-1 and row1 on
// lanes 8..8+BM-1 in parallel, reducing via __shfl_xor_sync(..., 8) before a
// single dirty-read atomicMax). When HAS_MASK=true (W10-40), uses a 3-way
// warp-uniform branch over (active0, active1).
template <int BM, bool HAS_MASK = false>
__global__ void __launch_bounds__(128)
    sm86_df12_gemv_kernel_contig_v3_2r_ze_argmax(
        const __nv_bfloat16* __restrict__ x_bf16,
        const uint8_t* __restrict__ sm_u8, const uint8_t* __restrict__ exp_nib,
        const int32_t* __restrict__ esc_row_ptr,
        const uint16_t* __restrict__ esc_col_idx,
        const uint8_t* __restrict__ esc_exp_u8,
        const int32_t* __restrict__ exp_idx,
        const float* __restrict__ temp_ptr,
        const int64_t* __restrict__ seeds_ptr,
        const int32_t* __restrict__ pos_ptr,
        uint64_t* __restrict__ best_key_u64, int M, int N, int K, int base_exp,
        uint32_t vocab_offset,
        const int32_t* __restrict__ mask_words = nullptr,
        int mask_stride = 0) {
  static_assert(BM <= 8, "v3_2r_ze_argmax lane mapping assumes BM <= 8");
  const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  if (row0 >= N) {
    return;
  }
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);
  uint32_t active0 = 0xFFFFFFFFu;
  uint32_t active1 = has1 ? 0xFFFFFFFFu : 0u;
  if constexpr (HAS_MASK) {
    active0 = 0u;
    active1 = 0u;
    const int w_idx = row0 >> 5;
    if (w_idx < mask_stride) {
      const uint32_t bit0 = 1u << (row0 & 31);
      const uint32_t bit1 = has1 ? (bit0 << 1) : 0u;
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M) {
          const uint32_t w = static_cast<uint32_t>(
              __ldg(&mask_words[(int64_t)m * mask_stride + w_idx]));
          if (w & bit0) {
            active0 |= (1u << m);
          }
          if (w & bit1) {
            active1 |= (1u << m);
          }
        }
      }
    }
    if ((active0 | active1) == 0u) {
      return;
    }
  }
  const int lane = threadIdx.x & 31;
  const uint32_t base_pair =
      (static_cast<uint32_t>(base_exp) << 7) |
      (static_cast<uint32_t>(base_exp) << 23);

  if constexpr (HAS_MASK) {
    if (active0 == 0u || active1 == 0u) {
      const int srow = (active0 != 0u) ? row0 : row1;
      const uint32_t smask = (active0 != 0u) ? active0 : active1;
      float acc[BM] = {0.0f};
      const uint8_t* sm_s = sm_u8 + (int64_t)srow * K;
      const uint8_t* ex_s = exp_nib + (int64_t)srow * (K >> 1);
      for (int c = lane * 16; c < K; c += 512) {
        const uint4 sm4 = ldcs_u4(sm_s + c);
        const uint2 nib2 = ldcs_u2(ex_s + (c >> 1));
        float2 wf[8];
        decode16_contig_f32_v3(sm4, nib2, base_pair, wf);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M && ((smask >> m) & 1u)) {
            const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
            const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
            const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
            const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                    ay.x, ay.y, ay.z, ay.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 f0 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
              const float2 f1 = __bfloat1622float2(
                  *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
              acc[m] += wf[i].x * f0.x;
              acc[m] += wf[4 + i].x * f1.x;
              acc[m] += wf[i].y * f0.y;
              acc[m] += wf[4 + i].y * f1.y;
            }
          }
        }
      }
      const int esc_lo = esc_row_ptr[srow];
      const int esc_hi = esc_row_ptr[srow + 1];
      for (int e = esc_lo + lane; e < esc_hi; e += 32) {
        const int col = esc_col_idx[e];
        const float w = df12_to_f32(__ldg(sm_s + col), esc_exp_u8[e]);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m < M && ((smask >> m) & 1u)) {
            const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
            acc[m] += w * __uint_as_float(
                              (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                              << 16);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if ((smask >> m) & 1u) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], off);
          }
        }
      }
      float my_acc = 0.0f;
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if ((smask >> m) & 1u) {
          const float v = __shfl_sync(0xffffffff, acc[m], 0);
          if (lane == m) {
            my_acc = v;
          }
        }
      }
      if (lane < M && ((smask >> lane) & 1u)) {
        const uint32_t global_tok =
            vocab_offset + static_cast<uint32_t>(srow);
        float logit = __bfloat162float(__float2bfloat16(my_acc));
        const int32_t req_idx = exp_idx[lane];
        const bool valid = (req_idx >= 0);
        const float temp = valid ? temp_ptr[req_idx] : 0.0f;
        float score = logit;
        if (temp != 0.0f) {
          if (temp != 1.0f) {
            // IEEE-exact: bit-exact with Triton '/' (was __fdividef)
            score = __fdiv_rn(score, temp);
          }
          const int64_t seed = valid ? seeds_ptr[req_idx] : 0LL;
          const int64_t pos = static_cast<int64_t>(pos_ptr[lane]);
          score += murmur3_gumbel32(seed, pos, global_tok);
        }
        const uint64_t key = pack_score_tok_key(score, global_tok);
        if (key > __ldcg(&best_key_u64[lane])) {
          atomicMax(reinterpret_cast<unsigned long long*>(&best_key_u64[lane]),
                    static_cast<unsigned long long>(key));
        }
      }
      return;
    }
  }

  float acc0[BM] = {0.0f};
  float acc1[BM] = {0.0f};
  const uint8_t* sm0 = sm_u8 + (int64_t)row0 * K;
  const uint8_t* ex0 = exp_nib + (int64_t)row0 * (K >> 1);
  const uint8_t* sm1 = has1 ? (sm_u8 + (int64_t)row1 * K) : sm0;
  const uint8_t* ex1 = has1 ? (exp_nib + (int64_t)row1 * (K >> 1)) : ex0;
  const uint32_t active_any = active0 | active1;

  for (int c = lane * 16; c < K; c += 512) {
    const uint4 s0 = ldcs_u4(sm0 + c);
    const uint2 n0 = ldcs_u2(ex0 + (c >> 1));
    const uint4 s1 = ldcs_u4(sm1 + c);
    const uint2 n1 = ldcs_u2(ex1 + (c >> 1));
    float2 wf0[8];
    float2 wf1[8];
    decode16_contig_f32_v3(s0, n0, base_pair, wf0);
    decode16_contig_f32_v3(s1, n1, base_pair, wf1);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active_any >> m) & 1u))) {
        const __nv_bfloat16* x_row = x_bf16 + (int64_t)m * K + c;
        const uint4 ax = __ldg(reinterpret_cast<const uint4*>(x_row));
        const uint4 ay = __ldg(reinterpret_cast<const uint4*>(x_row + 8));
        const uint32_t xv[8] = {ax.x, ax.y, ax.z, ax.w,
                                ay.x, ay.y, ay.z, ay.w};
        const bool m0 = !HAS_MASK || ((active0 >> m) & 1u);
        const bool m1 = !HAS_MASK || ((active1 >> m) & 1u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[i]));
          const float2 f1 = __bfloat1622float2(
              *reinterpret_cast<const __nv_bfloat162*>(&xv[4 + i]));
          if (m0) {
            acc0[m] += wf0[i].x * f0.x;
            acc0[m] += wf0[4 + i].x * f1.x;
            acc0[m] += wf0[i].y * f0.y;
            acc0[m] += wf0[4 + i].y * f1.y;
          }
          if (m1) {
            acc1[m] += wf1[i].x * f0.x;
            acc1[m] += wf1[4 + i].x * f1.x;
            acc1[m] += wf1[i].y * f0.y;
            acc1[m] += wf1[4 + i].y * f1.y;
          }
        }
      }
    }
  }

  const int esc0_lo = esc_row_ptr[row0];
  const int esc0_hi = esc_row_ptr[row0 + 1];
  for (int e = esc0_lo + lane; e < esc0_hi; e += 32) {
    const int col = esc_col_idx[e];
    const float w = df12_to_f32(__ldg(sm0 + col), esc_exp_u8[e]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < M && (!HAS_MASK || ((active0 >> m) & 1u))) {
        const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
        acc0[m] += w * __uint_as_float(
                           (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                           << 16);
      }
    }
  }
  if (has1) {
    const int esc1_lo = esc_row_ptr[row1];
    const int esc1_hi = esc_row_ptr[row1 + 1];
    for (int e = esc1_lo + lane; e < esc1_hi; e += 32) {
      const int col = esc_col_idx[e];
      const float w = df12_to_f32(__ldg(sm1 + col), esc_exp_u8[e]);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < M && (!HAS_MASK || ((active1 >> m) & 1u))) {
          const __nv_bfloat16* xp = x_bf16 + (int64_t)m * K + col;
          acc1[m] += w * __uint_as_float(
                             (uint32_t)(*reinterpret_cast<const uint16_t*>(xp))
                             << 16);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_any >> m) & 1u)) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc0[m] += __shfl_down_sync(0xffffffff, acc0[m], off);
        acc1[m] += __shfl_down_sync(0xffffffff, acc1[m], off);
      }
    }
  }

  float my_acc = 0.0f;
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (!HAS_MASK || ((active_any >> m) & 1u)) {
      const float v0 = __shfl_sync(0xffffffff, acc0[m], 0);
      if (lane == m) {
        my_acc = v0;
      }
      const float v1 = __shfl_sync(0xffffffff, acc1[m], 0);
      if (lane == 8 + m) {
        my_acc = v1;
      }
    }
  }

  uint64_t my_key = 0ULL;
  const int m_slot = lane & 7;
  const bool is_r1 = (lane >= 8 && lane < 16);
  const bool is_r0 = (lane < 8);
  const bool lane_active =
      (m_slot < M) &&
      ((is_r0 && (!HAS_MASK || ((active0 >> m_slot) & 1u))) ||
       (is_r1 && has1 && (!HAS_MASK || ((active1 >> m_slot) & 1u))));
  if (lane_active) {
    const uint32_t global_tok =
        vocab_offset + static_cast<uint32_t>(is_r1 ? row1 : row0);
    float logit = __bfloat162float(__float2bfloat16(my_acc));
    const int32_t req_idx = exp_idx[m_slot];
    const bool valid = (req_idx >= 0);
    const float temp = valid ? temp_ptr[req_idx] : 0.0f;
    float score = logit;
    if (temp != 0.0f) {
      if (temp != 1.0f) {
        // IEEE-exact: bit-exact with Triton '/' (was __fdividef)
        score = __fdiv_rn(score, temp);
      }
      const int64_t seed = valid ? seeds_ptr[req_idx] : 0LL;
      const int64_t pos = static_cast<int64_t>(pos_ptr[m_slot]);
      score += murmur3_gumbel32(seed, pos, global_tok);
    }
    my_key = pack_score_tok_key(score, global_tok);
  }
  const uint64_t other_key = __shfl_xor_sync(0xffffffff, my_key, 8);
  if (lane < M && (!HAS_MASK || ((active_any >> lane) & 1u))) {
    const bool has_r0 = !HAS_MASK || ((active0 >> lane) & 1u);
    const bool has_r1 = has1 && (!HAS_MASK || ((active1 >> lane) & 1u));
    const uint64_t win =
        (has_r0 && (!has_r1 || my_key >= other_key)) ? my_key : other_key;
    if (win > __ldcg(&best_key_u64[lane])) {
      atomicMax(reinterpret_cast<unsigned long long*>(&best_key_u64[lane]),
                static_cast<unsigned long long>(win));
    }
  }
}

// Fused grammar half-mask + ordered-int32 row_max update in a single pass.
__global__ void __launch_bounds__(256) sm86_apply_mask_rowmax_i32_kernel(
    __nv_bfloat16* __restrict__ logits, int logits_stride,
    const int32_t* __restrict__ mask_words, int mask_stride,
    int32_t* __restrict__ row_max_i32, int half_size) {
  __shared__ int32_t s_ord[8];
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int32_t local_ord = kOrderedNegInf;
  __nv_bfloat16* lrow = logits + (int64_t)row * logits_stride;
  const int32_t* mrow = mask_words + (int64_t)row * mask_stride;
  const int stride_elems = gridDim.x * blockDim.x;
  const __nv_bfloat16 neg_inf_bf16 = __float2bfloat16(-INFINITY);

  for (int idx = blockIdx.x * blockDim.x + tid; idx < half_size;
       idx += stride_elems) {
    const int w_idx = idx >> 5;
    const uint32_t w =
        (w_idx < mask_stride) ? static_cast<uint32_t>(mrow[w_idx]) : 0u;
    const bool allowed = ((w >> (idx & 31)) & 1u) != 0u;
    if (!allowed) {
      lrow[idx] = neg_inf_bf16;
    } else {
      const float vf = __bfloat162float(lrow[idx]);
      if (vf == vf) {
        const int32_t ord = float_to_ordered_int(vf);
        if (ord > local_ord) {
          local_ord = ord;
        }
      }
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int32_t other = __shfl_down_sync(0xffffffff, local_ord, off);
    if (other > local_ord) {
      local_ord = other;
    }
  }
  if (lane == 0) {
    s_ord[warp] = local_ord;
  }
  __syncthreads();
  if (warp == 0) {
    int32_t v = (lane < 8) ? s_ord[lane] : kOrderedNegInf;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const int32_t other = __shfl_down_sync(0xffffffff, v, off);
      if (other > v) {
        v = other;
      }
    }
    if (lane == 0 && v > __ldcg(&row_max_i32[row])) {
      atomicMax(&row_max_i32[row], v);
    }
  }
}

// Single-pass exact-ZE argmax from BF16 logits with optional fused
// max(rm_a_i32, rm_b_i32) min_p filter AND optional on-the-fly grammar mask.
// Eliminates _max_rows_kernel + _exact_ze_target_argmax_kernel +
// _reduce_half_best_kernel (and _apply_half_mask_kernel when !has_min_p).
__global__ void __launch_bounds__(256) sm86_ze_argmax_from_logits_kernel(
    const __nv_bfloat16* __restrict__ logits, int logits_stride,
    const int32_t* __restrict__ exp_idx, const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seeds_ptr, const int32_t* __restrict__ pos_ptr,
    const float* __restrict__ minp_ptr, const int32_t* __restrict__ rm_a_i32,
    const int32_t* __restrict__ rm_b_i32,
    const int32_t* __restrict__ mask_words, int mask_stride,
    uint64_t* __restrict__ best_key_u64, int half_size, uint32_t vocab_offset,
    int has_min_p) {
  __shared__ uint64_t s_key[8];
  const int row = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t req_idx = exp_idx[row];
  const bool valid = (req_idx >= 0);
  const float temp = valid ? temp_ptr[req_idx] : 0.0f;
  const int64_t seed = valid ? seeds_ptr[req_idx] : 0LL;
  const int64_t pos = static_cast<int64_t>(pos_ptr[row]);

  bool use_min_p = false;
  float thresh = -INFINITY;
  if (has_min_p) {
    const float mp = valid ? minp_ptr[req_idx] : 0.0f;
    if (temp != 0.0f && mp > 0.0f) {
      const int32_t gm_ord = max(rm_a_i32[row], rm_b_i32[row]);
      float r_max = ordered_int_to_float(gm_ord);
      if (temp != 1.0f) {
        // IEEE-exact min_p threshold (was fast-approx __fdividef)
        r_max = __fdiv_rn(r_max, temp);
      }
      thresh = r_max + logf(fminf(mp, 1.0f));
      use_min_p = true;
    }
  }

  const __nv_bfloat16* lrow = logits + (int64_t)row * logits_stride;
  const int32_t* mrow =
      mask_words ? (mask_words + (int64_t)row * mask_stride) : nullptr;
  const int stride_elems = gridDim.x * blockDim.x;
  uint64_t local_key = 0ULL;

  for (int idx = blockIdx.x * blockDim.x + tid; idx < half_size;
       idx += stride_elems) {
    float logit;
    if (mrow) {
      const int w_idx = idx >> 5;
      const uint32_t w =
          (w_idx < mask_stride) ? static_cast<uint32_t>(mrow[w_idx]) : 0u;
      if (((w >> (idx & 31)) & 1u) == 0u) {
        continue;
      }
      logit = __bfloat162float(lrow[idx]);
    } else {
      logit = __bfloat162float(lrow[idx]);
    }

    if (temp != 0.0f && temp != 1.0f) {
      // IEEE-exact temperature scale (was fast-approx __fdividef)
      logit = __fdiv_rn(logit, temp);
    }
    if (use_min_p && logit < thresh) {
      // Exact skip: global max token t* always satisfies logit(t*) >= thresh
      // whenever any finite unmasked token exists (log(min(mp, 1)) <= 0), and
      // when all tokens are -inf/NaN, thresh == -inf so logit < thresh is
      // false (combine_split_keys maps 0ULL -> (0, -inf) identically).
      continue;
    }
    const uint32_t global_tok = vocab_offset + static_cast<uint32_t>(idx);
    float score = logit;
    if (temp != 0.0f) {
      score += murmur3_gumbel32(seed, pos, global_tok);
    }
    const uint64_t key = pack_score_tok_key(score, global_tok);
    if (key > local_key) {
      local_key = key;
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint64_t other = __shfl_down_sync(0xffffffff, local_key, off);
    if (other > local_key) {
      local_key = other;
    }
  }
  if (lane == 0) {
    s_key[warp] = local_key;
  }
  __syncthreads();
  if (warp == 0) {
    uint64_t k = (lane < 8) ? s_key[lane] : 0ULL;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const uint64_t other = __shfl_down_sync(0xffffffff, k, off);
      if (other > k) {
        k = other;
      }
    }
    if (lane == 0 && k > __ldcg(&best_key_u64[row])) {
      atomicMax(reinterpret_cast<unsigned long long*>(&best_key_u64[row]),
                static_cast<unsigned long long>(k));
    }
  }
}

// Combine GPU0 and GPU1 packed (score_uord, ~tok) winners into (best_tok, val).
__global__ void __launch_bounds__(64) sm86_combine_split_keys_kernel(
    const uint64_t* __restrict__ key0_u64,
    const uint64_t* __restrict__ key1_u64, int64_t* __restrict__ best_tok,
    float* __restrict__ best_val, int M) {
  const int m = threadIdx.x;
  if (m >= M) {
    return;
  }
  const uint64_t k0 = key0_u64[m];
  const uint64_t k1 = key1_u64[m];
  const uint64_t win = (k0 >= k1) ? k0 : k1;
  if (win == 0ULL) {
    best_tok[m] = 0;
    best_val[m] = -INFINITY;
    return;
  }
  best_tok[m] = static_cast<int64_t>(
      0xFFFFFFFFu - static_cast<uint32_t>(win & 0xFFFFFFFFULL));
  best_val[m] = uord_to_float(static_cast<uint32_t>(win >> 32));
}

extern "C" int sm86_split_pack_inputs(
    const void* temp_src, int temp_len, const void* seeds_src, int seeds_len,
    const void* minp_src, int minp_len, const void* exp_src, int exp_is_i64,
    const void* pos_src, int pos_is_i64, const void* hidden_src, int M, int K,
    void* in_buf, int off_temp, int off_seeds, int off_minp, int off_exp,
    int off_pos, int off_rm_init, int off_key_init, int off_hidden,
    void* row_max0_i32, void* best_key0_u64, void* stream) {
  if (!temp_src || !seeds_src || !exp_src || !pos_src || !hidden_src ||
      !in_buf || M <= 0 || K <= 0 || temp_len < 0 || seeds_len < 0 ||
      minp_len < 0) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  sm86_split_pack_inputs_kernel<<<1, 256, 0, st>>>(
      static_cast<const float*>(temp_src), temp_len,
      static_cast<const int64_t*>(seeds_src), seeds_len,
      static_cast<const float*>(minp_src), minp_len, exp_src, exp_is_i64,
      pos_src, pos_is_i64, static_cast<const __nv_bfloat16*>(hidden_src), M, K,
      static_cast<uint8_t*>(in_buf), off_temp, off_seeds, off_minp, off_exp,
      off_pos, off_rm_init, off_key_init, off_hidden,
      static_cast<int32_t*>(row_max0_i32),
      static_cast<uint64_t*>(best_key0_u64));
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm86_df12_gemv_rowmax(
    const void* x_bf16, const void* sm_u8, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx, const void* esc_exp_u8,
    void* out_bf16, void* row_max_i32, int M, int N, int K, int exp_base,
    void* stream) {
  if (!x_bf16 || !sm_u8 || !exp_nib || !esc_row_ptr || !esc_col_idx ||
      !esc_exp_u8 || !out_bf16 || !row_max_i32 || M <= 0 || N <= 0 || K <= 0 ||
      (K & 15) != 0 || exp_base < 0 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int grid = (N + 3) / 4;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
  __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);
  int32_t* rmax = static_cast<int32_t*>(row_max_i32);
  const uint8_t* sm = static_cast<const uint8_t*>(sm_u8);
  const uint8_t* nib = static_cast<const uint8_t*>(exp_nib);
  const int32_t* esc_ptr = static_cast<const int32_t*>(esc_row_ptr);
  const uint16_t* esc_col = static_cast<const uint16_t*>(esc_col_idx);
  const uint8_t* esc_exp = static_cast<const uint8_t*>(esc_exp_u8);

  int base = 0;
  while (base < M) {
    const int rem = M - base;
    const int tile = (rem < 8) ? rem : 8;
    const __nv_bfloat16* xt = x + (int64_t)base * K;
    __nv_bfloat16* ot = out + (int64_t)base * N;
    int32_t* rt = rmax + base;
    if (rem == 1) {
      sm86_df12_gemv_kernel_contig_v3_rowmax<1><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K, exp_base);
    } else if (rem == 2) {
      sm86_df12_gemv_kernel_contig_v3_rowmax<2><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K, exp_base);
    } else if (rem <= 4) {
      if (N >= 65536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_rowmax<4><<<grid2, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K,
            exp_base);
      } else {
        sm86_df12_gemv_kernel_contig_v3_rowmax<4><<<grid, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K,
            exp_base);
      }
    } else {
      if (N >= 1536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_rowmax<8>
            <<<grid2, 128, 0, st>>>(xt, sm, nib, esc_ptr, esc_col, esc_exp, ot,
                                    rt, tile, N, K, exp_base);
      } else {
        sm86_df12_gemv_kernel_contig_v3_rowmax<8><<<grid, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K,
            exp_base);
      }
    }
    if (cudaGetLastError() != cudaSuccess) {
      return -2;
    }
    base += tile;
  }
  return 0;
}

extern "C" int sm86_df12_gemv_rowmax_masked(
    const void* x_bf16, const void* sm_u8, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx, const void* esc_exp_u8,
    void* out_bf16, void* row_max_i32, const void* mask_words, int mask_stride,
    int M, int N, int K, int exp_base, void* stream) {
  if (!x_bf16 || !sm_u8 || !exp_nib || !esc_row_ptr || !esc_col_idx ||
      !esc_exp_u8 || !out_bf16 || !row_max_i32 || !mask_words ||
      mask_stride <= 0 || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0 ||
      exp_base < 0 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int grid = (N + 3) / 4;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
  __nv_bfloat16* out = static_cast<__nv_bfloat16*>(out_bf16);
  int32_t* rmax = static_cast<int32_t*>(row_max_i32);
  const int32_t* mw = static_cast<const int32_t*>(mask_words);
  const uint8_t* sm = static_cast<const uint8_t*>(sm_u8);
  const uint8_t* nib = static_cast<const uint8_t*>(exp_nib);
  const int32_t* esc_ptr = static_cast<const int32_t*>(esc_row_ptr);
  const uint16_t* esc_col = static_cast<const uint16_t*>(esc_col_idx);
  const uint8_t* esc_exp = static_cast<const uint8_t*>(esc_exp_u8);

  const bool masked_2r = use_df12_masked_2r();
  int base = 0;
  while (base < M) {
    const int rem = M - base;
    const int tile = (rem < 8) ? rem : 8;
    const __nv_bfloat16* xt = x + (int64_t)base * K;
    __nv_bfloat16* ot = out + (int64_t)base * N;
    int32_t* rt = rmax + base;
    const int32_t* mt = mw + (int64_t)base * mask_stride;
    if (rem == 1) {
      sm86_df12_gemv_kernel_contig_v3_rowmax<1, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K, exp_base,
          mt, mask_stride);
    } else if (rem == 2) {
      sm86_df12_gemv_kernel_contig_v3_rowmax<2, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K, exp_base,
          mt, mask_stride);
    } else if (rem <= 4) {
      sm86_df12_gemv_kernel_contig_v3_rowmax<4, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K, exp_base,
          mt, mask_stride);
    } else {
      if (masked_2r && N >= 1536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_rowmax<8, true>
            <<<grid2, 128, 0, st>>>(xt, sm, nib, esc_ptr, esc_col, esc_exp, ot,
                                    rt, tile, N, K, exp_base, mt, mask_stride);
      } else {
        sm86_df12_gemv_kernel_contig_v3_rowmax<8, true><<<grid, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, ot, rt, tile, N, K,
            exp_base, mt, mask_stride);
      }
    }
    if (cudaGetLastError() != cudaSuccess) {
      return -2;
    }
    base += tile;
  }
  return 0;
}

extern "C" int sm86_df12_gemv_ze_argmax(
    const void* x_bf16, const void* sm_u8, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx, const void* esc_exp_u8,
    const void* exp_idx, const void* temp_ptr, const void* seeds_ptr,
    const void* pos_ptr, void* best_key_u64, int M, int N, int K, int exp_base,
    uint32_t vocab_offset, void* stream) {
  if (!x_bf16 || !sm_u8 || !exp_nib || !esc_row_ptr || !esc_col_idx ||
      !esc_exp_u8 || !exp_idx || !temp_ptr || !seeds_ptr || !pos_ptr ||
      !best_key_u64 || M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0 ||
      exp_base < 0 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int grid = (N + 3) / 4;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
  const uint8_t* sm = static_cast<const uint8_t*>(sm_u8);
  const uint8_t* nib = static_cast<const uint8_t*>(exp_nib);
  const int32_t* esc_ptr = static_cast<const int32_t*>(esc_row_ptr);
  const uint16_t* esc_col = static_cast<const uint16_t*>(esc_col_idx);
  const uint8_t* esc_exp = static_cast<const uint8_t*>(esc_exp_u8);
  const int32_t* eidx = static_cast<const int32_t*>(exp_idx);
  const float* tptr = static_cast<const float*>(temp_ptr);
  const int64_t* sptr = static_cast<const int64_t*>(seeds_ptr);
  const int32_t* pptr = static_cast<const int32_t*>(pos_ptr);
  uint64_t* bkey = static_cast<uint64_t*>(best_key_u64);

  int base = 0;
  while (base < M) {
    const int rem = M - base;
    const int tile = (rem < 8) ? rem : 8;
    const __nv_bfloat16* xt = x + (int64_t)base * K;
    const int32_t* et = eidx + base;
    const int32_t* pt = pptr + base;
    uint64_t* bt = bkey + base;
    if (rem == 1) {
      sm86_df12_gemv_kernel_contig_v3_ze_argmax<1><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt, tile,
          N, K, exp_base, vocab_offset);
    } else if (rem == 2) {
      sm86_df12_gemv_kernel_contig_v3_ze_argmax<2><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt, tile,
          N, K, exp_base, vocab_offset);
    } else if (rem <= 4) {
      if (N >= 65536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_ze_argmax<4><<<grid2, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt,
            tile, N, K, exp_base, vocab_offset);
      } else {
        sm86_df12_gemv_kernel_contig_v3_ze_argmax<4><<<grid, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt,
            tile, N, K, exp_base, vocab_offset);
      }
    } else {
      if (N >= 1536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_ze_argmax<8>
            <<<grid2, 128, 0, st>>>(xt, sm, nib, esc_ptr, esc_col, esc_exp, et,
                                    tptr, sptr, pt, bt, tile, N, K, exp_base,
                                    vocab_offset);
      } else {
        sm86_df12_gemv_kernel_contig_v3_ze_argmax<8><<<grid, 128, 0, st>>>(
            xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt,
            tile, N, K, exp_base, vocab_offset);
      }
    }
    if (cudaGetLastError() != cudaSuccess) {
      return -2;
    }
    base += tile;
  }
  return 0;
}

extern "C" int sm86_df12_gemv_ze_argmax_masked(
    const void* x_bf16, const void* sm_u8, const void* exp_nib,
    const void* esc_row_ptr, const void* esc_col_idx, const void* esc_exp_u8,
    const void* exp_idx, const void* temp_ptr, const void* seeds_ptr,
    const void* pos_ptr, void* best_key_u64, const void* mask_words,
    int mask_stride, int M, int N, int K, int exp_base, uint32_t vocab_offset,
    void* stream) {
  if (!x_bf16 || !sm_u8 || !exp_nib || !esc_row_ptr || !esc_col_idx ||
      !esc_exp_u8 || !exp_idx || !temp_ptr || !seeds_ptr || !pos_ptr ||
      !best_key_u64 || !mask_words || mask_stride <= 0 || M <= 0 || N <= 0 ||
      K <= 0 || (K & 15) != 0 || exp_base < 0 || exp_base > 241) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int grid = (N + 3) / 4;
  const __nv_bfloat16* x = static_cast<const __nv_bfloat16*>(x_bf16);
  const uint8_t* sm = static_cast<const uint8_t*>(sm_u8);
  const uint8_t* nib = static_cast<const uint8_t*>(exp_nib);
  const int32_t* esc_ptr = static_cast<const int32_t*>(esc_row_ptr);
  const uint16_t* esc_col = static_cast<const uint16_t*>(esc_col_idx);
  const uint8_t* esc_exp = static_cast<const uint8_t*>(esc_exp_u8);
  const int32_t* eidx = static_cast<const int32_t*>(exp_idx);
  const float* tptr = static_cast<const float*>(temp_ptr);
  const int64_t* sptr = static_cast<const int64_t*>(seeds_ptr);
  const int32_t* pptr = static_cast<const int32_t*>(pos_ptr);
  uint64_t* bkey = static_cast<uint64_t*>(best_key_u64);
  const int32_t* mw = static_cast<const int32_t*>(mask_words);

  const bool masked_2r = use_df12_masked_2r();
  int base = 0;
  while (base < M) {
    const int rem = M - base;
    const int tile = (rem < 8) ? rem : 8;
    const __nv_bfloat16* xt = x + (int64_t)base * K;
    const int32_t* et = eidx + base;
    const int32_t* pt = pptr + base;
    uint64_t* bt = bkey + base;
    const int32_t* mt = mw + (int64_t)base * mask_stride;
    if (rem == 1) {
      sm86_df12_gemv_kernel_contig_v3_ze_argmax<1, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt, tile,
          N, K, exp_base, vocab_offset, mt, mask_stride);
    } else if (rem == 2) {
      sm86_df12_gemv_kernel_contig_v3_ze_argmax<2, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt, tile,
          N, K, exp_base, vocab_offset, mt, mask_stride);
    } else if (rem <= 4) {
      sm86_df12_gemv_kernel_contig_v3_ze_argmax<4, true><<<grid, 128, 0, st>>>(
          xt, sm, nib, esc_ptr, esc_col, esc_exp, et, tptr, sptr, pt, bt, tile,
          N, K, exp_base, vocab_offset, mt, mask_stride);
    } else {
      if (masked_2r && N >= 1536) {
        const int grid2 = (N + 7) / 8;
        sm86_df12_gemv_kernel_contig_v3_2r_ze_argmax<8, true>
            <<<grid2, 128, 0, st>>>(xt, sm, nib, esc_ptr, esc_col, esc_exp, et,
                                    tptr, sptr, pt, bt, tile, N, K, exp_base,
                                    vocab_offset, mt, mask_stride);
      } else {
        sm86_df12_gemv_kernel_contig_v3_ze_argmax<8, true>
            <<<grid, 128, 0, st>>>(xt, sm, nib, esc_ptr, esc_col, esc_exp, et,
                                   tptr, sptr, pt, bt, tile, N, K, exp_base,
                                   vocab_offset, mt, mask_stride);
      }
    }
    if (cudaGetLastError() != cudaSuccess) {
      return -2;
    }
    base += tile;
  }
  return 0;
}

extern "C" int sm86_apply_mask_rowmax_i32(void* logits, int logits_stride,
                                          const void* mask_words,
                                          int mask_stride, void* row_max_i32,
                                          int M, int half_size, void* stream) {
  if (!logits || !mask_words || !row_max_i32 || M <= 0 || half_size <= 0 ||
      logits_stride < half_size || mask_stride <= 0) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int blocks_x = min(64, (half_size + 255) / 256);
  dim3 grid(blocks_x, M);
  sm86_apply_mask_rowmax_i32_kernel<<<grid, 256, 0, st>>>(
      static_cast<__nv_bfloat16*>(logits), logits_stride,
      static_cast<const int32_t*>(mask_words), mask_stride,
      static_cast<int32_t*>(row_max_i32), half_size);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm86_ze_argmax_from_logits(
    const void* logits, int logits_stride, const void* exp_idx,
    const void* temp_ptr, const void* seeds_ptr, const void* pos_ptr,
    const void* minp_ptr, const void* rm_a_i32, const void* rm_b_i32,
    const void* mask_words, int mask_stride, void* best_key_u64, int M,
    int half_size, uint32_t vocab_offset, int has_min_p, void* stream) {
  if (!logits || !exp_idx || !temp_ptr || !seeds_ptr || !pos_ptr ||
      !best_key_u64 || M <= 0 || half_size <= 0 || logits_stride < half_size ||
      (has_min_p && (!minp_ptr || !rm_a_i32 || !rm_b_i32))) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int blocks_x = min(64, (half_size + 255) / 256);
  dim3 grid(blocks_x, M);
  sm86_ze_argmax_from_logits_kernel<<<grid, 256, 0, st>>>(
      static_cast<const __nv_bfloat16*>(logits), logits_stride,
      static_cast<const int32_t*>(exp_idx),
      static_cast<const float*>(temp_ptr),
      static_cast<const int64_t*>(seeds_ptr),
      static_cast<const int32_t*>(pos_ptr),
      static_cast<const float*>(minp_ptr),
      static_cast<const int32_t*>(rm_a_i32),
      static_cast<const int32_t*>(rm_b_i32),
      static_cast<const int32_t*>(mask_words), mask_stride,
      static_cast<uint64_t*>(best_key_u64), half_size, vocab_offset, has_min_p);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

extern "C" int sm86_combine_split_keys(const void* key0_u64,
                                       const void* key1_u64, void* best_tok,
                                       void* best_val, int M, void* stream) {
  if (!key0_u64 || !key1_u64 || !best_tok || !best_val || M <= 0 || M > 64) {
    return -1;
  }
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  sm86_combine_split_keys_kernel<<<1, 64, 0, st>>>(
      static_cast<const uint64_t*>(key0_u64),
      static_cast<const uint64_t*>(key1_u64), static_cast<int64_t*>(best_tok),
      static_cast<float*>(best_val), M);
  return cudaGetLastError() == cudaSuccess ? 0 : -2;
}
