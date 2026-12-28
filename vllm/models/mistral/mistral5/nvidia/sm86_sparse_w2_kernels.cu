// Exact SM86 MXFP4 W4A16 W_down GEMM with clamped-ReLU2 quad-level zero
// skipping for Humming's repacked K-blocked layout (K=4096, N=768).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kK = 4096;
constexpr int kN = 768;
constexpr int kNumOutTiles = kN / 64;    // 12
constexpr int kGroups = kK / 32;         // 128
constexpr int kSplits = 8;               // warps per CTA (K-group splits)
constexpr int kSplitGroups = kGroups / kSplits;  // 16
constexpr int kMaxRoutes = 4;
constexpr int kMaxRoutesPerBlock = 128;
constexpr int kW2SlotStride = (kK / 16) * (2 * kN);  // 393216 int32
constexpr int kS2SlotStride = (kK / 32) * kN;        // 98304 bytes

__device__ __forceinline__ float e8m0_half_scale(uint8_t s) {
  const uint32_t bits = static_cast<uint32_t>(s) << 23;
  return 0.5f * __uint_as_float(bits);
}

__device__ __forceinline__ float e2m1_doubled(int code) {
  const int mag = (0xC8643210u >> ((code & 7) * 4)) & 0xF;
  const float v = static_cast<float>(mag);
  return (code & 8) && mag ? -v : v;
}

__device__ __forceinline__ void decode_word(
    int word, float& w0, float& w1, float& w2, float& w3,
    bool odd) {
  const int b0 = odd ? ((word >> 8) & 0xFF) : (word & 0xFF);
  const int b1 = odd ? ((word >> 24) & 0xFF) : ((word >> 16) & 0xFF);
  w0 = e2m1_doubled(b0 & 0xF);
  w1 = e2m1_doubled(b1 & 0xF);
  w2 = e2m1_doubled(b0 >> 4);
  w3 = e2m1_doubled(b1 >> 4);
}

__global__ void __launch_bounds__(256) sm86_sparse_w2_grouped_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_padded,
    const int32_t* __restrict__ w2,
    const uint8_t* __restrict__ s2,
    __nv_bfloat16* __restrict__ out,
    int num_routes,
    int block_size) {
  __shared__ int32_t s_routes[kMaxRoutes];
  __shared__ int32_t s_all_routes[kMaxRoutesPerBlock];
  __shared__ int s_total_routes;
  __shared__ float s_red[kSplits][kMaxRoutes][32][2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt2 = blockIdx.x;
  const int block = blockIdx.y;
  const int start = block * block_size;
  const int limit = *num_tokens_padded;
  if (start >= limit) return;
  const int slot = expert_ids[block];
  if (slot < 0) return;

  if (tid == 0) {
    int nr = 0;
    for (int p = start; p < start + block_size && nr < kMaxRoutesPerBlock;
         ++p) {
      if (p >= limit) break;
      const int route = sorted_ids[p];
      if (route >= 0 && route < num_routes) s_all_routes[nr++] = route;
    }
    s_total_routes = nr;
  }
  __syncthreads();
  const int total_routes = s_total_routes;
  if (total_routes == 0) return;

  const int r_out = lane >> 2;
  const int word_idx = lane & 3;
  const int j_lo = word_idx * 2;
  const int j_hi = j_lo + 1;
  const int32_t* w_slot = w2 + static_cast<size_t>(slot) * kW2SlotStride;
  const uint8_t* s_slot = s2 + static_cast<size_t>(slot) * kS2SlotStride;

  for (int chunk = 0; chunk * kMaxRoutes < total_routes; ++chunk) {
    if (tid == 0) {
      const int base = chunk * kMaxRoutes;
      const int rem = (total_routes - base < kMaxRoutes)
                          ? (total_routes - base)
                          : kMaxRoutes;
      for (int i = 0; i < rem; ++i) s_routes[i] = s_all_routes[base + i];
      if (rem < kMaxRoutes) s_routes[rem] = -1;
    }
    __syncthreads();
    int nr = 0;
#pragma unroll
    for (int i = 0; i < kMaxRoutes; ++i) {
      if (s_routes[i] < 0) break;
      ++nr;
    }
    if (nr == 0) break;

    float acc_lo[kMaxRoutes];
    float acc_hi[kMaxRoutes];
#pragma unroll
    for (int m = 0; m < kMaxRoutes; ++m) {
      acc_lo[m] = 0.0f;
      acc_hi[m] = 0.0f;
    }

    const int g_begin = warp * kSplitGroups;
    for (int gi = 0; gi < kSplitGroups; ++gi) {
      const int g = g_begin + gi;
      const int base_k = g * 32;
      float actv[kMaxRoutes];
      uint32_t nz = 0;
#pragma unroll
      for (int m = 0; m < kMaxRoutes; ++m) {
        if (m < nr) {
          actv[m] = __bfloat162float(
              x[static_cast<size_t>(s_routes[m]) * kK + base_k + lane]);
          nz |= static_cast<uint32_t>(
              __ballot_sync(0xffffffffu, actv[m] != 0.0f));
        }
      }
      int qmask = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        const int kb = (q >> 2) * 16 + (q & 3) * 2;
        const uint32_t bits = (1u << kb) | (1u << (kb + 1)) |
                              (1u << (kb + 8)) | (1u << (kb + 9));
        if (nz & bits) qmask |= 1 << q;
      }
      float gs_lo[kMaxRoutes];
      float gs_hi[kMaxRoutes];
#pragma unroll
      for (int m = 0; m < kMaxRoutes; ++m) {
        gs_lo[m] = 0.0f;
        gs_hi[m] = 0.0f;
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        if (qmask & (1 << q)) {
          const int sub = q >> 2;
          const int kp = q & 3;
          const int word = __ldg(
              &w_slot[(2 * g + sub) * (2 * kN) + nt2 * 128 +
                      r_out * 16 + kp * 4 + word_idx]);
          float w0, w1, w2v, w3;
          float v0, v1, v2, v3;
          decode_word(word, w0, w1, w2v, w3, false);
          decode_word(word, v0, v1, v2, v3, true);
          const int kb = sub * 16 + kp * 2;
#pragma unroll
          for (int m = 0; m < kMaxRoutes; ++m) {
            if (m < nr) {
              const float a0 = __shfl_sync(0xffffffffu, actv[m], kb);
              const float a1 = __shfl_sync(0xffffffffu, actv[m], kb + 1);
              const float a2 = __shfl_sync(0xffffffffu, actv[m], kb + 8);
              const float a3 = __shfl_sync(0xffffffffu, actv[m], kb + 9);
              gs_lo[m] = fmaf(w3, a3, fmaf(w2v, a2, fmaf(w1, a1,
                          fmaf(w0, a0, gs_lo[m]))));
              gs_hi[m] = fmaf(v3, a3, fmaf(v2, a2, fmaf(v1, a1,
                          fmaf(v0, a0, gs_hi[m]))));
            }
          }
        }
      }
      if (qmask) {
        const uint16_t sc2 = *reinterpret_cast<const uint16_t*>(
            &s_slot[g * kN + nt2 * 64 + r_out * 8 + 2 * word_idx]);
        const float slo = e8m0_half_scale(static_cast<uint8_t>(sc2 & 0xFF));
        const float shi = e8m0_half_scale(static_cast<uint8_t>(sc2 >> 8));
#pragma unroll
        for (int m = 0; m < kMaxRoutes; ++m) {
          if (m < nr) {
            acc_lo[m] = fmaf(gs_lo[m], slo, acc_lo[m]);
            acc_hi[m] = fmaf(gs_hi[m], shi, acc_hi[m]);
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < kMaxRoutes; ++m) {
      if (m < nr) {
        s_red[warp][m][lane][0] = acc_lo[m];
        s_red[warp][m][lane][1] = acc_hi[m];
      }
    }
    __syncthreads();
    if (warp == 0) {
      const int col_lo = nt2 * 64 + j_lo * 8 + r_out;
      const int col_hi = nt2 * 64 + j_hi * 8 + r_out;
#pragma unroll
      for (int m = 0; m < kMaxRoutes; ++m) {
        if (m < nr) {
          float vlo = 0.0f;
          float vhi = 0.0f;
#pragma unroll
          for (int s = 0; s < kSplits; ++s) {
            vlo += s_red[s][m][lane][0];
            vhi += s_red[s][m][lane][1];
          }
          const size_t base = static_cast<size_t>(s_routes[m]) * kN;
          out[base + col_lo] = __float2bfloat16(vlo);
          out[base + col_hi] = __float2bfloat16(vhi);
        }
      }
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" void sm86_sparse_w2_grouped_launch(
    void* stream,
    const void* x,
    const void* sorted_ids,
    const void* expert_ids,
    const void* num_tokens_padded,
    const void* w2,
    const void* s2,
    void* out,
    int num_routes,
    int block_size,
    int max_blocks) {
  dim3 grid(kNumOutTiles, max_blocks);
  sm86_sparse_w2_grouped_kernel<<<grid, 256, 0,
                                   reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<const int32_t*>(sorted_ids),
      reinterpret_cast<const int32_t*>(expert_ids),
      reinterpret_cast<const int32_t*>(num_tokens_padded),
      reinterpret_cast<const int32_t*>(w2),
      reinterpret_cast<const uint8_t*>(s2),
      reinterpret_cast<__nv_bfloat16*>(out),
      num_routes,
      block_size);
}
