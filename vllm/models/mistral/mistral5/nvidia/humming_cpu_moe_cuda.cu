#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <chrono>
#include <thread>
#include <sched.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include "humming_cpu_moe_shared.h"

static_assert(offsetof(CpuMoeMailbox, miss_toks) % 16 == 0,
              "miss_toks must be 16B aligned");
static_assert(offsetof(CpuMoeMailbox, miss_weights) % 16 == 0,
              "miss_weights must be 16B aligned");
static_assert(offsetof(RemoteVaultMailbox, done) == 64,
              "RemoteVaultMailbox::done must start on cache line 1");
static_assert(offsetof(RemoteVaultMailbox, layer_idx) == 128,
              "RemoteVaultMailbox::layer_idx must start on cache line 2");
static_assert(offsetof(RemoteVaultMailbox, vault_topk_ids) % 16 == 0,
              "vault_topk_ids must be 16B aligned");
static_assert(offsetof(RemoteVaultMailbox, vault_weights) % 16 == 0,
              "vault_weights must be 16B aligned");
static_assert(CPU_MOE_MAX_M <= 8,
              "row masks must fit in top 8 bits of dev_seq[1]");

constexpr uint32_t SEQ24_MASK = 0x00FFFFFFu;

extern "C" void cpu_moe_set_vault_x_ptr(const void* vmb_host_ptr);

namespace {

static int parse_spin_ms_env(const char* name) {
    const char* s = std::getenv(name);
    if (s == nullptr) return 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0) return 0;
    if (v > 60000) v = 60000;
    return static_cast<int>(v);
}

// System-scope release store and ld.global.cv cache-bypass loads for the
// zero-copy CpuMoeMailbox handed off to the host (PCIe, no native system atomics).
__device__ __forceinline__ void store_release_sys_u32(volatile uint32_t* ptr,
                                                      uint32_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val)
                 : "memory");
#else
    __threadfence_system();
    *ptr = val;
#endif
}

__device__ __forceinline__ uint32_t load_acquire_sys_u32(
    const volatile uint32_t* ptr) {
    uint32_t val;
#if __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(val) : "l"(ptr) : "memory");
#else
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(val) : "l"(ptr));
    __threadfence_system();
#endif
    return val;
}

__device__ __forceinline__ float load_cv_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t load_cv_u32(
    const volatile uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cv.u32 %0, [%1];"
                 : "=r"(val)
                 : "l"(const_cast<const uint32_t*>(ptr))
                 : "memory");
    return val;
}

__device__ __forceinline__ int32_t load_cv_i32(const int32_t* ptr) {
#if __CUDA_ARCH__ >= 700
    int32_t val;
    asm volatile("ld.global.cv.s32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint16_t load_cv_u16(const uint16_t* ptr) {
#if __CUDA_ARCH__ >= 700
    uint16_t val;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(val) : "l"(ptr) : "memory");
    return val;
#else
    return *ptr;
#endif
}

// 128-bit ld.global.cv vector loads for system-scope (bypass L1/L2)
// reads of the host-mapped mailbox. Used by the vault unpack and join
// kernels when the source/destination pointers are 16-byte aligned.
__device__ __forceinline__ uint4 load_cv_v4_u32(
    const uint32_t* __restrict__ ptr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ int4 load_cv_v4_s32(
    const int32_t* __restrict__ ptr) {
    int4 v;
    asm volatile("ld.global.cv.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float4 load_cv_v4_f32(
    const float* __restrict__ ptr) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

static_assert(CPU_MOE_MAX_M % 4 == 0 && CPU_MOE_MAX_M <= 8,
              "CPU_MOE_MAX_M must be a multiple of 4 and <= 8");
static_assert(VAULT_MAX_TOPK <= 32,
              "VAULT_MAX_TOPK must fit in uint32_t bitmask");

__device__ __forceinline__ int pack_active_rows(
    int M, uint32_t row_mask, uint32_t* packed_out) {
    uint32_t packed = 0u;
    int n = 0;
    for (int m = 0; m < M; ++m) {
        if ((row_mask & (1u << m)) != 0u) {
            packed |= static_cast<uint32_t>(m) << (n << 2);
            ++n;
        }
    }
    *packed_out = packed;
    return n;
}

__device__ __forceinline__ void copy_bf16_masked_vec(
    uint16_t* __restrict__ dst, const uint16_t* __restrict__ src,
    int M, int K, uint32_t row_mask) {
    uint32_t packed = 0u;
    const int n_active = pack_active_rows(M, row_mask, &packed);
    if (n_active == 0) return;
    const int tid = threadIdx.x;
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(dst) |
           reinterpret_cast<uintptr_t>(src)) & 15u) == 0);
    if (aligned && (K & 7) == 0) {
        const int vec_per_row = K >> 3;
        const int total_vec = n_active * vec_per_row;
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (int idx = tid; idx < total_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed >> (r << 2)) & 0xFu);
            const int off = m * vec_per_row + c;
            d4[off] = s4[off];
        }
    } else {
        const int total_elems = n_active * K;
        for (int idx = tid; idx < total_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed >> (r << 2)) & 0xFu);
            const int off = m * K + c;
            dst[off] = src[off];
        }
    }
}

// Stages vault route/weight/active-row payloads into RemoteVaultMailbox
// without issuing a fence or ringing the doorbell (caller coalesces the
// fence when both CPU and Vault are active).
__device__ __forceinline__ void stage_vault_payload(
    const int32_t* __restrict__ s_topk_ids,
    const float* __restrict__ s_weights,
    RemoteVaultMailbox* __restrict__ vmb,
    const uint16_t* __restrict__ x_bf16,
    int M, int topk, int K, uint32_t vault_row_mask) {
    const int tid = threadIdx.x;
    const int total_k = M * topk;
    const bool k_aligned =
        (((reinterpret_cast<uintptr_t>(s_topk_ids) |
           reinterpret_cast<uintptr_t>(vmb->vault_topk_ids) |
           reinterpret_cast<uintptr_t>(s_weights) |
           reinterpret_cast<uintptr_t>(vmb->vault_weights)) &
          15u) == 0);
    if (k_aligned && (total_k & 3) == 0) {
        const int vec_k = total_k >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(s_topk_ids);
        int4* dst4 = reinterpret_cast<int4*>(vmb->vault_topk_ids);
        for (int i = tid; i < vec_k; i += blockDim.x) {
            dst4[i] = src4[i];
        }
        const float4* srcf4 = reinterpret_cast<const float4*>(s_weights);
        float4* dstf4 = reinterpret_cast<float4*>(vmb->vault_weights);
        for (int i = tid; i < vec_k; i += blockDim.x) {
            dstf4[i] = srcf4[i];
        }
    } else {
        for (int i = tid; i < total_k; i += blockDim.x) {
            vmb->vault_topk_ids[i] = s_topk_ids[i];
            vmb->vault_weights[i] = s_weights[i];
        }
    }
    copy_bf16_masked_vec(vmb->x_bf16, x_bf16, M, K, vault_row_mask);
}

// Standalone dual-vault dispatch (used when n_miss == 0). Stages both primary
// and peer vault payloads before ONE coalesced __threadfence_system().
__device__ __forceinline__ void dispatch_dual_vault_stage(
    const int32_t* __restrict__ s_topk_ids,
    const float* __restrict__ s_weights,
    RemoteVaultMailbox* __restrict__ vmb,
    uint32_t* __restrict__ vault_dev_seq,
    int n_vault, uint32_t vault_row_mask,
    const int32_t* __restrict__ s_topk_ids2,
    const float* __restrict__ s_weights2,
    RemoteVaultMailbox* __restrict__ peer_vmb,
    uint32_t* __restrict__ peer_dev_seq,
    int n_vault2, uint32_t vault2_row_mask,
    const uint16_t* __restrict__ x_bf16,
    int layer_idx, int M, int topk, int K) {
    const int tid = threadIdx.x;
    const bool fire0 = (vmb != nullptr && vault_dev_seq != nullptr && n_vault > 0);
    const bool fire1 = (peer_vmb != nullptr && peer_dev_seq != nullptr && n_vault2 > 0);
    if (fire0) {
        stage_vault_payload(s_topk_ids, s_weights, vmb, x_bf16,
                            M, topk, K, vault_row_mask);
    }
    if (fire1) {
        stage_vault_payload(s_topk_ids2, s_weights2, peer_vmb, x_bf16,
                            M, topk, K, vault2_row_mask);
    }
    if (fire0 || fire1) {
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t vseq0 = 0u;
        uint32_t vseq1 = 0u;
        if (vmb != nullptr && vault_dev_seq != nullptr) {
            if (n_vault > 0) {
                vmb->layer_idx = layer_idx;
                vmb->M = M;
                vmb->topk = topk;
                vmb->n_vault_routes = n_vault;
                vseq0 = (vault_dev_seq[0] + 1u) & SEQ24_MASK;
                if (vseq0 == 0u) vseq0 = 1u;
                vault_dev_seq[0] = vseq0;
                vault_dev_seq[1] = ((vault_row_mask & 0xFFu) << 24) | vseq0;
            } else {
                vault_dev_seq[1] = 0u;
            }
        }
        if (peer_vmb != nullptr && peer_dev_seq != nullptr) {
            if (n_vault2 > 0) {
                peer_vmb->layer_idx = layer_idx;
                peer_vmb->M = M;
                peer_vmb->topk = topk;
                peer_vmb->n_vault_routes = n_vault2;
                vseq1 = (peer_dev_seq[0] + 1u) & SEQ24_MASK;
                if (vseq1 == 0u) vseq1 = 1u;
                peer_dev_seq[0] = vseq1;
                peer_dev_seq[1] = ((vault2_row_mask & 0xFFu) << 24) | vseq1;
            } else {
                peer_dev_seq[1] = 0u;
            }
        }
        if (vseq0 != 0u || vseq1 != 0u) {
            __threadfence_system();
            if (vseq0 != 0u) {
                store_release_sys_u32(&vmb->doorbell, vseq0);
            }
            if (vseq1 != 0u) {
                store_release_sys_u32(&peer_vmb->doorbell, vseq1);
            }
        }
    }
}


// Single-CTA (256 threads) CUDA-graph-capturable hybrid dispatch kernel:
// Classifies topk_ids against slot_of, masks misses to -1 in hit_topk_ids,
// boosts Freq-LRU scores on hits, packs missed routes + BF16 activations into
// pinned zero-copy CpuMoeMailbox, and rings system-coherent doorbell.
constexpr int CPU_MOE_ALIGN_MAX_EXPERTS = 1024;

// Fused moe_align_block_size (small-batch reference) + remap_expert_ids
// epilogue. Runs on the hit-only routes inside hybrid_dispatch_kernel and
// vault_unpack_and_align_kernel so decode skips separate align/remap launches.
// Uses a 256-thread parallel warp-scan over num_experts (<=1024), active-only
// slot_of lookups, and parallel SMEM route-rank placement (num_routes<=128)
// to match _moe_align_block_size_small_batch_expert bit-for-bit with zero
// serial 512-iteration thread-0 bottleneck.
__device__ void fused_align_epilogue(
    const int32_t* __restrict__ hit_topk_ids,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_padded_out,
    const int32_t* __restrict__ slot_of,
    int layer_idx, int num_experts, int num_routes,
    int block_size, int max_pad) {
  __shared__ int s_cnt[CPU_MOE_ALIGN_MAX_EXPERTS];
  __shared__ int s_cum[CPU_MOE_ALIGN_MAX_EXPERTS];
  __shared__ int s_warp_totals[8];
  __shared__ int32_t s_routes[128];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  for (int e = tid; e < num_experts; e += blockDim.x) {
    s_cnt[e] = 0;
  }
  for (int j = tid; j < max_pad; j += blockDim.x) {
    sorted_ids[j] = num_routes;
  }
  const int max_blocks = (max_pad + block_size - 1) / block_size;
  for (int j = tid; j < max_blocks; j += blockDim.x) {
    expert_ids[j] = -1;
  }
  __syncthreads();

  if (num_routes <= 128) {
    for (int r = tid; r < num_routes; r += blockDim.x) {
      const int e = hit_topk_ids[r];
      s_routes[r] = e;
      if (e >= 0 && e < num_experts) {
        atomicAdd(&s_cnt[e], 1);
      }
    }
  } else {
    for (int r = tid; r < num_routes; r += blockDim.x) {
      const int e = hit_topk_ids[r];
      if (e >= 0 && e < num_experts) {
        atomicAdd(&s_cnt[e], 1);
      }
    }
  }
  __syncthreads();

  // Parallel exclusive prefix sum over up to 1024 experts (4 experts/thread
  // across 256 threads = 8 warps).
  const int base_e = tid * 4;
  int len[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int e = base_e + k;
    const int c = (e < num_experts) ? s_cnt[e] : 0;
    len[k] = (c > 0) ? (((c + block_size - 1) / block_size) * block_size) : 0;
  }
  const int tsum = len[0] + len[1] + len[2] + len[3];
  int scan = tsum;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int n = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane >= off) scan += n;
  }
  if (lane == 31) {
    s_warp_totals[warp] = scan;
  }
  __syncthreads();
  if (warp == 0) {
    int wv = (lane < 8) ? s_warp_totals[lane] : 0;
#pragma unroll
    for (int off = 1; off < 8; off <<= 1) {
      const int n = __shfl_up_sync(0xffffffffu, wv, off);
      if (lane >= off) wv += n;
    }
    if (lane < 8) {
      s_warp_totals[lane] = wv;
    }
  }
  __syncthreads();
  const int warp_prefix = (warp > 0) ? s_warp_totals[warp - 1] : 0;
  const int excl = warp_prefix + scan - tsum;
  int running = excl;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int e = base_e + k;
    if (e < num_experts) {
      s_cum[e] = running;
    }
    running += len[k];
  }
  if (tid == 255) {
    *num_tokens_padded_out = s_warp_totals[7];
  }
  __syncthreads();

  // Ascending-route placement into sorted_ids (bit-exact with small-batch ref).
  if (num_routes <= 128) {
    for (int r = tid; r < num_routes; r += blockDim.x) {
      const int e = s_routes[r];
      if (e >= 0 && e < num_experts) {
        int rank = 0;
        for (int j = 0; j < r; ++j) {
          if (s_routes[j] == e) ++rank;
        }
        sorted_ids[s_cum[e] + rank] = r;
      }
    }
  } else if (tid == 0) {
    for (int e = 0; e < num_experts; ++e) s_cnt[e] = 0;
    for (int r = 0; r < num_routes; ++r) {
      const int e = hit_topk_ids[r];
      if (e >= 0 && e < num_experts) {
        sorted_ids[s_cum[e] + s_cnt[e]] = r;
        ++s_cnt[e];
      }
    }
  }
  __syncthreads();

  // Parallel expert_ids fill + remap ONLY for active experts (cnt > 0).
  const int safe_layer = layer_idx >= 0 ? layer_idx : 0;
  const int layer_base = safe_layer * num_experts;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    const int cnt = s_cnt[e];
    if (cnt > 0) {
      const int start_blk = s_cum[e] / block_size;
      const int n_blks = (cnt + block_size - 1) / block_size;
      const int mapped = slot_of[layer_base + e];
      const int slot = mapped < 0 ? 0 : mapped;
      for (int b = 0; b < n_blks; ++b) {
        expert_ids[start_blk + b] = slot;
      }
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void select_victim_slot(
    int tid, int n_slots, int64_t cur_step, int layer_idx,
    int num_experts, int num_layers, int layer_dist_weight,
    const int32_t* __restrict__ owner,
    const int64_t* __restrict__ usage,
    const int64_t* __restrict__ last_step,
    uint64_t* key_scratch, uint64_t* best_key_out
) {
    uint64_t my_key = 0x3FFFFFFFFFFFFFFFULL;
    for (int s = tid; s < n_slots; s += blockDim.x) {
        if (last_step[s] < cur_step) {
            int64_t score = 0;
            if (owner[s] >= 0) {
                const int mod_layers = num_layers > 0 ? num_layers : 28;
                const int own_layer = owner[s] / num_experts;
                int fwd_dist = (own_layer - layer_idx) % mod_layers;
                if (fwd_dist < 0) fwd_dist += mod_layers;
                const int w = layer_dist_weight > 0 ? layer_dist_weight : 0;
                score = usage[s] - (int64_t)fwd_dist * w;
                if (score < 1) score = 1;
            }
            const uint64_t k = ((uint64_t)score << 16) | (uint64_t)s;
            if (k < my_key) my_key = k;
        }
    }
    key_scratch[tid] = my_key;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && key_scratch[tid] > key_scratch[tid + stride]) {
            key_scratch[tid] = key_scratch[tid + stride];
        }
        __syncthreads();
    }
    *best_key_out = key_scratch[0];
}

static int knob_int_env(const char* name, int dflt) {
    const char* s = getenv(name);
    if (s == nullptr) return dflt;
    char* end = nullptr;
    const long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0 || v > 2147483647L) return dflt;
    return static_cast<int>(v);
}

__global__ void hybrid_dispatch_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ hit_topk_ids,
    int32_t* __restrict__ tok_hit_counts,
    int32_t* __restrict__ slot_of,
    int64_t* __restrict__ usage,
    int64_t* __restrict__ last_step,
    int64_t* __restrict__ step_ptr,
    uint32_t* __restrict__ dev_seq,      // [2]: [0]=monotonic seq, [1]=expected_seq (0 if no miss)
    int64_t* __restrict__ stats,         // [3]: calls, active, misses
    CpuMoeMailbox* __restrict__ mb,
    int32_t* __restrict__ owner,
    int32_t* __restrict__ miss_count,
    int32_t* __restrict__ fetch_slots,
    int32_t* __restrict__ fetch_experts,
    int32_t* __restrict__ fetch_count,
    int layer_idx, int num_experts, int M, int topk, int K,
    const int32_t* __restrict__ active_n_slots_ptr,
    int promote_thresh, int max_promote,
    int32_t* __restrict__ vault_slot_of,
    uint32_t* __restrict__ vault_dev_seq,
    RemoteVaultMailbox* __restrict__ vmb,
    int64_t* __restrict__ ghost_step,
    int64_t* __restrict__ route_counts,
    int hit_bonus,
    int max_bonus,
    int32_t* __restrict__ align_sorted_ids = nullptr,
    int32_t* __restrict__ align_expert_ids = nullptr,
    int32_t* __restrict__ align_num_tokens_padded = nullptr,
    int moe_block_size = 0,
    int w2_block_size = 0,
    int32_t* __restrict__ align_sorted_ids2 = nullptr,
    int32_t* __restrict__ align_expert_ids2 = nullptr,
    int32_t* __restrict__ align_num_tokens_padded2 = nullptr,
    int num_layers = 28,
    int layer_dist_weight = 2,
    int brake_pct = 92,
    int vault_promote_thresh = 0,
    int ghost_window = 1024,
    int vault_swap_enabled = 0,
    int dedup_x_bf16 = 0,
    uint32_t* __restrict__ peer_vault_dev_seq = nullptr,
    RemoteVaultMailbox* __restrict__ peer_vmb = nullptr
) {
    __shared__ int s_n_miss;
    __shared__ int s_n_vault;
    __shared__ int s_n_vault2;
    __shared__ uint32_t s_miss_row_mask;
    __shared__ uint32_t s_vault_row_mask;
    __shared__ uint32_t s_vault2_row_mask;
    __shared__ int64_t s_cur_step;
    __shared__ int s_n_promo;
    __shared__ int s_n_gpu_hits;
    __shared__ int s_cand_e[4];
    __shared__ uint8_t s_cand_ghost[4];
    __shared__ uint64_t s_key[256];
    __shared__ int s_cand_mc[4];

    __shared__ int s_n_active_routes;
    __shared__ __align__(16) int s_miss_eids[CPU_MOE_MAX_MISS];
    __shared__ __align__(16) int s_miss_ntoks[CPU_MOE_MAX_MISS];
    __shared__ __align__(16) int s_miss_toks[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    __shared__ __align__(16) float s_miss_weights[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    __shared__ __align__(16) int s_vault_topk_ids[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    __shared__ __align__(16) float s_vault_weights[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    __shared__ __align__(16) int s_vault2_topk_ids[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    __shared__ __align__(16) float s_vault2_weights[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    __shared__ __align__(16) int s_hash_e[256];
    __shared__ __align__(16) int s_hash_j[256];
    __shared__ int s_tok_hit_counts[CPU_MOE_MAX_M];
    const int tid = threadIdx.x;
    const int layer_base = layer_idx * num_experts;
    const bool vault_enabled =
        vmb != nullptr && vault_slot_of != nullptr && vault_dev_seq != nullptr;
    const bool peer_vault_enabled =
        vault_enabled && peer_vmb != nullptr && peer_vault_dev_seq != nullptr;
    // Per-launch dynamic slot count so CUDA-graph captures observe
    // elastic VMM growth/shrink without recapturing.
    const int n_slots = *active_n_slots_ptr;

    if (tid == 0) {
        // Publish any completed GPU0<->GPU1 vault swaps before classifying
        // routes so newly swapped victims are immediately routable to Vault.
        if (vault_enabled && vault_swap_enabled != 0 &&
            load_cv_u32(&vmb->swap.enabled) != 0) {
            uint32_t pub = load_cv_u32(&vmb->swap.published);
            const uint32_t comp = load_cv_u32(&vmb->swap.completed);
            const uint32_t orig_pub = pub;
            while (pub != comp) {
                const int idx = static_cast<int>(pub & VAULT_SWAP_RING_MASK);
                const int v_slot = load_cv_i32(&vmb->swap.ring[idx].vault_slot);
                const int swapped_owner =
                    load_cv_i32(&vmb->swap.ring[idx].old_owner);
                if (swapped_owner >= 0 && v_slot >= 0) {
                    vault_slot_of[swapped_owner] = v_slot;
                }
                ++pub;
            }
            if (pub != orig_pub) {
                store_release_sys_u32(&vmb->swap.published, pub);
            }
        }
        int64_t cur_step = *step_ptr + 1;
        if (cur_step < 2) cur_step = 2;
        *step_ptr = cur_step;
        s_cur_step = cur_step;
        s_n_miss = 0;
        s_n_vault = 0;
        s_n_vault2 = 0;
        s_miss_row_mask = 0u;
        s_vault_row_mask = 0u;
        s_vault2_row_mask = 0u;
        s_n_active_routes = 0;
    }
    if (tid < M) s_tok_hit_counts[tid] = 0;
    for (int i = tid; i < 256; i += blockDim.x) {
        s_hash_e[i] = -1;
        s_hash_j[i] = -1;
    }
    for (int i = tid; i < M * topk; i += blockDim.x) {
        s_vault_topk_ids[i] = -1;
        s_vault_weights[i] = 0.0f;
        if (peer_vault_enabled) {
            s_vault2_topk_ids[i] = -1;
            s_vault2_weights[i] = 0.0f;
        }
    }
    __syncthreads();

    const int64_t cur_step = s_cur_step;
    const int total_routes = M * topk;
    for (int r = tid; r < total_routes; r += blockDim.x) {
        const int m = r / topk;
        const int e = topk_ids[r];
        if (e < 0 || e >= num_experts) {
            hit_topk_ids[r] = -1;
            if (vault_enabled) s_vault_topk_ids[r] = -1;
            continue;
        }
        atomicAdd(&s_n_active_routes, 1);
        if (route_counts != nullptr) {
            atomicAdd(
                reinterpret_cast<unsigned long long*>(
                    &route_counts[layer_base + e]),
                8ull);
        }
        const int s = slot_of[layer_base + e];
        if (s >= 0) {
            hit_topk_ids[r] = e;
            if (vault_enabled) s_vault_topk_ids[r] = -1;
            atomicAdd(&s_tok_hit_counts[m], 1);
            atomicExch(&miss_count[layer_base + e], 0);
            last_step[s] = cur_step;
            int64_t old_val = usage[s];
            for (;;) {
                int64_t base_u =
                    old_val > cur_step ? old_val : cur_step;
                int64_t new_val = base_u + hit_bonus;
                if (new_val > cur_step + max_bonus) {
                    new_val = cur_step + max_bonus;
                }
                unsigned long long old_bits =
                    static_cast<unsigned long long>(old_val);
                unsigned long long new_bits =
                    static_cast<unsigned long long>(new_val);
                unsigned long long prev = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&usage[s]),
                    old_bits, new_bits);
                if (prev == old_bits) break;
                old_val = static_cast<int64_t>(prev);
            }
        } else {
            const int vs = vault_enabled ? vault_slot_of[layer_base + e] : -1;
            if (vs >= 0 && (vs & VAULT_PEER_SLOT_FLAG) == 0) {
                hit_topk_ids[r] = -1;
                s_vault_topk_ids[r] = e;
                s_vault_weights[r] = topk_weights[r];
                atomicAdd(&s_n_vault, 1);
                atomicOr(&s_vault_row_mask, 1u << m);
            } else if (peer_vault_enabled && vs >= 0 &&
                       (vs & VAULT_PEER_SLOT_FLAG) != 0) {
                hit_topk_ids[r] = -1;
                s_vault_topk_ids[r] = -1;
                s_vault2_topk_ids[r] = e;
                s_vault2_weights[r] = topk_weights[r];
                atomicAdd(&s_n_vault2, 1);
                atomicOr(&s_vault2_row_mask, 1u << m);
            } else {
                hit_topk_ids[r] = -1;
                if (vault_enabled) s_vault_topk_ids[r] = -1;
                atomicOr(&s_miss_row_mask, 1u << m);
                // Register the miss expert in the shared linear-probe hash.
                unsigned h =
                    (static_cast<unsigned>(e) * 2654435761u) & 255u;
                for (int probe = 0; probe < 256; ++probe) {
                    unsigned hh = (h + probe) & 255u;
                    // Lock-free claim: CAS an empty bucket (-1 -> e).
                    const int prev = atomicCAS(&s_hash_e[hh], -1, e);
                    if (prev == e) {
                        break;  // already registered
                    }
                    if (prev == -1) {
                        const int slot_idx = atomicAdd(&s_n_miss, 1);
                        s_hash_j[hh] = slot_idx;
                        if (slot_idx < CPU_MOE_MAX_MISS) {
                            s_miss_eids[slot_idx] = e;
                            s_miss_ntoks[slot_idx] = 0;
                        }
                        break;
                    }
                }
            }
        }
    }
    __syncthreads();
    // Append routes for registered miss experts (hash is now stable).
    const int n_miss_reg =
        s_n_miss < CPU_MOE_MAX_MISS ? s_n_miss : CPU_MOE_MAX_MISS;
    if (n_miss_reg > 0) {
        for (int r = tid; r < total_routes; r += blockDim.x) {
            const int m = r / topk;
            const int e = topk_ids[r];
            if (e < 0 || e >= num_experts) continue;
            if (slot_of[layer_base + e] >= 0) continue;
            if (vault_enabled) {
                const int vs = vault_slot_of[layer_base + e];
                if (vs >= 0 &&
                    ((vs & VAULT_PEER_SLOT_FLAG) == 0 || peer_vault_enabled)) {
                    continue;
                }
            }
            unsigned h =
                (static_cast<unsigned>(e) * 2654435761u) & 255u;
            for (int probe = 0; probe < 256; ++probe) {
                unsigned hh = (h + probe) & 255u;
                if (s_hash_e[hh] == -1) break;
                if (s_hash_e[hh] != e) continue;
                const int slot_idx = s_hash_j[hh];
                if (slot_idx >= 0 && slot_idx < CPU_MOE_MAX_MISS) {
                    int nt = atomicAdd(&s_miss_ntoks[slot_idx], 1);
                    if (nt < CPU_MOE_MAX_M) {
                        s_miss_toks[slot_idx][nt] = m;
                        s_miss_weights[slot_idx][nt] =
                            topk_weights[r];
                    } else {
                        atomicSub(&s_miss_ntoks[slot_idx], 1);
                    }
                }
                break;
            }
        }
    }
    __syncthreads();
    if (tid < M) tok_hit_counts[tid] = s_tok_hit_counts[tid];
    const int n_miss = n_miss_reg;
    const int n_vault = s_n_vault;
    const int n_vault2 = s_n_vault2;
    const uint32_t miss_row_mask = s_miss_row_mask;
    const uint32_t vault_row_mask = s_vault_row_mask;
    const uint32_t vault2_row_mask = s_vault2_row_mask;
    if (tid == 0) {
        stats[0] += 1;
        stats[1] += s_n_active_routes;
        stats[2] += n_miss;
    }
    if (n_miss > 0) {
        // Zero inactive tail slots [nt..CPU_MOE_MAX_M) only for active misses.
        for (int idx = tid; idx < n_miss * CPU_MOE_MAX_M; idx += blockDim.x) {
            const int j = idx / CPU_MOE_MAX_M;
            const int k_slot = idx - j * CPU_MOE_MAX_M;
            if (k_slot >= s_miss_ntoks[j]) {
                s_miss_toks[j][k_slot] = 0;
                s_miss_weights[j][k_slot] = 0.0f;
            }
        }
        __syncthreads();
        // Flush ONLY active n_miss entries (10-40x smaller PCIe write) and
        // active miss rows of x_bf16. When Vault is also active, stage its
        // payload before ONE coalesced __threadfence_system() and ring Vault
        // first to give PCIe x1 GPU1 a head start.
        for (int i = tid; i < n_miss; i += blockDim.x) {
            mb->miss_eids[i] = s_miss_eids[i];
            mb->miss_ntoks[i] = s_miss_ntoks[i];
        }
        {
            const int vec_miss = (n_miss * CPU_MOE_MAX_M) >> 2;
            const uint4* src4 =
                reinterpret_cast<const uint4*>(s_miss_toks);
            uint4* dst4 = reinterpret_cast<uint4*>(mb->miss_toks);
            for (int i = tid; i < vec_miss; i += blockDim.x) {
                dst4[i] = src4[i];
            }
            const float4* srcf4 =
                reinterpret_cast<const float4*>(s_miss_weights);
            float4* dstf4 = reinterpret_cast<float4*>(mb->miss_weights);
            for (int i = tid; i < vec_miss; i += blockDim.x) {
                dstf4[i] = srcf4[i];
            }
        }
        const uint32_t overlap_mask =
            (dedup_x_bf16 != 0 && vault_enabled && n_vault > 0)
                ? (miss_row_mask & vault_row_mask)
                : 0u;
        const uint32_t mb_x_mask = miss_row_mask & ~overlap_mask;
        if (mb_x_mask != 0u) {
            copy_bf16_masked_vec(mb->x_bf16, x_bf16, M, K, mb_x_mask);
        }
        if (vault_enabled && n_vault > 0) {
            stage_vault_payload(s_vault_topk_ids, s_vault_weights,
                                vmb, x_bf16, M, topk, K, vault_row_mask);
        }
        if (peer_vault_enabled && n_vault2 > 0) {
            stage_vault_payload(s_vault2_topk_ids, s_vault2_weights,
                                peer_vmb, x_bf16, M, topk, K, vault2_row_mask);
        }
        __syncthreads();
        if (tid == 0) {
            mb->layer_idx = layer_idx;
            mb->M = M;
            mb->n_miss_experts = n_miss;
            mb->miss_row_mask = miss_row_mask;
            mb->alt_x_row_mask = overlap_mask;
            uint32_t seq = (dev_seq[0] + 1u) & SEQ24_MASK;
            if (seq == 0u) seq = 1u;
            dev_seq[0] = seq;
            dev_seq[1] = ((miss_row_mask & 0xFFu) << 24) | seq;
            uint32_t vseq = 0;
            uint32_t vseq2 = 0;
            if (vault_enabled) {
                if (n_vault > 0) {
                    vmb->layer_idx = layer_idx;
                    vmb->M = M;
                    vmb->topk = topk;
                    vmb->n_vault_routes = n_vault;
                    vseq = (vault_dev_seq[0] + 1u) & SEQ24_MASK;
                    if (vseq == 0u) vseq = 1u;
                    vault_dev_seq[0] = vseq;
                    vault_dev_seq[1] = ((vault_row_mask & 0xFFu) << 24) | vseq;
                } else {
                    vault_dev_seq[1] = 0;
                }
            }
            if (peer_vault_enabled) {
                if (n_vault2 > 0) {
                    peer_vmb->layer_idx = layer_idx;
                    peer_vmb->M = M;
                    peer_vmb->topk = topk;
                    peer_vmb->n_vault_routes = n_vault2;
                    vseq2 = (peer_vault_dev_seq[0] + 1u) & SEQ24_MASK;
                    if (vseq2 == 0u) vseq2 = 1u;
                    peer_vault_dev_seq[0] = vseq2;
                    peer_vault_dev_seq[1] =
                        ((vault2_row_mask & 0xFFu) << 24) | vseq2;
                } else {
                    peer_vault_dev_seq[1] = 0;
                }
            }
            __threadfence_system();
            if (vseq != 0) {
                store_release_sys_u32(&vmb->doorbell, vseq);
            }
            if (vseq2 != 0) {
                store_release_sys_u32(&peer_vmb->doorbell, vseq2);
            }
            store_release_sys_u32(&mb->doorbell, seq);
        }
    
        // Lazy hot-miss promotion: while the CPU runs the missed routes, swap
        // the hottest missed experts into the LRU local slots and report them
        // via fetch_slots/fetch_experts/fetch_count for async loading.
        const int64_t cur_step = s_cur_step;
        int actual = 0;
        if (max_promote > 0 && promote_thresh > 0) {
            if (tid == 0) {
                s_n_promo = 0;
                s_n_gpu_hits = 0;
                for (int m = 0; m < M; ++m) {
                    s_n_gpu_hits += s_tok_hit_counts[m];
                }
                const bool braked =
                    brake_pct > 0 && brake_pct < 100 &&
                    s_n_active_routes > 0 &&
                    s_n_gpu_hits * 100 >= brake_pct * s_n_active_routes;
                int (&cand_mc)[4] = s_cand_mc;
                if (!braked) {
                for (int j = 0; j < n_miss; ++j) {
                        int e = s_miss_eids[j];
                        int mc = ++miss_count[layer_base + e];
                        bool is_ghost = ghost_window > 0 && ghost_step != nullptr && ghost_step[layer_base + e] > 0 && (cur_step - ghost_step[layer_base + e]) <= ghost_window;
                        int eff_mc = is_ghost ? (mc + promote_thresh) : mc;
                        if (eff_mc >= promote_thresh) {
                            int pos;
                            if (s_n_promo < 4) {
                                pos = s_n_promo++;
                            } else if (eff_mc > cand_mc[3]) {
                                pos = 3;
                            } else {
                                continue;
                            }
                            while (pos > 0 && cand_mc[pos - 1] < eff_mc) {
                                s_cand_e[pos] = s_cand_e[pos - 1];
                                s_cand_ghost[pos] = s_cand_ghost[pos - 1];
                                cand_mc[pos] = cand_mc[pos - 1];
                                --pos;
                            }
                            s_cand_e[pos] = e;
                            s_cand_ghost[pos] = is_ghost ? 1 : 0;
                            cand_mc[pos] = eff_mc;
                        }
                    }
                if (vault_enabled && vault_promote_thresh > 0) {
                    const int total_routes = M * topk;
                    for (int r = 0; r < total_routes; ++r) {
                        const int e = s_vault_topk_ids[r];
                        if (e < 0 || e >= num_experts) continue;
                        bool seen = false;
                        for (int q = 0; q < r; ++q) {
                            if (s_vault_topk_ids[q] == e) {
                                seen = true;
                                break;
                            }
                        }
                        if (seen) continue;
                        const int mc = ++miss_count[layer_base + e];
                        const bool is_ghost =
                            ghost_window > 0 && ghost_step != nullptr &&
                            ghost_step[layer_base + e] > 0 &&
                            (cur_step - ghost_step[layer_base + e]) <= ghost_window;
                        const int eff_mc = is_ghost ? (mc + promote_thresh) : mc;
                        if (eff_mc >= vault_promote_thresh) {
                            int pos;
                            if (s_n_promo < 4) {
                                pos = s_n_promo++;
                            } else if (eff_mc > cand_mc[3]) {
                                pos = 3;
                            } else {
                                continue;
                            }
                            while (pos > 0 && cand_mc[pos - 1] < eff_mc) {
                                s_cand_e[pos] = s_cand_e[pos - 1];
                                s_cand_ghost[pos] = s_cand_ghost[pos - 1];
                                cand_mc[pos] = cand_mc[pos - 1];
                                --pos;
                            }
                            s_cand_e[pos] = e;
                            s_cand_ghost[pos] = is_ghost ? 1 : 0;
                            cand_mc[pos] = eff_mc;
                        }
                    }
                }
                }
                if (s_n_promo > max_promote) s_n_promo = max_promote;
            }
            __syncthreads();

            const int n_promo = s_n_promo;
            for (int p = 0; p < n_promo; ++p) {
                // 256-thread shared-memory tree reduction over slots: find the
                // minimum key ((uint64_t)usage[s] << 16) | s among slots that
                // have been idle since cur_step. Empty elastic-VMM slots win
                // automatically with usage==0 as the minimum key.
                uint64_t best_key;
                select_victim_slot(
                    tid, n_slots, cur_step, layer_idx, num_experts,
                    num_layers, layer_dist_weight, owner, usage, last_step,
                    s_key, &best_key);
                if (tid == 0) {
                    if (best_key != 0x3FFFFFFFFFFFFFFFULL) {
                        const int best_slot = (int)(best_key & 0xFFFFULL);
                        const int e = s_cand_e[p];
                        const int old_owner = owner[best_slot];
                        const int new_owner = layer_base + e;
                        bool ok = true;
                        if (vault_enabled && vault_swap_enabled != 0 &&
                            load_cv_u32(&vmb->swap.enabled) != 0) {
                            const int v_slot = vault_slot_of[new_owner];
                            if (v_slot == -2) {
                                ok = false;
                            } else if (v_slot >= 0 &&
                                       (v_slot & VAULT_PEER_SLOT_FLAG) == 0 &&
                                       old_owner >= 0 &&
                                       old_owner != new_owner) {
                                const int old_vslot = vault_slot_of[old_owner];
                                if (old_vslot == -1) {
                                    const uint32_t head =
                                        load_cv_u32(&vmb->swap.head);
                                    const uint32_t pub =
                                        load_cv_u32(&vmb->swap.published);
                                    if ((head - pub) <
                                        static_cast<uint32_t>(
                                            VAULT_SWAP_RING_CAP)) {
                                        vault_slot_of[new_owner] = -1;
                                        vault_slot_of[old_owner] = -2;
                                        const int idx = static_cast<int>(
                                            head & VAULT_SWAP_RING_MASK);
                                        vmb->swap.ring[idx].vault_slot = v_slot;
                                        vmb->swap.ring[idx].new_owner =
                                            new_owner;
                                        vmb->swap.ring[idx].old_owner =
                                            old_owner;
                                        __threadfence_system();
                                        store_release_sys_u32(
                                            &vmb->swap.head, head + 1);
                                    } else {
                                        ok = false;
                                    }
                                } else if (old_vslot == -2) {
                                    ok = false;
                                }
                            }
                        }
                        if (ok) {
                            if (old_owner >= 0) slot_of[old_owner] = -1;
                            if (old_owner >= 0 && ghost_step != nullptr)
                                ghost_step[old_owner] = cur_step;
                            owner[best_slot] = new_owner;
                            slot_of[new_owner] = best_slot;
                            // Pin promoted slot across remaining layers of this
                            // step so deferred _promo_stream fetches cannot be
                            // evicted before layer-27 join (W10-11 race fix).
                            last_step[best_slot] =
                                cur_step + (num_layers > 0 ? num_layers : 28);
                            usage[best_slot] = cur_step +
                                (s_cand_ghost[p] ? max_bonus : hit_bonus);
                            if (ghost_step != nullptr) ghost_step[new_owner] = 0;
                            miss_count[layer_base + e] = 0;
                            fetch_slots[actual] = best_slot;
                            fetch_experts[actual] = e;
                            ++actual;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            *fetch_count = actual;
        }
    } else {
    // Ring the vault doorbell(s) before the eviction/promotion scan below.
    if (vault_enabled) {
        dispatch_dual_vault_stage(
            s_vault_topk_ids, s_vault_weights,
            vmb, vault_dev_seq, n_vault, vault_row_mask,
            s_vault2_topk_ids, s_vault2_weights,
            peer_vault_enabled ? peer_vmb : nullptr,
            peer_vault_enabled ? peer_vault_dev_seq : nullptr,
            n_vault2, vault2_row_mask,
            x_bf16, layer_idx, M, topk, K);
    }
        const bool vault_promo_active =
            max_promote > 0 && vault_enabled &&
            vault_promote_thresh > 0 && n_vault > 0;
        if (vault_promo_active) {
            const int64_t cur_step = s_cur_step;
            int actual = 0;
            if (tid == 0) {
                s_n_promo = 0;
                s_n_gpu_hits = 0;
                for (int m = 0; m < M; ++m) {
                    s_n_gpu_hits += s_tok_hit_counts[m];
                }
                const bool braked =
                    brake_pct > 0 && brake_pct < 100 &&
                    s_n_active_routes > 0 &&
                    s_n_gpu_hits * 100 >= brake_pct * s_n_active_routes;
                int (&cand_mc)[4] = s_cand_mc;
                if (!braked) {
                    const int total_routes = M * topk;
                    for (int r = 0; r < total_routes; ++r) {
                        const int e = s_vault_topk_ids[r];
                        if (e < 0 || e >= num_experts) continue;
                        bool seen = false;
                        for (int q = 0; q < r; ++q) {
                            if (s_vault_topk_ids[q] == e) {
                                seen = true;
                                break;
                            }
                        }
                        if (seen) continue;
                        const int mc = ++miss_count[layer_base + e];
                        const bool is_ghost =
                            ghost_window > 0 && ghost_step != nullptr &&
                            ghost_step[layer_base + e] > 0 &&
                            (cur_step - ghost_step[layer_base + e]) <= ghost_window;
                        const int eff_mc =
                            is_ghost ? (mc + promote_thresh) : mc;
                        if (eff_mc >= vault_promote_thresh) {
                            int pos;
                            if (s_n_promo < 4) {
                                pos = s_n_promo++;
                            } else if (eff_mc > cand_mc[3]) {
                                pos = 3;
                            } else {
                                continue;
                            }
                            while (pos > 0 && cand_mc[pos - 1] < eff_mc) {
                                s_cand_e[pos] = s_cand_e[pos - 1];
                                s_cand_ghost[pos] = s_cand_ghost[pos - 1];
                                cand_mc[pos] = cand_mc[pos - 1];
                                --pos;
                            }
                            s_cand_e[pos] = e;
                            s_cand_ghost[pos] = is_ghost ? 1 : 0;
                            cand_mc[pos] = eff_mc;
                        }
                    }
                }
                if (s_n_promo > max_promote) s_n_promo = max_promote;
            }
            __syncthreads();
            const int n_promo = s_n_promo;
            for (int p = 0; p < n_promo; ++p) {
                uint64_t best_key;
                select_victim_slot(
                    tid, n_slots, cur_step, layer_idx, num_experts,
                    num_layers, layer_dist_weight, owner, usage, last_step,
                    s_key, &best_key);
                if (tid == 0) {
                    if (best_key != 0x3FFFFFFFFFFFFFFFULL) {
                        const int best_slot = (int)(best_key & 0xFFFFULL);
                        const int e = s_cand_e[p];
                        const int old_owner = owner[best_slot];
                        const int new_owner = layer_base + e;
                        bool ok = true;
                        if (vault_enabled && vault_swap_enabled != 0 &&
                            load_cv_u32(&vmb->swap.enabled) != 0) {
                            const int v_slot = vault_slot_of[new_owner];
                            if (v_slot == -2) {
                                ok = false;
                            } else if (v_slot >= 0 &&
                                       (v_slot & VAULT_PEER_SLOT_FLAG) == 0 &&
                                       old_owner >= 0 &&
                                       old_owner != new_owner) {
                                const int old_vslot = vault_slot_of[old_owner];
                                if (old_vslot == -1) {
                                    const uint32_t head =
                                        load_cv_u32(&vmb->swap.head);
                                    const uint32_t pub =
                                        load_cv_u32(&vmb->swap.published);
                                    if ((head - pub) <
                                        static_cast<uint32_t>(
                                            VAULT_SWAP_RING_CAP)) {
                                        vault_slot_of[new_owner] = -1;
                                        vault_slot_of[old_owner] = -2;
                                        const int idx = static_cast<int>(
                                            head & VAULT_SWAP_RING_MASK);
                                        vmb->swap.ring[idx].vault_slot = v_slot;
                                        vmb->swap.ring[idx].new_owner =
                                            new_owner;
                                        vmb->swap.ring[idx].old_owner =
                                            old_owner;
                                        __threadfence_system();
                                        store_release_sys_u32(
                                            &vmb->swap.head, head + 1);
                                    } else {
                                        ok = false;
                                    }
                                } else if (old_vslot == -2) {
                                    ok = false;
                                }
                            }
                        }
                        if (ok) {
                            if (old_owner >= 0) slot_of[old_owner] = -1;
                            if (old_owner >= 0 && ghost_step != nullptr)
                                ghost_step[old_owner] = cur_step;
                            owner[best_slot] = new_owner;
                            slot_of[new_owner] = best_slot;
                            last_step[best_slot] =
                                cur_step + (num_layers > 0 ? num_layers : 28);
                            usage[best_slot] =
                                cur_step + (s_cand_ghost[p] ? max_bonus : hit_bonus);
                            if (ghost_step != nullptr) ghost_step[new_owner] = 0;
                            miss_count[layer_base + e] = 0;
                            fetch_slots[actual] = best_slot;
                            fetch_experts[actual] = e;
                            ++actual;
                        }
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                dev_seq[1] = 0;
                *fetch_count = actual;
            }
        } else if (tid == 0) {
            dev_seq[1] = 0;
            *fetch_count = 0;
        }
    }

    // Fused align+remap epilogue (hybrid decode only). Runs after the CPU/
    // vault doorbells ring so their async work overlaps with alignment.
    if (align_sorted_ids != nullptr && moe_block_size > 0 &&
        num_experts <= CPU_MOE_ALIGN_MAX_EXPERTS) {
        const int num_routes = M * topk;
        const int max_pad =
            (num_routes < num_experts)
                ? num_routes * moe_block_size
                : ((num_routes + num_experts * (moe_block_size - 1)
                    + moe_block_size - 1)
                   / moe_block_size)
                      * moe_block_size;
        fused_align_epilogue(
            hit_topk_ids, align_sorted_ids, align_expert_ids,
            align_num_tokens_padded, slot_of, layer_idx, num_experts,
            num_routes, moe_block_size, max_pad);
        if (align_sorted_ids2 != nullptr && w2_block_size > 0 &&
            w2_block_size != moe_block_size) {
            const int max_pad2 =
                (num_routes < num_experts)
                    ? num_routes * w2_block_size
                    : ((num_routes + num_experts * (w2_block_size - 1)
                        + w2_block_size - 1)
                       / w2_block_size)
                          * w2_block_size;
            fused_align_epilogue(
                hit_topk_ids, align_sorted_ids2, align_expert_ids2,
                align_num_tokens_padded2, slot_of, layer_idx, num_experts,
                num_routes, w2_block_size, max_pad2);
        }
    }
}

// Single-CTA (256 threads) CUDA-graph-capturable hybrid join kernel:
// Spins on system-coherent mailbox->done, then adds CPU FP32 partial into BF16 output
// (overwriting output if tok_hit_counts[m] == 0 so all-miss tokens never read stale output).
__global__ void hybrid_join_kernel(
    __nv_bfloat16* __restrict__ output,
    const int32_t* __restrict__ tok_hit_counts,
    const uint32_t* __restrict__ dev_seq,
    CpuMoeMailbox* __restrict__ mb,
    int M, int K,
    const uint32_t* __restrict__ vault_dev_seq,
    RemoteVaultMailbox* __restrict__ vmb,
    const uint32_t* __restrict__ peer_vault_dev_seq = nullptr,
    RemoteVaultMailbox* __restrict__ peer_vmb = nullptr
) {
    __shared__ uint32_t s_expected;
    __shared__ uint32_t s_vault_expected;
    __shared__ uint32_t s_vault2_expected;
    __shared__ uint32_t s_hit_mask;
    __shared__ uint32_t s_miss_mask;
    __shared__ uint32_t s_vault_mask;
    __shared__ uint32_t s_vault2_mask;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t raw_seq = dev_seq[1];
        const uint32_t expected = raw_seq & SEQ24_MASK;
        const uint32_t raw_vseq =
            (vmb != nullptr && vault_dev_seq != nullptr) ? vault_dev_seq[1] : 0u;
        const uint32_t vault_expected = raw_vseq & SEQ24_MASK;
        const uint32_t raw_vseq2 =
            (peer_vmb != nullptr && peer_vault_dev_seq != nullptr)
                ? peer_vault_dev_seq[1]
                : 0u;
        const uint32_t vault2_expected = raw_vseq2 & SEQ24_MASK;
        s_expected = expected;
        s_vault_expected = vault_expected;
        s_vault2_expected = vault2_expected;
        if (expected != 0u) {
            while (load_acquire_sys_u32(&mb->done) != expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault_expected != 0u) {
            while (load_acquire_sys_u32(&vmb->done) != vault_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault2_expected != 0u) {
            while (load_acquire_sys_u32(&peer_vmb->done) != vault2_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        uint32_t hmask = 0u;
        for (int m = 0; m < M; ++m) {
            if (tok_hit_counts[m] > 0) hmask |= (1u << m);
        }
        uint32_t mmask = 0u;
        if (expected != 0u) {
            mmask = raw_seq >> 24;
            if (mmask == 0u) {
                mmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(&mb->miss_row_mask));
                if (mmask == 0u) mmask = 0xFFFFFFFFu;
            }
        }
        uint32_t vmask = 0u;
        if (vault_expected != 0u) {
            vmask = raw_vseq >> 24;
            if (vmask == 0u) {
                vmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &vmb->vault_row_mask));
                if (vmask == 0u) vmask = 0xFFFFFFFFu;
            }
        }
        uint32_t vmask2 = 0u;
        if (vault2_expected != 0u) {
            vmask2 = raw_vseq2 >> 24;
            if (vmask2 == 0u) {
                vmask2 = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &peer_vmb->vault_row_mask));
                if (vmask2 == 0u) vmask2 = 0xFFFFFFFFu;
            }
        }
        s_hit_mask = hmask;
        s_miss_mask = mmask;
        s_vault_mask = vmask;
        s_vault2_mask = vmask2;
    }
    __syncthreads();
    const uint32_t expected = s_expected;
    const uint32_t vault_expected = s_vault_expected;
    const uint32_t vault2_expected = s_vault2_expected;
    if (expected == 0 && vault_expected == 0 && vault2_expected == 0) return;
    const uint32_t hit_mask = s_hit_mask;
    const uint32_t miss_mask = s_miss_mask;
    const uint32_t vault_mask = s_vault_mask;
    const uint32_t vault2_mask = s_vault2_mask;
    // Skip hit-only rows (has_hit && !has_miss && !has_vault && !has_vault2);
    // compact all remaining rows into a single 256-thread flat loop so PCIe
    // loads saturate all 8 warps simultaneously instead of 96 threads per row.
    const uint32_t work_mask = (~hit_mask) | miss_mask | vault_mask | vault2_mask;
    uint32_t packed_work = 0u;
    const int n_work = pack_active_rows(M, work_mask, &packed_work);
    if (n_work == 0) return;

    const uintptr_t vmb_addr = (vault_expected != 0)
        ? reinterpret_cast<uintptr_t>(vmb->y_bf16) : 0u;
    const uintptr_t peer_vmb_addr = (vault2_expected != 0)
        ? reinterpret_cast<uintptr_t>(peer_vmb->y_bf16) : 0u;
    const bool aligned =
        (((reinterpret_cast<uintptr_t>(output) |
           reinterpret_cast<uintptr_t>(mb->y_f32) |
           vmb_addr |
           peer_vmb_addr) & 15u) == 0);
    if (aligned && (K & 7) == 0) {
        const int vec_per_row = K >> 3;
        const int total_vec = n_work * vec_per_row;
        for (int idx = tid; idx < total_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed_work >> (r << 2)) & 0xFu);
            const uint32_t bit = 1u << m;
            const bool has_hit = (hit_mask & bit) != 0u;
            const bool has_miss = (miss_mask & bit) != 0u;
            const bool has_vault = (vault_mask & bit) != 0u;
            const bool has_vault2 = (vault2_mask & bit) != 0u;
            const int off = m * K + (c << 3);
            float a[8];
            if (has_hit) {
                const uint4 out4 =
                    *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const __nv_bfloat16*>(output) + off);
                const uint16_t* ot =
                    reinterpret_cast<const uint16_t*>(&out4);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] = __bfloat162float(__ushort_as_bfloat16(ot[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) a[j] = 0.0f;
            }
            if (has_miss) {
                const float4 y0 = load_cv_v4_f32(mb->y_f32 + off);
                const float4 y1 = load_cv_v4_f32(mb->y_f32 + off + 4);
                a[0] += y0.x; a[1] += y0.y;
                a[2] += y0.z; a[3] += y0.w;
                a[4] += y1.x; a[5] += y1.y;
                a[6] += y1.z; a[7] += y1.w;
            }
            if (has_vault) {
                const uint4 v0 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(
                        vmb->y_bf16 + off));
                const uint16_t* vt =
                    reinterpret_cast<const uint16_t*>(&v0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            }
            if (has_vault2) {
                const uint4 v1 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(
                        peer_vmb->y_bf16 + off));
                const uint16_t* vt =
                    reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            }
            __nv_bfloat16 out_bf[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_bf[j] = __float2bfloat16(a[j]);
            }
            *reinterpret_cast<uint4*>(
                reinterpret_cast<__nv_bfloat16*>(output) + off) =
                *reinterpret_cast<const uint4*>(out_bf);
        }
    } else {
        const int total_elems = n_work * K;
        for (int idx = tid; idx < total_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed_work >> (r << 2)) & 0xFu);
            const uint32_t bit = 1u << m;
            const bool has_hit = (hit_mask & bit) != 0u;
            const bool has_miss = (miss_mask & bit) != 0u;
            const bool has_vault = (vault_mask & bit) != 0u;
            const bool has_vault2 = (vault2_mask & bit) != 0u;
            const int off = m * K + c;
            float acc = has_hit ? __bfloat162float(output[off]) : 0.0f;
            if (has_miss) acc += load_cv_f32(&mb->y_f32[off]);
            if (has_vault) {
                acc += __bfloat162float(
                    __ushort_as_bfloat16(load_cv_u16(&vmb->y_bf16[off])));
            }
            if (has_vault2) {
                acc += __bfloat162float(
                    __ushort_as_bfloat16(load_cv_u16(&peer_vmb->y_bf16[off])));
            }
            output[off] = __float2bfloat16(acc);
        }
    }
}

// Multi-CTA (M CTAs x 128 threads, 1 CTA per token row) CUDA-graph-capturable
// fused GPU0 epilogue:
// Phase 1 computes row m's hit-only weighted sum across M SMs in parallel
// BEFORE spinning on mb->done / vmb->done, keeping the BF16-rounded hit
// partial in registers (0 intermediate output VRAM write/read for K<=1024).
// Phase 2 waits for CPU/Vault completion, adds active partials, and writes
// output[m] once, bit-for-bit identical to moe_fused_mul_sum + hybrid_join.
__global__ void hybrid_mul_sum_join_kernel(
    const uint16_t* __restrict__ down_output,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ hit_topk_ids,
    __nv_bfloat16* __restrict__ output,
    const uint32_t* __restrict__ dev_seq,
    CpuMoeMailbox* __restrict__ mb,
    int M, int topk, int K,
    const uint32_t* __restrict__ vault_dev_seq,
    RemoteVaultMailbox* __restrict__ vmb,
    const uint32_t* __restrict__ peer_vault_dev_seq = nullptr,
    RemoteVaultMailbox* __restrict__ peer_vmb = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __shared__ uint32_t s_k_mask;
    __shared__ float s_w[VAULT_MAX_TOPK];
    __shared__ uint32_t s_expected;
    __shared__ uint32_t s_vault_expected;
    __shared__ uint32_t s_vault2_expected;
    __shared__ uint32_t s_miss_mask;
    __shared__ uint32_t s_vault_mask;
    __shared__ uint32_t s_vault2_mask;
    const int tid = threadIdx.x;

    // Phase 1: resolve row m's hit slots.
    if (tid == 0) {
        uint32_t km = 0u;
        const int base = m * topk;
        for (int k = 0; k < topk; ++k) {
            if (hit_topk_ids[base + k] >= 0) {
                km |= (1u << k);
                s_w[k] = topk_weights[base + k];
            }
        }
        s_k_mask = km;
    }
    __syncthreads();
    const uint32_t km_init = s_k_mask;
    const bool has_hit = (km_init != 0u);

    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(output);
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(down_output);
    const int vec_per_row = K >> 3;
    const bool reg_fast =
        (((out_addr | in_addr) & 15u) == 0) &&
        ((K & 7) == 0) &&
        (vec_per_row <= blockDim.x);

    float hit_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (reg_fast) {
        if (has_hit && tid < vec_per_row) {
            const int c8 = tid << 3;
            const uint16_t* row_in = down_output + m * topk * K + c8;
            uint32_t km = km_init;
            while (km) {
                const int k = __ffs(km) - 1;
                km &= km - 1;
                const float w = s_w[k];
                const uint4 v =
                    *reinterpret_cast<const uint4*>(row_in + k * K);
                const uint16_t* vu = reinterpret_cast<const uint16_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] = fmaf(
                        __bfloat162float(__ushort_as_bfloat16(vu[j])),
                        w, hit_r[j]);
                }
            }
            // Match exact BF16 intermediate rounding of moe_fused_mul_sum.
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hit_r[j] = __bfloat162float(__float2bfloat16(hit_r[j]));
            }
        }
    } else if (has_hit) {
        const int row_stride = topk * K;
        for (int c = tid; c < K; c += blockDim.x) {
            float acc = 0.0f;
            uint32_t km = km_init;
            const uint16_t* row_in = down_output + m * row_stride + c;
            while (km) {
                const int k = __ffs(km) - 1;
                km &= km - 1;
                acc = fmaf(
                    __bfloat162float(__ushort_as_bfloat16(row_in[k * K])),
                    s_w[k], acc);
            }
            output[m * K + c] = __float2bfloat16(acc);
        }
        __syncthreads();
    }

    // Phase 2: wait for CPU/Vault completion (if dispatched) & merge row m.
    if (tid == 0) {
        const uint32_t raw_seq = dev_seq[1];
        const uint32_t expected = raw_seq & SEQ24_MASK;
        const uint32_t raw_vseq =
            (vmb != nullptr && vault_dev_seq != nullptr) ? vault_dev_seq[1] : 0u;
        const uint32_t vault_expected = raw_vseq & SEQ24_MASK;
        const uint32_t raw_vseq2 =
            (peer_vmb != nullptr && peer_vault_dev_seq != nullptr)
                ? peer_vault_dev_seq[1]
                : 0u;
        const uint32_t vault2_expected = raw_vseq2 & SEQ24_MASK;
        s_expected = expected;
        s_vault_expected = vault_expected;
        s_vault2_expected = vault2_expected;
        if (expected != 0u) {
            while (load_acquire_sys_u32(&mb->done) != expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault_expected != 0u) {
            while (load_acquire_sys_u32(&vmb->done) != vault_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault2_expected != 0u) {
            while (load_acquire_sys_u32(&peer_vmb->done) != vault2_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        uint32_t mmask = 0u;
        uint32_t vmask = 0u;
        uint32_t vmask2 = 0u;
        if (expected != 0u) {
            mmask = raw_seq >> 24;
            if (mmask == 0u) {
                mmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &mb->miss_row_mask));
                if (mmask == 0u) mmask = 0xFFFFFFFFu;
            }
        }
        if (vault_expected != 0u) {
            vmask = raw_vseq >> 24;
            if (vmask == 0u) {
                vmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &vmb->vault_row_mask));
                if (vmask == 0u) vmask = 0xFFFFFFFFu;
            }
        }
        if (vault2_expected != 0u) {
            vmask2 = raw_vseq2 >> 24;
            if (vmask2 == 0u) {
                vmask2 = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &peer_vmb->vault_row_mask));
                if (vmask2 == 0u) vmask2 = 0xFFFFFFFFu;
            }
        }
        s_miss_mask = mmask;
        s_vault_mask = vmask;
        s_vault2_mask = vmask2;
    }
    __syncthreads();

    const uint32_t expected = s_expected;
    const uint32_t vault_expected = s_vault_expected;
    const uint32_t vault2_expected = s_vault2_expected;
    const uint32_t bit = 1u << m;
    const bool has_miss = (s_miss_mask & bit) != 0u;
    const bool has_vault = (s_vault_mask & bit) != 0u;
    const bool has_vault2 = (s_vault2_mask & bit) != 0u;

    if (reg_fast) {
        // When no CPU/Vault fired and row has no hits, leave output untouched
        // (matches separate moe_fused_mul_sum + hybrid_join early return).
        if (expected == 0 && vault_expected == 0 && vault2_expected == 0 && !has_hit) return;
        if (tid >= vec_per_row) return;
        const int off = m * K + (tid << 3);
        const uintptr_t vmb_addr = (vault_expected != 0)
            ? reinterpret_cast<uintptr_t>(vmb->y_bf16) : 0u;
        const uintptr_t peer_vmb_addr = (vault2_expected != 0)
            ? reinterpret_cast<uintptr_t>(peer_vmb->y_bf16) : 0u;
        const bool mb_aligned =
            (((reinterpret_cast<uintptr_t>(mb->y_f32) | vmb_addr |
               peer_vmb_addr) & 15u) == 0);
        if (has_miss) {
            if (mb_aligned) {
                const float4 y0 = load_cv_v4_f32(mb->y_f32 + off);
                const float4 y1 = load_cv_v4_f32(mb->y_f32 + off + 4);
                hit_r[0] += y0.x; hit_r[1] += y0.y;
                hit_r[2] += y0.z; hit_r[3] += y0.w;
                hit_r[4] += y1.x; hit_r[5] += y1.y;
                hit_r[6] += y1.z; hit_r[7] += y1.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += load_cv_f32(&mb->y_f32[off + j]);
                }
            }
        }
        if (has_vault) {
            if (mb_aligned) {
                const uint4 v0 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(vmb->y_bf16 + off));
                const uint16_t* vt = reinterpret_cast<const uint16_t*>(&v0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(
                        __ushort_as_bfloat16(load_cv_u16(&vmb->y_bf16[off + j])));
                }
            }
        }
        if (has_vault2) {
            if (mb_aligned) {
                const uint4 v1 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(peer_vmb->y_bf16 + off));
                const uint16_t* vt = reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(
                        __ushort_as_bfloat16(
                            load_cv_u16(&peer_vmb->y_bf16[off + j])));
                }
            }
        }
        alignas(16) __nv_bfloat16 out_bf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_bf[j] = __float2bfloat16(hit_r[j]);
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<__nv_bfloat16*>(output) + off) =
            *reinterpret_cast<const uint4*>(out_bf);
    } else {
        if (expected == 0 && vault_expected == 0 && vault2_expected == 0) return;
        if (has_hit && !has_miss && !has_vault && !has_vault2) return;
        const int row_off = m * K;
        for (int c = tid; c < K; c += blockDim.x) {
            const int off = row_off + c;
            float acc = has_hit ? __bfloat162float(output[off]) : 0.0f;
            if (has_miss) acc += load_cv_f32(&mb->y_f32[off]);
            if (has_vault) {
                acc += __bfloat162float(
                    __ushort_as_bfloat16(load_cv_u16(&vmb->y_bf16[off])));
            }
            if (has_vault2) {
                acc += __bfloat162float(
                    __ushort_as_bfloat16(load_cv_u16(&peer_vmb->y_bf16[off])));
            }
            output[off] = __float2bfloat16(acc);
        }
    }
}

// W10-34 Single-CTA Single-Poller fused epilogue (<<<1, 256>>>):
// Computes all M rows' BF16-rounded hit partials into 12 KiB static SMEM
// BEFORE waiting on CPU/Vault, polls mb->done & vmb->done from ONE single
// thread (cutting PCIe non-posted read traffic 4x-8x vs <<<M, 128>>>), reads
// miss/vault row masks directly from GPU0 VRAM dev_seq[1] (0 PCIe mask reads),
// and merges all M rows in parallel with vectorized 128-bit loads/stores.
// Bit-for-bit identical (torch.equal) to hybrid_mul_sum_join_kernel.
__global__ void __launch_bounds__(256)
hybrid_mul_sum_join_1cta_kernel(
    const uint16_t* __restrict__ down_output,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ hit_topk_ids,
    __nv_bfloat16* __restrict__ output,
    const uint32_t* __restrict__ dev_seq,
    CpuMoeMailbox* __restrict__ mb,
    int M, int topk, int K,
    const uint32_t* __restrict__ vault_dev_seq,
    RemoteVaultMailbox* __restrict__ vmb,
    const uint32_t* __restrict__ peer_vault_dev_seq = nullptr,
    RemoteVaultMailbox* __restrict__ peer_vmb = nullptr
) {
    __shared__ uint32_t s_k_mask[CPU_MOE_MAX_M];
    __shared__ float s_w[CPU_MOE_MAX_M][VAULT_MAX_TOPK];
    __shared__ __align__(16) uint16_t s_hit_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    __shared__ uint32_t s_expected;
    __shared__ uint32_t s_vault_expected;
    __shared__ uint32_t s_vault2_expected;
    __shared__ uint32_t s_miss_mask;
    __shared__ uint32_t s_vault_mask;
    __shared__ uint32_t s_vault2_mask;

    const int tid = threadIdx.x;
    if (tid < M) {
        uint32_t km = 0u;
        const int base = tid * topk;
        for (int k = 0; k < topk; ++k) {
            if (hit_topk_ids[base + k] >= 0) {
                km |= (1u << k);
                s_w[tid][k] = topk_weights[base + k];
            }
        }
        s_k_mask[tid] = km;
    }
    __syncthreads();

    // Phase 1: compute hit-only weighted sums for all M rows into s_hit_bf16
    // with exact BF16 intermediate rounding before waiting on PCIe.
    const int vec_per_row = K >> 3;
    const int total_vec = M * vec_per_row;
    for (int idx = tid; idx < total_vec; idx += 256) {
        const int m = idx / vec_per_row;
        const uint32_t km_init = s_k_mask[m];
        if (km_init == 0u) continue;
        const int c8 = (idx - m * vec_per_row) << 3;
        const uint16_t* row_in = down_output + m * topk * K + c8;
        float hit_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        uint32_t km = km_init;
        while (km) {
            const int k = __ffs(km) - 1;
            km &= km - 1;
            const float w = s_w[m][k];
            const uint4 v =
                *reinterpret_cast<const uint4*>(row_in + k * K);
            const uint16_t* vu = reinterpret_cast<const uint16_t*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hit_r[j] = fmaf(
                    __bfloat162float(__ushort_as_bfloat16(vu[j])),
                    w, hit_r[j]);
            }
        }
        alignas(16) __nv_bfloat16 bf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf[j] = __float2bfloat16(hit_r[j]);
        }
        *reinterpret_cast<uint4*>(s_hit_bf16 + m * K + c8) =
            *reinterpret_cast<const uint4*>(bf);
    }

    // Phase 2: single-thread PCIe poller (1 thread total, 0 PCIe mask reads).
    if (tid == 0) {
        const uint32_t raw_seq = dev_seq[1];
        const uint32_t expected = raw_seq & SEQ24_MASK;
        const uint32_t raw_vseq =
            (vmb != nullptr && vault_dev_seq != nullptr) ? vault_dev_seq[1] : 0u;
        const uint32_t vault_expected = raw_vseq & SEQ24_MASK;
        const uint32_t raw_vseq2 =
            (peer_vmb != nullptr && peer_vault_dev_seq != nullptr)
                ? peer_vault_dev_seq[1]
                : 0u;
        const uint32_t vault2_expected = raw_vseq2 & SEQ24_MASK;
        s_expected = expected;
        s_vault_expected = vault_expected;
        s_vault2_expected = vault2_expected;
        if (expected != 0u) {
            while (load_acquire_sys_u32(&mb->done) != expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault_expected != 0u) {
            while (load_acquire_sys_u32(&vmb->done) != vault_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        if (vault2_expected != 0u) {
            while (load_acquire_sys_u32(&peer_vmb->done) != vault2_expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
        }
        uint32_t mmask = 0u;
        uint32_t vmask = 0u;
        uint32_t vmask2 = 0u;
        if (expected != 0u) {
            mmask = raw_seq >> 24;
            if (mmask == 0u) {
                mmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &mb->miss_row_mask));
                if (mmask == 0u) mmask = 0xFFFFFFFFu;
            }
        }
        if (vault_expected != 0u) {
            vmask = raw_vseq >> 24;
            if (vmask == 0u) {
                vmask = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &vmb->vault_row_mask));
                if (vmask == 0u) vmask = 0xFFFFFFFFu;
            }
        }
        if (vault2_expected != 0u) {
            vmask2 = raw_vseq2 >> 24;
            if (vmask2 == 0u) {
                vmask2 = load_cv_u32(
                    reinterpret_cast<const volatile uint32_t*>(
                        &peer_vmb->vault_row_mask));
                if (vmask2 == 0u) vmask2 = 0xFFFFFFFFu;
            }
        }
        s_miss_mask = mmask;
        s_vault_mask = vmask;
        s_vault2_mask = vmask2;
    }
    __syncthreads();

    // Phase 3: merge all M rows in parallel and write output once.
    const uint32_t expected = s_expected;
    const uint32_t vault_expected = s_vault_expected;
    const uint32_t vault2_expected = s_vault2_expected;
    const uint32_t miss_mask = s_miss_mask;
    const uint32_t vault_mask = s_vault_mask;
    const uint32_t vault2_mask = s_vault2_mask;
    const uintptr_t mb_addr =
        (expected != 0u && mb != nullptr)
            ? reinterpret_cast<uintptr_t>(mb->y_f32)
            : 0u;
    const uintptr_t vmb_addr =
        (vault_expected != 0u && vmb != nullptr)
            ? reinterpret_cast<uintptr_t>(vmb->y_bf16)
            : 0u;
    const uintptr_t peer_vmb_addr =
        (vault2_expected != 0u && peer_vmb != nullptr)
            ? reinterpret_cast<uintptr_t>(peer_vmb->y_bf16)
            : 0u;
    const bool mb_aligned = (((mb_addr | vmb_addr | peer_vmb_addr) & 15u) == 0);

    for (int idx = tid; idx < total_vec; idx += 256) {
        const int m = idx / vec_per_row;
        const bool has_hit = (s_k_mask[m] != 0u);
        if (expected == 0u && vault_expected == 0u && vault2_expected == 0u &&
            !has_hit) {
            continue;
        }
        const uint32_t bit = 1u << m;
        const bool has_miss = (miss_mask & bit) != 0u;
        const bool has_vault = (vault_mask & bit) != 0u;
        const bool has_vault2 = (vault2_mask & bit) != 0u;
        const int c8 = (idx - m * vec_per_row) << 3;
        const int off = m * K + c8;
        if (has_hit && !has_miss && !has_vault && !has_vault2) {
            *reinterpret_cast<uint4*>(
                reinterpret_cast<__nv_bfloat16*>(output) + off) =
                *reinterpret_cast<const uint4*>(s_hit_bf16 + off);
            continue;
        }
        float hit_r[8];
        if (has_hit) {
            const uint4 hv = *reinterpret_cast<const uint4*>(s_hit_bf16 + off);
            const uint16_t* hu = reinterpret_cast<const uint16_t*>(&hv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                hit_r[j] = __bfloat162float(__ushort_as_bfloat16(hu[j]));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) hit_r[j] = 0.0f;
        }
        if (has_miss) {
            if (mb_aligned) {
                const float4 y0 = load_cv_v4_f32(mb->y_f32 + off);
                const float4 y1 = load_cv_v4_f32(mb->y_f32 + off + 4);
                hit_r[0] += y0.x; hit_r[1] += y0.y;
                hit_r[2] += y0.z; hit_r[3] += y0.w;
                hit_r[4] += y1.x; hit_r[5] += y1.y;
                hit_r[6] += y1.z; hit_r[7] += y1.w;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += load_cv_f32(&mb->y_f32[off + j]);
                }
            }
        }
        if (has_vault) {
            if (mb_aligned) {
                const uint4 v0 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(vmb->y_bf16 + off));
                const uint16_t* vt = reinterpret_cast<const uint16_t*>(&v0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(
                        __ushort_as_bfloat16(load_cv_u16(&vmb->y_bf16[off + j])));
                }
            }
        }
        if (has_vault2) {
            if (mb_aligned) {
                const uint4 v1 = load_cv_v4_u32(
                    reinterpret_cast<const uint32_t*>(peer_vmb->y_bf16 + off));
                const uint16_t* vt = reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(__ushort_as_bfloat16(vt[j]));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hit_r[j] += __bfloat162float(
                        __ushort_as_bfloat16(
                            load_cv_u16(&peer_vmb->y_bf16[off + j])));
                }
            }
        }
        alignas(16) __nv_bfloat16 out_bf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            out_bf[j] = __float2bfloat16(hit_r[j]);
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<__nv_bfloat16*>(output) + off) =
            *reinterpret_cast<const uint4*>(out_bf);
    }
}

// Device-side pre-queued doorbell wait (W10-39).
// Only invoked by tid == 0 when a GPU1 decode graph is pre-queued ahead of the
// next layer's doorbell. Returns 0 on normal doorbell hit with matching M, or 1
// on M mismatch / host abort / bounded watchdog timeout (graph becomes a clean
// no-op and signals prequeue_ack without touching vmb->y_bf16 or vmb->done).
__device__ __forceinline__ int wait_prequeue_doorbell(
    const RemoteVaultMailbox* __restrict__ vmb,
    int expected_M
) {
    if (load_acquire_sys_u32(&vmb->prequeue_active) == 0u) {
        return 0;
    }
    const uint32_t expected = load_cv_u32(&vmb->prequeue_expected_seq);
    const uint64_t t_start = clock64();
    // ~25 ms safety watchdog on SM86 (~1.8 GHz) so GPU1 can never hang even
    // if the host watcher dies unexpectedly.
    constexpr uint64_t kMaxWaitCycles = 45000000ULL;
    while (true) {
        const uint32_t db = load_acquire_sys_u32(&vmb->doorbell);
        if (db == expected) {
            const int actual_m = load_cv_i32(&vmb->M);
            return (actual_m == expected_M) ? 0 : 1;
        }
        if (load_acquire_sys_u32(&vmb->prequeue_abort) != 0u) {
            return 1;
        }
        if (clock64() - t_start >= kMaxWaitCycles) {
            return 1;
        }
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
}

// Single-CTA (256 threads) CUDA-graph-capturable vault unpack kernel: loads
// topk/weights FIRST to determine active rows, then reads ONLY active rows of
// vmb->x_bf16 over PCIe x1 (zeroing inactive rows locally in GPU1 VRAM).
__global__ void vault_unpack_kernel(
    const RemoteVaultMailbox* __restrict__ vmb,
    uint16_t* __restrict__ dst_x,
    int32_t* __restrict__ dst_topk,
    float* __restrict__ dst_weights,
    int32_t* __restrict__ dst_layer_idx,
    int32_t* __restrict__ dst_tok_counts,
    int32_t* __restrict__ dst_skip_flag,
    int M, int topk, int K
) {
    __shared__ int s_tok_counts[CPU_MOE_MAX_M];
    __shared__ int s_skip;
    const int tid = threadIdx.x;
    const int total_k = M * topk;
    if (tid == 0) {
        const int skip =
            (dst_skip_flag != nullptr) ? wait_prequeue_doorbell(vmb, M) : 0;
        s_skip = skip;
        if (dst_skip_flag != nullptr) *dst_skip_flag = skip;
    }
    __syncthreads();
    if (s_skip != 0) {
        for (int i = tid; i < total_k; i += blockDim.x) {
            dst_topk[i] = -1;
        }
        if (tid < M) dst_tok_counts[tid] = 0;
        if (tid == 0) *dst_layer_idx = 0;
        return;
    }
    const bool k_aligned =
        (((reinterpret_cast<uintptr_t>(vmb->vault_topk_ids) |
           reinterpret_cast<uintptr_t>(dst_topk)) & 15u) == 0 &&
         ((reinterpret_cast<uintptr_t>(vmb->vault_weights) |
           reinterpret_cast<uintptr_t>(dst_weights)) & 15u) == 0);
    if (k_aligned && (total_k & 3) == 0) {
        const int vec = total_k >> 2;
        for (int i = tid; i < vec; i += blockDim.x) {
            const int off = i << 2;
            const int4 ids =
                load_cv_v4_s32(vmb->vault_topk_ids + off);
            const float4 wt =
                load_cv_v4_f32(vmb->vault_weights + off);
            *reinterpret_cast<int4*>(dst_topk + off) = ids;
            *reinterpret_cast<float4*>(dst_weights + off) = wt;
        }
    } else {
        for (int i = tid; i < total_k; i += blockDim.x) {
            dst_topk[i] = load_cv_i32(&vmb->vault_topk_ids[i]);
            dst_weights[i] =
                load_cv_f32(&vmb->vault_weights[i]);
        }
    }
    if (tid == 0) {
        *dst_layer_idx = load_cv_i32(&vmb->layer_idx);
    }
    __syncthreads();
    if (tid < M) {
        int cnt = 0;
        const int base = tid * topk;
        for (int k = 0; k < topk; ++k) {
            if (dst_topk[base + k] >= 0) ++cnt;
        }
        s_tok_counts[tid] = cnt;
        dst_tok_counts[tid] = cnt;
    }
    __syncthreads();
    uint32_t active_mask = 0u;
    for (int m = 0; m < M; ++m) {
        if (s_tok_counts[m] > 0) active_mask |= (1u << m);
    }
    uint32_t packed_act = 0u, packed_zero = 0u;
    const int n_act = pack_active_rows(M, active_mask, &packed_act);
    const int n_zero = pack_active_rows(M, ~active_mask, &packed_zero);
    const bool x_aligned =
        (((reinterpret_cast<uintptr_t>(vmb->x_bf16) |
           reinterpret_cast<uintptr_t>(dst_x)) & 15u) == 0);
    if (x_aligned && (K & 7) == 0) {
        const int vec_per_row = K >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(vmb->x_bf16);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_x);
        const int act_vec = n_act * vec_per_row;
        for (int idx = tid; idx < act_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed_act >> (r << 2)) & 0xFu);
            const int off = m * vec_per_row + c;
            dst4[off] = load_cv_v4_u32(
                reinterpret_cast<const uint32_t*>(src4 + off));
        }
        const int zero_vec = n_zero * vec_per_row;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = tid; idx < zero_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed_zero >> (r << 2)) & 0xFu);
            dst4[m * vec_per_row + c] = z;
        }
    } else {
        const int act_elems = n_act * K;
        for (int idx = tid; idx < act_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed_act >> (r << 2)) & 0xFu);
            const int off = m * K + c;
            dst_x[off] = load_cv_u16(&vmb->x_bf16[off]);
        }
        const int zero_elems = n_zero * K;
        for (int idx = tid; idx < zero_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed_zero >> (r << 2)) & 0xFu);
            dst_x[m * K + c] = 0;
        }
    }
}

// Single-CTA (256 threads) fused vault unpack + moe_align_block_size +
// vault_remap_eids kernel: loads topk/weights FIRST, reads ONLY active rows
// of vmb->x_bf16 over PCIe x1, and produces aligned sorted_ids + remapped
// vault expert_ids in one launch.
__global__ void vault_unpack_and_align_kernel(
    const RemoteVaultMailbox* __restrict__ vmb,
    uint16_t* __restrict__ dst_x,
    int32_t* __restrict__ dst_topk,
    float* __restrict__ dst_weights,
    int32_t* __restrict__ dst_layer_idx,
    int32_t* __restrict__ dst_tok_counts,
    const int32_t* __restrict__ vault_slot_of,
    int32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ num_tokens_padded_out,
    int32_t* __restrict__ dst_skip_flag,
    int M, int topk, int K, int num_experts, int block_size, int max_pad
) {
    __shared__ int s_layer_idx;
    __shared__ int s_tok_counts[CPU_MOE_MAX_M];
    __shared__ int s_skip;
    const int tid = threadIdx.x;
    const int total_k = M * topk;
    if (tid == 0) {
        const int skip =
            (dst_skip_flag != nullptr) ? wait_prequeue_doorbell(vmb, M) : 0;
        s_skip = skip;
        if (dst_skip_flag != nullptr) *dst_skip_flag = skip;
    }
    __syncthreads();
    if (s_skip != 0) {
        for (int i = tid; i < total_k; i += blockDim.x) {
            dst_topk[i] = -1;
        }
        if (tid < M) dst_tok_counts[tid] = 0;
        if (tid == 0) {
            *num_tokens_padded_out = 0;
            *dst_layer_idx = 0;
        }
        return;
    }
    const bool k_aligned =
        (((reinterpret_cast<uintptr_t>(vmb->vault_topk_ids) |
           reinterpret_cast<uintptr_t>(dst_topk)) & 15u) == 0 &&
         ((reinterpret_cast<uintptr_t>(vmb->vault_weights) |
           reinterpret_cast<uintptr_t>(dst_weights)) & 15u) == 0);
    if (k_aligned && (total_k & 3) == 0) {
        const int vec = total_k >> 2;
        for (int i = tid; i < vec; i += blockDim.x) {
            const int off = i << 2;
            const int4 ids =
                load_cv_v4_s32(vmb->vault_topk_ids + off);
            const float4 wt =
                load_cv_v4_f32(vmb->vault_weights + off);
            *reinterpret_cast<int4*>(dst_topk + off) = ids;
            *reinterpret_cast<float4*>(dst_weights + off) = wt;
        }
    } else {
        for (int i = tid; i < total_k; i += blockDim.x) {
            dst_topk[i] = load_cv_i32(&vmb->vault_topk_ids[i]);
            dst_weights[i] =
                load_cv_f32(&vmb->vault_weights[i]);
        }
    }
    if (tid == 0) {
        const int lidx = load_cv_i32(&vmb->layer_idx);
        *dst_layer_idx = lidx;
        s_layer_idx = lidx;
    }
    __syncthreads();
    if (tid < M) {
        int cnt = 0;
        const int base = tid * topk;
        for (int k = 0; k < topk; ++k) {
            if (dst_topk[base + k] >= 0) ++cnt;
        }
        s_tok_counts[tid] = cnt;
        dst_tok_counts[tid] = cnt;
    }
    __syncthreads();
    uint32_t active_mask = 0u;
    for (int m = 0; m < M; ++m) {
        if (s_tok_counts[m] > 0) active_mask |= (1u << m);
    }
    uint32_t packed_act = 0u, packed_zero = 0u;
    const int n_act = pack_active_rows(M, active_mask, &packed_act);
    const int n_zero = pack_active_rows(M, ~active_mask, &packed_zero);
    const bool x_aligned =
        (((reinterpret_cast<uintptr_t>(vmb->x_bf16) |
           reinterpret_cast<uintptr_t>(dst_x)) & 15u) == 0);
    if (x_aligned && (K & 7) == 0) {
        const int vec_per_row = K >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(vmb->x_bf16);
        uint4* dst4 = reinterpret_cast<uint4*>(dst_x);
        const int act_vec = n_act * vec_per_row;
        for (int idx = tid; idx < act_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed_act >> (r << 2)) & 0xFu);
            const int off = m * vec_per_row + c;
            dst4[off] = load_cv_v4_u32(
                reinterpret_cast<const uint32_t*>(src4 + off));
        }
        const int zero_vec = n_zero * vec_per_row;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int idx = tid; idx < zero_vec; idx += blockDim.x) {
            const int r = idx / vec_per_row;
            const int c = idx - r * vec_per_row;
            const int m = static_cast<int>((packed_zero >> (r << 2)) & 0xFu);
            dst4[m * vec_per_row + c] = z;
        }
    } else {
        const int act_elems = n_act * K;
        for (int idx = tid; idx < act_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed_act >> (r << 2)) & 0xFu);
            const int off = m * K + c;
            dst_x[off] = load_cv_u16(&vmb->x_bf16[off]);
        }
        const int zero_elems = n_zero * K;
        for (int idx = tid; idx < zero_elems; idx += blockDim.x) {
            const int r = idx / K;
            const int c = idx - r * K;
            const int m = static_cast<int>((packed_zero >> (r << 2)) & 0xFu);
            dst_x[m * K + c] = 0;
        }
    }
    fused_align_epilogue(
        dst_topk, sorted_ids, expert_ids, num_tokens_padded_out,
        vault_slot_of, s_layer_idx, num_experts, total_k,
        block_size, max_pad);
}

// Single-CTA (256 threads) kernel: remaps vault expert ids to local slot
// ids, clamping unmapped slots to 0 so padding blocks never reach GEMM.
__global__ void vault_remap_eids_kernel(
    int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ vault_slot_of,
    const int32_t* __restrict__ layer_idx_dev,
    int num_eids, int num_experts
) {
    const int layer_base = (*layer_idx_dev) * num_experts;
    for (int i = threadIdx.x; i < num_eids; i += blockDim.x) {
        const int eid = expert_ids[i];
        if (eid >= 0 && eid < num_experts) {
            const int mapped = vault_slot_of[layer_base + eid];
            expert_ids[i] = mapped >= 0 ? mapped : 0;
        }
    }
}

// Remaps expert ids using a constant layer_base (no device layer_idx read).
// Supports both in-place (src_eids == dst_eids) and out-of-place operation,
// preserving out-of-range ids and clamping unmapped slots (< 0) to 0.
__global__ void remap_eids_const_kernel(
    const int32_t* src_eids,
    int32_t* dst_eids,
    const int32_t* __restrict__ slot_of,
    int layer_base, int num_eids, int num_experts
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < num_eids; i += stride) {
        const int eid = src_eids[i];
        if (eid >= 0 && eid < num_experts) {
            const int mapped = slot_of[layer_base + eid];
            dst_eids[i] = mapped >= 0 ? mapped : 0;
        } else {
            dst_eids[i] = eid;
        }
    }
}

// Single-CTA (256 threads) kernel: writes ONLY active vault BF16 rows back
// into the mailbox (stopping empty zero-row writes over PCIe x1), publishes
// vault_row_mask on the done cache line, then echoes doorbell -> done with
// system-scope release semantics.
__global__ void vault_pack_and_signal_kernel(
    const uint16_t* __restrict__ src_y,
    const int32_t* __restrict__ tok_counts,
    RemoteVaultMailbox* __restrict__ vmb,
    const int32_t* __restrict__ layer_idx_dev,
    const int32_t* __restrict__ skip_flag,
    int M, int K
) {
    __shared__ uint32_t s_rmask;
    const int tid = threadIdx.x;
    if (skip_flag != nullptr && *skip_flag != 0) {
        if (tid == 0) {
            __threadfence_system();
            const uint32_t prev_ack = load_cv_u32(&vmb->prequeue_ack);
            store_release_sys_u32(&vmb->prequeue_ack, prev_ack + 1u);
        }
        return;
    }
    if (tid == 0) {
        uint32_t rmask = 0u;
        for (int m = 0; m < M; ++m) {
            if (tok_counts[m] > 0) rmask |= (1u << m);
        }
        s_rmask = rmask;
    }
    __syncthreads();
    const uint32_t rmask = s_rmask;
    copy_bf16_masked_vec(vmb->y_bf16, src_y, M, K, rmask);
    __syncthreads();
    if (tid == 0) {
        vmb->vault_row_mask = rmask;
        vmb->done_layer_idx = (layer_idx_dev != nullptr) ? *layer_idx_dev : -1;
        __threadfence_system();
        const uint32_t cur = load_cv_u32(&vmb->doorbell);
        store_release_sys_u32(&vmb->done, cur);
    }
}

// Single-CTA (256 threads) fused GPU1 Vault epilogue: computes the weighted
// sum of active down_output (M, topk, K) routes directly into vmb->y_bf16
// (eliminating the Triton moe_fused_mul_sum launch and v_out VRAM round-trip),
// publishes vault_row_mask on the done cache line, and signals vmb->done.
__global__ void vault_mul_sum_pack_signal_kernel(
    const uint16_t* __restrict__ down_output,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    RemoteVaultMailbox* __restrict__ vmb,
    const int32_t* __restrict__ layer_idx_dev,
    const int32_t* __restrict__ skip_flag,
    int M, int topk, int K
) {
    __shared__ uint32_t s_k_mask[CPU_MOE_MAX_M];
    __shared__ float s_w[CPU_MOE_MAX_M][VAULT_MAX_TOPK];
    __shared__ uint32_t s_rmask;
    const int tid = threadIdx.x;
    if (skip_flag != nullptr && *skip_flag != 0) {
        if (tid == 0) {
            __threadfence_system();
            const uint32_t prev_ack = load_cv_u32(&vmb->prequeue_ack);
            store_release_sys_u32(&vmb->prequeue_ack, prev_ack + 1u);
        }
        return;
    }
    if (tid < M) {
        uint32_t km = 0u;
        const int base = tid * topk;
        for (int k = 0; k < topk; ++k) {
            if (topk_ids[base + k] >= 0) {
                km |= (1u << k);
                s_w[tid][k] = topk_weights[base + k];
            }
        }
        s_k_mask[tid] = km;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t rmask = 0u;
        for (int m = 0; m < M; ++m) {
            if (s_k_mask[m] != 0u) rmask |= (1u << m);
        }
        s_rmask = rmask;
    }
    __syncthreads();
    const uint32_t rmask = s_rmask;
    uint32_t packed = 0u;
    const int n_act = pack_active_rows(M, rmask, &packed);
    if (n_act > 0) {
        const bool aligned =
            (((reinterpret_cast<uintptr_t>(down_output) |
               reinterpret_cast<uintptr_t>(vmb->y_bf16)) & 15u) == 0);
        const int row_stride = topk * K;
        if (aligned && (K & 7) == 0) {
            const int vec_per_row = K >> 3;
            const int total_vec = n_act * vec_per_row;
            for (int idx = tid; idx < total_vec; idx += blockDim.x) {
                const int r = idx / vec_per_row;
                const int c = idx - r * vec_per_row;
                const int m = static_cast<int>((packed >> (r << 2)) & 0xFu);
                const int c8 = c << 3;
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint32_t km = s_k_mask[m];
                const uint16_t* row_in = down_output + m * row_stride + c8;
                while (km) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1;
                    const float w = s_w[m][k];
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        row_in + k * K);
                    const uint16_t* vu = reinterpret_cast<const uint16_t*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        a[j] = fmaf(
                            __bfloat162float(__ushort_as_bfloat16(vu[j])),
                            w, a[j]);
                    }
                }
                __nv_bfloat16 out_bf[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_bf[j] = __float2bfloat16(a[j]);
                }
                *reinterpret_cast<uint4*>(vmb->y_bf16 + m * K + c8) =
                    *reinterpret_cast<const uint4*>(out_bf);
            }
        } else {
            const int total_elems = n_act * K;
            for (int idx = tid; idx < total_elems; idx += blockDim.x) {
                const int r = idx / K;
                const int c = idx - r * K;
                const int m = static_cast<int>((packed >> (r << 2)) & 0xFu);
                float acc = 0.0f;
                uint32_t km = s_k_mask[m];
                const uint16_t* row_in = down_output + m * row_stride + c;
                while (km) {
                    const int k = __ffs(km) - 1;
                    km &= km - 1;
                    acc = fmaf(
                        __bfloat162float(__ushort_as_bfloat16(row_in[k * K])),
                        s_w[m][k], acc);
                }
                vmb->y_bf16[m * K + c] =
                    __bfloat16_as_ushort(__float2bfloat16(acc));
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        vmb->vault_row_mask = rmask;
        vmb->done_layer_idx = (layer_idx_dev != nullptr) ? *layer_idx_dev : -1;
        __threadfence_system();
        const uint32_t cur = load_cv_u32(&vmb->doorbell);
        store_release_sys_u32(&vmb->done, cur);
    }
}

// Single-thread GPU1 kernel: atomically updates vault_slot_of_dev1 strictly
// after the 4 async H2D weight/scale copies complete on vault_stream.
__global__ void vault_update_slot_dev1_kernel(
    int32_t* __restrict__ vault_slot_of_dev1,
    int new_owner,
    int old_owner,
    int vault_slot
) {
    if (new_owner >= 0) vault_slot_of_dev1[new_owner] = -1;
    if (old_owner >= 0) vault_slot_of_dev1[old_owner] = vault_slot;
}

// Single-thread GPU0 kernel: publishes completed swaps into vault_slot_of_dev0
// during prefill/VMM-grow drain so GPU0 and GPU1 tables are 100% consistent.
__global__ void vault_publish_swaps_dev0_kernel(
    RemoteVaultMailbox* __restrict__ vmb,
    int32_t* __restrict__ vault_slot_of_dev0
) {
    uint32_t pub = load_cv_u32(&vmb->swap.published);
    const uint32_t comp = load_cv_u32(&vmb->swap.completed);
    const uint32_t orig_pub = pub;
    while (pub != comp) {
        const int idx = static_cast<int>(pub & VAULT_SWAP_RING_MASK);
        const int v_slot = load_cv_i32(&vmb->swap.ring[idx].vault_slot);
        const int swapped_owner = load_cv_i32(&vmb->swap.ring[idx].old_owner);
        if (swapped_owner >= 0 && v_slot >= 0) {
            vault_slot_of_dev0[swapped_owner] = v_slot;
        }
        ++pub;
    }
    if (pub != orig_pub) {
        store_release_sys_u32(&vmb->swap.published, pub);
    }
}

} // namespace

// Vault watcher state: supports up to VAULT_MAX_INSTANCES independent remote
// vaults (e.g., Vault 0 on headless GPU1 + Vault 1 on GUI GPU2 for remnants).
struct VaultRuntime {
    cudaGraphExec_t exec[CPU_MOE_MAX_M + 1] = {};
    bool owned[CPU_MOE_MAX_M + 1] = {};
    bool prequeue_capable[CPU_MOE_MAX_M + 1] = {};
    std::thread thread;
    std::atomic<bool> stop{false};
    std::atomic<int> swap_registered{0};
    std::atomic<int> prequeue_cancel_req{0};
    std::atomic<int> prequeue_in_flight{0};
    std::atomic<uint64_t> prequeue_abort_epoch{0};
};
static VaultRuntime g_vaults[VAULT_MAX_INSTANCES];
static std::atomic<int> g_vault_x_dedup_registered{0};
static std::atomic<RemoteVaultMailbox*> g_vault0_vmb_dev0{nullptr};
static std::atomic<RemoteVaultMailbox*> g_vault_peer_vmb_dev0{nullptr};
static std::atomic<uint32_t*> g_vault_peer_dev_seq{nullptr};

static inline bool valid_vault_id(int vault_id) {
    return vault_id >= 0 && vault_id < VAULT_MAX_INSTANCES;
}

static inline uint32_t vault_next_seq24(uint32_t cur) {
    uint32_t n = (cur + 1u) & SEQ24_MASK;
    return (n == 0u) ? 1u : n;
}

extern "C" {

void cuda_vault_link_peer(void* vmb0_dev0, void* vmb1_dev0, void* dev_seq1) {
    g_vault_peer_vmb_dev0.store((RemoteVaultMailbox*)vmb1_dev0,
                                std::memory_order_relaxed);
    g_vault_peer_dev_seq.store((uint32_t*)dev_seq1,
                               std::memory_order_relaxed);
    g_vault0_vmb_dev0.store((RemoteVaultMailbox*)vmb0_dev0,
                            std::memory_order_release);
}

void cuda_moe_set_vault_x_registered(int enabled) {
    g_vault_x_dedup_registered.store(enabled ? 1 : 0, std::memory_order_release);
}

CpuMoeMailbox* cuda_moe_alloc_mailbox(CpuMoeMailbox** dev_ptr_out) {
    CpuMoeMailbox* host_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&host_ptr, sizeof(CpuMoeMailbox), cudaHostAllocMapped);
    if (err != cudaSuccess) return nullptr;
    memset(host_ptr, 0, sizeof(CpuMoeMailbox));
    cudaHostGetDevicePointer(dev_ptr_out, host_ptr, 0);
    return host_ptr;
}

void cuda_moe_free_mailbox(CpuMoeMailbox* host_ptr) {
    if (host_ptr) cudaFreeHost(host_ptr);
}

void cuda_moe_launch_dispatch(
    const void* x_bf16, const void* topk_ids, const void* topk_weights,
    void* hit_topk_ids, void* tok_hit_counts,
    void* slot_of, void* usage, void* last_step, void* step_ptr,
    void* dev_seq, void* stats, void* mb_dev_ptr,
    int layer_idx, int num_experts, int M, int topk, int K,
    void* owner, void* miss_count, void* fetch_slots, void* fetch_experts,
    void* fetch_count, const int32_t* __restrict__ active_n_slots_ptr,
    int promote_thresh, int max_promote,
    int32_t* vault_slot_of, uint32_t* vault_dev_seq,
    RemoteVaultMailbox* vmb,
    int64_t* ghost_step,
    int64_t* route_counts,
    int hit_bonus,
    int max_bonus,
    void* cuda_stream
) {
    const int num_layers =
        knob_int_env("VLLM_HUMMING_NUM_LAYERS", 28);
    const int layer_dist_weight =
        knob_int_env("VLLM_HUMMING_LAYER_DIST_WEIGHT", 2);
    const int brake_pct =
        knob_int_env("VLLM_HUMMING_PROMO_BRAKE_PCT", 92);
    const int vault_promote_thresh = knob_int_env(
        "VLLM_HUMMING_VAULT_PROMOTE_THRESH", 0);
    const int vault_swap_env =
        knob_int_env("VLLM_HUMMING_VAULT_SWAP", 1);
    const int vault_swap_active =
        (vault_swap_env > 0 && vault_promote_thresh > 0 &&
         g_vaults[0].swap_registered.load(std::memory_order_acquire) != 0)
            ? 1
            : 0;
    const int ghost_window =
        knob_int_env("VLLM_HUMMING_GHOST_WINDOW", 1024);
    const int dedup_x_bf16 =
        (knob_int_env("VLLM_HUMMING_DEDUP_X_BF16", 1) > 0 &&
         g_vault_x_dedup_registered.load(std::memory_order_acquire) != 0)
            ? 1
            : 0;
    RemoteVaultMailbox* peer_vmb = nullptr;
    uint32_t* peer_dev_seq = nullptr;
    if (vmb != nullptr &&
        vmb == g_vault0_vmb_dev0.load(std::memory_order_acquire)) {
        peer_vmb = g_vault_peer_vmb_dev0.load(std::memory_order_acquire);
        peer_dev_seq = g_vault_peer_dev_seq.load(std::memory_order_acquire);
    }
    hybrid_dispatch_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
        (const uint16_t*)x_bf16, (const int32_t*)topk_ids, (const float*)topk_weights,
        (int32_t*)hit_topk_ids, (int32_t*)tok_hit_counts,
        (int32_t*)slot_of, (int64_t*)usage, (int64_t*)last_step, (int64_t*)step_ptr,
        (uint32_t*)dev_seq, (int64_t*)stats, (CpuMoeMailbox*)mb_dev_ptr,
        (int32_t*)owner, (int32_t*)miss_count,
        (int32_t*)fetch_slots, (int32_t*)fetch_experts, (int32_t*)fetch_count,
        layer_idx, num_experts, M, topk, K,
        active_n_slots_ptr, promote_thresh, max_promote,
        vault_slot_of, vault_dev_seq, vmb, ghost_step,
        route_counts, hit_bonus, max_bonus,
        nullptr, nullptr, nullptr, 0, 0, nullptr, nullptr, nullptr,
            num_layers, layer_dist_weight, brake_pct,
            vault_promote_thresh, ghost_window, vault_swap_active,
            dedup_x_bf16, peer_dev_seq, peer_vmb
    );
}

void cuda_moe_launch_dispatch_fused(
    const void* x_bf16, const void* topk_ids, const void* topk_weights,
    void* hit_topk_ids, void* tok_hit_counts,
    void* slot_of, void* usage, void* last_step, void* step_ptr,
    void* dev_seq, void* stats, void* mb_dev_ptr,
    int layer_idx, int num_experts, int M, int topk, int K,
    void* owner, void* miss_count, void* fetch_slots, void* fetch_experts,
    void* fetch_count, const int32_t* __restrict__ active_n_slots_ptr,
    int promote_thresh, int max_promote,
    int32_t* vault_slot_of, uint32_t* vault_dev_seq,
    RemoteVaultMailbox* vmb,
    int64_t* ghost_step,
    int64_t* route_counts,
    int hit_bonus,
    int max_bonus,
    void* align_sorted_ids, void* align_expert_ids,
    void* align_num_tokens_padded,
    int moe_block_size, int w2_block_size,
    void* align_sorted_ids2, void* align_expert_ids2,
    void* align_num_tokens_padded2,
    void* cuda_stream
) {
    const int num_layers =
        knob_int_env("VLLM_HUMMING_NUM_LAYERS", 28);
    const int layer_dist_weight =
        knob_int_env("VLLM_HUMMING_LAYER_DIST_WEIGHT", 2);
    const int brake_pct =
        knob_int_env("VLLM_HUMMING_PROMO_BRAKE_PCT", 92);
    const int vault_promote_thresh = knob_int_env(
        "VLLM_HUMMING_VAULT_PROMOTE_THRESH", 0);
    const int vault_swap_env =
        knob_int_env("VLLM_HUMMING_VAULT_SWAP", 1);
    const int vault_swap_active =
        (vault_swap_env > 0 && vault_promote_thresh > 0 &&
         g_vaults[0].swap_registered.load(std::memory_order_acquire) != 0)
            ? 1
            : 0;
    const int ghost_window =
        knob_int_env("VLLM_HUMMING_GHOST_WINDOW", 1024);
    const int dedup_x_bf16 =
        (knob_int_env("VLLM_HUMMING_DEDUP_X_BF16", 1) > 0 &&
         g_vault_x_dedup_registered.load(std::memory_order_acquire) != 0)
            ? 1
            : 0;
    assert(align_sorted_ids == nullptr || num_experts <= CPU_MOE_ALIGN_MAX_EXPERTS);
    if (align_sorted_ids != nullptr && num_experts > CPU_MOE_ALIGN_MAX_EXPERTS) {
        return;
    }
    RemoteVaultMailbox* peer_vmb = nullptr;
    uint32_t* peer_dev_seq = nullptr;
    if (vmb != nullptr &&
        vmb == g_vault0_vmb_dev0.load(std::memory_order_acquire)) {
        peer_vmb = g_vault_peer_vmb_dev0.load(std::memory_order_acquire);
        peer_dev_seq = g_vault_peer_dev_seq.load(std::memory_order_acquire);
    }
    hybrid_dispatch_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
        (const uint16_t*)x_bf16, (const int32_t*)topk_ids, (const float*)topk_weights,
        (int32_t*)hit_topk_ids, (int32_t*)tok_hit_counts,
        (int32_t*)slot_of, (int64_t*)usage, (int64_t*)last_step, (int64_t*)step_ptr,
        (uint32_t*)dev_seq, (int64_t*)stats, (CpuMoeMailbox*)mb_dev_ptr,
        (int32_t*)owner, (int32_t*)miss_count,
        (int32_t*)fetch_slots, (int32_t*)fetch_experts, (int32_t*)fetch_count,
        layer_idx, num_experts, M, topk, K,
        active_n_slots_ptr, promote_thresh, max_promote,
        vault_slot_of, vault_dev_seq, vmb, ghost_step,
        route_counts, hit_bonus, max_bonus,
        (int32_t*)align_sorted_ids, (int32_t*)align_expert_ids,
        (int32_t*)align_num_tokens_padded,
        moe_block_size, w2_block_size,
        (int32_t*)align_sorted_ids2, (int32_t*)align_expert_ids2,
        (int32_t*)align_num_tokens_padded2,
            num_layers, layer_dist_weight, brake_pct,
            vault_promote_thresh, ghost_window, vault_swap_active,
            dedup_x_bf16, peer_dev_seq, peer_vmb
    );
}

void cuda_moe_launch_join(
    void* output, const void* tok_hit_counts, const void* dev_seq,
    void* mb_dev_ptr, int M, int K,
    const uint32_t* vault_dev_seq, RemoteVaultMailbox* vmb,
    void* cuda_stream
) {
    RemoteVaultMailbox* peer_vmb = nullptr;
    const uint32_t* peer_dev_seq = nullptr;
    if (vmb != nullptr &&
        vmb == g_vault0_vmb_dev0.load(std::memory_order_acquire)) {
        peer_vmb = g_vault_peer_vmb_dev0.load(std::memory_order_acquire);
        peer_dev_seq = g_vault_peer_dev_seq.load(std::memory_order_acquire);
    }
    hybrid_join_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
        (__nv_bfloat16*)output, (const int32_t*)tok_hit_counts, (const uint32_t*)dev_seq,
        (CpuMoeMailbox*)mb_dev_ptr, M, K,
        vault_dev_seq, vmb, peer_dev_seq, peer_vmb
    );
}

void cuda_moe_launch_mul_sum_join(
    const void* down_output, const void* topk_weights,
    const void* hit_topk_ids, void* output, const void* dev_seq,
    void* mb_dev_ptr, int M, int topk, int K,
    const uint32_t* vault_dev_seq, RemoteVaultMailbox* vmb,
    void* cuda_stream
) {
    if (M <= 0) return;
    RemoteVaultMailbox* peer_vmb = nullptr;
    const uint32_t* peer_dev_seq = nullptr;
    if (vmb != nullptr &&
        vmb == g_vault0_vmb_dev0.load(std::memory_order_acquire)) {
        peer_vmb = g_vault_peer_vmb_dev0.load(std::memory_order_acquire);
        peer_dev_seq = g_vault_peer_dev_seq.load(std::memory_order_acquire);
    }
    const bool use_1cta =
        knob_int_env("VLLM_HUMMING_SINGLE_POLLER_JOIN", 1) > 0 &&
        M <= CPU_MOE_MAX_M &&
        K > 0 && K <= CPU_MOE_MAX_K &&
        (K & 7) == 0 &&
        topk > 0 && topk <= VAULT_MAX_TOPK &&
        (((reinterpret_cast<uintptr_t>(output) |
           reinterpret_cast<uintptr_t>(down_output)) & 15u) == 0);
    if (use_1cta) {
        hybrid_mul_sum_join_1cta_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
            (const uint16_t*)down_output, (const float*)topk_weights,
            (const int32_t*)hit_topk_ids, (__nv_bfloat16*)output,
            (const uint32_t*)dev_seq, (CpuMoeMailbox*)mb_dev_ptr,
            M, topk, K, vault_dev_seq, vmb, peer_dev_seq, peer_vmb
        );
        return;
    }
    hybrid_mul_sum_join_kernel<<<M, 128, 0, (cudaStream_t)cuda_stream>>>(
        (const uint16_t*)down_output, (const float*)topk_weights,
        (const int32_t*)hit_topk_ids, (__nv_bfloat16*)output,
        (const uint32_t*)dev_seq, (CpuMoeMailbox*)mb_dev_ptr,
        M, topk, K, vault_dev_seq, vmb, peer_dev_seq, peer_vmb
    );
}

RemoteVaultMailbox* cuda_vault_alloc_mailbox(RemoteVaultMailbox** dev0_out,
                                             int vault_dev,
                                             RemoteVaultMailbox** dev1_out) {
    *dev0_out = nullptr;
    *dev1_out = nullptr;
    RemoteVaultMailbox* host_ptr = nullptr;
    cudaError_t err = cudaHostAlloc(&host_ptr, sizeof(RemoteVaultMailbox),
                                    cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) return nullptr;
    memset(host_ptr, 0, sizeof(RemoteVaultMailbox));
    int caller_device = -1;
    cudaGetDevice(&caller_device);
    err = cudaHostGetDevicePointer(dev0_out, host_ptr, 0);
    if (err == cudaSuccess && cudaSetDevice(vault_dev) == cudaSuccess) {
        err = cudaHostGetDevicePointer(dev1_out, host_ptr, 0);
    }
    cudaSetDevice(caller_device);
    return host_ptr;
}

void cuda_vault_free_mailbox_id(int vault_id, RemoteVaultMailbox* host_ptr) {
    if (valid_vault_id(vault_id)) {
        g_vaults[vault_id].swap_registered.store(0, std::memory_order_release);
    }
    if (vault_id == 0) {
        g_vault_x_dedup_registered.store(0, std::memory_order_release);
        cpu_moe_set_vault_x_ptr(nullptr);
        g_vault0_vmb_dev0.store(nullptr, std::memory_order_release);
        g_vault_peer_vmb_dev0.store(nullptr, std::memory_order_release);
        g_vault_peer_dev_seq.store(nullptr, std::memory_order_release);
    } else if (vault_id == 1) {
        g_vault_peer_vmb_dev0.store(nullptr, std::memory_order_release);
        g_vault_peer_dev_seq.store(nullptr, std::memory_order_release);
    }
    if (host_ptr) cudaFreeHost(host_ptr);
}

void cuda_vault_free_mailbox(RemoteVaultMailbox* host_ptr) {
    cuda_vault_free_mailbox_id(0, host_ptr);
}

int cuda_vault_register_swap(
    void* vmb_host,
    int num_layers,
    int num_experts,
    int vault_n_slots,
    size_t w13_slot_bytes,
    size_t w2_slot_bytes,
    size_t s13_slot_bytes,
    size_t s2_slot_bytes,
    const void* const* host_w13_ptrs,
    const void* const* host_w2_ptrs,
    const void* const* host_s13_ptrs,
    const void* const* host_s2_ptrs,
    void* pool_w13,
    void* pool_w2,
    void* pool_s13,
    void* pool_s2,
    void* vault_slot_of_dev0,
    void* vault_slot_of_dev1
) {
    if (!vmb_host || num_layers <= 0 || num_layers > VAULT_SWAP_MAX_LAYERS ||
        num_experts <= 0 || vault_n_slots <= 0 ||
        !host_w13_ptrs || !host_w2_ptrs || !host_s13_ptrs || !host_s2_ptrs ||
        !pool_w13 || !pool_w2 || !pool_s13 || !pool_s2 ||
        !vault_slot_of_dev0 || !vault_slot_of_dev1) {
        return -1;
    }
    RemoteVaultMailbox* vmb = (RemoteVaultMailbox*)vmb_host;
    __atomic_store_n((uint32_t*)&vmb->swap.enabled, 0u, __ATOMIC_RELEASE);
    vmb->swap.num_layers = num_layers;
    vmb->swap.num_experts = num_experts;
    vmb->swap.vault_n_slots = vault_n_slots;
    vmb->swap.w13_slot_bytes = w13_slot_bytes;
    vmb->swap.w2_slot_bytes = w2_slot_bytes;
    vmb->swap.s13_slot_bytes = s13_slot_bytes;
    vmb->swap.s2_slot_bytes = s2_slot_bytes;
    for (int l = 0; l < num_layers; ++l) {
        if (!host_w13_ptrs[l] || !host_w2_ptrs[l] ||
            !host_s13_ptrs[l] || !host_s2_ptrs[l]) {
            return -2;
        }
        vmb->swap.host_w13[l] = host_w13_ptrs[l];
        vmb->swap.host_w2[l] = host_w2_ptrs[l];
        vmb->swap.host_s13[l] = host_s13_ptrs[l];
        vmb->swap.host_s2[l] = host_s2_ptrs[l];
    }
    vmb->swap.pool_w13 = pool_w13;
    vmb->swap.pool_w2 = pool_w2;
    vmb->swap.pool_s13 = pool_s13;
    vmb->swap.pool_s2 = pool_s2;
    vmb->swap.vault_slot_of_dev0 = (int32_t*)vault_slot_of_dev0;
    vmb->swap.vault_slot_of_dev1 = (int32_t*)vault_slot_of_dev1;
    __atomic_store_n((uint32_t*)&vmb->swap.head, 0u, __ATOMIC_RELEASE);
    __atomic_store_n((uint32_t*)&vmb->swap.published, 0u, __ATOMIC_RELEASE);
    __atomic_store_n((uint32_t*)&vmb->swap.completed, 0u, __ATOMIC_RELEASE);
    __atomic_store_n((uint32_t*)&vmb->swap.drain_requested, 0u, __ATOMIC_RELEASE);
    __atomic_store_n((uint32_t*)&vmb->swap.enabled, 1u, __ATOMIC_RELEASE);
    g_vaults[0].swap_registered.store(1, std::memory_order_release);
    return 0;
}

void cuda_vault_abort_prequeue_id(int vault_id, void* vmb_host) {
    if (!vmb_host || !valid_vault_id(vault_id)) return;
    VaultRuntime& vr = g_vaults[vault_id];
    RemoteVaultMailbox* vmb = (RemoteVaultMailbox*)vmb_host;
    vr.prequeue_abort_epoch.fetch_add(1, std::memory_order_seq_cst);
    vr.prequeue_cancel_req.fetch_add(1, std::memory_order_seq_cst);
    if (vr.prequeue_in_flight.load(std::memory_order_seq_cst) != 0) {
        __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 1u, __ATOMIC_RELEASE);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        int spins = 0;
        while (vr.thread.joinable() &&
               !vr.stop.load(std::memory_order_relaxed) &&
               vr.prequeue_in_flight.load(std::memory_order_acquire) != 0) {
            if (std::chrono::steady_clock::now() >= deadline) break;
            if (++spins < 4096) {
#if defined(__x86_64__)
                _mm_pause();
#endif
            } else {
                usleep(10);
            }
        }
    }
    vr.prequeue_cancel_req.fetch_sub(1, std::memory_order_seq_cst);
}

void cuda_vault_abort_prequeue(void* vmb_host) {
    cuda_vault_abort_prequeue_id(0, vmb_host);
}

void cuda_vault_drain_swaps(void* vmb_host, void* vmb_dev0, void* dev0_stream,
                            int sync_dev0) {
    if (!vmb_host || !vmb_dev0) return;
    if (sync_dev0 != 0) {
        cudaStreamSynchronize((cudaStream_t)dev0_stream);
    }
    cuda_vault_abort_prequeue_id(0, vmb_host);
    RemoteVaultMailbox* vmb = (RemoteVaultMailbox*)vmb_host;
    if (__atomic_load_n((const uint32_t*)&vmb->swap.enabled,
                        __ATOMIC_ACQUIRE) == 0u) {
        return;
    }
    const uint32_t target =
        __atomic_load_n((const uint32_t*)&vmb->swap.head, __ATOMIC_ACQUIRE);
    const uint32_t cur_pub =
        __atomic_load_n((const uint32_t*)&vmb->swap.published, __ATOMIC_ACQUIRE);
    if (target == cur_pub) {
        return;
    }
    // Wait for cuda_vault_watcher to complete all GPU1 copies up to target.
    // Signal drain_requested so watcher bypasses quiet-window/cooldown pacing.
    __atomic_store_n((uint32_t*)&vmb->swap.drain_requested, 1u,
                     __ATOMIC_RELEASE);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (g_vaults[0].thread.joinable() &&
           !g_vaults[0].stop.load(std::memory_order_relaxed)) {
        const uint32_t comp = __atomic_load_n(
            (const uint32_t*)&vmb->swap.completed, __ATOMIC_ACQUIRE);
        if (static_cast<int32_t>(comp - target) >= 0) break;
        if (std::chrono::steady_clock::now() >= deadline) {
            fprintf(stderr,
                    "[HummingRemoteVault] drain_swaps timed out "
                    "(comp=%u target=%u)\n",
                    comp, target);
            fflush(stderr);
            break;
        }
        usleep(50);
    }
    __atomic_store_n((uint32_t*)&vmb->swap.drain_requested, 0u,
                     __ATOMIC_RELEASE);
    if (vmb->swap.vault_slot_of_dev0 != nullptr) {
        vault_publish_swaps_dev0_kernel<<<1, 1, 0, (cudaStream_t)dev0_stream>>>(
            (RemoteVaultMailbox*)vmb_dev0, vmb->swap.vault_slot_of_dev0);
    }
}

void* cuda_vault_create_stream(int vault_dev) {
    int caller_device = -1;
    cudaGetDevice(&caller_device);
    cudaStream_t stream = nullptr;
    cudaError_t err = cudaSetDevice(vault_dev);
    if (err == cudaSuccess) {
        err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    }
    cudaSetDevice(caller_device);
    return err == cudaSuccess ? (void*)stream : nullptr;
}

void cuda_vault_destroy_stream(int vault_dev, void* stream) {
    if (!stream) return;
    int caller_device = -1;
    cudaGetDevice(&caller_device);
    cudaSetDevice(vault_dev);
    cudaStreamDestroy((cudaStream_t)stream);
    cudaSetDevice(caller_device);
}

int cuda_vault_begin_capture(int vault_dev, void* stream) {
    int caller_device = -1;
    cudaGetDevice(&caller_device);
    cudaError_t err = cudaSetDevice(vault_dev);
    if (err == cudaSuccess) {
        err = cudaStreamBeginCapture((cudaStream_t)stream,
                                     cudaStreamCaptureModeThreadLocal);
    }
    cudaSetDevice(caller_device);
    return (int)err;
}

int cuda_vault_end_capture_id(int vault_id, int vault_dev, void* stream,
                              int m_slot) {
    if (!valid_vault_id(vault_id)) return (int)cudaErrorInvalidValue;
    VaultRuntime& vr = g_vaults[vault_id];
    int caller_device = -1;
    cudaGetDevice(&caller_device);
    cudaError_t err = cudaSetDevice(vault_dev);
    cudaGraph_t graph = nullptr;
    if (err == cudaSuccess) {
        err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    }
    if (err == cudaSuccess && m_slot >= 0 && m_slot <= CPU_MOE_MAX_M) {
        err = cudaGraphInstantiate(&vr.exec[m_slot], graph, nullptr,
                                   nullptr, 0);
    }
    if (err == cudaSuccess && m_slot >= 0 && m_slot <= CPU_MOE_MAX_M) {
        vr.owned[m_slot] = true;
        vr.prequeue_capable[m_slot] = false;
    }
    if (graph) cudaGraphDestroy(graph);
    cudaSetDevice(caller_device);
    return (int)err;
}

int cuda_vault_end_capture(int vault_dev, void* stream, int m_slot) {
    return cuda_vault_end_capture_id(0, vault_dev, stream, m_slot);
}

void cuda_vault_register_exec_id(int vault_id, int m_slot, void* graph_exec) {
    if (valid_vault_id(vault_id) && m_slot >= 0 && m_slot <= CPU_MOE_MAX_M) {
        VaultRuntime& vr = g_vaults[vault_id];
        vr.exec[m_slot] = (cudaGraphExec_t)graph_exec;
        vr.owned[m_slot] = false;
        vr.prequeue_capable[m_slot] = false;
    }
}

void cuda_vault_register_exec(int m_slot, void* graph_exec) {
    cuda_vault_register_exec_id(0, m_slot, graph_exec);
}

void cuda_vault_register_prequeue_capable_id(int vault_id, int m_slot,
                                             int capable) {
    if (valid_vault_id(vault_id) && m_slot >= 0 && m_slot <= CPU_MOE_MAX_M) {
        g_vaults[vault_id].prequeue_capable[m_slot] = (capable != 0);
    }
}

void cuda_vault_register_prequeue_capable(int m_slot, int capable) {
    cuda_vault_register_prequeue_capable_id(0, m_slot, capable);
}

void cuda_vault_launch_unpack(const void* vmb_dev1, void* dst_x,
                              void* dst_topk, void* dst_weights,
                              void* dst_layer_idx, void* dst_tok_counts,
                              int M, int topk, int K, void* stream) {
    vault_unpack_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const RemoteVaultMailbox*)vmb_dev1, (uint16_t*)dst_x,
        (int32_t*)dst_topk, (float*)dst_weights, (int32_t*)dst_layer_idx,
        (int32_t*)dst_tok_counts, nullptr, M, topk, K);
}

void cuda_vault_launch_unpack_v2(const void* vmb_dev1, void* dst_x,
                                 void* dst_topk, void* dst_weights,
                                 void* dst_layer_idx, void* dst_tok_counts,
                                 void* dst_skip_flag, int M, int topk, int K,
                                 void* stream) {
    vault_unpack_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const RemoteVaultMailbox*)vmb_dev1, (uint16_t*)dst_x,
        (int32_t*)dst_topk, (float*)dst_weights, (int32_t*)dst_layer_idx,
        (int32_t*)dst_tok_counts, (int32_t*)dst_skip_flag, M, topk, K);
}

void cuda_vault_launch_unpack_aligned(
    const void* vmb_dev1, void* dst_x, void* dst_topk, void* dst_weights,
    void* dst_layer_idx, void* dst_tok_counts, const void* vault_slot_of,
    void* sorted_ids, void* expert_ids, void* num_tokens_padded_out,
    int M, int topk, int K, int num_experts, int block_size, int max_pad,
    void* stream) {
    vault_unpack_and_align_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const RemoteVaultMailbox*)vmb_dev1, (uint16_t*)dst_x,
        (int32_t*)dst_topk, (float*)dst_weights, (int32_t*)dst_layer_idx,
        (int32_t*)dst_tok_counts, (const int32_t*)vault_slot_of,
        (int32_t*)sorted_ids, (int32_t*)expert_ids,
        (int32_t*)num_tokens_padded_out, nullptr,
        M, topk, K, num_experts, block_size, max_pad);
}

void cuda_vault_launch_unpack_aligned_v2(
    const void* vmb_dev1, void* dst_x, void* dst_topk, void* dst_weights,
    void* dst_layer_idx, void* dst_tok_counts, const void* vault_slot_of,
    void* sorted_ids, void* expert_ids, void* num_tokens_padded_out,
    void* dst_skip_flag, int M, int topk, int K, int num_experts,
    int block_size, int max_pad, void* stream) {
    vault_unpack_and_align_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const RemoteVaultMailbox*)vmb_dev1, (uint16_t*)dst_x,
        (int32_t*)dst_topk, (float*)dst_weights, (int32_t*)dst_layer_idx,
        (int32_t*)dst_tok_counts, (const int32_t*)vault_slot_of,
        (int32_t*)sorted_ids, (int32_t*)expert_ids,
        (int32_t*)num_tokens_padded_out, (int32_t*)dst_skip_flag,
        M, topk, K, num_experts, block_size, max_pad);
}

void cuda_vault_launch_remap_eids(void* expert_ids,
                                  const void* vault_slot_of,
                                  const void* layer_idx_dev, int num_eids,
                                  int num_experts, void* stream) {
    vault_remap_eids_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (int32_t*)expert_ids, (const int32_t*)vault_slot_of,
        (const int32_t*)layer_idx_dev, num_eids, num_experts);
}

void cuda_vault_launch_remap_eids_const(const void* src_eids, void* dst_eids,
                                        const void* slot_of, int layer_base,
                                        int num_eids, int num_experts,
                                        void* stream) {
    if (num_eids <= 0 || num_experts <= 0) return;
    int blocks = (num_eids + 255) / 256;
    if (blocks > 16) blocks = 16;
    remap_eids_const_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const int32_t*)src_eids, (int32_t*)dst_eids, (const int32_t*)slot_of,
        layer_base, num_eids, num_experts);
}

void cuda_vault_launch_pack_and_signal(const void* src_y,
                                       const void* tok_counts,
                                       void* vmb_dev1, int M, int K,
                                       void* stream) {
    vault_pack_and_signal_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)src_y, (const int32_t*)tok_counts,
        (RemoteVaultMailbox*)vmb_dev1, nullptr, nullptr, M, K);
}

void cuda_vault_launch_pack_and_signal_v2(const void* src_y,
                                          const void* tok_counts,
                                          void* vmb_dev1,
                                          const void* layer_idx_dev,
                                          const void* skip_flag,
                                          int M, int K, void* stream) {
    vault_pack_and_signal_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)src_y, (const int32_t*)tok_counts,
        (RemoteVaultMailbox*)vmb_dev1, (const int32_t*)layer_idx_dev,
        (const int32_t*)skip_flag, M, K);
}

void cuda_vault_launch_mul_sum_pack_and_signal(
    const void* down_output, const void* topk_weights, const void* topk_ids,
    void* vmb_dev1, int M, int topk, int K, void* stream) {
    vault_mul_sum_pack_signal_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)down_output, (const float*)topk_weights,
        (const int32_t*)topk_ids, (RemoteVaultMailbox*)vmb_dev1,
        nullptr, nullptr, M, topk, K);
}

void cuda_vault_launch_mul_sum_pack_and_signal_v2(
    const void* down_output, const void* topk_weights, const void* topk_ids,
    void* vmb_dev1, const void* layer_idx_dev, const void* skip_flag,
    int M, int topk, int K, void* stream) {
    vault_mul_sum_pack_signal_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(
        (const uint16_t*)down_output, (const float*)topk_weights,
        (const int32_t*)topk_ids, (RemoteVaultMailbox*)vmb_dev1,
        (const int32_t*)layer_idx_dev, (const int32_t*)skip_flag, M, topk, K);
}

void cuda_vault_watcher_start_id(int vault_id, void* vmb_host, int vault_dev,
                                 void* stream) {
    if (!valid_vault_id(vault_id)) return;
    VaultRuntime& vr = g_vaults[vault_id];
    vr.stop.store(false, std::memory_order_relaxed);
    RemoteVaultMailbox* vmb = (RemoteVaultMailbox*)vmb_host;
    cudaStream_t cuda_stream = (cudaStream_t)stream;
    vr.thread = std::thread([vault_id, vmb, vault_dev, cuda_stream]() {
        VaultRuntime& vr_local = g_vaults[vault_id];
        cudaSetDevice(vault_dev);

        // Optional pinning of the watcher thread to a logical CPU id.
        const char* cpu_env = std::getenv(
            vault_id == 0 ? "VLLM_HUMMING_VAULT_CPU"
                          : "VLLM_HUMMING_VAULT2_CPU");
        if (cpu_env != nullptr) {
            char* end = nullptr;
            long cpu = std::strtol(cpu_env, &end, 10);
            if (end != cpu_env && *end == '\0' &&
                cpu >= 0 && cpu < CPU_SETSIZE) {
                cpu_set_t cpuset;
                CPU_ZERO(&cpuset);
                CPU_SET(static_cast<int>(cpu), &cpuset);
                sched_setaffinity(0, sizeof(cpu_set_t), &cpuset);
            }
        }

        // Optional post-doorbell holdout (ms): spin (pause) after the
        // last doorbell until spin_ms elapses, then usleep(50) and
        // re-poll.
        const int spin_ms = parse_spin_ms_env("VLLM_HUMMING_VAULT_SPIN_MS");
        std::chrono::steady_clock::time_point last_active{};
        bool spinning = false;
        int spin_pauses = 0;

        const char* dbg = std::getenv("VLLM_HUMMING_VAULT_DEBUG");
        bool debug = dbg && dbg[0] != 0 && dbg[0] != '0';
        int dbg_cnt = 0;
        const int swap_quiet_us =
            knob_int_env("VLLM_HUMMING_VAULT_SWAP_QUIET_US", 1200);
        const int swap_cooldown_ms =
            knob_int_env("VLLM_HUMMING_VAULT_SWAP_COOLDOWN_MS", 20);
        const bool prequeue_enabled =
            (vault_id == 0)
                ? (knob_int_env("VLLM_HUMMING_VAULT_PREQUEUE", 1) > 0)
                : (knob_int_env("VLLM_HUMMING_VAULT2_PREQUEUE", 0) > 0);
        const int num_moe_layers =
            knob_int_env("VLLM_HUMMING_NUM_LAYERS", 28);
        const int prequeue_idle_abort_us =
            knob_int_env("VLLM_HUMMING_VAULT_PREQUEUE_ABORT_US", 1000);
        uint32_t last = 0;
        uint32_t swap_launched = 0;
        uint32_t swap_completed = 0;
        bool pq_active = false;
        bool pq_abort_sent = false;
        uint32_t pq_expected = 0;
        uint32_t pq_ack_base = 0;
        uint64_t pq_launch_epoch = 0;
        int pq_m = 0;
        int pq_wait_spins = 0;
        auto pq_launch_tp = std::chrono::steady_clock::now();
        cudaStream_t swap_stream = nullptr;
        if (cudaStreamCreateWithFlags(&swap_stream, cudaStreamNonBlocking) !=
            cudaSuccess) {
            swap_stream = cuda_stream;
        }
        const bool own_swap_stream = (swap_stream != cuda_stream);
        cudaEvent_t swap_events[VAULT_SWAP_RING_CAP] = {};
        for (int i = 0; i < VAULT_SWAP_RING_CAP; ++i) {
            cudaEventCreateWithFlags(&swap_events[i], cudaEventDisableTiming);
        }
        auto last_doorbell_tp = std::chrono::steady_clock::now();
        auto last_swap_tp =
            last_doorbell_tp - std::chrono::milliseconds(swap_cooldown_ms);
        int spin = 0;
        auto try_prequeue = [&](int m, int completed_layer,
                                uint32_t completed_seq,
                                uint64_t expected_epoch) {
            if (!prequeue_enabled || m < 1 || m > CPU_MOE_MAX_M ||
                vr_local.exec[m] == nullptr || !vr_local.prequeue_capable[m] ||
                completed_layer < 0 ||
                completed_layer >= num_moe_layers - 1 ||
                vr_local.stop.load(std::memory_order_relaxed) ||
                vr_local.prequeue_cancel_req.load(std::memory_order_seq_cst) >
                    0 ||
                vr_local.prequeue_abort_epoch.load(std::memory_order_seq_cst) !=
                    expected_epoch ||
                __atomic_load_n((const uint32_t*)&vmb->swap.drain_requested,
                                __ATOMIC_ACQUIRE) != 0u) {
                return;
            }
            const uint32_t next_s = vault_next_seq24(completed_seq);
            pq_ack_base = __atomic_load_n(
                (const uint32_t*)&vmb->prequeue_ack, __ATOMIC_ACQUIRE);
            __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 0u,
                             __ATOMIC_RELAXED);
            __atomic_store_n((uint32_t*)&vmb->prequeue_expected_seq, next_s,
                             __ATOMIC_RELAXED);
            __atomic_store_n((uint32_t*)&vmb->prequeue_active, 1u,
                             __ATOMIC_RELEASE);
            vr_local.prequeue_in_flight.store(1, std::memory_order_seq_cst);
            // Dekker re-check against concurrent cuda_vault_abort_prequeue_id().
            if (vr_local.prequeue_cancel_req.load(std::memory_order_seq_cst) >
                    0 ||
                vr_local.prequeue_abort_epoch.load(std::memory_order_seq_cst) !=
                    expected_epoch ||
                vr_local.stop.load(std::memory_order_relaxed)) {
                __atomic_store_n((uint32_t*)&vmb->prequeue_active, 0u,
                                 __ATOMIC_RELEASE);
                vr_local.prequeue_in_flight.store(0, std::memory_order_seq_cst);
                return;
            }
            cudaError_t perr = cudaGraphLaunch(vr_local.exec[m], cuda_stream);
            if (perr == cudaSuccess) {
                pq_active = true;
                pq_abort_sent = false;
                pq_expected = next_s;
                pq_launch_epoch = expected_epoch;
                pq_m = m;
                pq_wait_spins = 0;
                pq_launch_tp = std::chrono::steady_clock::now();
            } else {
                __atomic_store_n((uint32_t*)&vmb->prequeue_active, 0u,
                                 __ATOMIC_RELEASE);
                vr_local.prequeue_in_flight.store(0, std::memory_order_seq_cst);
                fprintf(stderr,
                        "[HummingRemoteVault:%d] prequeue launch M=%d failed: "
                        "%s\n",
                        vault_id, m, cudaGetErrorString(perr));
                fflush(stderr);
            }
        };
        while (!vr_local.stop.load(std::memory_order_relaxed)) {
            if (pq_active) {
                const uint32_t done_now = __atomic_load_n(
                    (const uint32_t*)&vmb->done, __ATOMIC_ACQUIRE);
                if (done_now == pq_expected) {
                    const int done_layer = __atomic_load_n(
                        (const int32_t*)&vmb->done_layer_idx, __ATOMIC_ACQUIRE);
                    const bool suppress_requeue =
                        pq_abort_sent ||
                        vr_local.prequeue_abort_epoch.load(
                            std::memory_order_seq_cst) != pq_launch_epoch;
                    pq_active = false;
                    pq_abort_sent = false;
                    __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 0u,
                                     __ATOMIC_RELAXED);
                    __atomic_store_n((uint32_t*)&vmb->prequeue_active, 0u,
                                     __ATOMIC_RELEASE);
                    vr_local.prequeue_in_flight.store(
                        0, std::memory_order_seq_cst);
                    last = pq_expected;
                    spin = 0;
                    const auto now = std::chrono::steady_clock::now();
                    last_doorbell_tp = now;
                    if (spin_ms > 0) {
                        last_active = now;
                        spinning = true;
                        spin_pauses = 0;
                    }
                    if (debug && dbg_cnt < 8) {
                        fprintf(stderr,
                                "[HummingRemoteVault:%d] prequeue HIT seq=%u "
                                "M=%d layer=%d\n",
                                vault_id, last, pq_m, done_layer);
                        fflush(stderr);
                        ++dbg_cnt;
                    }
                    while (swap_completed != swap_launched) {
                        const int idx = static_cast<int>(
                            swap_completed & VAULT_SWAP_RING_MASK);
                        if (cudaEventQuery(swap_events[idx]) != cudaSuccess) {
                            break;
                        }
                        ++swap_completed;
                        __atomic_store_n((uint32_t*)&vmb->swap.completed,
                                         swap_completed, __ATOMIC_RELEASE);
                    }
                    if (!suppress_requeue) {
                        try_prequeue(pq_m, done_layer, last, pq_launch_epoch);
                    }
                    continue;
                }
                const uint32_t ack_now = __atomic_load_n(
                    (const uint32_t*)&vmb->prequeue_ack, __ATOMIC_ACQUIRE);
                if (ack_now != pq_ack_base) {
                    pq_active = false;
                    pq_abort_sent = false;
                    __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 0u,
                                     __ATOMIC_RELAXED);
                    __atomic_store_n((uint32_t*)&vmb->prequeue_active, 0u,
                                     __ATOMIC_RELEASE);
                    vr_local.prequeue_in_flight.store(
                        0, std::memory_order_seq_cst);
                    continue;
                }
                if (!pq_abort_sent) {
                    const bool need_abort =
                        vr_local.prequeue_cancel_req.load(
                            std::memory_order_acquire) > 0 ||
                        vr_local.prequeue_abort_epoch.load(
                            std::memory_order_acquire) != pq_launch_epoch ||
                        __atomic_load_n(
                            (const uint32_t*)&vmb->swap.drain_requested,
                            __ATOMIC_ACQUIRE) != 0u ||
                        ((pq_wait_spins >= 8192 || (pq_wait_spins & 63) == 63) &&
                         std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - pq_launch_tp)
                                 .count() >= prequeue_idle_abort_us);
                    if (need_abort) {
                        __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 1u,
                                         __ATOMIC_RELEASE);
                        pq_abort_sent = true;
                    }
                }
                if (++pq_wait_spins < 8192) {
#if defined(__x86_64__)
                    _mm_pause();
#endif
                } else {
                    if ((pq_wait_spins & 1023) == 0) {
                        cudaError_t q = cudaStreamQuery(cuda_stream);
                        if (q != cudaErrorNotReady) {
                            // Stream finished or errored; re-check done/ack.
                            if (__atomic_load_n((const uint32_t*)&vmb->done,
                                                __ATOMIC_ACQUIRE) ==
                                pq_expected) {
                                continue;
                            }
                            if (__atomic_load_n(
                                    (const uint32_t*)&vmb->prequeue_ack,
                                    __ATOMIC_ACQUIRE) != pq_ack_base) {
                                continue;
                            }
                            pq_active = false;
                            pq_abort_sent = false;
                            __atomic_store_n((uint32_t*)&vmb->prequeue_abort,
                                             0u, __ATOMIC_RELAXED);
                            __atomic_store_n((uint32_t*)&vmb->prequeue_active,
                                             0u, __ATOMIC_RELEASE);
                            vr_local.prequeue_in_flight.store(
                                0, std::memory_order_seq_cst);
                            continue;
                        }
                    }
                    usleep(10);
                }
                continue;
            }
            const uint32_t cur = __atomic_load_n(
                (const uint32_t*)&vmb->doorbell, __ATOMIC_ACQUIRE);
            if (cur != last) {
                last = cur;
                spin = 0;
                const auto now = std::chrono::steady_clock::now();
                last_doorbell_tp = now;
                if (spin_ms > 0) {
                    last_active = now;
                    spinning = true;
                    spin_pauses = 0;
                }
                const int m = vmb->M;
                const int req_layer = vmb->layer_idx;
                const uint64_t launch_epoch =
                    vr_local.prequeue_abort_epoch.load(
                        std::memory_order_seq_cst);
                if (debug && dbg_cnt < 8) {
                    fprintf(stderr,
                            "[HummingRemoteVault:%d] doorbell=%u M=%d layer=%d "
                            "routes=%d\n",
                            vault_id, cur, vmb->M, req_layer,
                            vmb->n_vault_routes);
                    fflush(stderr);
                    ++dbg_cnt;
                }
                bool launched_ok = false;
                if (m >= 0 && m <= CPU_MOE_MAX_M &&
                    vr_local.exec[m] != nullptr) {
                    __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 0u,
                                     __ATOMIC_RELAXED);
                    __atomic_store_n((uint32_t*)&vmb->prequeue_active, 0u,
                                     __ATOMIC_RELEASE);
                    cudaError_t err = cudaGraphLaunch(
                        vr_local.exec[m], cuda_stream);
                    if (err == cudaSuccess) {
                        // Wait on host-coherent vmb->done written by the graph's
                        // terminal vault_pack_and_signal_kernel (zero CUDA API
                        // calls in the hot loop — avoids both blocking
                        // cudaStreamSynchronize deadlocks and per-layer
                        // cudaEventRecord/Query driver-lock overhead).
                        int poll_spins = 0;
                        while (!vr_local.stop.load(
                            std::memory_order_relaxed)) {
                            if (__atomic_load_n(
                                    (const uint32_t*)&vmb->done,
                                    __ATOMIC_ACQUIRE) == cur) {
                                launched_ok = true;
                                break;
                            }
                            if (++poll_spins < 8192) {
#if defined(__x86_64__)
                                _mm_pause();
#endif
                            } else {
                                // Only touch CUDA runtime if GPU stalls
                                // abnormally long (catch sticky errors).
                                if ((poll_spins & 1023) == 0) {
                                    cudaError_t q =
                                        cudaStreamQuery(cuda_stream);
                                    if (q != cudaSuccess &&
                                        q != cudaErrorNotReady) {
                                        err = q;
                                        break;
                                    }
                                    if (q == cudaSuccess &&
                                        __atomic_load_n(
                                            (const uint32_t*)&vmb->done,
                                            __ATOMIC_ACQUIRE) != cur) {
                                        // Stream completed without signaling
                                        // done; unblock GPU0 defensively.
                                        __atomic_store_n(
                                            (uint32_t*)&vmb->done, cur,
                                            __ATOMIC_RELEASE);
                                        break;
                                    }
                                }
                                usleep(10);
                            }
                        }
                    }
                    if (err != cudaSuccess) {
                        fprintf(stderr,
                                "[HummingRemoteVault:%d] M=%d layer=%d failed: "
                                "%s\n",
                                vault_id, m, req_layer,
                                cudaGetErrorString(err));
                        fflush(stderr);
                        __atomic_store_n((uint32_t*)&vmb->done, cur,
                                         __ATOMIC_RELEASE);
                    }
                } else {
                    __atomic_store_n((uint32_t*)&vmb->done, cur,
                                     __ATOMIC_RELEASE);
                }
                last_doorbell_tp = std::chrono::steady_clock::now();
                // Non-blocking poll of any swaps completed on swap_stream.
                while (swap_completed != swap_launched) {
                    const int idx =
                        static_cast<int>(swap_completed & VAULT_SWAP_RING_MASK);
                    if (cudaEventQuery(swap_events[idx]) != cudaSuccess) {
                        break;
                    }
                    ++swap_completed;
                    __atomic_store_n(
                        (uint32_t*)&vmb->swap.completed,
                        swap_completed, __ATOMIC_RELEASE);
                }
                if (launched_ok &&
                    vr_local.prequeue_abort_epoch.load(
                        std::memory_order_seq_cst) == launch_epoch) {
                    try_prequeue(m, req_layer, cur, launch_epoch);
                }
            } else {
                // Non-blocking poll of any completed in-flight GPU1 swaps.
                while (swap_completed != swap_launched) {
                    const int idx =
                        static_cast<int>(swap_completed & VAULT_SWAP_RING_MASK);
                    if (cudaEventQuery(swap_events[idx]) != cudaSuccess) {
                        break;
                    }
                    ++swap_completed;
                    __atomic_store_n(
                        (uint32_t*)&vmb->swap.completed,
                        swap_completed, __ATOMIC_RELEASE);
                }
                // Check for newly enqueued GPU0<->GPU1 vault swaps.
                if (__atomic_load_n((const uint32_t*)&vmb->swap.enabled,
                                    __ATOMIC_ACQUIRE) != 0u) {
                    const uint32_t head = __atomic_load_n(
                        (const uint32_t*)&vmb->swap.head, __ATOMIC_ACQUIRE);
                    if (swap_launched != head) {
                        // Release-acquire ordering guard: GPU0 writes doorbell
                        // BEFORE swap.head. Re-check doorbell so we NEVER
                        // overwrite v_slot before the step that read it runs.
                        const uint32_t cur2 = __atomic_load_n(
                            (const uint32_t*)&vmb->doorbell, __ATOMIC_ACQUIRE);
                        if (cur2 != last) {
                            continue;
                        }
                        const bool draining =
                            __atomic_load_n(
                                (const uint32_t*)&vmb->swap.drain_requested,
                                __ATOMIC_ACQUIRE) != 0u;
                        bool allow_launch = draining;
                        auto now = std::chrono::steady_clock::now();
                        if (!allow_launch &&
                            swap_launched == swap_completed) {
                            const auto quiet_elapsed =
                                std::chrono::duration_cast<
                                    std::chrono::microseconds>(
                                    now - last_doorbell_tp)
                                    .count();
                            const auto cd_elapsed =
                                std::chrono::duration_cast<
                                    std::chrono::milliseconds>(
                                    now - last_swap_tp)
                                    .count();
                            if (quiet_elapsed >= swap_quiet_us &&
                                cd_elapsed >= swap_cooldown_ms) {
                                allow_launch = true;
                            }
                        }
                        if (allow_launch) {
                            spin = 0;
                            const int idx = static_cast<int>(
                                swap_launched & VAULT_SWAP_RING_MASK);
                            const int v_slot = vmb->swap.ring[idx].vault_slot;
                            const int new_owner = vmb->swap.ring[idx].new_owner;
                            const int old_owner = vmb->swap.ring[idx].old_owner;
                            const int n_l = vmb->swap.num_layers;
                            const int n_e = vmb->swap.num_experts;
                            const int n_slots = vmb->swap.vault_n_slots;
                            const int total_exp = n_l * n_e;
                            if (v_slot >= 0 && v_slot < n_slots &&
                                old_owner >= 0 && old_owner < total_exp &&
                                new_owner >= 0 && new_owner < total_exp) {
                                const int v_l = old_owner / n_e;
                                const int v_e = old_owner % n_e;
                                const size_t w13_b = vmb->swap.w13_slot_bytes;
                                const size_t w2_b = vmb->swap.w2_slot_bytes;
                                const size_t s13_b = vmb->swap.s13_slot_bytes;
                                const size_t s2_b = vmb->swap.s2_slot_bytes;
                                const char* src_w13 =
                                    static_cast<const char*>(
                                        vmb->swap.host_w13[v_l])
                                    + static_cast<size_t>(v_e) * w13_b;
                                const char* src_w2 =
                                    static_cast<const char*>(
                                        vmb->swap.host_w2[v_l])
                                    + static_cast<size_t>(v_e) * w2_b;
                                const char* src_s13 =
                                    static_cast<const char*>(
                                        vmb->swap.host_s13[v_l])
                                    + static_cast<size_t>(v_e) * s13_b;
                                const char* src_s2 =
                                    static_cast<const char*>(
                                        vmb->swap.host_s2[v_l])
                                    + static_cast<size_t>(v_e) * s2_b;
                                char* dst_w13 =
                                    static_cast<char*>(vmb->swap.pool_w13)
                                    + static_cast<size_t>(v_slot) * w13_b;
                                char* dst_w2 =
                                    static_cast<char*>(vmb->swap.pool_w2)
                                    + static_cast<size_t>(v_slot) * w2_b;
                                char* dst_s13 =
                                    static_cast<char*>(vmb->swap.pool_s13)
                                    + static_cast<size_t>(v_slot) * s13_b;
                                char* dst_s2 =
                                    static_cast<char*>(vmb->swap.pool_s2)
                                    + static_cast<size_t>(v_slot) * s2_b;
                                cudaMemcpyAsync(dst_w13, src_w13, w13_b,
                                                cudaMemcpyHostToDevice,
                                                swap_stream);
                                cudaMemcpyAsync(dst_w2, src_w2, w2_b,
                                                cudaMemcpyHostToDevice,
                                                swap_stream);
                                cudaMemcpyAsync(dst_s13, src_s13, s13_b,
                                                cudaMemcpyHostToDevice,
                                                swap_stream);
                                cudaMemcpyAsync(dst_s2, src_s2, s2_b,
                                                cudaMemcpyHostToDevice,
                                                swap_stream);
                                vault_update_slot_dev1_kernel<<<
                                    1, 1, 0, swap_stream>>>(
                                    vmb->swap.vault_slot_of_dev1,
                                    new_owner, old_owner, v_slot);
                            }
                            cudaEventRecord(swap_events[idx], swap_stream);
                            ++swap_launched;
                            last_swap_tp = now;
                            continue;
                        }
                    }
                }
                if (spin_ms > 0) {
                    if (spinning) {
                        if (++spin_pauses < 64) {
    #if defined(__x86_64__)
                            _mm_pause();
    #endif
                            continue;
                        }
                        spin_pauses = 0;
                        if (std::chrono::steady_clock::now() - last_active <
                            std::chrono::milliseconds(spin_ms)) {
    #if defined(__x86_64__)
                            _mm_pause();
    #endif
                            continue;
                        }
                        spinning = false;
                    }
                    usleep(50);
                    continue;
                }
                if (++spin >= 80000) {
                    usleep(50);
                }
#if defined(__x86_64__)
                else {
                    _mm_pause();
                }
#endif
            }
        }
        // If a prequeued graph is still spinning on GPU1 at stop time, signal
        // abort before draining streams so teardown completes immediately.
        if (pq_active) {
            __atomic_store_n((uint32_t*)&vmb->prequeue_abort, 1u,
                             __ATOMIC_RELEASE);
        }
        // Bounded non-blocking drain of in-flight GPU1 work before tearing
        // down events, swap_stream, g_vault_exec, and pinned vmb_host.
        const auto exit_deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (std::chrono::steady_clock::now() < exit_deadline) {
            const cudaError_t q_main = cudaStreamQuery(cuda_stream);
            const cudaError_t q_swap =
                own_swap_stream ? cudaStreamQuery(swap_stream) : cudaSuccess;
            if (q_main != cudaErrorNotReady && q_swap != cudaErrorNotReady) {
                break;
            }
            usleep(100);
        }
        vr_local.prequeue_in_flight.store(0, std::memory_order_seq_cst);
        for (int i = 0; i < VAULT_SWAP_RING_CAP; ++i) {
            if (swap_events[i] != nullptr) cudaEventDestroy(swap_events[i]);
        }
        if (own_swap_stream && swap_stream != nullptr) {
            cudaStreamDestroy(swap_stream);
        }
    });
}

void cuda_vault_watcher_start(void* vmb_host, int vault_dev, void* stream) {
    cuda_vault_watcher_start_id(0, vmb_host, vault_dev, stream);
}

void cuda_vault_watcher_stop_id(int vault_id) {
    if (!valid_vault_id(vault_id)) return;
    VaultRuntime& vr = g_vaults[vault_id];
    vr.swap_registered.store(0, std::memory_order_release);
    vr.stop.store(true, std::memory_order_relaxed);
    if (vr.thread.joinable()) vr.thread.join();
    vr.prequeue_in_flight.store(0, std::memory_order_seq_cst);
    for (int i = 0; i <= CPU_MOE_MAX_M; ++i) {
        if (vr.exec[i] != nullptr) {
            if (vr.owned[i]) cudaGraphExecDestroy(vr.exec[i]);
            vr.exec[i] = nullptr;
            vr.owned[i] = false;
        }
        vr.prequeue_capable[i] = false;
    }
}

void cuda_vault_watcher_stop() {
    cuda_vault_watcher_stop_id(0);
}

} // extern C



