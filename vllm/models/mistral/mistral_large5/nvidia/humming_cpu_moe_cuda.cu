#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "humming_cpu_moe_shared.h"

namespace {

// System-scope release store / acquire load with L1/L2 cache bypass for the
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
#if __CUDA_ARCH__ >= 700
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val)
                 : "l"(ptr) : "memory");
    return val;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float load_cv_f32(const float* ptr) {
    float val;
    asm volatile("ld.global.cv.f32 %0, [%1];" : "=f"(val) : "l"(ptr));
    return val;
}

// Single-CTA (256 threads) CUDA-graph-capturable hybrid dispatch kernel:
// Classifies topk_ids against slot_of, masks misses to -1 in hit_topk_ids,
// boosts Freq-LRU scores on hits, packs missed routes + BF16 activations into
// pinned zero-copy CpuMoeMailbox, and rings system-coherent doorbell.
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
    int promote_thresh, int max_promote
) {
    __shared__ int s_n_miss;
    __shared__ int64_t s_cur_step;
    __shared__ int s_n_promo;
    __shared__ int s_cand_e[4];
    __shared__ uint64_t s_key[256];
    const int tid = threadIdx.x;
    const int total_x = M * K;
    const int layer_base = layer_idx * num_experts;
    // Per-launch dynamic slot count so CUDA-graph captures observe
    // elastic VMM growth/shrink without recapturing.
    const int n_slots = *active_n_slots_ptr;

    if (tid == 0) {
        int64_t cur_step = *step_ptr + 1;
        if (cur_step < 2) cur_step = 2;
        *step_ptr = cur_step;
        s_cur_step = cur_step;

        int n_miss = 0;
        int n_active_routes = 0;

        for (int m = 0; m < M; ++m) {
            int hits_m = 0;
            for (int k = 0; k < topk; ++k) {
                int idx = m * topk + k;
                int e = topk_ids[idx];
                if (e < 0 || e >= num_experts) {
                    hit_topk_ids[idx] = -1;
                    continue;
                }
                n_active_routes++;
                int s = slot_of[layer_base + e];
                if (s >= 0) {
                    hit_topk_ids[idx] = e;
                    hits_m++;
                    miss_count[layer_base + e] = 0;
                    last_step[s] = cur_step;
                    int64_t old_u = usage[s];
                    int64_t base_u = old_u > cur_step ? old_u : cur_step;
                    int64_t boosted = base_u + 64;
                    if (boosted > cur_step + 512) boosted = cur_step + 512;
                    usage[s] = boosted;
                } else {
                    hit_topk_ids[idx] = -1;
                    // Deduplicate expert e in miss_eids[0..n_miss-1]
                    int slot_idx = -1;
                    for (int j = 0; j < n_miss; ++j) {
                        if (mb->miss_eids[j] == e) {
                            slot_idx = j;
                            break;
                        }
                    }
                    if (slot_idx < 0 && n_miss < CPU_MOE_MAX_MISS) {
                        slot_idx = n_miss++;
                        mb->miss_eids[slot_idx] = e;
                        mb->miss_ntoks[slot_idx] = 0;
                    }
                    if (slot_idx >= 0) {
                        int nt = mb->miss_ntoks[slot_idx];
                        if (nt < CPU_MOE_MAX_M) {
                            mb->miss_toks[slot_idx][nt] = m;
                            mb->miss_weights[slot_idx][nt] = topk_weights[idx];
                            mb->miss_ntoks[slot_idx] = nt + 1;
                        }
                    }
                }
            }
            tok_hit_counts[m] = hits_m;
        }
        s_n_miss = n_miss;
        mb->layer_idx = layer_idx;
        mb->M = M;
        mb->n_miss_experts = n_miss;
        stats[0] += 1;
        stats[1] += n_active_routes;
        stats[2] += n_miss;
    }
    __syncthreads();

    const int n_miss = s_n_miss;
    if (n_miss > 0) {
        // Vectorized copy of x_bf16[0..M*K-1] into pinned mapped mailbox
        for (int i = tid; i < total_x; i += blockDim.x) {
            mb->x_bf16[i] = x_bf16[i];
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t seq = dev_seq[0] + 1;
            if (seq == 0) seq = 1;
            dev_seq[0] = seq;
            dev_seq[1] = seq;
            __threadfence_system();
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
                int cand_mc[4];
                for (int j = 0; j < n_miss; ++j) {
                    int e = mb->miss_eids[j];
                    int mc = ++miss_count[layer_base + e];
                    if (mc >= promote_thresh) {
                        int pos;
                        if (s_n_promo < 4) {
                            pos = s_n_promo++;
                        } else if (mc > cand_mc[3]) {
                            pos = 3;
                        } else {
                            continue;
                        }
                        while (pos > 0 && cand_mc[pos - 1] < mc) {
                            s_cand_e[pos] = s_cand_e[pos - 1];
                            cand_mc[pos] = cand_mc[pos - 1];
                            --pos;
                        }
                        s_cand_e[pos] = e;
                        cand_mc[pos] = mc;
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
                uint64_t my_key = 0x3FFFFFFFFFFFFFFFULL;
                for (int s = tid; s < n_slots; s += blockDim.x) {
                    if (last_step[s] < cur_step) {
                        uint64_t k = ((uint64_t)usage[s] << 16) | (uint64_t)s;
                        if (k < my_key) my_key = k;
                    }
                }
                s_key[tid] = my_key;
                __syncthreads();
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride && s_key[tid] > s_key[tid + stride]) {
                        s_key[tid] = s_key[tid + stride];
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    const uint64_t best_key = s_key[0];
                    if (best_key != 0x3FFFFFFFFFFFFFFFULL) {
                        const int best_slot = (int)(best_key & 0xFFFFULL);
                        const int e = s_cand_e[p];
                        const int old_owner = owner[best_slot];
                        if (old_owner >= 0) slot_of[old_owner] = -1;
                        const int new_owner = layer_base + e;
                        owner[best_slot] = new_owner;
                        slot_of[new_owner] = best_slot;
                        last_step[best_slot] = cur_step;
                        usage[best_slot] = cur_step + 64;
                        miss_count[layer_base + e] = 0;
                        fetch_slots[actual] = best_slot;
                        fetch_experts[actual] = e;
                        ++actual;
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0) {
            *fetch_count = actual;
        }
    } else if (tid == 0) {
        dev_seq[1] = 0;
        *fetch_count = 0;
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
    int M, int K
) {
    __shared__ uint32_t s_expected;
    const int tid = threadIdx.x;
    if (tid == 0) {
        uint32_t expected = dev_seq[1];
        s_expected = expected;
        if (expected != 0) {
            while (load_acquire_sys_u32(&mb->done) != expected) {
                #if __CUDA_ARCH__ >= 700
                __nanosleep(200);
                #endif
            }
            __threadfence_system();
        }
    }
    __syncthreads();
    if (s_expected == 0) return;

    const int total = M * K;
    for (int i = tid; i < total; i += blockDim.x) {
        int m = i / K;
        float cpu_v = load_cv_f32(&mb->y_f32[i]);
        if (tok_hit_counts[m] > 0) {
            float gpu_v = __bfloat162float(output[i]);
            output[i] = __float2bfloat16(gpu_v + cpu_v);
        } else {
            output[i] = __float2bfloat16(cpu_v);
        }
    }
}

} // namespace

extern "C" {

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
    void* cuda_stream
) {
    hybrid_dispatch_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
        (const uint16_t*)x_bf16, (const int32_t*)topk_ids, (const float*)topk_weights,
        (int32_t*)hit_topk_ids, (int32_t*)tok_hit_counts,
        (int32_t*)slot_of, (int64_t*)usage, (int64_t*)last_step, (int64_t*)step_ptr,
        (uint32_t*)dev_seq, (int64_t*)stats, (CpuMoeMailbox*)mb_dev_ptr,
        (int32_t*)owner, (int32_t*)miss_count,
        (int32_t*)fetch_slots, (int32_t*)fetch_experts, (int32_t*)fetch_count,
        layer_idx, num_experts, M, topk, K,
        active_n_slots_ptr, promote_thresh, max_promote
    );
}

void cuda_moe_launch_join(
    void* output, const void* tok_hit_counts, const void* dev_seq,
    void* mb_dev_ptr, int M, int K, void* cuda_stream
) {
    hybrid_join_kernel<<<1, 256, 0, (cudaStream_t)cuda_stream>>>(
        (__nv_bfloat16*)output, (const int32_t*)tok_hit_counts, (const uint32_t*)dev_seq,
        (CpuMoeMailbox*)mb_dev_ptr, M, K
    );
}

} // extern C
