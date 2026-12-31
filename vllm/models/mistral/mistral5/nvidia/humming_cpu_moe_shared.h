#pragma once
#include <cstddef>
#include <cstdint>

constexpr int CPU_MOE_MAX_M = 8;
constexpr int CPU_MOE_MAX_K = 768;
constexpr int CPU_MOE_MAX_MISS = 80;
constexpr int VAULT_MAX_TOPK = 16;
constexpr int VAULT_MAX_INSTANCES = 2;
constexpr int VAULT_PEER_SLOT_FLAG = 0x10000;
constexpr int VAULT_SWAP_RING_CAP = 64;
constexpr int VAULT_SWAP_RING_MASK = VAULT_SWAP_RING_CAP - 1;
constexpr int VAULT_SWAP_MAX_LAYERS = 64;

struct alignas(64) CpuMoeMailbox {
    volatile uint32_t doorbell;
    uint32_t alt_x_row_mask; // same cache line as doorbell; bit m set iff row m lives in vmb->x_bf16
    uint32_t _pad0[14];
    volatile uint32_t done;
    uint32_t _pad1[15];
    int32_t layer_idx;
    int32_t M;
    int32_t n_miss_experts;
    uint32_t miss_row_mask;  // bit m set iff token m has >=1 CPU miss route
    int32_t miss_eids[CPU_MOE_MAX_MISS];
    int32_t miss_ntoks[CPU_MOE_MAX_MISS];
    int32_t miss_toks[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    float   miss_weights[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    alignas(64) uint16_t x_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) float    y_f32[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
};

struct VaultSwapEntry {
    int32_t vault_slot;
    int32_t new_owner;
    int32_t old_owner;
    int32_t _pad;
};

struct alignas(64) RemoteVaultSwapState {
    // 3-cursor monotonic SPSC ring: published <= completed <= head.
    // head: released by GPU0 hybrid_dispatch_kernel after enqueueing swap.
    // completed: released by CPU cuda_vault_watcher after GPU1 H2D + dev1 map.
    // published: released by GPU0 kernel (or drain) after updating dev0 map.
    volatile uint32_t head;
    uint32_t _pad_h[15];
    volatile uint32_t published;
    uint32_t _pad_p[15];
    volatile uint32_t completed;
    volatile uint32_t drain_requested;
    uint32_t _pad_c[14];
    volatile uint32_t enabled;
    int32_t num_layers;
    int32_t num_experts;
    int32_t vault_n_slots;
    size_t w13_slot_bytes;
    size_t w2_slot_bytes;
    size_t s13_slot_bytes;
    size_t s2_slot_bytes;
    const void* host_w13[VAULT_SWAP_MAX_LAYERS];
    const void* host_w2[VAULT_SWAP_MAX_LAYERS];
    const void* host_s13[VAULT_SWAP_MAX_LAYERS];
    const void* host_s2[VAULT_SWAP_MAX_LAYERS];
    void* pool_w13;
    void* pool_w2;
    void* pool_s13;
    void* pool_s2;
    int32_t* vault_slot_of_dev0;
    int32_t* vault_slot_of_dev1;
    alignas(64) VaultSwapEntry ring[VAULT_SWAP_RING_CAP];
};

struct alignas(64) RemoteVaultMailbox {
    volatile uint32_t doorbell;
    volatile uint32_t prequeue_active;       // 1 if launched graph spins on doorbell==prequeue_expected_seq
    volatile uint32_t prequeue_expected_seq; // exact next 24-bit non-zero doorbell seq
    volatile uint32_t prequeue_abort;        // host->GPU1 abort signal for prequeued graph
    uint32_t _pad0[12];
    volatile uint32_t done;
    uint32_t vault_row_mask;  // same cache line as done; bit m iff tok_counts[m]>0
    int32_t  done_layer_idx;  // written by GPU1 BEFORE store_release_sys(&vmb->done)
    volatile uint32_t prequeue_ack; // incremented by GPU1 when a prequeued graph aborts/skips cleanly
    uint32_t _pad1[12];
    int32_t layer_idx;
    int32_t M;
    int32_t topk;
    int32_t n_vault_routes;
    int32_t vault_topk_ids[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    float   vault_weights[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    alignas(64) uint16_t x_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) uint16_t y_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    RemoteVaultSwapState swap;
};

struct CpuMoeLayerDesc {
    const int32_t* w13;
    const uint8_t* s13;
    const int32_t* w2;
    const uint8_t* s2;
    int N1;
    int K1;
};
