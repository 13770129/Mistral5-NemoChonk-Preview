#pragma once
#include <cstdint>

constexpr int CPU_MOE_MAX_M = 8;
constexpr int CPU_MOE_MAX_K = 768;
constexpr int CPU_MOE_MAX_MISS = 80;
constexpr int VAULT_MAX_TOPK = 16;

struct alignas(64) CpuMoeMailbox {
    volatile uint32_t doorbell;
    uint32_t _pad0[15];
    volatile uint32_t done;
    uint32_t _pad1[15];
    int32_t layer_idx;
    int32_t M;
    int32_t n_miss_experts;
    int32_t _pad2;
    int32_t miss_eids[CPU_MOE_MAX_MISS];
    int32_t miss_ntoks[CPU_MOE_MAX_MISS];
    int32_t miss_toks[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    float   miss_weights[CPU_MOE_MAX_MISS][CPU_MOE_MAX_M];
    alignas(64) uint16_t x_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) float    y_f32[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
};

struct alignas(64) RemoteVaultMailbox {
    volatile uint32_t doorbell;
    uint32_t _pad0[15];
    volatile uint32_t done;
    uint32_t _pad1[15];
    int32_t layer_idx;
    int32_t M;
    int32_t topk;
    int32_t n_vault_routes;
    int32_t vault_topk_ids[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    float   vault_weights[CPU_MOE_MAX_M * VAULT_MAX_TOPK];
    alignas(64) uint16_t x_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
    alignas(64) uint16_t y_bf16[CPU_MOE_MAX_M * CPU_MOE_MAX_K];
};

struct CpuMoeLayerDesc {
    const int32_t* w13;
    const uint8_t* s13;
    const int32_t* w2;
    const uint8_t* s2;
    int N1;
    int K1;
};
