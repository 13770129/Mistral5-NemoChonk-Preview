#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderBS {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using ElementBS = typename Ctx::ElementBS;

  static constexpr bool kUseBlockScaledMma = Ctx::kUseBlockScaledMma;
  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaBS;
  static constexpr bool kEvictWeightsFirst = Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

  static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsGroup = Ctx::kIsGroupWeightScale;
  static constexpr bool kIsBlock = Ctx::kIsBlockWeightScale;
  static constexpr bool kIsGroupOrBlock = kIsGroup || kIsBlock;
  static constexpr bool kUseMxScale = kUseBlockScaledMma && kIsGroupOrBlock;
  static constexpr uint32_t kGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : ProblemShape::K;
  static constexpr uint32_t kGroupSizeN = kIsBlock ? Ctx::kWeightScaleGroupSizeN : 1;

  static constexpr uint32_t kSmemStride = CEIL_DIV(BlockShape::N, kGroupSizeN) * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kProblemNumGroups = CEIL_DIV(ProblemShape::K, kGroupSize);
  static constexpr uint32_t kGmemExpertStride = kGmemStride * kProblemNumGroups;
  static constexpr uint32_t kNumGroups = CEIL_DIV(BlockShape::K, kGroupSize);
  static constexpr uint32_t kNumInt4s = kSmemStride * kNumGroups;
  static constexpr uint32_t kLoadsPerGroup = kIsChannel ? 1 : CEIL_DIV(kGroupSize, BlockShape::K);

  static constexpr uint32_t kPartMmaShapeK = 256 / MmaOpClass::kATypeBits;
  static constexpr uint32_t kMxScaleVec = kPartMmaShapeK / kGroupSize;
  static constexpr bool kUseUmmaScale = Ctx::kUseUmma && kUseMxScale;
  static constexpr uint32_t kUmmaScaleN = MAX(BlockShape::N, 128);
  static constexpr uint32_t kMxTmaWidth = kUseUmmaScale ? kUmmaScaleN : BlockShape::N / (kMxScaleVec == 1 ? 2 : 1);
  static constexpr uint32_t kMxSmemStride = kUseUmmaScale ? kUmmaScaleN / 4 : BlockShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kMxGmemStride = kUseUmmaScale ? CEIL_DIV(ProblemShape::N, 128) * 32 : ProblemShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kMxGmemExpertStride = kMxGmemStride * kProblemNumGroups / (kMxScaleVec == 1 ? 2 : 4);
  static constexpr uint32_t kMxNumInt4s = kUseUmmaScale ? kMxSmemStride * CEIL_DIV(kNumGroups, 4) : kMxSmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);

#ifdef HUMMING_DF_SCALE
  // DF scale overlay: engages only for NemoChonk e8m0 scale streams.
  //   w1: N=4096, K=768  -> DF2, 2-bit deltas, branchless
  //   w2: N=768,  K=4096 -> lossless DF2 + inline column escapes
  static constexpr bool kDfScale =
      !kUseTma && !kUseMxScale && kIsGroup &&
      !kUseWarpSpec && kGroupSize == 32 &&
      ElementBS::kBits == 8 &&
      ((ProblemShape::N == 4096 && ProblemShape::K == 768) ||
       (ProblemShape::N == 768 && ProblemShape::K == 4096));
  static constexpr bool kDfIsW1 = ProblemShape::N == 4096;
  static constexpr uint32_t kDfN = ProblemShape::N;
  static constexpr uint32_t kDfHeaderBytes = 16;
  // Compact VRAM slots: w1 and w2 both fit exactly 32 KiB per expert.
  //  w1: header(16) + base[4096] + 24,576 B DF2 codes
  //  w2: header(16) + base[768] + 24,576 B DF2 codes
  //        + 48x uint16 group masks + col-idx[768] + inline values
  static constexpr uint32_t kDfC = kDfIsW1 ? 24 : 128;
  static constexpr uint32_t kDfCodeBytes = kDfC * (kDfN >> 2);
  static constexpr uint32_t kDfMaskOffset =
      kDfHeaderBytes + kDfN + kDfCodeBytes;
  static constexpr uint32_t kDfColIdxOffset =
      kDfMaskOffset + (kDfN >> 4) * 2;
  static constexpr uint32_t kDfInlineOffset =
      kDfColIdxOffset + kDfN;
  static constexpr uint32_t kDfSlotBytes = 32768;
  static constexpr uint32_t kDfSlotInt4 = kDfSlotBytes / 16;
#else
  static constexpr bool kDfScale = false;
  static constexpr bool kDfIsW1 = false;
  static constexpr uint32_t kDfN = 0;
  static constexpr uint32_t kDfHeaderBytes = 0;
  static constexpr uint32_t kDfC = 0;
  static constexpr uint32_t kDfCodeBytes = 0;
  static constexpr uint32_t kDfMaskOffset = 0;
  static constexpr uint32_t kDfColIdxOffset = 0;
  static constexpr uint32_t kDfInlineOffset = 0;
  static constexpr uint32_t kDfSlotBytes = 0;
  static constexpr uint32_t kDfSlotInt4 = 0;
#endif

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t row_offset = 0;
  uint32_t col_offset;
  uint32_t counter = 0;
  uint32_t scale_group_offset = 0;
#ifdef HUMMING_DF_SCALE
  const uint8_t *df_slot_ptr = nullptr;
  uint32_t df_k_row = 0;
#endif

  CUDA_INLINE
  G2SMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.bs;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  template <bool kShouldAdvance = true, uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load(int4 *smem_ptr, void *mbar_ptr) {
    counter = kLoadsPerGroup != 1 ? (counter + 1) % kLoadsPerGroup : 0;
    if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_ptr, mbar_ptr);
    else if constexpr (kDfScale) df_load_legacy(smem_ptr);
    else load_legacy(smem_ptr);
    if constexpr (kShouldAdvance) advance();
  };

  template <uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load_tma(int4 *smem_ptr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) {
      if constexpr (!kUseMxScale) tma_load_3d<1, kEvictWeightsFirst, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset, row_offset);
      else if constexpr (kMxTmaWidth > 256) tma_load_3d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset / 256, row_offset);
      else tma_load_2d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, col_offset, row_offset);
    }
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma) {
      if (ctx.load_thread_id() == 0) {
        if constexpr (!kUseMxScale) tma_prefetch_3d(tensor_map_ptr, 0, col_offset, row_offset);
        else if constexpr (kMxTmaWidth > 256) tma_prefetch_3d(tensor_map_ptr, 0, col_offset / 256, row_offset);
        else tma_prefetch_2d(tensor_map_ptr, col_offset, row_offset);
      }
    }
  }

  CUDA_INLINE
  void load_legacy(int4 *smem_ptr) {
    if constexpr (kIsBlock) {
      constexpr uint32_t kLoadStride = ProblemShape::N / kGroupSizeN;
      constexpr uint32_t kNW = CEIL_DIV(BlockShape::N, kGroupSizeN);
      constexpr uint32_t kNumScales = CEIL_DIV(BlockShape::K, kGroupSize) * kNW;
      static_assert(kNumScales <= kNumLoadThreads);
      const uint32_t thread_id = ctx.load_thread_id();
      if (thread_id < kNumScales) {
        const uint32_t *gmem_ptr_load = reinterpret_cast<const uint32_t *>(gmem_ptr_raw);
        uint32_t *smem_ptr_load = reinterpret_cast<uint32_t *>(smem_ptr);
        uint32_t gmem_row = row_offset + thread_id / kNW;
        uint32_t gmem_col = col_offset + thread_id % kNW;
        legacy_load<Ctx::kUseCpAsync>(&gmem_ptr_load[gmem_row * kLoadStride + gmem_col], &smem_ptr_load[thread_id]);
      }
    } else if constexpr (kUseMxScale) {
      legacy_load_2d<
          kUseCpAsync, kMxNumInt4s, kNumLoadThreads,
          kMxGmemStride, kMxSmemStride, kLoadThreadOffset>(gmem_ptr, smem_ptr);
    } else {
      legacy_load_2d<
          kUseCpAsync, kNumInt4s, kNumLoadThreads,
          kGmemStride, kSmemStride, kLoadThreadOffset>(gmem_ptr, smem_ptr);
    }
  }

  CUDA_INLINE
  void advance() {
    if constexpr (kDfScale) {
      if (kLoadsPerGroup == 1 || counter == 0) {
        df_k_row += kNumGroups;
      }
      return;
    }
    if constexpr (kUseUmmaScale) {
      scale_group_offset += kNumGroups;
      uint32_t next_row = scale_group_offset / 4;
      gmem_ptr += (next_row - row_offset) * kMxGmemStride;
      row_offset = next_row;
    } else if constexpr (kUseMxScale) {
      row_offset += kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
      gmem_ptr += kMxGmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
    } else if (kIsGroupOrBlock && (kLoadsPerGroup == 1 || counter == 0)) {
      row_offset += kNumGroups;
      gmem_ptr += kGmemStride * kNumGroups;
    }
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    if constexpr (kDfScale) {
      df_slot_ptr = reinterpret_cast<const uint8_t *>(gmem_ptr_raw) +
                    (size_t)expert_id * kDfSlotBytes;
      df_k_row = (BlockShape::K >= kGroupSize)
                     ? (k_block_id * kNumGroups)
                     : ((k_block_id * BlockShape::K) / kGroupSize);
      col_offset = n_block_id * kSmemStride;
      return;
    }
    if constexpr (kUseUmmaScale) {
      scale_group_offset = CEIL_DIV(kProblemNumGroups, 4) * 4 * expert_id + k_block_id * kNumGroups;
      row_offset = scale_group_offset / 4;
      col_offset = n_block_id * BlockShape::N / 128 * 128;
      gmem_ptr = gmem_ptr_raw + row_offset * kMxGmemStride + col_offset / 4;
      return;
    }
    if constexpr (kUseMxScale) {
      row_offset = kProblemNumGroups / (kMxScaleVec == 1 ? 2 : 4) * expert_id;
    } else {
      row_offset = kProblemNumGroups * expert_id;
    }

    if constexpr (kIsGroupOrBlock) {
      if constexpr (kUseMxScale) {
        row_offset += k_block_id * (kNumGroups / (kMxScaleVec == 1 ? 2 : 4));
      } else if constexpr (BlockShape::K >= kGroupSize) {
        row_offset += k_block_id * kNumGroups;
      } else {
        row_offset += (k_block_id * BlockShape::K) / kGroupSize;
      }
    }

    if constexpr (kUseMxScale) {
      col_offset = n_block_id * (BlockShape::N / (kMxScaleVec == 1 ? 2 : 1));
    } else if constexpr (kIsBlock) {
      col_offset = (n_block_id * BlockShape::N) / kGroupSizeN;
    } else {
      col_offset = n_block_id * (BlockShape::N / 16);
    }

    uint32_t gmem_offset;
    if constexpr (kUseMxScale) {
      gmem_offset = row_offset * kMxGmemStride + n_block_id * kMxSmemStride;
    } else {
      gmem_offset = row_offset * kGmemStride + n_block_id * kSmemStride;
    }
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }

#ifdef HUMMING_DF_SCALE
  // Inline DF2/DF4 scale decode into smem. The copy loop mirrors upstream
  // legacy_load_2d exactly: kNumInt4s int4 words are filled by
  // kNumLoadThreads threads, one 16-column word per iteration. The block
  // only consumes its own column window (col_offset in 16-column units).
  CUDA_INLINE
  void df_load_legacy(int4 *smem_ptr) {
    const uint32_t thread_id = ctx.load_thread_id();
    const uint8_t *base_u8 = df_slot_ptr + kDfHeaderBytes;

    if constexpr (kDfIsW1) {
      // Branchless DF2 (w1): ZERO escapes proven across all 60.8M
      // rows, so no header reads and no escape branch.
      const uint8_t *codes = base_u8 + kDfN;
      for (uint32_t idx = thread_id; idx < kNumInt4s;
           idx += kNumLoadThreads) {
        const uint32_t r = idx / kSmemStride;
        const uint32_t c = idx % kSmemStride;
        const uint32_t k_row = df_k_row + r;
        const uint32_t n0 = (col_offset + c) * 16;
        const uint4 b16 = __ldg(
            reinterpret_cast<const uint4 *>(base_u8 + n0));
        const uint32_t c4 = *reinterpret_cast<const uint32_t *>(
            codes + (size_t)k_row * (kDfN >> 2) + (n0 >> 2));
        const uint32_t d0 = c4 & 0x03030303u;
        const uint32_t d1 = (c4 >> 2) & 0x03030303u;
        const uint32_t d2 = (c4 >> 4) & 0x03030303u;
        const uint32_t d3 = (c4 >> 6) & 0x03030303u;
        smem_ptr[idx] = make_int4((int)__vadd4(b16.x, d0),
                                  (int)__vadd4(b16.y, d1),
                                  (int)__vadd4(b16.z, d2),
                                  (int)__vadd4(b16.w, d3));
      }
    } else {
      // DF4 (w2): header read once per active thread; idle threads skip
      // the global reads entirely.
      const uint8_t *codes = base_u8 + kDfN;
      if (thread_id < kNumInt4s) {
        const uint64_t flags =
            *reinterpret_cast<const uint64_t *>(df_slot_ptr);
        // slot[8:16] holds an absolute GPU device pointer to the raw
        // scale block of an escaped expert (side buffer on the same GPU);
        // it stays valid across VMM slot moves / host fetch.
        const uint8_t *raw_ptr = *reinterpret_cast<
            const uint8_t * const *>(df_slot_ptr + 8);
        const bool esc = (flags & 1u) != 0;
        const bool has_inline = (flags & 2u) != 0;
        if (esc) {
          // Full-expert raw copy (no DF2 decode at all).
          for (uint32_t idx = thread_id; idx < kNumInt4s;
               idx += kNumLoadThreads) {
            const uint32_t r = idx / kSmemStride;
            const uint32_t c = idx % kSmemStride;
            const uint32_t k_row = df_k_row + r;
            const uint32_t n0 = (col_offset + c) * 16;
            const uint8_t *src = raw_ptr + (size_t)k_row * kDfN + n0;
            const uint4 raw = *reinterpret_cast<const uint4 *>(src);
            smem_ptr[idx] = make_int4((int)raw.x, (int)raw.y,
                                        (int)raw.z, (int)raw.w);
          }
        } else if (!has_inline) {
          // Pure DF2 SWAR fast path (zero-escape experts).
          for (uint32_t idx = thread_id; idx < kNumInt4s;
               idx += kNumLoadThreads) {
            const uint32_t r = idx / kSmemStride;
            const uint32_t c = idx % kSmemStride;
            const uint32_t k_row = df_k_row + r;
            const uint32_t n0 = (col_offset + c) * 16;
            const uint4 b16 = __ldg(
                  reinterpret_cast<const uint4 *>(base_u8 + n0));
            const uint32_t c4 = *reinterpret_cast<
                  const uint32_t *>(codes
                  + (size_t)k_row * (kDfN >> 2) + (n0 >> 2));
            const uint32_t d0 = c4 & 0x03030303u;
            const uint32_t d1 = (c4 >> 2) & 0x03030303u;
            const uint32_t d2 = (c4 >> 4) & 0x03030303u;
            const uint32_t d3 = (c4 >> 6) & 0x03030303u;
            smem_ptr[idx] = make_int4((int)__vadd4(b16.x, d0),
                                        (int)__vadd4(b16.y, d1),
                                        (int)__vadd4(b16.z, d2),
                                        (int)__vadd4(b16.w, d3));
          }
        } else {
          // DF2 + inline column-escape patching (bit1 set).
          const uint8_t *col_idx = df_slot_ptr + kDfColIdxOffset;
          const uint8_t *inline_vals =
              df_slot_ptr + kDfInlineOffset;
          for (uint32_t idx = thread_id; idx < kNumInt4s;
               idx += kNumLoadThreads) {
            const uint32_t r = idx / kSmemStride;
            const uint32_t c = idx % kSmemStride;
            const uint32_t k_row = df_k_row + r;
            const uint32_t n0 = (col_offset + c) * 16;
            const uint4 b16 = __ldg(
                  reinterpret_cast<const uint4 *>(base_u8 + n0));
            const uint32_t c4 = *reinterpret_cast<
                  const uint32_t *>(codes
                  + (size_t)k_row * (kDfN >> 2) + (n0 >> 2));
            const uint32_t d0 = c4 & 0x03030303u;
            const uint32_t d1 = (c4 >> 2) & 0x03030303u;
            const uint32_t d2 = (c4 >> 4) & 0x03030303u;
            const uint32_t d3 = (c4 >> 6) & 0x03030303u;
            int4 out = make_int4((int)__vadd4(b16.x, d0),
                                   (int)__vadd4(b16.y, d1),
                                   (int)__vadd4(b16.z, d2),
                                   (int)__vadd4(b16.w, d3));
            const uint16_t mask = *reinterpret_cast<
                  const uint16_t *>(df_slot_ptr
                  + kDfMaskOffset + ((n0 >> 4) << 1));
            if (mask) {
              uint16_t m = mask;
              while (m) {
                const uint32_t lane = __ffs(m) - 1;
                const uint32_t col = n0 + lane;
                const uint32_t ord = col_idx[col];
                const uint8_t val = inline_vals[
                      (size_t)ord * kDfC + k_row];
                const uint32_t shift = (lane & 3u) << 3;
                const uint32_t comp = lane >> 2;
                if (comp == 0) {
                  const uint32_t o = uint32_t(out.x);
                  out.x = int((o & ~(0xFFu << shift))
                                | ((uint32_t)val << shift));
                } else if (comp == 1) {
                  const uint32_t o = uint32_t(out.y);
                  out.y = int((o & ~(0xFFu << shift))
                                | ((uint32_t)val << shift));
                } else if (comp == 2) {
                  const uint32_t o = uint32_t(out.z);
                  out.z = int((o & ~(0xFFu << shift))
                                | ((uint32_t)val << shift));
                } else {
                  const uint32_t o = uint32_t(out.w);
                  out.w = int((o & ~(0xFFu << shift))
                                | ((uint32_t)val << shift));
                }
              m &= m - 1;
              }
            }
            smem_ptr[idx] = out;
          }
        }
      }
    }
  }
#endif
};
