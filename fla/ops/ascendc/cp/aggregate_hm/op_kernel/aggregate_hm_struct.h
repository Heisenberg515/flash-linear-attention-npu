/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef AGGREGATE_HM_STRUCT_H
#define AGGREGATE_HM_STRUCT_H

#include <cstdint>

namespace AggregateHm {

// Single Mix launch: Vector packs/adds, Cube GEMMs. Mode-4 per-head CV/VC
// so add(h) overlaps GEMM(h+1) and GEMM step i+1(h) starts when add(h) of
// step i finishes — no chip-wide SyncAll in the row loop.
//
// Two passes over the same row chain: pass 0 folds the affine state h
// (h ← M_i @ h + He_i), pass 1 folds the transition accumulator M
// (M ← M_i @ M, no He term). Both passes share the M_i sequence, so the
// kernel is the merge chain run twice with a per-pass "add He" switch.
struct AggregateHmTilingData {
    int64_t S;
    int64_t Hv;
    int64_t K;
    int64_t V;
    int64_t forward;
    int64_t usedAic;
    int64_t sysWorkspaceSize;
};

static_assert(sizeof(AggregateHmTilingData) == 56, "TilingData is 7 int64 fields");

constexpr uint32_t kKDim = 128;
constexpr uint32_t kVDim = 128;
constexpr uint32_t kTileM = 64;
constexpr uint32_t kRowStride = kVDim + kKDim; // 256
constexpr uint32_t kKvElems = kKDim * kVDim;
constexpr uint32_t kKkElems = kKDim * kKDim;

constexpr uint32_t kHFp32Bytes = kKvElems * 4;
constexpr uint32_t kMFp32Bytes = kKkElems * 4;

// FP32 scratch [3, HV, 128, 128]: bank0=accumulator (h in pass 0, M in pass 1),
// bank1/2=M_i ping-pong so Vector can pack M_{i+1} while Cube GEMMs M_i.
constexpr uint32_t kScratchBanks = 3;
constexpr uint32_t kScratchBankH = 0;
constexpr uint32_t kScratchBankM0 = 1;
constexpr uint32_t kScratchBankM1 = 2;

// Two passes: 0 folds h (adds He_i), 1 folds the transition accumulator M (no add).
constexpr int32_t kPassCount = 2;
constexpr int32_t kPassH = 0;
constexpr int32_t kPassM = 1;

constexpr uint32_t kCTileElems = kTileM * kVDim;

// Mode 4: AIC↔AIV0/AIV1 independent. Flag IDs 0..7; AIV1 uses +16.
// CV/VC are per-AIV (flag = base + (h&1)*16), so all heads on the same AIV
// share one C UB (fp32Buf). The owner sets CUbFree on PIPE_MTE3 only after
// that buffer has been drained, and Cube waits it before every Fixpipe.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
constexpr uint8_t kCrossCoreModeAiv = 0x4;  // per-AIV flags, AIV1 uses +16
#else
constexpr uint8_t kCrossCoreModeAiv = 0x2;  // 910b/910_93: one flag, both AIVs
#endif
constexpr uint8_t kCvReadyFlag = 2;    // Cube C0 Fixpipe → Vector add top 64 rows
constexpr uint8_t kCvC1ReadyFlag = 3;  // Cube C1 Fixpipe → Vector add bottom 64 rows
constexpr uint8_t kVcReadyFlag = 4;    // Vector H/M ready → Cube GEMM
constexpr uint8_t kCUbFreeFlag = 5;    // Vector drained fp32Buf → Cube may Fixpipe C
constexpr uint8_t kSubBlockFlagOffset = 16;

// 910b/910_93 leftover Mode-2 constants (unused on the fused Mix path).
constexpr uint8_t kCrossCoreModeIndep = 0x2;
constexpr uint8_t kChunkReadyFlag = 2;
constexpr uint8_t kChunkFreeFlag = 4;
constexpr uint8_t kChunkC1Flag = 3;
constexpr uint8_t kChunkRoundFlag = 5;
constexpr uint32_t kAivHeadSlots = 2;
constexpr uint32_t kMaxTaskPerAic = 4;
constexpr uint32_t kCoreStride = kMaxTaskPerAic * (kHFp32Bytes + kMFp32Bytes);

} // namespace AggregateHm

#endif
