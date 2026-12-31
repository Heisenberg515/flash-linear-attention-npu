/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 *
 * Fused Mix Vector: pack FP32 H/M into scratch, add He, write user h.
 * M ping-pong overlaps pack of M_{i+1} with Cube GEMM i. Mode-4 per-head
 * CV/VC replaces chip-wide SyncAll: add(h) overlaps GEMM(h+1), and GEMM
 * step i+1(h) starts when add(h) of step i finishes.
 */
#ifndef AGGREGATE_HM_ARCH35_VECTOR_H
#define AGGREGATE_HM_ARCH35_VECTOR_H

#include "aggregate_hm_common.h"

#include <type_traits>

using namespace AscendC;

namespace AggregateHm {

template <typename T>
class AggregateHmVectorProcess {
public:
    __aicore__ inline AggregateHmVectorProcess(
        GM_ADDR agHm, GM_ADDR scratch, GM_ADDR hCard, GM_ADDR mCard, GM_ADDR workspace,
        const AggregateHmTilingData *tiling)
        : agHm_(agHm), scratch_(scratch), hCard_(hCard), mCard_(mCard), tiling_(tiling)
    {
        (void)workspace;
    }

    __aicore__ inline void Init(TPipe *pipe)
    {
        pipe_ = pipe;
        hv_ = tiling_->Hv;
        s_ = tiling_->S;
        n_ = tiling_->S;
        forward_ = tiling_->forward != 0;
        usedCoreNum_ = tiling_->usedAic > 0 ? static_cast<uint32_t>(tiling_->usedAic) : 1U;

        agHmTensor_.SetGlobalBuffer((__gm__ T *)agHm_);
        hCardTensor_.SetGlobalBuffer((__gm__ T *)hCard_);
        mCardTensor_.SetGlobalBuffer((__gm__ T *)mCard_);
        scratchTensor_.SetGlobalBuffer((__gm__ float *)scratch_);
        agHmTensor_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        hCardTensor_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        mCardTensor_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        scratchTensor_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);

        pipe_->InitBuffer(fp32Buf_, kKvElems * sizeof(float));
        pipe_->InitBuffer(hmmBuf_, kKvElems * sizeof(float));
        pipe_->InitBuffer(bf16Buf_, kKvElems * sizeof(bfloat16_t));
        mte2ToV_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        vToMte3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        mte2ToMte3_ = pipe_->AllocEventID<HardEvent::MTE2_MTE3>();
        mte3ToMte2_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
        vToMte2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
#endif
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    }

    // pass 0 folds the affine state h (h <- M_i @ h + He_i), pass 1 folds the
    // transition accumulator M (M <- M_i @ M, no He term). Both passes walk the
    // same row chain and the same M_i sequence, so only the accumulator seed,
    // the optional Add and the output tensor differ.
    __aicore__ inline void Process(int32_t pass)
    {
        const bool addHe = (pass == kPassH);
        const uint32_t coreIdx = GetBlockIdx() / GetSubBlockNum();
        const uint32_t subIdx = GetSubBlockIdx();
        uint64_t hBegin = 0;
        uint64_t hEnd = 0;
        CoreTaskRange(coreIdx, usedCoreNum_, static_cast<uint64_t>(hv_), hBegin, hEnd);
        if (n_ <= 1) {
            // Single row: the chain is a pure copy of that row's He (pass 0) or M (pass 1).
            for (uint64_t h = hBegin; h < hEnd; ++h) {
                if ((h & 1U) != subIdx) {
                    continue;
                }
                LoadInitFp32(SrcRow(0, s_, forward_), static_cast<int64_t>(h), addHe);
                StoreUserTensor(static_cast<int64_t>(h), fp32Buf_.Get<float>(), addHe);
            }
            PipeBarrier<PIPE_ALL>();
            ReleaseEvents();
            return;
        }
        bool ownsHead = false;
        for (uint64_t h = hBegin; h < hEnd; ++h) {
            if ((h & 1U) == subIdx) {
                ownsHead = true;
                break;
            }
        }
        // One fp32Buf per AIV. Pack every owned head before the first Fixpipe;
        // an early CUbFree lets Cube overwrite a later head's seed.
        for (uint64_t h = hBegin; h < hEnd; ++h) {
            if ((h & 1U) != subIdx) {
                continue;
            }
            LoadInitFp32(SrcRow(0, s_, forward_), static_cast<int64_t>(h), addHe);
            StoreScratchH(static_cast<int64_t>(h), true);
            StoreScratchM(SrcRow(1, s_, forward_), static_cast<int64_t>(h), 0U);
            VecSetVc(subIdx);
        }
        if (ownsHead) {
            VecSetCUbFree(subIdx);
        }
        for (int64_t i = 1; i < n_; ++i) {
            for (uint64_t h = hBegin; h < hEnd; ++h) {
                if ((h & 1U) != subIdx) {
                    continue;
                }
                if (addHe) {
                    LoadHeToHmm(SrcRow(i, s_, forward_), static_cast<int64_t>(h));
                }
                PrepareGemmTile(subIdx, static_cast<int64_t>(h), 0);
                if (addHe) {
                    LocalTensor<float> acc = fp32Buf_.Get<float>();
                    LocalTensor<float> he = hmmBuf_.Get<float>();
                    Add(acc, acc, he, kCTileElems);
                    PipeBarrier<PIPE_V>();
                }
                PrepareGemmTile(subIdx, static_cast<int64_t>(h), 1);
                if (addHe) {
                    LocalTensor<float> acc = fp32Buf_.Get<float>()[kCTileElems];
                    LocalTensor<float> he = hmmBuf_.Get<float>()[kCTileElems];
                    Add(acc, acc, he, kCTileElems);
                    PipeBarrier<PIPE_V>();
                }
                if (i + 1 >= n_) {
                    StoreUserTensor(static_cast<int64_t>(h), fp32Buf_.Get<float>(), addHe);
                } else {
                    StoreScratchH(static_cast<int64_t>(h), true);
                    StoreScratchM(
                        SrcRow(i + 1, s_, forward_), static_cast<int64_t>(h),
                        static_cast<uint32_t>(i & 1));
                    VecSetVc(subIdx);
                }
                VecSetCUbFree(subIdx);
            }
        }
        PipeBarrier<PIPE_ALL>();
        ReleaseEvents();
    }

private:
    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(mte2ToV_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(vToMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE2_MTE3>(mte2ToMte3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(mte3ToMte2_);
#if !(defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510))
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(vToMte2_);
#endif
    }

    __aicore__ inline void CopyStridedToUb(
        LocalTensor<T> dst, int64_t srcRank, int64_t h, uint32_t col, uint32_t cols)
    {
        const uint64_t base = AgHmHeadOffset(srcRank, hv_, h) + col;
        DataCopyExtParams params;
        params.blockCount = static_cast<uint16_t>(kKDim);
        params.blockLen = static_cast<uint32_t>(cols * sizeof(T));
        params.srcStride = static_cast<uint32_t>((kRowStride - cols) * sizeof(T));
        params.dstStride = 0;
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(dst, agHmTensor_[base], params, pad);
    }

    // Accumulator seed: pass 0 takes the row's He (leading V columns), pass 1
    // takes the row's M (trailing K columns). Both are [128, 128].
    __aicore__ inline void LoadInitFp32(int64_t srcRow, int64_t h, bool takeHe)
    {
        LocalTensor<float> dst = fp32Buf_.Get<float>();
        const uint32_t col = takeHe ? 0U : kVDim;
        const uint32_t cols = takeHe ? kVDim : kKDim;
        if constexpr (std::is_same<T, float>::value) {
            CopyStridedToUb(dst, srcRow, h, col, cols);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        } else {
            LocalTensor<T> src = bf16Buf_.Get<T>();
            CopyStridedToUb(src, srcRow, h, col, cols);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            Cast(dst, src, RoundMode::CAST_NONE, kKvElems);
        }
    }

    __aicore__ inline void IssueHeToHmm(int64_t srcRank, int64_t h)
    {
        if constexpr (std::is_same<T, float>::value) {
            CopyStridedToUb(hmmBuf_.Get<float>(), srcRank, h, 0, kVDim);
        } else {
            CopyStridedToUb(bf16Buf_.Get<T>(), srcRank, h, 0, kVDim);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToV_);
    }

    __aicore__ inline void WaitHeToHmm()
    {
        WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        if constexpr (!std::is_same<T, float>::value) {
            Cast(hmmBuf_.Get<float>(), bf16Buf_.Get<T>(), RoundMode::CAST_NONE, kKvElems);
        }
    }

    __aicore__ inline void LoadHeToHmm(int64_t srcRank, int64_t h)
    {
        IssueHeToHmm(srcRank, h);
        WaitHeToHmm();
    }

    // A5: Cube already Fixpiped this tile into fp32Buf, so the CV wait is all
    // the ordering the consumer needs.
    __aicore__ inline void WaitGemmTile(uint32_t subIdx, int64_t tile)
    {
        if (tile == 0) {
            VecWaitCv0(subIdx);
        } else {
            VecWaitCv1(subIdx);
        }
    }

    __aicore__ inline void PrepareGemmTile(uint32_t subIdx, int64_t h, int64_t tile)
    {
        WaitGemmTile(subIdx, tile);
        (void)h;
    }

    __aicore__ inline void StoreScratchH(int64_t h, bool drainMte3)
    {
        LocalTensor<float> src = fp32Buf_.Get<float>();
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        DataCopy(scratchTensor_[ScratchHElemOff(static_cast<uint64_t>(h))], src, kKvElems);
        if (drainMte3) {
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        }
    }

    __aicore__ inline void StoreScratchM(int64_t srcRank, int64_t h, uint32_t mBank)
    {
        LocalTensor<float> dst = hmmBuf_.Get<float>();
        if constexpr (std::is_same<T, float>::value) {
            CopyStridedToUb(dst, srcRank, h, kVDim, kKDim);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
        } else {
            LocalTensor<T> src = bf16Buf_.Get<T>();
            CopyStridedToUb(src, srcRank, h, kVDim, kKDim);
            SetFlag<HardEvent::MTE2_V>(mte2ToV_);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV_);
            Cast(dst, src, RoundMode::CAST_NONE, kKkElems);
        }
        SetFlag<HardEvent::V_MTE3>(vToMte3_);
        WaitFlag<HardEvent::V_MTE3>(vToMte3_);
        DataCopy(
            scratchTensor_[ScratchMElemOff(static_cast<uint64_t>(hv_), static_cast<uint64_t>(h), mBank)],
            dst, kKkElems);
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    }

    // Pass 0 writes h_card, pass 1 writes m_card. Both are [HV, 128, 128] and
    // keep the scratch GEMM's [K, V] element order.
    __aicore__ inline void StoreUserTensor(int64_t h, LocalTensor<float> fp32, bool toHCard)
    {
        GlobalTensor<T> &dst = toHCard ? hCardTensor_ : mCardTensor_;
        if constexpr (std::is_same<T, float>::value) {
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            DataCopy(dst[static_cast<uint64_t>(h) * kKvElems], fp32, kKvElems);
        } else {
            LocalTensor<T> casted = bf16Buf_.Get<T>();
            Cast(casted, fp32, RoundMode::CAST_RINT, kKvElems);
            SetFlag<HardEvent::V_MTE3>(vToMte3_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3_);
            DataCopy(dst[static_cast<uint64_t>(h) * kKvElems], casted, kKvElems);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2_);
    }

    TPipe *pipe_ = nullptr;
    GM_ADDR agHm_ = nullptr;
    GM_ADDR scratch_ = nullptr;
    GM_ADDR hCard_ = nullptr;
    GM_ADDR mCard_ = nullptr;
    const AggregateHmTilingData *tiling_ = nullptr;
    GlobalTensor<T> agHmTensor_;
    GlobalTensor<T> hCardTensor_;
    GlobalTensor<T> mCardTensor_;
    GlobalTensor<float> scratchTensor_;
    TBuf<TPosition::VECCALC> fp32Buf_;
    TBuf<TPosition::VECCALC> hmmBuf_;
    TBuf<TPosition::VECCALC> bf16Buf_;
    int32_t mte2ToV_ = 0;
    int32_t vToMte3_ = 0;
    int32_t mte2ToMte3_ = 0;
    int32_t mte3ToMte2_ = 0;
    int32_t vToMte2_ = 0;
    int64_t hv_ = 1;
    int64_t s_ = 1;
    int64_t n_ = 1;
    bool forward_ = true;
    uint32_t usedCoreNum_ = 1;
};

} // namespace AggregateHm

#endif
