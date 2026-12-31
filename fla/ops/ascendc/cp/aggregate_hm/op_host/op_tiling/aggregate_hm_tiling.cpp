/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "aggregate_hm_tiling.h"
#include "../../op_kernel/aggregate_hm_struct.h"
#include "../../op_kernel/aggregate_hm_tiling_key.h"

#include <algorithm>
#include <cstdlib>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include <string>
#include "graph/utils/type_utils.h"

namespace optiling {

constexpr int64_t kK = 128;
constexpr int64_t kV = 128;
constexpr int64_t kVK = kV + kK;
constexpr size_t ATTR_FORWARD = 0;
constexpr size_t INPUT_AG_HM = 0;
constexpr size_t OUTPUT_H_CARD = 0;
constexpr size_t OUTPUT_M_CARD = 1;

ge::graphStatus Tiling4AggregateHm(gert::TilingContext *context)
{
    auto *tiling = context->GetTilingData<AggregateHm::AggregateHmTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const auto *agDesc = context->GetInputDesc(INPUT_AG_HM);
    const auto *agShapePtr = context->GetInputShape(INPUT_AG_HM);
    const auto *hDesc = context->GetOutputDesc(OUTPUT_H_CARD);
    const auto *hShapePtr = context->GetOutputShape(OUTPUT_H_CARD);
    const auto *mDesc = context->GetOutputDesc(OUTPUT_M_CARD);
    const auto *mShapePtr = context->GetOutputShape(OUTPUT_M_CARD);
    if (agDesc == nullptr || agShapePtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "ag_hm");
        return ge::GRAPH_FAILED;
    }
    if (hDesc == nullptr || hShapePtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "h_card");
        return ge::GRAPH_FAILED;
    }
    if (mDesc == nullptr || mShapePtr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "m_card");
        return ge::GRAPH_FAILED;
    }

    const ge::DataType dtype = agDesc->GetDataType();
    if (dtype != ge::DT_FLOAT && dtype != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "ag_hm",
            ge::TypeUtils::DataTypeToSerialString(dtype), "ag_hm dtype must be FP32 or BF16");
        return ge::GRAPH_FAILED;
    }
    if (hDesc->GetDataType() != dtype || mDesc->GetDataType() != dtype) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "h_card,m_card",
            ge::TypeUtils::DataTypeToSerialString(hDesc->GetDataType()) + "," +
                ge::TypeUtils::DataTypeToSerialString(mDesc->GetDataType()),
            "h_card and m_card dtype must match ag_hm");
        return ge::GRAPH_FAILED;
    }

    const gert::Shape ag = agShapePtr->GetOriginShape();
    if (ag.GetDimNum() != 4) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "ag_hm",
            std::to_string(ag.GetDimNum()), "ag_hm must be rank-4 [S,HV,K,V+K]");
        return ge::GRAPH_FAILED;
    }
    const int64_t S = ag.GetDim(0);
    const int64_t Hv = ag.GetDim(1);
    const int64_t K = ag.GetDim(2);
    const int64_t VK = ag.GetDim(3);
    if (S < 1 || S > 1024 || Hv < 1 || Hv > 256) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "S,HV",
            "S=" + std::to_string(S) + ",HV=" + std::to_string(Hv),
            "S must be in [1,1024] and HV must be in [1,256]");
        return ge::GRAPH_FAILED;
    }
    if (K != kK || VK != kVK) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "K,VK",
            "K=" + std::to_string(K) + ",VK=" + std::to_string(VK),
            "K must be 128 and VK must be 256");
        return ge::GRAPH_FAILED;
    }

    const auto outOk = [Hv](const gert::Shape &shape) {
        return shape.GetDimNum() == 3 && shape.GetDim(0) == Hv && shape.GetDim(1) == kK &&
               shape.GetDim(2) == kV;
    };
    const auto shapeText = [](const gert::Shape &shape) {
        if (shape.GetDimNum() != 3) {
            return "rank=" + std::to_string(shape.GetDimNum());
        }
        return "[" + std::to_string(shape.GetDim(0)) + "," + std::to_string(shape.GetDim(1)) +
            "," + std::to_string(shape.GetDim(2)) + "]";
    };
    if (!outOk(hShapePtr->GetOriginShape())) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "h_card",
            shapeText(hShapePtr->GetOriginShape()), "h_card must be [HV,128,128]");
        return ge::GRAPH_FAILED;
    }
    if (!outOk(mShapePtr->GetOriginShape())) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "m_card",
            shapeText(mShapePtr->GetOriginShape()), "m_card must be [HV,128,128]");
        return ge::GRAPH_FAILED;
    }

    auto *attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);
    const bool *forwardPtr = attrPtr->GetAttrPointer<bool>(ATTR_FORWARD);
    const bool forward = forwardPtr == nullptr || *forwardPtr;

    tiling->S = S;
    tiling->Hv = Hv;
    tiling->K = kK;
    tiling->V = kV;
    tiling->forward = forward ? 1 : 0;

    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t coreNum = ascendcPlatform.GetCoreNum();
    const auto *compileInfo = context->GetCompileInfo<AggregateHmCompileInfo>();
    if (aicNum <= 2U && compileInfo != nullptr && compileInfo->aicNum > 2U) {
        aicNum = compileInfo->aicNum;
    }
    if (aivNum < 8U && compileInfo != nullptr && compileInfo->aivNum >= 8U) {
        aivNum = compileInfo->aivNum;
    }
    if (aicNum <= 2U) {
        if (aivNum >= 8U) {
            aicNum = aivNum / 2U;
        } else if (coreNum >= 8U) {
            aicNum = coreNum;
        } else {
            aicNum = 28U;
        }
    }
    if (aivNum < aicNum * 2U) {
        aivNum = aicNum * 2U;
    }
    // Fixpipe→UB: each AIV has one C slot. Default keep ≤4 heads/Mix core
    // (≤2/AIV). AGGREGATE_HM_USED_AIC pin is honored as-is for stress.
    uint32_t usedAic = static_cast<uint32_t>(std::min<int64_t>(
        static_cast<int64_t>(std::max(1U, aicNum)), std::max<int64_t>(1, Hv)));
    const uint32_t minAicForUb = static_cast<uint32_t>((std::max<int64_t>(1, Hv) + 3) / 4);
    if (usedAic < minAicForUb) {
        usedAic = std::min(minAicForUb, std::max(1U, aicNum));
    }
    const char *usedAicEnv = std::getenv("AGGREGATE_HM_USED_AIC");
    if (usedAicEnv != nullptr) {
        const int64_t pin = std::strtoll(usedAicEnv, nullptr, 10);
        if (pin > 0) {
            usedAic = static_cast<uint32_t>(std::min<int64_t>(
                static_cast<int64_t>(std::max(1U, aicNum)), pin));
        }
    }
    tiling->usedAic = static_cast<int64_t>(usedAic);
    uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(usedAic * 2U, aicNum, aivNum);
    if (blockDim < usedAic) {
        blockDim = usedAic;
    }
    context->SetBlockDim(blockDim);
    context->SetScheduleMode(1);

    using namespace AggregateHm;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        dtype == ge::DT_FLOAT ? AGGREGATE_HM_TPL_FP32 : AGGREGATE_HM_TPL_BF16);
    context->SetTilingKey(tilingKey);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    const uint64_t sysWs = static_cast<uint64_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    tiling->sysWorkspaceSize = static_cast<int64_t>(sysWs);
    // Internal FP32 scratch [3,HV,128,128]: accumulator + M_i ping-pong (not an Op input).
    const uint64_t scratchWs = static_cast<uint64_t>(AggregateHm::kScratchBanks) *
                               static_cast<uint64_t>(std::max<int64_t>(1, Hv)) *
                               static_cast<uint64_t>(AggregateHm::kKvElems) * 4ULL;
    currentWorkspace[0] = sysWs + scratchWs;

    auto *rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    // Kernel GET_TILING_DATA opParaSize is sizeof+8 on this CANN; mismatch
    // makes sanitizer report an illegal tiling LOAD and can leave tiling GM unbound.
    rawTiling->SetDataSize(sizeof(AggregateHm::AggregateHmTilingData) + 8);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4AggregateHm(gert::TilingParseContext *context)
{
    auto *compileInfo = context->GetCompiledInfo<AggregateHmCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    compileInfo->aicNum = 24;
    compileInfo->aivNum = 48;
    auto *platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        const auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        const uint32_t aicNum = platform.GetCoreNumAic();
        const uint32_t aivNum = platform.GetCoreNumAiv();
        if (aicNum > 2U) {
            compileInfo->aicNum = aicNum;
        }
        if (aivNum >= 8U) {
            compileInfo->aivNum = aivNum;
        }
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AggregateHm)
    .Tiling(Tiling4AggregateHm)
    .TilingParse<AggregateHmCompileInfo>(TilingParse4AggregateHm);

} // namespace optiling
