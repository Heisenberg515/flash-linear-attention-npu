/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
constexpr int64_t kK = 128;
constexpr int64_t kV = 128;
constexpr size_t AG_HM_INDEX = 0;
constexpr size_t H_CARD_INDEX = 0;
constexpr size_t M_CARD_INDEX = 1;

static ge::graphStatus InferShapeAggregateHm(gert::InferShapeContext *context)
{
    const gert::Shape *agShape = context->GetInputShape(AG_HM_INDEX);
    if (agShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "ag_hm");
        return ge::GRAPH_FAILED;
    }
    gert::Shape *hShape = context->GetOutputShape(H_CARD_INDEX);
    gert::Shape *mShape = context->GetOutputShape(M_CARD_INDEX);
    if (hShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "h_card");
        return ge::GRAPH_FAILED;
    }
    if (mShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "m_card");
        return ge::GRAPH_FAILED;
    }
    if (agShape->GetDimNum() != 4) {
        return GRAPH_FAILED;
    }
    const int64_t hv = agShape->GetDim(1);
    // Both outputs are [HV, K, V]: h_card is the folded state, m_card is the folded
    // transition accumulator. K = V = 128, so the two shapes coincide.
    for (gert::Shape *shape : {hShape, mShape}) {
        shape->SetDimNum(3);
        shape->SetDim(0, hv);
        shape->SetDim(1, kK);
        shape->SetDim(2, kV);
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeAggregateHm(gert::InferDataTypeContext *context)
{
    const ge::DataType dtype = context->GetInputDataType(AG_HM_INDEX);
    context->SetOutputDataType(H_CARD_INDEX, dtype);
    context->SetOutputDataType(M_CARD_INDEX, dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AggregateHm)
    .InferShape(InferShapeAggregateHm)
    .InferDataType(InferDataTypeAggregateHm);
} // namespace ops
