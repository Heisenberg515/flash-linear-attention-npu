/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "op_common/log/log.h"
#include "aggregate_hm.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AggregateHm);

const std::array<const aclTensor *, 2> AggregateHm(
    const aclTensor *agHm, bool forward, const aclTensor *hCard, const aclTensor *mCard,
    aclOpExecutor *executor)
{
    L0_DFX(AggregateHm, agHm, forward, hCard, mCard);
    // OpDef registers FORMAT_ND. Relabel only after the bytes are already a packed public layout.
    if (IsPrivateFormat(agHm->GetStorageFormat()) || IsPrivateFormat(agHm->GetViewFormat()) ||
        IsPrivateFormat(hCard->GetStorageFormat()) || IsPrivateFormat(hCard->GetViewFormat()) ||
        IsPrivateFormat(mCard->GetStorageFormat()) || IsPrivateFormat(mCard->GetViewFormat()) ||
        !IsContiguous(hCard) || !IsContiguous(mCard)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "AggregateHm", "h_card,m_card",
            "actual=non-contiguous or private format; expected contiguous ND tensors");
        return {nullptr, nullptr};
    }
    for (auto *tensor : {const_cast<aclTensor *>(agHm), const_cast<aclTensor *>(hCard),
                         const_cast<aclTensor *>(mCard)}) {
        tensor->SetStorageFormat(Format::FORMAT_ND);
        tensor->SetViewFormat(Format::FORMAT_ND);
        tensor->SetOriginalFormat(Format::FORMAT_ND);
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        AggregateHm,
        OP_INPUT(agHm),
        OP_OUTPUT(hCard, mCard),
        OP_ATTR(forward));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "AggregateHm", "Kernel Launch",
            "kernel launch failed");
        return {nullptr, nullptr};
    }
    return {hCard, mCard};
}
} // namespace l0op
