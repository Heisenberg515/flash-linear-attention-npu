/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "aclnn_aggregate_hm.h"
#include "aggregate_hm.h"

#include <cstddef>
#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "op_common/log/log.h"
#include <string>
#include "graph/utils/type_utils.h"

static constexpr const char *OP_NAME = "aclnnAggregateHm";

using namespace op;

namespace {

constexpr int64_t kK = 128;
constexpr int64_t kV = 128;
constexpr int64_t kVK = kV + kK;
constexpr int64_t kSMax = 1024;
constexpr int64_t kHvMax = 256;

aclnnStatus CheckPublicFormat(const aclTensor *tensor, const char *name)
{
    const auto storageFormat = tensor->GetStorageFormat();
    const auto viewFormat = tensor->GetViewFormat();
    // ND/NCHW/NCL/NHWC name the same packed layout. NZ and other private formats do not.
    if (!(!IsPrivateFormat(storageFormat) && !IsPrivateFormat(viewFormat))) {
        const std::string actual = std::string("storage=") +
            ge::TypeUtils::FormatToSerialString(storageFormat) + ",view=" +
            ge::TypeUtils::FormatToSerialString(viewFormat);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, name, actual,
            "storage and view format must be public (ND/NCHW/NCL/NHWC), private formats such as NZ are not supported");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckOutShape(const aclTensor *tensor, int64_t hv, const char *name)
{
    const auto &view = tensor->GetViewShape();
    const auto shapeText = [](const op::Shape &shape) {
        if (shape.GetDimNum() != 3) {
            return "rank=" + std::to_string(shape.GetDimNum());
        }
        return "[" + std::to_string(shape.GetDim(0)) + "," + std::to_string(shape.GetDim(1)) +
            "," + std::to_string(shape.GetDim(2)) + "]";
    };
    if (!(view.GetDimNum() == 3 && view.GetDim(0) == hv && view.GetDim(1) == kK &&
          view.GetDim(2) == kV)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, name, "view=" + shapeText(view),
            "must be [HV,128,128]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(IsContiguous(tensor))) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME, name, "not contiguous",
            "output is written in place and must be contiguous");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t elements = hv * kK * kV;
    if (tensor->GetStorageShape().GetShapeSize() < elements) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(OP_NAME, name,
            "storage elements=" + std::to_string(tensor->GetStorageShape().GetShapeSize()),
            "contiguous storage must contain at least " + std::to_string(elements) + " elements");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckAggregateHmParams(
    const aclTensor *agHm, const aclTensor *hCard, const aclTensor *mCard)
{
    for (const auto &entry : {std::make_pair(agHm, "agHm"), std::make_pair(hCard, "hCard"),
                              std::make_pair(mCard, "mCard")}) {
        const aclnnStatus format = CheckPublicFormat(entry.first, entry.second);
        if (format != ACLNN_SUCCESS) {
            return format;
        }
    }

    const DataType dtype = agHm->GetDataType();
    if (!(dtype == DataType::DT_FLOAT || dtype == DataType::DT_BF16)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(OP_NAME, "agHm",
            ge::TypeUtils::DataTypeToSerialString(dtype), "agHm dtype must be FP32 or BF16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(hCard->GetDataType() == dtype) || !(mCard->GetDataType() == dtype)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(OP_NAME, "hCard,mCard",
            ge::TypeUtils::DataTypeToSerialString(hCard->GetDataType()) + "," +
                ge::TypeUtils::DataTypeToSerialString(mCard->GetDataType()),
            "hCard and mCard dtype must match agHm");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const Shape agView = agHm->GetViewShape();
    if (!(agView.GetDimNum() == 4)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(OP_NAME, "agHm",
            std::to_string(agView.GetDimNum()), "agHm must be rank-4 [S,HV,128,256]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t s = agView.GetDim(0);
    const int64_t hv = agView.GetDim(1);
    const int64_t k = agView.GetDim(2);
    const int64_t vk = agView.GetDim(3);
    if (!(s >= 1 && s <= kSMax && hv >= 1 && hv <= kHvMax)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "S,HV",
            "S=" + std::to_string(s) + ",HV=" + std::to_string(hv),
            "S must be in [1,1024] and HV must be in [1,256]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!(k == kK && vk == kVK)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(OP_NAME, "K,VK",
            "K=" + std::to_string(k) + ",VK=" + std::to_string(vk),
            "K must be 128 and VK must be 256");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const aclnnStatus hStatus = CheckOutShape(hCard, hv, "hCard");
    if (hStatus != ACLNN_SUCCESS) {
        return hStatus;
    }
    return CheckOutShape(mCard, hv, "mCard");
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnAggregateHmGetWorkspaceSize(
    const aclTensor *agHm, bool forward, const aclTensor *hCardOut, const aclTensor *mCardOut,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (agHm == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "agHm");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (hCardOut == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "hCard");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (mCardOut == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "mCard");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (workspaceSize == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    const aclnnStatus paramStatus = CheckAggregateHmParams(agHm, hCardOut, mCardOut);
    if (paramStatus != ACLNN_SUCCESS) {
        return paramStatus;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "executor",
            "executor is nullptr");
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto executorPtr = uniqueExecutor.get();

    // ag_hm is read-only, so a contiguous copy is safe. The outputs are not copied.
    const aclTensor *agContig = l0op::Contiguous(agHm, executorPtr);
    if (!(agContig != nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            OP_NAME, "agHm",
            "input tensor contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    agContig->SetOriginalShape(agContig->GetViewShape());
    const_cast<aclTensor *>(hCardOut)->SetOriginalShape(hCardOut->GetViewShape());
    const_cast<aclTensor *>(mCardOut)->SetOriginalShape(mCardOut->GetViewShape());

    auto outputs = l0op::AggregateHm(agContig, forward, hCardOut, mCardOut, executorPtr);
    if (!(outputs[0] != nullptr) || !(outputs[1] != nullptr)) {
        // 根因已在 l0op 内上报，外层只透传
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAggregateHm(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
