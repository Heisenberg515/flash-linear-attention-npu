/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef OP_API_INC_LEVEL0_OP_AGGREGATE_HM_H
#define OP_API_INC_LEVEL0_OP_AGGREGATE_HM_H

#include <array>
#include "opdev/op_executor.h"

namespace l0op {
const std::array<const aclTensor *, 2> AggregateHm(
    const aclTensor *agHm,
    bool forward,
    const aclTensor *hCard,
    const aclTensor *mCard,
    aclOpExecutor *executor);
} // namespace l0op

#endif
