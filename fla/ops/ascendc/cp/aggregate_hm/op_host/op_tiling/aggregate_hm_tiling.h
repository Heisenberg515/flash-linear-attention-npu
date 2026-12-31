/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#ifndef AGGREGATE_HM_TILING_H
#define AGGREGATE_HM_TILING_H

#include "register/op_impl_registry.h"

namespace optiling {
struct AggregateHmCompileInfo {
    uint32_t aicNum = 28;
    uint32_t aivNum = 56;
};
ge::graphStatus Tiling4AggregateHm(gert::TilingContext *context);
ge::graphStatus TilingParse4AggregateHm(gert::TilingParseContext *context);
} // namespace optiling

#endif
