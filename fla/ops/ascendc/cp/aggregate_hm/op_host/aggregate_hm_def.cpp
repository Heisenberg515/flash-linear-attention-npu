/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "register/op_def_registry.h"

namespace ops {
class AggregateHm : public OpDef {
public:
    explicit AggregateHm(const char *name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_BF16};
        const std::initializer_list<ge::Format> nd = {ge::FORMAT_ND, ge::FORMAT_ND};

        // ag_hm rows are the per-partition (He | M) pairs of one sequence; both
        // outputs are freshly written, nothing is read-modify-written.
        this->Input("ag_hm").ParamType(REQUIRED).DataType(dtypes).Format(nd).UnknownShapeFormat(nd)
            .AutoContiguous();

        this->Output("h_card").ParamType(REQUIRED).DataType(dtypes).Format(nd).UnknownShapeFormat(nd);
        this->Output("m_card").ParamType(REQUIRED).DataType(dtypes).Format(nd).UnknownShapeFormat(nd);

        // true: h <- M_p @ h + He_p, M <- M_p @ M for p = 0 .. S-1 (forward state fold);
        // false: same recurrence walked from row S-1 down to 0 (reverse fold of the
        // pre_process_bwd (E, P) summaries).
        this->Attr("forward").AttrType(OPTIONAL).Bool(true);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(false)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("opFile.value", "aggregate_hm")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        // Ascend950 only: the kernel is a Mode-4 Mix (1 AIC : 2 AIV) with L0C→UB
        // Fixpipe, which has no A2/A3 counterpart in this tree.
        this->AICore().AddConfig("ascend950", config);
    }
};

OP_ADD(AggregateHm);
} // namespace ops
