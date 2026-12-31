/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * Licensed under the BSD 3-Clause License.
 */
#include "kernel_operator.h"
#ifndef TORCH_MODE
#include "lib/matmul_intf.h"
#endif

#include "aggregate_hm_struct.h"
#include "aggregate_hm_tiling_key.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define AGGREGATE_HM_COMPILE 1
#include "arch35/aggregate_hm_cube.h"
#include "arch35/aggregate_hm_vector.h"
#else
// Ascend950 only. The OpDef registers no other SoC, so this branch only has to
// keep a non-950 build of the tree compiling; the kernel body stays empty.
#define AGGREGATE_HM_COMPILE 0
#endif

namespace AggregateHm {

#if AGGREGATE_HM_COMPILE
template <typename T>
__aicore__ inline void AggregateHmImpl(
    GM_ADDR agHm, GM_ADDR hCard, GM_ADDR mCard, GM_ADDR workspace,
    const AggregateHmTilingData *tiling)
{
    // FP32 scratch [3,HV,128,128] lives at the start of user workspace.
    GM_ADDR scratch = workspace;
    if ASCEND_IS_AIC {
        AggregateHmCubeProcess<T> cube(agHm, scratch, workspace);
        cube.Init(tiling);
        // Both passes run the same GEMM chain (M_i @ accumulator); only the
        // Vector side differs (pass 0 adds He_i, pass 1 does not).
        for (int32_t pass = 0; pass < kPassCount; ++pass) {
            cube.Process();
        }
    }
    if ASCEND_IS_AIV {
        TPipe pipe;
        AggregateHmVectorProcess<T> vector(agHm, scratch, hCard, mCard, workspace, tiling);
        vector.Init(&pipe);
        for (int32_t pass = 0; pass < kPassCount; ++pass) {
            vector.Process(pass);
        }
    }
}
#endif

} // namespace AggregateHm

#ifndef TORCH_MODE
using namespace AscendC;

__aicore__ inline void CopyTilingFromGm(
    const __gm__ AggregateHm::AggregateHmTilingData *src, AggregateHm::AggregateHmTilingData &dst)
{
    dst.S = src->S;
    dst.Hv = src->Hv;
    dst.K = src->K;
    dst.V = src->V;
    dst.forward = src->forward;
    dst.usedAic = src->usedAic;
    dst.sysWorkspaceSize = src->sysWorkspaceSize;
}

template <int D_T>
__global__ __aicore__ void aggregate_hm(
    GM_ADDR ag_hm, GM_ADDR h_card, GM_ADDR m_card, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::AscendCUtils::SetOverflow(1);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#if AGGREGATE_HM_COMPILE
    REGISTER_TILING_DEFAULT(AggregateHm::AggregateHmTilingData);
    AggregateHm::AggregateHmTilingData tilingData;
    CopyTilingFromGm(reinterpret_cast<__gm__ AggregateHm::AggregateHmTilingData *>(tiling), tilingData);
    // 3510 GetUserWorkspace() uses __get_kfc_workspace_addr() and is not shared
    // AIC/AIV. Adding sysWorkspaceSize here OOBs because `workspace` is already
    // the launch user pointer. Use the kernel argument as-is.
    GM_ADDR userWorkspace = workspace;

    if constexpr (D_T == AGGREGATE_HM_TPL_FP32) {
        AggregateHm::AggregateHmImpl<float>(ag_hm, h_card, m_card, userWorkspace, &tilingData);
    } else {
        AggregateHm::AggregateHmImpl<bfloat16_t>(ag_hm, h_card, m_card, userWorkspace, &tilingData);
    }
#else
    (void)ag_hm;
    (void)h_card;
    (void)m_card;
    (void)workspace;
    (void)tiling;
    (void)sizeof(D_T);
#endif
}
#endif
