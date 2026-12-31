// Stable-ABI adapter for npu_aggregate_hm.
// aclnn: aclnnAggregateHm
//
// One operator per file: csrc/src/stable_ops.cpp #includes this file into
// the single translation unit and registers it there.  The per-operator
// contract (schema == run_ == FLA_STABLE_EXEC == aclnn order) is in
// docs/architecture/适配层接入指南.md.
//
// Folds every row of ag_hm into the card-level (h_card, M_card) pair:
//   forward : h <- M_p @ h + He_p, M <- M_p @ M   for p = 0 .. S-1
//   backward: same recurrence walked from row S-1 down to 0
// Both outputs are freshly allocated here; nothing is read-modify-written.

#include "stable/at_facade.h"
#include "stable/boxed.h"
#include "stable/exec.h"

#include <cstdint>
#include <tuple>
#include <vector>

namespace {

using torch::stable::Tensor;
using fla_npu_stable::stable::TensorMeta;
using fla_npu_stable::stable::allocate_sizes;
using fla_npu_stable::stable::meta_of;
using fla_npu_stable::stable::nd_out_tensor;
using fla_npu_stable::stable::nd_tensor;
using fla_npu_stable::stable::scalar;

constexpr const char* kSchema_aggregate_hm =
    "npu_aggregate_hm(Tensor ag_hm, bool forward, int stream) -> (Tensor, Tensor)";

std::tuple<Tensor, Tensor> run_npu_aggregate_hm(Tensor ag_hm, bool forward,
                                                int64_t stream) {
  const TensorMeta ag_meta = meta_of(ag_hm);
  // ag_hm is [S, HV, K, V+K]; both outputs are [HV, K, V] and K == V == 128.
  const std::vector<int64_t> out_sizes = {SIZE_OF(ag_meta, 1), SIZE_OF(ag_meta, 2),
                                          SIZE_OF(ag_meta, 2)};
  Tensor h_card = allocate_sizes(out_sizes, ag_meta.scalar_type, ag_meta);
  Tensor m_card = allocate_sizes(out_sizes, ag_meta.scalar_type, ag_meta);
  FLA_STABLE_EXEC("aclnnAggregateHm", ag_meta, stream, nd_tensor(ag_meta),
                  scalar(forward), nd_out_tensor(meta_of(h_card)),
                  nd_out_tensor(meta_of(m_card)));
  return std::make_tuple(h_card, m_card);
}

}  // namespace
