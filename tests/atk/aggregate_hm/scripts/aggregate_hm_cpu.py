"""Independent CPU card-level aggregation from docs/api.md's recurrence.

Both recurrences start from ``h = 0`` and ``M = I``; the first row therefore
reduces to a pure copy (``M_0 @ 0 + He_0 = He_0`` and ``M_0 @ I = M_0``), which
is exactly what the kernel's prologue does. Rows are walked ``0 .. S-1`` for
``forward=True`` and ``S-1 .. 0`` otherwise. Accumulation is FP64.
"""

import torch


def aggregate_hm_cpu(ag_hm, forward=True):
    rows = int(ag_hm.shape[0])
    order = range(rows) if forward else range(rows - 1, -1, -1)
    state = None
    transition = None
    for row in order:
        pair = ag_hm[row].to(torch.float64)
        he, matrix = pair[..., :128], pair[..., 128:]
        if state is None:
            state = he.clone()
            transition = matrix.clone()
        else:
            state = matrix @ state + he
            transition = matrix @ transition
    dtype = ag_hm.dtype
    return state.to(dtype), transition.to(dtype)
