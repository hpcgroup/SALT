"""unifiedv arm for SABRE's raw-collective benchmarks.

This exists so our collective can be measured inside SABRE's OWN harness
rather than beside it. `_all_to_allv_unifiedv` below takes the exact argument
list that `benchmark_raw_collectives/*.py` already passes to `_all_to_allv`,
so the cycle loop, the tensors, the warmup/timed iteration counts, the CUDA
event timing and the result CSV are all bit-for-bit the same code path. The
only thing that differs between the `pccl`, `nccl` and `unifiedv` arms is
which collective gets called.

Counts are ROW counts against a 2D [rows, hidden] tensor -- identical to what
the `nccl` arm passes -- because stateful_a2a.all_to_all_single counts splits
along dim 0 exactly like torch.distributed.all_to_all_single.

"unifiedv" is the per-leg split: affinebreadth (read) on the dispatch leg and
mrwritebreadth (write) on the combine leg. Those two backends are selected by
STATEFUL_A2A_DISPATCH_MODE / STATEFUL_A2A_COMBINE_MODE in the environment; the
per-call `role` argument is derived from the communication matrix. Uniform send
totals plus skewed receive totals identify dispatch; the transpose identifies
combine. The CSV's forward/backward tag cannot do this because either pass can
contain both legs.
"""

from typing import List, Optional, Union

import numpy as np
import torch
import torch.distributed as dist

_a2a = None
_ROLE_DEFAULT = 0
_ROLE_DISPATCH = 1
_ROLE_COMBINE = 2


def _load():
    """Import the stateful collective lazily.

    Deliberately not imported at module scope: the extension does a JIT build
    on first import, and importing it from a rank that is never going to use
    the unifiedv arm would make every arm pay that cost.
    """
    global _a2a
    if _a2a is None:
        from deepspeed.moe import stateful_a2a
        _a2a = stateful_a2a
    return _a2a


def _cv(vec: np.ndarray) -> float:
    mu = float(np.mean(vec)) if vec.size else 0.0
    return float(np.std(vec)) / mu if mu > 0 else 0.0


def role_for_matrix(send_totals, recv_totals) -> int:
    """Decide dispatch vs combine from the communication matrix itself.

    DO NOT use the capture's `direction` column for this. `direction` is
    forward-pass vs backward-pass, and a backward pass contains the transposes
    of BOTH the dispatch and the combine all-to-all. Checking moe_balance.csv
    confirms it: rank 0's forward rows alternate
        [8192,4096] -> [2880,4096]   uniform sends, skewed receives  = dispatch
        [2880,4096] -> [8192,4096]   skewed sends, uniform receives  = combine
    so a single `direction` value covers both legs and cannot separate them.

    What does separate them is the shape of the traffic, which is exactly the
    asymmetry the per-leg split exists to exploit:
        dispatch -- every rank sends the same token count, receives a skewed
                    one  => send totals near-uniform, recv totals spread out.
        combine  -- the transpose.
    So compare the spread of the row sums against the spread of the column
    sums. This needs no naming convention and carries over unchanged to our own
    captured matrices.

    Ties (both sides near-uniform) resolve to dispatch. ROLE_DEFAULT is
    deliberately NOT used as the tie-break: it follows MULTI_RAIL_MODE, which
    this job sets to `off`, so it would quietly drop balanced payload calls to
    single-rail and make the arm something other than unifiedv. SABRE's 1-D
    token-count/schedule exchanges are filtered by the benchmark parser before
    this function is called; only 2-D [tokens, hidden] payloads are timed.
    """
    send_totals = np.asarray(send_totals, dtype=np.float64)
    recv_totals = np.asarray(recv_totals, dtype=np.float64)
    return _ROLE_DISPATCH if _cv(send_totals) <= _cv(recv_totals) else _ROLE_COMBINE


def _all_to_allv_unifiedv(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    sendcounts: List[Union[int, np.int64]],
    recvcounts: List[Union[int, np.int64]],
    group: Optional[dist.ProcessGroup] = None,
    async_op: bool = False,
    use_pccl_cpp_backend: bool = False,
    role: int = _ROLE_DEFAULT,
):
    """Signature-compatible with pccl's `_all_to_allv`.

    `use_pccl_cpp_backend` is accepted and ignored -- the benchmark passes it
    to every arm unconditionally. `group=None` means the default torch group,
    which is what the nccl arm uses too, so both see the same communicator.
    """
    if async_op:
        raise NotImplementedError("unifiedv arm: async_op=True is not supported")

    a2a = _load()
    a2a.all_to_all_single(
        output_tensor,
        input_tensor,
        output_split_sizes=[int(x) for x in recvcounts],
        input_split_sizes=[int(x) for x in sendcounts],
        group=group,
        async_op=False,
        role=role,
    )
    return None
