import torch
import os 
import math
import torch.distributed as dist
from torch.profiler import record_function

def init():
    rank = int(os.getenv("SLURM_PROCID", 0))
    world_size = int(os.getenv("SLURM_NTASKS", 1))
    dist.init_process_group(rank=rank, 
                            world_size=world_size,
                            backend="nccl", 
                            init_method="env://")
    torch.cuda.set_device(rank %  torch.cuda.device_count())
    

def _quantile(values, q):
    """Linearly interpolated quantile of a non-empty numeric sequence."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def time_something(fn, *args, warmup_iters=5, timed_iters=20, prof=None,
                   timing_statistic="max-rank-mean", return_stats=False,
                   **kwargs):
    if timing_statistic not in ("max-rank-mean", "median-iter-max-rank"):
        raise ValueError(f"unknown timing statistic: {timing_statistic}")
    if timed_iters <= 0:
        raise ValueError("timed_iters must be positive")

    for i in range(warmup_iters):
        with record_function(f"warmup_{i}"):
            fn(*args, **kwargs)
        if prof is not None:
            prof.step()
    torch.cuda.synchronize()

    timing_stats = {
        "statistic": timing_statistic,
        "samples": timed_iters,
        "mean_ms": None,
        "median_ms": None,
        "p10_ms": None,
        "p90_ms": None,
        "max_ms": None,
    }

    if timing_statistic == "max-rank-mean":
        # Historical SABRE raw-collective statistic: one event window around
        # all calls, divided by the iteration count, then max-reduced by rank.
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        for i in range(timed_iters):
            with record_function(f"iteration_{i}"):
                fn(*args, **kwargs)
            if prof is not None:
                prof.step()
        end_event.record()
        torch.cuda.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event) / timed_iters

        if dist.is_available() and dist.is_initialized():
            elapsed = torch.tensor(
                [elapsed_ms],
                dtype=torch.float64,
                device=torch.device("cuda", torch.cuda.current_device()),
            )
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            elapsed_ms = float(elapsed.item())
        timing_stats["mean_ms"] = elapsed_ms
    else:
        # Requested robust statistic: time every call separately, max-reduce
        # each call across ranks, then take the median over call ordinals. The
        # reduction happens after all CUDA timing and adds no collective time.
        # There is deliberately no barrier between calls, preserving the
        # benchmark's original back-to-back execution.
        start_events = [torch.cuda.Event(enable_timing=True)
                        for _ in range(timed_iters)]
        end_events = [torch.cuda.Event(enable_timing=True)
                      for _ in range(timed_iters)]
        for i in range(timed_iters):
            start_events[i].record()
            with record_function(f"iteration_{i}"):
                fn(*args, **kwargs)
            end_events[i].record()
            if prof is not None:
                prof.step()
        torch.cuda.synchronize()

        local_elapsed_ms = [start_events[i].elapsed_time(end_events[i])
                            for i in range(timed_iters)]
        rank_max_elapsed = torch.tensor(
            local_elapsed_ms,
            dtype=torch.float64,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(rank_max_elapsed, op=dist.ReduceOp.MAX)
        samples = [float(x) for x in rank_max_elapsed.cpu().tolist()]
        timing_stats.update({
            "mean_ms": sum(samples) / len(samples),
            "median_ms": _quantile(samples, 0.5),
            "p10_ms": _quantile(samples, 0.1),
            "p90_ms": _quantile(samples, 0.9),
            "max_ms": max(samples),
        })
        elapsed_ms = timing_stats["median_ms"]

    if return_stats:
        return elapsed_ms, timing_stats
    return elapsed_ms

def allclose(x, y, pct=2.0):
    mask = torch.isclose(x, y, rtol=1e-5)
    pct_diff = (mask.numel() - mask.sum()) / mask.numel() * 100
    if pct_diff > pct:
        print(x[torch.logical_not(mask)], y[torch.logical_not(mask)])
        print("{:.2f}% of values not close.".format(pct_diff))
        return False
    return True
