"""Per-rank timeline of one training step: when compute runs and when each all-reduce is in flight.

usage: torchrun --nproc-per-node 2 -m distributed_llm_training.experiments.timeline [--out FILE]
"""

import argparse
import time

import torch
import torch.distributed as dist

from distributed_llm_training.data_parallel import DataParallelBucket, DataParallelOverlap
from distributed_llm_training.distributed import gather_to_rank0, setup, write_json
from distributed_llm_training.experiments.step_time import MIB, MODELS, make
from distributed_llm_training.tracing import Timeline


def traced_step(model, x, world_size, after, warmup=3):
    for i in range(warmup + 1):
        tl = Timeline()
        if i == warmup:
            tl.trace_all_reduce()
        model.zero_grad()
        dist.barrier()
        tl.t0 = time.perf_counter()  # start the clock after the barrier
        t = tl.now()
        loss = model(x).pow(2).mean()
        tl.span("compute", "forward", t, t := tl.now())
        loss.backward()
        tl.span("compute", "backward", t, t := tl.now())
        if after:
            for p in model.parameters():
                dist.all_reduce(p.grad)
                p.grad /= world_size
        if hasattr(model, "finish_gradient_synchronization"):
            model.finish_gradient_synchronization()
        tl.span("compute", "wait", t, tl.now())
        tl.untrace()
    return tl.spans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="wide")
    parser.add_argument("--out", default="results/data_parallel/timeline.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rank, world_size = setup()
    layers, width = MODELS[args.model]
    x = torch.randn(64, width)
    modes = {
        "after backward": (make(layers, width), True),
        "overlap, per tensor": (DataParallelOverlap(make(layers, width)), False),
        "buckets 25 MiB": (DataParallelBucket(make(layers, width), cap=25 * MIB), False),
    }
    result = {name: gather_to_rank0(traced_step(m, x, world_size, after)) for name, (m, after) in modes.items()}
    if rank == 0:
        write_json(args.out, {"model": args.model, "world_size": world_size, "threads_per_rank": 1, "modes": result})
        for name, ranks in result.items():
            end = max(s[3] for s in ranks[0])
            print(f"{name:22s} step {end:6.1f} ms, {sum(s[0] == 'comm' for s in ranks[0])} all-reduces")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
