"""Step time of each data-parallel variant on a model with few large tensors and one with many small ones.

Both models have 33.6 M parameters (134 MB of fp32 gradients); only the number of tensors differs (16 vs 1024).
Modes are interleaved round-robin; the first rounds are warm-up.
usage: torchrun --nproc-per-node 2 -m distributed_llm_training.experiments.step_time --model wide [--out FILE]
"""

import argparse
import statistics
import time

import torch
import torch.distributed as dist
from torch import nn

from distributed_llm_training.data_parallel import DataParallelBucket, DataParallelNaive, DataParallelOverlap
from distributed_llm_training.distributed import setup, write_json

MODELS = {"wide": (8, 2048), "deep": (512, 256)}  # (layers, width) of Linear(width, width) + ReLU
BATCH = 64
MIB = 2**20 // 4  # elements per MiB of fp32
CAPS_MIB = [1, 4, 25, 128]  # 25 MiB = the PyTorch DDP default; 128 MiB > the whole model: one bucket


def make(layers, width):
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Sequential(nn.Linear(width, width), nn.ReLU()) for _ in range(layers)])


def step_fn(model, x, world_size, after=False):
    def step():
        model.zero_grad()
        model(x).pow(2).mean().backward()
        if after:  # communicate only after the whole backward, one blocking all-reduce per gradient
            for p in model.parameters():
                dist.all_reduce(p.grad)
                p.grad /= world_size
        if hasattr(model, "finish_gradient_synchronization"):
            model.finish_gradient_synchronization()

    return step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=list(MODELS), default="wide")
    parser.add_argument("--rounds", type=int, default=23)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rank, world_size = setup()
    layers, width = MODELS[args.model]
    x = torch.randn(BATCH, width)
    grads = [torch.randn_like(p) for p in make(layers, width).parameters()]
    modes = {
        "compute only": step_fn(make(layers, width), x, world_size),
        "comm only": lambda: [dist.all_reduce(g) for g in grads],
        "after backward": step_fn(make(layers, width), x, world_size, after=True),
        "blocking hooks": step_fn(DataParallelNaive(make(layers, width)), x, world_size),
        "overlap, per tensor": step_fn(DataParallelOverlap(make(layers, width)), x, world_size),
        **{
            f"buckets {c} MiB": step_fn(DataParallelBucket(make(layers, width), cap=c * MIB), x, world_size)
            for c in CAPS_MIB
        },
    }
    times = {k: [] for k in modes}
    for _ in range(args.rounds):
        for name, step in modes.items():
            dist.barrier()
            t = time.perf_counter()
            step()
            times[name].append((time.perf_counter() - t) * 1e3)
    if rank == 0:
        n = sum(p.numel() for p in make(layers, width).parameters())
        rows = []
        for name, v in times.items():
            v = v[args.warmup :]
            rows.append({"mode": name, "median_ms": statistics.median(v), "min_ms": min(v), "max_ms": max(v)})
            print(f"{args.model} {name:22s} {rows[-1]['median_ms']:7.1f} ms (min {min(v):6.1f}, max {max(v):6.1f})")
        write_json(
            args.out or f"results/data_parallel/step_time_{args.model}.json",
            {
                "model": args.model,
                "layers": layers,
                "width": width,
                "tensors": 2 * layers,
                "params": n,
                "batch_per_rank": BATCH,
                "world_size": world_size,
                "threads_per_rank": 1,
                "rounds_kept": args.rounds - args.warmup,
                "rows": rows,
            },
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
