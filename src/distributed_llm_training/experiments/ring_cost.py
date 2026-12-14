"""Time of three all-reduces (hand-written ring, reduce + broadcast, gloo's own) against message size.

Each timing ends with a barrier, so it covers the slowest rank; "barrier only" measures that overhead.

The settings are interleaved round-robin so background load hits all of them alike.
usage: torchrun --nproc-per-node 4 -m distributed_llm_training.experiments.ring_cost [--out FILE]
"""

import argparse
import statistics
import time

import torch
import torch.distributed as dist

from distributed_llm_training.collectives import naive_all_reduce, ring_all_reduce
from distributed_llm_training.distributed import setup, write_json

SIZES_KIB = [4, 16, 64, 256, 1024, 4096, 16384, 65536]
METHODS = {
    "barrier only": lambda tensor: None,
    "ring": ring_all_reduce,
    "reduce + broadcast": naive_all_reduce,
    "dist.all_reduce": dist.all_reduce,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=18)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out", default="results/collectives/ring_cost.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rank, world_size = setup()
    tensors = {kib: torch.zeros(kib * 256) for kib in SIZES_KIB}  # fp32
    times = {(name, kib): [] for name in METHODS for kib in SIZES_KIB}
    for _ in range(args.rounds):
        for kib, tensor in tensors.items():
            for name, all_reduce in METHODS.items():
                dist.barrier()
                start = time.perf_counter()
                all_reduce(tensor)
                dist.barrier()  # the call ends when the slowest rank is done
                times[name, kib].append((time.perf_counter() - start) * 1e3)
    if rank == 0:
        rows = []
        for (name, kib), values in times.items():
            kept = values[args.warmup :]
            rows.append(
                {
                    "method": name,
                    "kib": kib,
                    "median_ms": statistics.median(kept),
                    "min_ms": min(kept),
                    "max_ms": max(kept),
                }
            )
            print(f"{name:>18} {kib:6d} KiB: median {rows[-1]['median_ms']:8.2f} ms")
        write_json(
            args.out,
            {
                "world_size": world_size,
                "threads_per_rank": 1,
                "rounds_kept": args.rounds - args.warmup,
                "rows": rows,
            },
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
