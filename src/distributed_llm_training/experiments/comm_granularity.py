"""Same bytes, different number of tensors: what does one all-reduce call cost?

The same 16 MiB is all-reduced as 1, 4, ..., 4096 tensors (async launch all, then wait all), interleaved
round-robin so background load hits every setting alike.
usage: torchrun --nproc-per-node 2 -m distributed_llm_training.experiments.comm_granularity [--out FILE]
"""

import argparse
import statistics
import time

import torch
import torch.distributed as dist

from distributed_llm_training.distributed import setup, write_json

TOTAL = 4 * 2**20  # floats = 16 MiB
COUNTS = [1, 4, 16, 64, 256, 1024, 4096]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", default="results/data_parallel/comm_granularity.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rank, world_size = setup()
    chunks = {n: list(torch.zeros(TOTAL).chunk(n)) for n in COUNTS}
    times = {n: [] for n in COUNTS}
    for _ in range(args.rounds):
        for n in COUNTS:
            dist.barrier()
            t = time.perf_counter()
            for work in [dist.all_reduce(c, async_op=True) for c in chunks[n]]:
                work.wait()
            times[n].append((time.perf_counter() - t) * 1e3)
    if rank == 0:
        rows = []
        for n in COUNTS:
            v = times[n][args.warmup :]
            rows.append(
                {
                    "tensors": n,
                    "kib_each": TOTAL * 4 / n / 1024,
                    "median_ms": statistics.median(v),
                    "min_ms": min(v),
                    "max_ms": max(v),
                }
            )
            print(f"{n:5d} tensors x {TOTAL * 4 / n / 1024:8.1f} KiB: median {rows[-1]['median_ms']:7.1f} ms")
        write_json(
            args.out,
            {
                "world_size": world_size,
                "total_mib": TOTAL * 4 / 2**20,
                "threads_per_rank": 1,
                "rounds_kept": args.rounds - args.warmup,
                "rows": rows,
            },
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
