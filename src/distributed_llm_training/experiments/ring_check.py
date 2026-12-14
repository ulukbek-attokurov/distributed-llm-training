"""Every building block of the ring all-reduce against `dist.all_reduce`.

Element i on rank r starts as 100 r + i, so every value is distinct and float64 sums are exact.
usage: torchrun --nproc-per-node 4 -m distributed_llm_training.experiments.ring_check [--numel 13]
"""

import argparse

import torch
import torch.distributed as dist

from distributed_llm_training.collectives import (
    ring_all_gather,
    ring_all_reduce,
    ring_reduce_scatter,
    send_recv,
    split,
)
from distributed_llm_training.distributed import print_all, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--numel", type=int, default=13)
    args = parser.parse_args()
    rank, world_size = setup()
    start = torch.arange(args.numel, dtype=torch.float64) + 100 * rank
    expected = start.clone()
    dist.all_reduce(expected)
    finished = (rank + 1) % world_size  # the chunk that is complete on this rank after the reduce-scatter

    def check(name, ok):
        print_all(f"rank {rank} {name}: {'OK' if ok else 'MISMATCH'}")

    # 4 MiB message: with blocking sends, every rank would wait for its neighbour to receive
    received = torch.empty(2**20)
    send_recv(torch.full((2**20,), float(rank)), received, rank, world_size)
    check("send_recv", bool((received == (rank - 1) % world_size).all()))

    x = start.clone()
    chunks = split(x, world_size)
    ring_reduce_scatter(chunks, rank, world_size)
    check("reduce_scatter", torch.equal(chunks[finished], split(expected, world_size)[finished]))

    x = torch.full_like(expected, -1.0)
    chunks = split(x, world_size)
    chunks[finished].copy_(split(expected, world_size)[finished])
    ring_all_gather(chunks, rank, world_size)
    check("all_gather", torch.equal(x, expected))

    x = start.clone()
    ring_all_reduce(x)
    check("all_reduce", torch.equal(x, expected))

    x = start[:12].clone().view(3, 4)
    ring_all_reduce(x)
    check("all_reduce_2d", torch.equal(x.view(-1), expected[:12]))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
