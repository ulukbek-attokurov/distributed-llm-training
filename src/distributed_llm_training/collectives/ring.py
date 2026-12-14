"""Ring all-reduce from point-to-point messages: a reduce-scatter, then an all-gather, around a ring of ranks.

N = number of ranks. The tensor is cut into N chunks; each rank sends to rank + 1 and receives from rank - 1.
"""

import torch
import torch.distributed as dist


def send_recv(send, recv, rank, world_size):
    """Send `send` to the next rank and receive into `recv` from the previous rank, at the same time.

    Next = (rank + 1) % world_size, previous = (rank - 1) % world_size. Every rank calls this together.
    """
    send_op = dist.isend(send, dst=(rank + 1) % world_size)
    recv_op = dist.irecv(recv, src=(rank - 1) % world_size)
    send_op.wait()
    recv_op.wait()


def ring_reduce_scatter(chunks, rank, world_size):
    """In N - 1 steps, pass partial sums around the ring.

    `chunks` = this rank's tensor cut into N pieces (views, modified in place). Afterwards, chunk (rank + 1) % N
    holds the SUM of that chunk over all ranks. At step s, send chunk (rank - s) % N, receive chunk (rank - s - 1) % N
    and add it in.
    """
    for step in range(world_size - 1):
        send_idx = (rank - step) % world_size
        recv_idx = (rank - step - 1) % world_size
        buf = torch.empty_like(chunks[recv_idx])
        send_recv(chunks[send_idx], buf, rank, world_size)
        chunks[recv_idx] += buf


def ring_all_gather(chunks, rank, world_size):
    """In N - 1 steps, pass the finished chunks around the ring.

    Before: chunk (rank + 1) % N is final on this rank. After: every chunk is final on every rank. At step s, send
    chunk (rank + 1 - s) % N, receive chunk (rank - s) % N and copy it in.
    """
    for step in range(world_size - 1):
        send_idx = (rank + 1 - step) % world_size
        recv_idx = (rank - step) % world_size
        buf = torch.empty_like(chunks[recv_idx])
        send_recv(chunks[send_idx], buf, rank, world_size)
        chunks[recv_idx].copy_(buf)


def ring_all_reduce(tensor):
    """In-place SUM over ranks, like dist.all_reduce(tensor): reduce-scatter, then all-gather."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    chunks = split(tensor, world_size)
    ring_reduce_scatter(chunks, rank, world_size)
    ring_all_gather(chunks, rank, world_size)


def split(tensor, world_size):
    """N views into the flattened tensor (sizes may differ by one when the length is not divisible by N)."""
    return list(tensor.view(-1).tensor_split(world_size))


def naive_all_reduce(tensor):
    """Baseline: every rank sends everything to rank 0, rank 0 sums and sends the result back to everyone."""
    dist.reduce(tensor, dst=0)
    dist.broadcast(tensor, src=0)
