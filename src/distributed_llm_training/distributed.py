"""Process-group helpers for scripts launched with torchrun (gloo backend, CPU)."""

import json
from pathlib import Path

import torch.distributed as dist


def setup():
    """Join the default process group; torchrun has set RANK, WORLD_SIZE, MASTER_ADDR and MASTER_PORT."""
    dist.init_process_group(backend="gloo")
    return dist.get_rank(), dist.get_world_size()


def gather_to_rank0(obj):
    """Collect one picklable object per rank; rank 0 gets the list in rank order, other ranks get None."""
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out if dist.get_rank() == 0 else None


def print_all(msg):
    """Print one line per rank, in rank order, from rank 0."""
    lines = gather_to_rank0(msg)
    if lines is not None:
        print("\n".join(lines), flush=True)


def write_json(path, payload):
    """Write a result file (call on rank 0 only)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
