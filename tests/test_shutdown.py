"""Destroying the process group must stop gloo's threads, or they can abort the process at exit."""

import subprocess
import sys

import pytest

SCRIPT = """
import glob, tempfile, torch
import distributed_llm_training.distributed
import torch.distributed as dist
dist.init_process_group("gloo", init_method=f"file://{tempfile.mkdtemp()}/store", rank=0, world_size=1)
p = torch.nn.Parameter(torch.ones(1))
p.sum().backward()
torch.optim.SGD([p], lr=0.1).step()
dist.destroy_process_group()
print(sum("gloo" in open(f).read() for f in glob.glob("/proc/self/task/*/comm")))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counts threads in /proc")
def test_no_gloo_thread_survives_the_process_group():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True, timeout=120)
    assert out.stdout.strip() == "0"
