"""Launch a module under torchrun (gloo, CPU) with a timeout, so a hang fails instead of freezing."""

import os
import subprocess
import sys

import pytest

TIMEOUT_S = 120


def torchrun(nproc, module, *args):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={nproc}", "-m", module]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    try:
        out = subprocess.run([*cmd, *args], env=env, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        pytest.fail(f"HANG: no exit after {TIMEOUT_S} s (mismatched collectives?): {module} {' '.join(args)}")
    if out.returncode != 0:
        pytest.fail(f"a rank crashed (exit {out.returncode}):\n{out.stderr[-3000:]}")
    return [line for line in out.stdout.splitlines() if line.startswith("rank ")]
