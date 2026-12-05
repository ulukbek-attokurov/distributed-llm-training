"""Data-parallel training must reproduce single-process training; known pitfalls must be caught."""

import pytest
import torch
from conftest import torchrun
from torch import nn

from distributed_llm_training.data_parallel import Bucket, assign_buckets
from distributed_llm_training.toy import make_model

CORRECT = ["naive", "overlap", "overlap_auto", "bucket_cap1", "bucket_cap200", "bucket_cap433"]
MODULE = "distributed_llm_training.experiments.correctness"


@pytest.mark.parametrize(
    "cap, expected",
    [
        (200, [[1, 16, 16], [256], [16, 128]]),  # 256 > cap: alone
        (433, [[1, 16, 16, 256, 16, 128]]),  # exactly full: one bucket
        (33, [[1, 16, 16], [256], [16], [128]]),  # exact fit of the first three
        (1, [[1], [16], [16], [256], [16], [128]]),  # one bucket per parameter
    ],
)
def test_buckets_follow_gradient_ready_order(cap, expected):
    groups = assign_buckets(list(make_model().parameters()), cap)
    assert [[p.numel() for p in g] for g in groups] == expected


def test_bucket_views_share_the_flat_buffer():
    params = [nn.Parameter(torch.zeros(2, 3)), nn.Parameter(torch.zeros(4))]
    b = Bucket(params)
    assert b.flat.shape == (10,)
    assert b.views[params[0]].shape == (2, 3) and b.views[params[1]].shape == (4,)
    b.flat.copy_(torch.arange(10.0))  # writing the buffer must show through the views
    assert b.views[params[0]].tolist() == [[0, 1, 2], [3, 4, 5]]
    assert b.views[params[1]].tolist() == [6, 7, 8, 9]


@pytest.mark.parametrize("nproc", [2, 4])
def test_every_variant_matches_single_process(nproc):
    lines = torchrun(nproc, MODULE, "--out", "-", "--variants", *CORRECT)
    assert len(lines) == nproc * len(CORRECT) * 2, lines
    assert all(line.endswith("OK") for line in lines), "\n".join(lines)


@pytest.mark.parametrize(
    "variant, expected",
    [
        ("pitfall_hook_on_gradient", ["OK", "MISMATCH"]),  # wrong only with gradient accumulation
        ("pitfall_reduces_hook_argument", ["MISMATCH", "MISMATCH"]),  # never syncs the gradients
    ],
)
def test_pitfalls_are_detected(variant, expected):
    lines = [line for line in torchrun(2, MODULE, "--out", "-", "--variants", variant) if line.startswith("rank 0")]
    assert [line.rsplit(" ", 1)[1] for line in lines] == expected, lines
