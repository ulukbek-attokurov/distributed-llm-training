"""Data-parallel fine-tuning must reproduce the single-process step; the known mistakes must be caught."""

import pytest
from conftest import torchrun

from distributed_llm_training.sft import shard_micro_batches

MODULE = "distributed_llm_training.experiments.sft_check"


def test_every_micro_batch_goes_to_exactly_one_rank():
    shards = [shard_micro_batches(list(range(5)), rank, 2) for rank in range(2)]
    assert shards == [[0, 2, 4], [1, 3]]


def test_fewer_micro_batches_than_ranks_is_an_error():
    with pytest.raises(ValueError):
        shard_micro_batches([0], 0, 2)


@pytest.mark.parametrize("nproc", [2, 4])
def test_dp_step_matches_single_process(nproc):
    lines = torchrun(nproc, MODULE, "--variants", "correct")
    assert len(lines) == 3, lines
    assert all(line.endswith("OK") for line in lines), "\n".join(lines)


def test_mistakes_are_detected():
    variants = ["mean per rank", "loss not scaled by N", "clip before sync"]
    lines = torchrun(2, MODULE, "--micro-batches", "5", "--variants", *variants)
    assert len(lines) == 3, lines
    assert all(line.endswith("MISMATCH") for line in lines), "\n".join(lines)
