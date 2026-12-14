"""The ring all-reduce must equal `dist.all_reduce`, also when the tensor does not divide evenly by the ranks."""

import pytest
from conftest import torchrun


@pytest.mark.parametrize("nproc", [2, 3, 4])
@pytest.mark.parametrize("numel", [12, 13])
def test_ring_matches_dist_all_reduce(nproc, numel):
    lines = torchrun(nproc, "distributed_llm_training.experiments.ring_check", "--numel", str(numel))
    assert len(lines) == nproc * 5, lines
    assert all(line.endswith("OK") for line in lines), "\n".join(lines)
