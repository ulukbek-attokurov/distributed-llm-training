"""Data parallelism: every rank holds the whole model and a slice of each batch; gradients are averaged."""

from distributed_llm_training.data_parallel.bucket import Bucket, DataParallelBucket, assign_buckets
from distributed_llm_training.data_parallel.naive import DataParallelNaive
from distributed_llm_training.data_parallel.overlap import DataParallelOverlap, DataParallelOverlapAuto

__all__ = [
    "Bucket",
    "DataParallelBucket",
    "DataParallelNaive",
    "DataParallelOverlap",
    "DataParallelOverlapAuto",
    "assign_buckets",
]
