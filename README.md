# distributed-llm-training

The parallelism techniques used to train large language models, built from scratch with `torch.distributed`,
checked against single-process training and measured. Each release adds one technique and answers one question
with numbers, following Hugging Face's [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook).

This release (**v0.1**) covers **data parallelism**: *how do N workers train like one, and what does hiding the
communication buy?*

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything runs on CPU: each rank is a process, and
ranks talk through the `gloo` backend, so no GPU is needed.

```bash
uv sync
make check          # ruff + pytest; the tests launch 2 and 4 ranks with torchrun
make correctness    # every variant vs single-process training, 2 and 4 ranks (≈ 30 s)
make results        # every experiment and figure behind this README (≈ 15 min)
```

```python
from distributed_llm_training.data_parallel import DataParallelBucket

model = DataParallelBucket(model, cap=25 * 2**20 // 4)  # buckets of 25 MiB of fp32 gradients
loss.backward()  # hooks launch one async all-reduce per full bucket
model.finish_gradient_synchronization()  # wait, average, copy back
optimizer.step()
```

## How it works

Every rank holds the whole model and trains on its own slice of each batch. Before the optimizer step, the
gradients are averaged over ranks (`all_reduce`, then ÷ N), so every rank takes the same step as one process would
on the whole batch.

```mermaid
flowchart LR
    B["global batch (16)"] -->|"rows 0-7"| R0["rank 0: full model<br/>forward + backward"]
    B -->|"rows 8-15"| R1["rank 1: full model<br/>forward + backward"]
    R0 -->|"local grads"| AR(("all-reduce SUM<br/>÷ 2"))
    R1 -->|"local grads"| AR
    AR -->|"same averaged grads"| S0["rank 0: optimizer step"]
    AR -->|"same averaged grads"| S1["rank 1: optimizer step"]
```

The variants differ in **when** gradients are communicated and **in how many pieces**:

| Class | When the all-reduce runs | Calls per step | Idea |
|---|---|---|---|
| `DataParallelNaive` | inside backward, blocking, per gradient | one per tensor | baseline: hooks, but no overlap |
| `DataParallelOverlap` | launched async from a hook as soon as a gradient is ready; one wait before the optimizer | one per tensor | hide communication behind the rest of backward |
| `DataParallelOverlapAuto` | same; the wait runs as a callback when backward ends | one per tensor | no explicit call in the training loop |
| `DataParallelBucket` | gradients copied into flat buffers in the order they become ready; one async all-reduce per full buffer | one per bucket | fewer, larger messages, still overlapped |

All hooks are `register_post_accumulate_grad_hook`: it fires after the gradient was added into `p.grad`, so
gradient accumulation works by switching synchronization off for all but the last micro-batch
(`require_backward_grad_sync`).

## Findings

All numbers are *measured* on a laptop CPU (AMD Ryzen 5 7430U), gloo backend, one compute thread per rank, torch
2.15 (CPU build). They are **not GPU numbers**; see Limitations. Sources are linked under each finding.

**1. All four variants reproduce single-process training to float precision.** After 3 SGD steps on a 433-parameter
MLP, the weights on every rank equal the single-process weights to ≤ 3.7e-8 (max absolute difference), at 2 and 4
ranks, with and without gradient accumulation, and for bucket sizes from one parameter per bucket to the whole model
in one bucket. Source: [`correctness_2ranks.json`](results/data_parallel/correctness_2ranks.json),
[`correctness_4ranks.json`](results/data_parallel/correctness_4ranks.json).

![Correctness of every variant](docs/figures/correctness.png)

**2. Two plausible hooks train silently wrong: no error, wrong weights.** Both run without any error or warning; the
ranks' weights drift apart and away from single-process training. A check against a single-process run (or of the
weights across ranks) catches it.

| Pitfall | What goes wrong | max \|w − w_ref\|, 4 ranks |
|---|---|---|
| `register_hook` on each parameter, reducing the gradient it receives | the hook fires *before* the gradient is added to `p.grad` and sees one micro-batch: with gradient accumulation, the earlier micro-batches stay local | 3.0e-8 without accumulation, **7.5e-1** with 2 micro-batches |
| same body, registered with `register_post_accumulate_grad_hook` | this hook receives the *parameter*, so the body averages the (identical) weights and never the gradients | **3.5e-1** with and without accumulation |

Both patterns appear in Hugging Face's educational code. The first is in picotron_tutorial step 5
(`step5_data_parallel_naive/data_parallel.py:25`, commit `8c14c92`); the example command in its `train.py` uses 8
accumulation steps. The second is in picotron's `DataParallelNaive` (`picotron/data_parallel/data_parallel.py:39`, commit
`59714b1`); picotron's training script uses `DataParallelBucket`, which is not affected. Both are re-implemented in
[`pitfalls.py`](src/distributed_llm_training/experiments/pitfalls.py) and caught by the tests.

**3. Each all-reduce call has a fixed cost of about 0.25 ms, so many small messages are slow.** The same 16 MiB
takes 10 ms as one tensor and 1,037 ms as 4,096 tensors of 4 KiB: about 100× longer for the same bytes. Down to
about 1 MiB per call the cost is set by bytes; below that, by the number of calls. Source:
[`comm_granularity_run*.json`](results/data_parallel/) (3 runs, 20 rounds each).

![Cost of one all-reduce call](docs/figures/comm_granularity.png)

**4. Whether buckets help depends on the model's tensor sizes.** Two models with the same 33.6 M parameters
(134 MB of gradients), 2 ranks, median step time over 3 runs:

| Variant | wide: 16 tensors of up to 16 MiB | deep: 1,024 tensors of up to 256 KiB |
|---|---|---|
| compute only (no sync) | 236 ms | 251 ms |
| communication only (one call per tensor) | 76 ms | 312 ms |
| all-reduce after backward | 343 ms | 594 ms |
| blocking hooks | 349 ms | 624 ms |
| overlap, one call per tensor | **313 ms** | 436 ms |
| buckets, 25 MiB | 385 ms | **377 ms** |
| buckets, 128 MiB (whole model in one bucket) | 398 ms | 403 ms |

![Step time per variant](docs/figures/step_time.png)

- **Overlap works:** on the wide model it hides 26–40 % of the communication time (after-backward minus overlap,
  per run, over 76–84 ms of communication).
- **Buckets win on many small tensors:** on the deep model they cut the step from 594 ms (after backward) to 377 ms,
  37 % faster, and are 14 % faster than per-tensor overlap. Per-tensor communication alone already costs 312 ms
  there, against 76 ms for the same bytes in 16 tensors (finding 3).
- **Buckets lose on a few large tensors:** on the wide model they are 63–72 ms slower than per-tensor overlap
  (medians, buckets of 1–25 MiB).
  Copying 134 MB of gradients into the buffers and back costs 55 ms on its own
  ([`copy_cost.json`](results/data_parallel/copy_cost.json)), which explains most of the gap. PyTorch DDP avoids
  this copy with `gradient_as_bucket_view=True` (gradients live inside the buckets); this implementation does not.
- **One bucket for the whole model** gives up overlap (its all-reduce can only start when backward ends) and is the
  slowest bucket size on both models.
- **Blocking hooks are no faster than syncing after backward:** communicating inside backward without async lets
  nothing overlap.

**5. The timeline shows where the time goes.** One traced step per variant on the wide model, both ranks. Bars on the
communication lane run from launch to completion, including time spent queued behind earlier all-reduces.
Source: [`timeline.json`](results/data_parallel/timeline.json).

![Per-rank timeline of one step](docs/figures/timeline.png)

## Limitations

- **CPU, not GPU.** gloo on one laptop shares cores and memory bandwidth between compute and communication. On GPUs,
  NCCL runs communication on its own stream and links, so overlap and bucket sizes behave differently. All timings
  use one compute thread per rank. There are no GPU measurements yet.
- **Toy models.** Correctness is checked on a 433-parameter MLP; timings use stacks of `Linear` layers, not a
  transformer.
- **Buckets copy gradients.** One extra copy of all gradients in memory, plus the copy time of finding 4.
- **Every parameter must receive a gradient.** A bucket with an unused parameter never fills, so its all-reduce never
  launches and `finish_gradient_synchronization` fails. PyTorch DDP handles this with `find_unused_parameters`.
- **One process group, fp32 gradients**, no gradient compression.

## Layout

| Path | What it is |
|---|---|
| `src/distributed_llm_training/data_parallel/` | `naive.py`, `overlap.py`, `bucket.py`: the data-parallel wrappers |
| `src/distributed_llm_training/toy.py` | the small regression problem, its single-process reference and the training loop |
| `src/distributed_llm_training/tracing.py` | per-rank timeline: all-reduce start and completion times |
| `src/distributed_llm_training/experiments/` | the experiments behind the findings, and the figures |
| `tests/` | bucket assignment, buffer views, every variant at 2 and 4 ranks, pitfall detection |
| `results/data_parallel/` | result files (JSON) |

## Roadmap

v0.2 collectives and ring all-reduce · v0.3 data-parallel fine-tuning of a small causal language model · v0.4 ZeRO-1,
2, 3 · v0.5 where a transformer's memory goes · v0.6 tensor and sequence parallelism · v0.7 context parallelism ·
v0.8 pipeline parallelism · v0.9 expert parallelism · v0.10 combining them and choosing a configuration · v0.11
kernels and mixed precision · v1.0 distributed profiling.

## References

- Hugging Face, [*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*](https://huggingface.co/spaces/nanotron/ultrascale-playbook), 2025.
- [picotron](https://github.com/huggingface/picotron) (Apache-2.0) and
  [picotron_tutorial](https://github.com/huggingface/picotron_tutorial): read as references, no code copied.
- PyTorch `DistributedDataParallel` (`torch/nn/parallel/distributed.py`): bucketing in reverse parameter order,
  `gradient_as_bucket_view`, `find_unused_parameters`.

## How this was made

The author wrote the core data-parallel logic by hand: the asynchronous all-reduce hooks, the wait and averaging,
the automatic wait at the end of backward, and the bucketing (assignment in gradient-ready order, the flat buffer with
per-parameter views, launching on the last arrival, and finishing). An AI coding assistant (Claude) guided this work
step by step and wrote the baseline, the tests, the experiments, the tracing, the figures and the documentation. The
author ran the checks and reviewed the work.

## License

MIT, see [LICENSE](LICENSE).
