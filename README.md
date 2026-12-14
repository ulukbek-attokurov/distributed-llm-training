# distributed-llm-training

The parallelism techniques used to train large language models, built from scratch with `torch.distributed`,
checked against single-process training and measured. Each release adds one technique and answers one question
with numbers, following Hugging Face's [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook).

| Part | Question | Result |
|---|---|---|
| [Collectives](#collectives-a-ring-all-reduce) | How do ranks add up their tensors without a central rank? | a ring all-reduce from point-to-point messages; same sums as `dist.all_reduce` |
| [Data parallelism](#data-parallelism) | How do N workers train like one? | every variant matches single-process training to ≤ 3.7e-8 |
| [Fine-tuning an LLM on 2 GPUs](#fine-tuning-an-llm-on-2-gpus) | Does it hold on a real model, and how much time does it save? | **1.92× faster on 2 GPUs, same recommendation quality** |

![Validation loss per step and per minute, 1 GPU against 2 GPUs](docs/figures/sft_training.png)

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Everything except the 2-GPU run works on CPU: each rank is
a process, and ranks talk through the `gloo` backend.

```bash
uv sync
make check          # ruff + pytest; the tests launch 2 and 4 ranks with torchrun
make correctness    # every variant vs single-process training, 2 and 4 ranks (≈ 30 s)
make results        # every CPU experiment and figure behind this README (≈ 20 min)
```

```python
from distributed_llm_training.data_parallel import DataParallelBucket

model = DataParallelBucket(model, cap=25 * 2**20 // 4)  # buckets of 25 MiB of fp32 gradients
loss.backward()  # hooks launch one async all-reduce per full bucket
model.finish_gradient_synchronization()  # wait, average, copy back
optimizer.step()
```

## Collectives: a ring all-reduce

`ring_all_reduce` gives every rank the sum of all ranks' tensors, using only messages between neighbours. The tensor is
cut into N chunks. A **reduce-scatter** passes partial sums around the ring until each rank holds one finished chunk; an
**all-gather** then passes the finished chunks around until every rank has all of them.

```mermaid
flowchart LR
    R0["rank 0"] --> R1["rank 1"] --> R2["rank 2"] --> R3["rank 3"] --> R0
```

| | Steps | Each rank sends |
|---|---|---|
| reduce-scatter: receive a chunk, **add** it | N − 1 | (N − 1)/N of the tensor |
| all-gather: receive a chunk, **copy** it | N − 1 | (N − 1)/N of the tensor |
| all-reduce | 2(N − 1) | 2(N − 1)/N: always less than twice the tensor |

It equals `dist.all_reduce` exactly (float64) on 2, 3 and 4 ranks, including tensors that do not divide evenly.

**On one laptop the ring is not faster** (*measured*, CPU, gloo, median of 3 runs):

![Time of three all-reduces against tensor size](docs/figures/ring_cost.png)

| 64 MiB tensor | 2 ranks | 3 ranks | 4 ranks |
|---|---|---|---|
| ring (this repository) | 170 ms | 189 ms | 235 ms |
| `dist.reduce` + `dist.broadcast` | 107 ms | 137 ms | 181 ms |
| `dist.all_reduce` (gloo) | 57 ms | 88 ms | 126 ms |

- A ring spreads traffic evenly over the links between machines. Here all ranks share one memory, so there are no
  separate links to balance.
- Part of the cost is the implementation: every step allocates a new receive buffer. When the allocator is told to
  reuse memory, the 64 MiB ring on 2 ranks drops from 170 to 79 ms
  ([result](results/collectives/ring_cost_2ranks_reused_memory.json)).

Source: [`results/collectives/`](results/collectives/).

## Data parallelism

### How it works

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

### Findings

The numbers in this section are *measured* on a laptop CPU (AMD Ryzen 5 7430U), gloo backend, one compute thread per rank, torch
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

## Fine-tuning an LLM on 2 GPUs

The same fine-tuning was run twice on one machine: on 1 GPU with a released single-process script, and on 2 GPUs with
the `DataParallelBucket` of this repository. The task is generative recommendation: Qwen2.5-0.5B learns to generate the
code of the next item a user will interact with. Data, recipe and single-process code come from the author's
[generative-recsys](https://github.com/ulukbek-attokurov/generative-recsys) (v0.1.0), which follows
[MiniOneRec](https://github.com/AkaliKong/MiniOneRec).

### Result

*Measured* on 2 × RTX 4090 (NCCL), one run each:

| | 1 GPU | 2 GPUs | |
|---|---|---|---|
| One epoch (78 steps and 2 validations) | 9.0 min | **4.7 min** | 1.92× |
| Whole training (429 steps, both stopped early there) | 49.6 min | **25.9 min** | 1.92× |
| One optimizer step (1,024 examples) | 6.72 s | 3.51 s | 1.92× |
| Best validation loss (step 312 in both) | 1.5296 | 1.5313 | |
| Peak memory per GPU | 14.9 GiB | 15.8 GiB | +0.9 GiB |

| Test set, 4,533 users | HR@1 | HR@3 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
|---|---|---|---|---|---|---|
| 1 GPU | 0.0567 | 0.0818 | 0.0997 | 0.1328 | 0.0789 | 0.0895 |
| 2 GPUs | 0.0563 | 0.0838 | 0.1008 | 0.1332 | 0.0791 | 0.0895 |

- **The speedup is 96 % of the ideal 2×.** Gradients are synchronized once per optimizer step, after 32 micro-batches
  of computation on each GPU, so communication is a small part of the step.
- **The quality is the same within noise.** HR@10 differs by 0.0004; one binomial standard error is about 0.005
  (*estimate*). Two runs cannot rule out a smaller difference.
- **The runs agree exactly at first, then drift slightly.** The first two training losses are identical in every
  digit. After that, the weights are rounded to bf16 with gradients that were summed in a different order. The
  single-process script shows the same kind of drift against its own earlier run with the same seed
  ([first loss difference at step 3](https://github.com/ulukbek-attokurov/generative-recsys/blob/v0.1.0/results/sft/ours/rows.jsonl)).
- **Data parallelism saves time, not memory.** Each GPU holds the whole model and optimizer, plus the gradient buckets.

Sources: [`results/sft/single/`](results/sft/single/), [`results/sft/dp_2gpu/`](results/sft/dp_2gpu/) (per-step logs,
configuration, test metrics) and [`environment.txt`](results/sft/environment.txt).

### What the training step has to get right

```mermaid
flowchart LR
    A["64 micro-batches<br/>of one step"] -->|"every 2nd"| B["this rank's 32"]
    B --> C["count trained tokens<br/>all-reduce: global count"]
    C --> D["forward + backward × 32<br/>loss ÷ global count × N"]
    D -->|"last micro-batch"| E["buckets<br/>all-reduce gradients"]
    E --> F["clip → AdamW step"]
```

In fine-tuning only the answer tokens are trained, so ranks train on different numbers of tokens. The loss must be
divided by the **global** token count, not averaged per rank. Three plausible mistakes, on a tiny Qwen2 with 5
micro-batches per step after 4 AdamW steps (*measured*, CPU, 2 ranks):

| Variant | max \|w − w_ref\| | max gradient-norm error |
|---|---|---|
| correct | 1.9e-7 | 7e-8 |
| each rank divides by its own token count | 3.6e-3 | 10 % |
| gradients clipped before they are synchronized | 3.3e-4 | 67 % |
| loss not scaled by N, so gradients are N times too small | **1.1e-7** | **50 %** |

The last mistake is invisible in the weights here: gradient clipping and AdamW both cancel a constant factor. Comparing
gradient norms reveals it. Source: [`correctness_2ranks.json`](results/sft/correctness_2ranks.json),
[`correctness_4ranks.json`](results/sft/correctness_4ranks.json).

### Reproduce

On a Linux machine with two 24 GB GPUs. The reported runs, with evaluation, took about 1.5 hours:

```bash
bash scripts/run_gpu_comparison.sh setup
bash scripts/run_gpu_comparison.sh smoke   # 3 steps of both: the losses must agree
bash scripts/run_gpu_comparison.sh all
```

The reported runs used the same training code from a private development repository, before it was moved into this
package. This script is adapted from the one used there and has not been run end to end in this form.

## Limitations

- **One GPU setup.** The GPU result is one run per configuration, on one machine with 2 GPUs, for one model and one
  dataset. It says nothing about more GPUs or several machines.
- **The other timings are CPU timings.** gloo on one laptop shares cores and memory bandwidth between compute and communication. On GPUs,
  NCCL runs communication on its own stream and links, so overlap and bucket sizes behave differently. They use
  one compute thread per rank. The variants (naive, overlap, buckets) were not compared on GPUs.
- **Toy models on CPU.** Correctness is checked on a 433-parameter MLP and a 90,688-parameter Qwen2; CPU step times use
  stacks of `Linear` layers.
- **Every rank needs work in every step.** `shard_micro_batches` raises an error when a step, such as a short last one
  of an epoch, has fewer micro-batches than ranks.
- **Buckets copy gradients.** One extra copy of all gradients in memory, plus the copy time of finding 4.
- **Every parameter must receive a gradient.** A bucket with an unused parameter never fills, so its all-reduce never
  launches and `finish_gradient_synchronization` fails. PyTorch DDP handles this with `find_unused_parameters`.
- **One process group**, no gradient compression.

## Layout

| Path | What it is |
|---|---|
| `src/distributed_llm_training/collectives/` | `ring.py`: reduce-scatter, all-gather and all-reduce around a ring |
| `src/distributed_llm_training/data_parallel/` | `naive.py`, `overlap.py`, `bucket.py`: the data-parallel wrappers |
| `src/distributed_llm_training/sft/` | `step.py`: the data-parallel fine-tuning step; `single_process.py`: its reference; `toy.py`: the CPU check problem |
| `scripts/` | `train_sft_dp.py`: the multi-GPU training command; `run_gpu_comparison.sh`: the whole 2-GPU comparison |
| `src/distributed_llm_training/toy.py` | the small regression problem, its single-process reference and the training loop |
| `src/distributed_llm_training/tracing.py` | per-rank timeline: all-reduce start and completion times |
| `src/distributed_llm_training/experiments/` | the experiments behind the findings, and the figures |
| `tests/` | ring at 2, 3 and 4 ranks; buckets, data-parallel variants and fine-tuning step against one process; mistake detection |
| `results/` | result files of every experiment |

## Roadmap

v0.3 ZeRO-1, 2, 3 · v0.4 where a transformer's memory goes · v0.5 tensor and sequence parallelism · v0.6 context
parallelism · v0.7 pipeline parallelism · v0.8 expert parallelism · v0.9 combining them and choosing a configuration ·
v0.10 kernels and mixed precision · v1.0 distributed profiling.

## References

- Hugging Face, [*The Ultra-Scale Playbook: Training LLMs on GPU Clusters*](https://huggingface.co/spaces/nanotron/ultrascale-playbook), 2025.
- [picotron](https://github.com/huggingface/picotron) (Apache-2.0) and
  [picotron_tutorial](https://github.com/huggingface/picotron_tutorial): read as references, no code copied.
- [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) (Apache-2.0): data, training recipe and evaluation scripts of
  the fine-tuning task, downloaded and not included here.
- PyTorch `DistributedDataParallel` (`torch/nn/parallel/distributed.py`): bucketing in reverse parameter order,
  `gradient_as_bucket_view`, `find_unused_parameters`.

## How this was made

The author wrote the core distributed logic by hand: the ring all-reduce; the asynchronous all-reduce hooks, the wait
and averaging, the automatic wait at the end of backward, and the bucketing; and the data-parallel fine-tuning step
(sharding, global token count, loss scaling and synchronization, order of the update). An AI coding assistant (Claude)
guided this work step by step and wrote the baselines, the GPU training script, the tests, the experiments, the
tracing, the figures and the documentation, and ran the GPU comparison. The author reviewed the work.

## License

MIT, see [LICENSE](LICENSE).
