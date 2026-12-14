"""Fine-tune Qwen2.5-0.5B on semantic IDs with data parallelism: the N-GPU counterpart of `train_sft.py`.

Data, vocabulary, schedule, data order and early stopping come from the released single-process code
(github.com/ulukbek-attokurov/generative-recsys, v0.1.0). Only these parts differ: each optimizer step and each
validation pass is split over the ranks.

    export PYTHONPATH=$PWD/src:$GENREC/src:$GENREC/scripts      # GENREC = a generative-recsys checkout
    torchrun --standalone --nproc-per-node=2 scripts/train_sft_dp.py --base-model <Qwen2.5-0.5B> \
        --data-dir <MiniOneRec>/data/Amazon --output-dir <checkpoint> --report-dir <report>

Writes the same files as `train_sft.py`: the best checkpoint, rows.jsonl (one line per step or validation) and
report.json.
"""

import argparse
import dataclasses
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
import torch.distributed as dist
from genrec.sft.dataset import load_tasks
from genrec.sft.loss import causal_lm_loss
from genrec.sft.train import (
    EarlyStopping,
    FitConfig,
    collate,
    epoch_groups,
    lr_lambda,
    steps_per_epoch,
    to_device,
)
from genrec.sft.vocab import load_sid_tokens, prepare_for_sft
from train_sft import DATA_FILE, load_model, valid_examples

from distributed_llm_training.data_parallel import DataParallelBucket
from distributed_llm_training.sft import dp_train_step, shard_micro_batches, sum_over_ranks

BUCKET_BYTES = 25 * 2**20


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base-model", required=True)
    p.add_argument("--data-dir", type=Path, required=True, help="MiniOneRec's data/Amazon")
    p.add_argument("--category", default="Industrial_and_Scientific")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--report-dir", type=Path, required=True)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--micro-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=64, help="micro-batches per step, over all ranks")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=None, help="cap for short checks")
    p.add_argument("--tiny", action="store_true", help="2-layer random model (CPU dry run)")
    p.add_argument("--limit", type=int, default=None, help="first N train and validation examples")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, examples, pad_id, micro_batch_size, device):
    """Validation loss of the single-process `evaluate`, with the micro-batches split over the ranks.

    Every rank gets the same summed number, so all ranks take the same early-stopping decision.
    """
    model.eval()
    rank, world_size = dist.get_rank(), dist.get_world_size()
    starts = range(0, len(examples), micro_batch_size)
    total = 0.0
    for start in starts[rank::world_size]:
        chunk = examples[start : start + micro_batch_size]
        batch = to_device(collate(chunk, pad_id), device)
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        total += causal_lm_loss(logits, batch["labels"]).item() * len(chunk)
    return sum_over_ranks(total) / len(examples)


def fit(model, train, valid, pad_id, config, device, on_row):
    """`genrec.sft.train.fit` with sharded steps and validation; restores the best weights on rank 0."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    per_epoch = steps_per_epoch(len(train), config.micro_batch_size, config.grad_accum)
    total = config.max_steps or config.epochs * per_epoch
    eval_every = math.ceil(config.eval_fraction * total)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_lambda(s, config.warmup, total))
    stopper = EarlyStopping(config.patience)
    best_state, step = None, 0
    for epoch in range(math.ceil(total / per_epoch)):
        # the same global groups on every rank; each rank keeps its share of every group
        for group in epoch_groups(len(train), config.micro_batch_size, config.grad_accum, config.seed, epoch):
            mine = shard_micro_batches(group, rank, world_size)
            batches = [to_device(collate([train[i] for i in mb], pad_id), device) for mb in mine]
            row = dp_train_step(model, batches, optimizer, scheduler)
            step += 1
            on_row({"step": step, "epoch": epoch, **row})
            stop = step >= total
            if step % eval_every == 0:
                eval_loss = evaluate(model, valid, pad_id, config.micro_batch_size, device)
                on_row({"step": step, "eval_loss": eval_loss})
                is_new_best, out_of_patience = stopper.update(eval_loss)
                stop = stop or out_of_patience
                if is_new_best and rank == 0:
                    state = model.module.state_dict()
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in state.items()}
            if stop:
                if best_state is not None:
                    model.module.load_state_dict(best_state)
                return


def main():
    args = parse_args()
    on_gpu = torch.cuda.is_available()
    if on_gpu:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda" if on_gpu else "cpu")
    dist.init_process_group(backend="nccl" if on_gpu else "gloo")
    rank, world_size = dist.get_rank(), dist.get_world_size()

    torch.manual_seed(args.seed)
    base_model, tokenizer = load_model(args, torch.bfloat16)
    index_json = args.data_dir / f"index/{args.category}.index.json"
    prepare_for_sft(base_model, tokenizer, load_sid_tokens(index_json))
    base_model.to(device)
    model = DataParallelBucket(base_model, cap=BUCKET_BYTES // torch.bfloat16.itemsize)

    data_file = DATA_FILE.format(category=args.category)
    item_json = args.data_dir / f"index/{args.category}.item.json"
    tasks = load_tasks(args.data_dir / "train" / data_file, index_json, item_json, tokenizer, args.max_len)
    train = [example for task in tasks for example in task][: args.limit]
    valid = valid_examples(args.data_dir / "valid" / data_file, tokenizer, args.max_len)[: args.limit]
    config = FitConfig(
        micro_batch_size=args.micro_batch_size,
        grad_accum=args.grad_accum,
        seed=args.seed,
        max_steps=args.max_steps,
    )

    rows = []
    log = None
    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        args.report_dir.mkdir(parents=True, exist_ok=True)
        log = (args.report_dir / "rows.jsonl").open("w")
        print(f"{world_size} ranks, train {len(train)}, valid {len(valid)}, {device}", flush=True)
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    start = time.perf_counter()

    def on_row(row):
        row = {**row, "elapsed_s": round(time.perf_counter() - start, 1)}
        rows.append(row)
        if rank == 0:
            log.write(json.dumps(row) + "\n")
            log.flush()
            if "eval_loss" in row or row["step"] <= 5 or row["step"] % 10 == 0:
                print(row, flush=True)

    fit(model, train, valid, tokenizer.pad_token_id, config, device, on_row)
    if rank == 0:
        base_model.save_pretrained(args.output_dir)
    wall = time.perf_counter() - start

    peak = torch.cuda.max_memory_allocated() / 2**30 if on_gpu else 0.0
    peaks = [None] * world_size
    dist.all_gather_object(peaks, round(peak, 2))
    if rank == 0:
        tokenizer.save_pretrained(args.output_dir)
        evals = [r for r in rows if "eval_loss" in r]
        steps = [r for r in rows if "loss" in r]
        best = min(evals, key=lambda r: r["eval_loss"])
        report = {
            "world_size": world_size,
            "backend": dist.get_backend(),
            "bucket_bytes": BUCKET_BYTES,
            "n_buckets": len(model.buckets),
            "config": dataclasses.asdict(config),
            "n_train": len(train),
            "n_valid": len(valid),
            "steps_per_epoch": steps_per_epoch(len(train), config.micro_batch_size, config.grad_accum),
            "steps_done": len(steps),
            "best_step": best["step"],
            "best_eval_loss": best["eval_loss"],
            "last_train_loss": steps[-1]["loss"],
            "wall_time_s": round(wall, 1),
            "device": torch.cuda.get_device_name() if on_gpu else platform.machine(),
            "peak_vram_gib_per_rank": peaks if on_gpu else None,
            "torch": torch.__version__,
        }
        (args.report_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        log.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
