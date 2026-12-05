.PHONY: check lint test fmt results correctness comm-granularity step-time copy-cost timeline figures

# Every distributed run: CPU processes on the gloo backend, one compute thread per rank.
TORCHRUN = OMP_NUM_THREADS=1 uv run torchrun --standalone
OUT = results/data_parallel

check: lint test   ## run before every commit

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

fmt:
	uv run ruff format .
	uv run ruff check --fix .

results: correctness comm-granularity step-time copy-cost timeline figures   ## everything behind the README (≈ 15 min)

correctness:   ## every variant vs the single-process reference, 2 and 4 ranks (≈ 30 s)
	$(TORCHRUN) --nproc-per-node 2 -m distributed_llm_training.experiments.correctness --out $(OUT)
	$(TORCHRUN) --nproc-per-node 4 -m distributed_llm_training.experiments.correctness --out $(OUT)

comm-granularity:   ## cost of one all-reduce call, 3 runs (≈ 2 min)
	for i in 1 2 3; do $(TORCHRUN) --nproc-per-node 2 -m distributed_llm_training.experiments.comm_granularity \
		--out $(OUT)/comm_granularity_run$$i.json; done

step-time:   ## step time per variant, two models, 3 runs each (≈ 10 min)
	for m in wide deep; do for i in 1 2 3; do $(TORCHRUN) --nproc-per-node 2 \
		-m distributed_llm_training.experiments.step_time --model $$m --out $(OUT)/step_time_$${m}_run$$i.json; done; done

copy-cost:   ## bucket buffer copies alone, no communication (≈ 5 s)
	uv run python -m distributed_llm_training.experiments.copy_cost

timeline:   ## one traced step per variant (≈ 20 s)
	$(TORCHRUN) --nproc-per-node 2 -m distributed_llm_training.experiments.timeline --out $(OUT)/timeline.json

figures:   ## plots from the result files
	uv run python -m distributed_llm_training.experiments.figures
