#!/usr/bin/env bash
# The GPU comparison of this repository, on a Linux machine with 2 GPUs (24 GB each): the same fine-tuning on
# 1 GPU (the released single-process script) and on 2 GPUs (data parallelism), then MiniOneRec's unmodified
# evaluation of both checkpoints.
#
#   bash scripts/run_gpu_comparison.sh setup    code, data, Python environment and base model
#   bash scripts/run_gpu_comparison.sh smoke    3 steps of both: the losses must agree
#   bash scripts/run_gpu_comparison.sh all      train on 1 GPU, train on 2 GPUs, evaluate both, score
#
# WORK (default: ./gpu_work) holds everything this script downloads and writes.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-$REPO/gpu_work}
GENREC=$WORK/generative-recsys
UPSTREAM=$GENREC/third_party/MiniOneRec
PY=$WORK/venv/bin/python
BASE=$WORK/checkpoints/base
RESULTS=$WORK/results
CATEGORY=Industrial_and_Scientific
DATA=${CATEGORY}_5_2016-10-2018-11
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$REPO/src:$GENREC/src:$GENREC/scripts

setup() {
  mkdir -p "$WORK"
  [[ -d $GENREC ]] || git clone -q --branch v0.1.0 https://github.com/ulukbek-attokurov/generative-recsys "$GENREC"
  [[ -d $UPSTREAM ]] || make -C "$GENREC" upstream
  [[ -x $PY ]] || uv venv -q --python 3.11 "$WORK/venv"
  uv pip install -q --python "$PY" -r "$GENREC/requirements-gpu.txt" \
    --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
  "$PY" -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B', \
revision='060db6499f32faf8b98477b0a26969ef7d8b9987', local_dir='$BASE', \
allow_patterns=['*.json', '*.safetensors', 'merges.txt', 'vocab.json'])"
}

single() {  # $1 = run name, rest = extra arguments
  local name=$1; shift
  CUDA_VISIBLE_DEVICES=0 "$PY" "$GENREC/scripts/train_sft.py" --base-model "$BASE" \
    --output-dir "$WORK/checkpoints/$name" --report-dir "$RESULTS/$name" "$@"
}

data_parallel() {
  local name=$1; shift
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 "$REPO/scripts/train_sft_dp.py" \
    --base-model "$BASE" --data-dir "$UPSTREAM/data/Amazon" \
    --output-dir "$WORK/checkpoints/$name" --report-dir "$RESULTS/$name" "$@"
}

evaluate() {  # $1 = run name, $2 = GPU
  (
    cd "$UPSTREAM"
    CUDA_VISIBLE_DEVICES=$2 "$PY" evaluate.py --base_model "$WORK/checkpoints/$1" \
      --info_file "data/Amazon/info/$DATA.txt" --category "$CATEGORY" \
      --test_data_path "data/Amazon/test/$DATA.csv" --result_json_data "$RESULTS/$1/pred.json" \
      --batch_size 4 --num_beams 50 --max_new_tokens 256 --length_penalty 0.0
    "$PY" calc.py --path "$RESULTS/$1/pred.json" --item_path "data/Amazon/info/$DATA.txt" \
      | tee "$RESULTS/$1/metrics.txt"
  )
}

case "${1:-}" in
  setup) setup ;;
  smoke) single smoke_single --max-steps 3 && data_parallel smoke_dp --max-steps 3 ;;
  all)
    single single
    data_parallel dp_2gpu
    evaluate single 0 & first=$!
    evaluate dp_2gpu 1 & second=$!
    wait $first && wait $second
    ;;
  *) sed -n '2,10p' "$0" >&2; exit 1 ;;
esac
