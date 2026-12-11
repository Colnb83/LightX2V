#!/bin/bash
# Run the self-contained Realita NVFP4 release on two GPUs (Ulysses sequence parallel; CUDA_VISIBLE_DEVICES=0,1).
# Needs LightX2V with the realita-nvfp4 patches: https://github.com/Colnb83/LightX2V/tree/realita-nvfp4
# usage: run_release_2gpu.sh <release dir> <image> <audio> <global.txt> <motions.yaml> <num_frames> <out.mp4> [H W]
#   LIGHTX2V       patched LightX2V checkout (default: ../../LightX2V from the release dir)
#   VENV           Python env to activate (default: $LIGHTX2V/../venv if it exists)
#   VRAM_FRACTION  per-process VRAM cap, protects a display GPU (default 0.8)
set -eo pipefail
ROOT=$(realpath "$1"); shift
LIGHTX2V=$(realpath "${LIGHTX2V:-$ROOT/../../LightX2V}")
VENV=${VENV:-$LIGHTX2V/../venv}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
cfg=$(mktemp --suffix=.json); trap 'rm -f -- "$cfg"' EXIT
sed "s#@ROOT@#$ROOT#g" "$ROOT/refa2v_nvfp4_2gpu.json" > "$cfg"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PLATFORM=cuda DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16 PROFILING_DEBUG_LEVEL=0 PYTHONPATH=$LIGHTX2V
prompt=$(< "$3")
motions=$(python -c 'import json,sys,yaml;print(json.dumps(yaml.safe_load(open(sys.argv[1],encoding="utf-8")),ensure_ascii=False))' "$4")
img=$(realpath "$1"); aud=$(realpath "$2"); out=$(realpath -m "$6")
cd "$LIGHTX2V"
python -m torch.distributed.run --standalone --nproc_per_node=2 "$LIGHTX2V/tools/realita_nvfp4/sp_infer.py" \
  --model_cls minimax_h3_causal --task refa2v --model_path "$ROOT" \
  --config_json "$cfg" --prompt "$prompt" --image_path "$img" --audio_path "$aud" --motions "$motions" \
  --seed 42 --num_frames "$5" --size ${7:-1344} ${8:-768} --save_result_path "$out"
