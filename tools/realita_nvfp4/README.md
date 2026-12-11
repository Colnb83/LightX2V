# SenseNova-Realita V1.0 in NVFP4 on RTX PRO 6000 Blackwell

This branch of LightX2V runs [SenseNova-Realita V1.0](https://huggingface.co/lightx2v/SenseNova-Realita-V1.0)
(`minimax_h3_causal`, task `refa2v`) from a self-contained NVFP4 release: one or two RTX PRO 6000 Blackwell
(sm_120, 96 GB) cards, with no bf16 or FP8 checkpoint on disk.

Weights: [colinb83/SenseNova-Realita-V1.0-NVFP4](https://huggingface.co/colinb83/SenseNova-Realita-V1.0-NVFP4)
(MiniMax H3 Community License: read it before downloading; it excludes some territories).

## Speed

The 40 s example from the official repo (974 frames, 768x1344, 24 fps, audio-driven):

| Setup | Wall time | Generation |
|---|---|---|
| Official FP8, 1 GPU | 328 s | 3.4 fps |
| NVFP4, 1 GPU | 200 s | 5.35 fps |
| NVFP4, 2 GPUs (sequence parallel) | 133 s | 8.8 fps |

Wall time includes loading and about 20 s of `torch.compile` warm-up. One GPU uses about 95 GB (mostly
allocator cache), so nothing else fits on that card. Two GPUs use about 58 GB and 66 GB.

## What the branch changes

- `nvfp4-ck` matmul scheme (`lightx2v/common/ops/mm/nvfp4_ck.py`): E2M1 weights with E4M3 block scales through
  [comfy-kitchen](https://pypi.org/project/comfy-kitchen/)'s Blackwell kernels, dynamic per-tensor activation scale.
  Used for the DiT and the Qwen3-VL text encoder. Q/K/V share one activation quantization.
- `ck_int8_attn` attention (`lightx2v/common/ops/attn/ck_attn.py`): comfy-kitchen INT8 attention (the kernel behind
  ComfyUI's `--use-ck-attention`). It was the fastest on sm_120, ahead of cuDNN, FlashAttention and SageAttention3.
- `sgl_kernel` has no CUDA 13 build, so its FP8 per-token quant falls back to a one-pass Triton kernel and its
  scaled GEMM to `torch._scaled_mm`.
- `adaln_cache_identity: "quantized_ckpt"`: keys the AdaLN cache to the quantized DiT file (name and size), so a
  shipped cache works without the bf16 transformer. The NVFP4 DiT leaves out `adaln_proj` (about 26 GB), which
  `minimax_h3_causal` never loads.
- `nvfp4-ck` is also accepted for the video VAE decoder linears. It is slower than FP8 at those sizes, so the release
  keeps the official FP8 VAE.

## Tools (`tools/realita_nvfp4/`)

| File | Purpose |
|---|---|
| `quantize_realita_nvfp4.py` | Quantize the DiT or the text-encoder prefix to NVFP4 from bf16, using the FP8 release as the layer template |
| `restamp_adaln_cache.py` | Re-key an AdaLN cache built from bf16 to the NVFP4 DiT file |
| `assemble_release.py` | Build the self-contained release folder |
| `run_release.sh`, `run_release_2gpu.sh` | Launchers (also shipped in the release) |
| `sp_infer.py` | torchrun entry with a per-process VRAM cap, to protect a GPU that also drives a display |
| `release_refa2v_nvfp4*.json` | Release configs (`@ROOT@` is replaced by the release path at launch) |

## Running

Python 3.12 venv with torch 2.11 (cu130), this branch installed with `pip install -e .`, `comfy-kitchen`, `triton`
and `torchcodec`. Then:

```bash
export LIGHTX2V=/path/to/this/LightX2V   # default: ../../LightX2V from the release folder
./run_release.sh /path/to/SenseNova-Realita-V1.0-NVFP4 image.png audio.wav global.txt motions.yaml 974 out.mp4
CUDA_VISIBLE_DEVICES=0,1 ./run_release_2gpu.sh /path/to/SenseNova-Realita-V1.0-NVFP4 image.png audio.wav global.txt motions.yaml 974 out.mp4
```

`num_frames` must be 17n+5, and motion cues must sit on 17-frame boundaries. The shipped AdaLN cache covers the
refa2v 4-step schedule at any resolution or length; other tasks need a cache built from the bf16 transformer.

## Licence

Code changes: Apache-2.0, like LightX2V. Model weights: MiniMax H3 Community License (see the Hugging Face repo).
