"""usage: assemble_release.py <work dir> <out dir> <nvfp4 text encoder file>
<work dir> holds official/ (the bf16 lightx2v/SenseNova-Realita-V1.0 download), ckpt-fp8/ (the FP8 release, for its VAE
file) and ckpt-nvfp4/ (realita_dit_nvfp4.safetensors and adaln_cache/ from the other tools).

Assemble the self-contained Realita NVFP4 folder (hardlinks, no extra disk). It runs with LightX2V using
model_path=<release> and needs nothing from the bf16 or FP8 releases.

  transformer_realita/config.json + realita_dit_nvfp4.safetensors   NVFP4 DiT (no adaln_proj: cache below)
  adaln_cache/                                                      AdaLN tables, keyed to the NVFP4 DiT file
  text_encoder/realita_text_encoder_nvfp4.safetensors               NVFP4 Qwen3-VL prefix (layers 0-49)
  text_encoder/vision.safetensors + index                           bf16 vision tower only
  vae/realita_video_vae_fp8.safetensors                             video VAE (as released, FP8 linears)
  audio_vae, tokenizer, processor, schedulers, configs              copied unchanged
"""
import json, os, shutil, sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

R = Path(sys.argv[1]); O = R / "official"; HERE = Path(__file__).resolve().parent; out = Path(sys.argv[2]); te = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): dst.unlink()
    os.link(src, dst)
for d in ("audio_scheduler", "audio_vae", "processor", "tokenizer", "scheduler"):
    for f in (O / d).iterdir(): link(f, out / d / f.name)
for f in ("modular_model_index.json", "README.md"):
    if (O / f).exists(): link(O / f, out / f)
link(O / "vae/config.json", out / "vae/config.json")
link(R / "ckpt-fp8/realita_video_vae_fp8.safetensors", out / "vae/realita_video_vae_fp8.safetensors")
link(O / "transformer_realita/config.json", out / "transformer_realita/config.json")
link(R / "ckpt-nvfp4/realita_dit_nvfp4.safetensors", out / "transformer_realita/realita_dit_nvfp4.safetensors")
if (out / "adaln_cache").exists(): shutil.rmtree(out / "adaln_cache")
shutil.copytree(R / "ckpt-nvfp4/adaln_cache", out / "adaln_cache", copy_function=os.link)
T = O / "text_encoder"
for f in T.iterdir():
    if f.suffix != ".safetensors" and f.name != "model.safetensors.index.json": link(f, out / "text_encoder" / f.name)
wm = json.loads((T / "model.safetensors.index.json").read_text())["weight_map"]
vis = {k: v for k, v in wm.items() if k.startswith("model.visual.")}
state = {}
for shard in set(vis.values()):
    with safe_open(str(T / shard), "pt") as f:
        for k in (k for k, v in vis.items() if v == shard): state[k] = f.get_tensor(k)
save_file(state, str(out / "text_encoder/vision.safetensors"), metadata={"format": "pt"})
(out / "text_encoder/model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"note": "vision tower only; the language model is realita_text_encoder_nvfp4.safetensors"},
     "weight_map": {k: "vision.safetensors" for k in sorted(state)}}, indent=1))
link(te, out / "text_encoder/realita_text_encoder_nvfp4.safetensors")
shutil.copy(HERE / "release_refa2v_nvfp4.json", out / "refa2v_nvfp4.json")
shutil.copy(HERE / "run_release.sh", out / "run_release.sh")
shutil.copy(HERE / "release_refa2v_nvfp4_2gpu.json", out / "refa2v_nvfp4_2gpu.json")
shutil.copy(HERE / "run_release_2gpu.sh", out / "run_release_2gpu.sh")
print(f"{len(state)} vision tensors; release at {out}")
