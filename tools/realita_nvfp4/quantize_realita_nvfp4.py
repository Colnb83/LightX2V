"""Build a self-contained NVFP4 Realita checkpoint (scheme "nvfp4-ck") from the bf16 release.

The official FP8 file is the template: every layer it quantizes is quantized here instead, from bf16, and every
other tensor it holds is copied unchanged from bf16. Works for the DiT and for the text-encoder prefix.
For the DiT, adaln_proj layers are left out: minimax_h3_causal always runs from the AdaLN cache and never loads them.
Usage: quantize_realita_nvfp4.py <bf16 dir> <fp8 template file> <out file>
"""
import json, sys, torch, comfy_kitchen as ck
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

src, fp8, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
idx = json.loads(next(src.glob("*.safetensors.index.json")).read_text())["weight_map"]
with safe_open(fp8, "pt") as f:
    keys = list(f.keys())
quant = {k[:-len("_scale")] for k in keys if k.endswith(".weight_scale")}
skip = lambda k: ".adaln_proj." in k
handles = {}
def get(k):
    fn = idx[k]
    if fn not in handles: handles[fn] = safe_open(str(src / fn), "pt", device="cpu")
    return handles[fn].get_tensor(k)
res, nq = {}, 0
for k in keys:
    if k.endswith(".weight_scale") or skip(k): continue
    w = get(k)
    if k in quant:
        w = w.to("cuda", torch.bfloat16)
        g = (w.abs().amax().float().clamp(min=1e-12) / (6.0 * 448.0)).reshape(1)
        q, s = ck.quantize_nvfp4(w, g)
        err = ((ck.dequantize_nvfp4(q, g, s, torch.float32)[:w.shape[0], :w.shape[1]] - w.float()).norm() / w.float().norm()).item()
        if err > 0.2: raise SystemExit(f"{k}: rel err {err:.3f}")
        res[k], res[k + "_scale"], res[k[:-len(".weight")] + ".weight_global"] = q.cpu(), s.cpu(), g.cpu()
        nq += 1
    else:
        res[k] = w.contiguous()
save_file(res, out, metadata={"format": "pt", "quantization_profile": "h3-nvfp4-ck", "nvfp4_layers": str(nq)})
print(f"{nq} NVFP4 layers, {len(res)} tensors -> {out}")
