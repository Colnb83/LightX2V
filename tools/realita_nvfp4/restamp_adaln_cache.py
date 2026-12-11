"""Re-key an H3 AdaLN cache to a quantized DiT file so it loads with adaln_cache_identity="quantized_ckpt".

The tables are unchanged (AdaLN weights are never quantized; they come from the bf16 build). Only the manifest's
checkpoint identity and the folder fingerprint change. Usage: restamp_adaln_cache.py <cache dir> <dit file> <out root>
"""
import hashlib, json, os, shutil, sys
from pathlib import Path

old, dit, root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
spec = json.loads((old / "manifest.json").read_text())
spec["checkpoint"] = [{"name": dit.name, "size": os.stat(dit).st_size}]
plan_name = old.name.rsplit("_", 1)[0]
fp = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
new = root / old.parent.name / f"{plan_name}_{fp}"
new.mkdir(parents=True, exist_ok=True)
shutil.copy2(old / "adaln_cache.safetensors", new / "adaln_cache.safetensors")
(new / "manifest.json").write_text(json.dumps(spec, indent=2, sort_keys=True))
print(new)
