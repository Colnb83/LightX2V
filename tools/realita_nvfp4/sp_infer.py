"""Launch lightx2v.infer under torchrun with a per-process VRAM cap, so a rank on the display GPU cannot starve it.
VRAM_FRACTION (default 0.8) caps PyTorch's allocator on this rank's device."""
import os, runpy, sys, torch
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("VRAM_FRACTION", "0.8")), int(os.environ.get("LOCAL_RANK", 0)))
sys.argv = ["lightx2v.infer"] + sys.argv[1:]
runpy.run_module("lightx2v.infer", run_name="__main__")
