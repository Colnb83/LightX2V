"""NVFP4 x NVFP4 linear through comfy-kitchen's prebuilt Blackwell kernels (local addition, scheme "nvfp4-ck").

Checkpoint per layer (from tools/quantize_realita_nvfp4.py):
  {name}.weight         uint8 [N, K/2]   E2M1 codes, kitchen nibble order (hi_first)
  {name}.weight_scale   float8_e4m3fn    kitchen block scales (one per 16 inputs, swizzled layout)
  {name}.weight_global  float32 [1]      per-tensor scale
Activations are quantized per call with a dynamic per-tensor scale amax / (6 * 448): no calibration.
"""

import math

import torch

from lightx2v.utils.registry_factory import MM_WEIGHT_REGISTER

from .mm_weight import MMWeightQuantTemplate

try:
    import comfy_kitchen as ck
except ImportError:
    ck = None

FP4_MAX_X_E4M3_MAX = 6.0 * 448.0


@MM_WEIGHT_REGISTER("nvfp4-ck")
class MMWeightNVFP4Kitchen(MMWeightQuantTemplate):
    def __init__(self, weight_name, bias_name, *args, **kwargs):
        super().__init__(weight_name, bias_name, *args, **kwargs)
        self.weight_need_transpose = False
        self.weight_global_name = self.weight_name.removesuffix(".weight") + ".weight_global"
        self.load_func = self.load_quantized
        self._update_base_attrs()

    def _update_base_attrs(self):
        super()._update_base_attrs()
        if hasattr(self, "weight_global_name"):
            self.base_attrs.insert(2, (self.weight_global_name, "weight_global", False))

    def load_quantized(self, weight_dict):
        # Same as the template, but for every attr in base_attrs (the template only knows weight/scale/bias).
        from lightx2v.common.ops.utils import create_cpu_buffers, create_cuda_buffers, create_default_tensors

        attrs = [a for _, a, _ in self.base_attrs]
        if not self.create_cuda_buffer and not self.create_cpu_buffer and not self.lazy_load:
            device_tensors, pin_tensors = create_default_tensors(self.base_attrs, weight_dict)
            for a in attrs:
                setattr(self, a, device_tensors.get(a))
                setattr(self, f"pin_{a}", pin_tensors.get(a))
        elif self.create_cuda_buffer:
            result = create_cuda_buffers(self.base_attrs, weight_dict, self.lazy_load, self.lazy_load_file)
            for a in attrs:
                setattr(self, f"{a}_cuda_buffer", result.get(a))
        else:
            result = create_cpu_buffers(self.base_attrs, self.lazy_load_file)
            for a in attrs:
                setattr(self, f"pin_{a}", result.get(a))
                setattr(self, a, None)

    def _wg(self):
        # the loader may cast fp32 tensors to the run dtype; the stored value is exact in fp32 only
        if self.weight_global.dtype != torch.float32:
            self.weight_global = self.weight_global.float()
        return self.weight_global

    def quantize_input(self, input_tensor):
        """Quantize an activation once so several projections of the same input (Q/K/V) can share it."""
        x = input_tensor.reshape(-1, input_tensor.shape[-1])
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        x_global = torch.linalg.vector_norm(x, float("inf"), dtype=torch.float32).clamp(min=1e-12).reshape(1) / FP4_MAX_X_E4M3_MAX  # one reduction, no abs copy
        xq, x_scale = ck.quantize_nvfp4(x, x_global, pad_16x=x.shape[0] % 16 != 0)
        return xq, x_scale, x_global, input_tensor.shape

    def project(self, xq, x_scale, x_global, shape):
        out = ck.scaled_mm_nvfp4(xq, self.weight, x_global, self._wg(), x_scale, self.weight_scale,
                                 bias=self._get_actual_bias(), out_dtype=self.infer_dtype)
        return out[: math.prod(shape[:-1])].reshape(*shape[:-1], out.shape[-1])

    def apply(self, input_tensor):
        if self.has_lora_branch:
            return self.add_lora(self.project(*self.quantize_input(input_tensor)), input_tensor)
        return self.project(*self.quantize_input(input_tensor))
