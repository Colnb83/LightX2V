import torch

from lightx2v.utils import workload_stats

try:
    import sgl_kernel
except ImportError:
    sgl_kernel = None


@torch.library.custom_op("lightx2v::sgl_fp8_per_token_quant", mutates_args=(), device_types="cuda")
def sgl_fp8_per_token_quant(input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    quantized = torch.empty(input_tensor.shape, dtype=torch.float8_e4m3fn, device=input_tensor.device)
    scales = torch.empty((input_tensor.shape[0], 1), dtype=torch.float32, device=input_tensor.device)
    if sgl_kernel is None:  # local fallback (no sgl-kernel build for CUDA 13): same per-token E4M3 scaling in torch
        return torch_fp8_per_token_quant(input_tensor)
    sgl_kernel.sgl_per_token_quant_fp8(input_tensor, quantized, scales)
    return quantized, scales


import triton
import triton.language as tl


@triton.jit
def _fp8_per_token_quant_kernel(x_ptr, q_ptr, s_ptr, K, stride_x, stride_q, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    xr = x_ptr + row * stride_x
    amax = tl.zeros([BLOCK], dtype=tl.float32)
    for k in range(0, K, BLOCK):
        o = k + tl.arange(0, BLOCK)
        amax = tl.maximum(amax, tl.abs(tl.load(xr + o, mask=o < K, other=0.0).to(tl.float32)))
    scale = tl.maximum(tl.max(amax, 0), 1e-12) / 448.0
    tl.store(s_ptr + row, scale)
    for k in range(0, K, BLOCK):
        o = k + tl.arange(0, BLOCK)
        v = tl.load(xr + o, mask=o < K, other=0.0).to(tl.float32) / scale
        v = tl.minimum(tl.maximum(v, -448.0), 448.0)
        tl.store(q_ptr + row * stride_q + o, v.to(tl.float8e4nv), mask=o < K)


def torch_fp8_per_token_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Local fallback (no sgl-kernel build for CUDA 13): per-token E4M3, one Triton pass, no autotune."""
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M, K = x2.shape
    out = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M:
        _fp8_per_token_quant_kernel[(M,)](x2, out, scales, K, x2.stride(0), out.stride(0), BLOCK=min(4096, triton.next_power_of_2(K)), num_warps=8)
    return out.reshape(x.shape), scales


@sgl_fp8_per_token_quant.register_fake
def sgl_fp8_per_token_quant_fake(input_tensor):
    return input_tensor.new_empty(input_tensor.shape, dtype=torch.float8_e4m3fn), input_tensor.new_empty((input_tensor.shape[0], 1), dtype=torch.float32)


def sgl_scaled_mm_meta(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty((mat_a.shape[0], mat_b.shape[1]), dtype=out_dtype, device=mat_a.device)


if sgl_kernel is not None:
    for _name in ("fp8_scaled_mm", "int8_scaled_mm"):
        if hasattr(torch.ops.sgl_kernel, _name):
            _op = getattr(torch.ops.sgl_kernel, _name).default
            if not _op.has_kernel_for_dispatch_key("Meta"):
                torch.library.register_fake(_op, sgl_scaled_mm_meta)


def sgl_fp8_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scales_a: torch.Tensor,
    scales_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if sgl_kernel is None:  # local fallback: torch row-wise scaled FP8 GEMM
        return torch._scaled_mm(mat_a, mat_b, scale_a=scales_a.float(), scale_b=scales_b.float().reshape(1, -1),
                                bias=bias, out_dtype=out_dtype)
    result = sgl_kernel.fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=bias)
    if workload_stats.enabled("gemm"):
        workload_stats.record_uncovered("gemm", "sgl_kernel::fp8_scaled_mm", "Direct call bypassed the common MM base; HF Linear forward statistics are not integrated")
    return result
