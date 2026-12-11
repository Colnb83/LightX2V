"""Comfy Kitchen int8 attention (what ComfyUI's --use-ck-attention uses). Local addition for Blackwell (sm_120)."""
import os
import torch

_SEEN = set()
import torch.nn.functional as F

from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

from .template import AttnWeightTemplate

try:
    import comfy_kitchen
except ImportError:
    comfy_kitchen = None


@ATTN_WEIGHT_REGISTER("ck_int8_attn")
class CKInt8AttnWeight(AttnWeightTemplate):
    def __init__(self):
        self.config = {}

    def apply(self, q, k, v, drop_rate=0, attn_mask=None, causal=False, cu_seqlens_q=None, cu_seqlens_kv=None,
              max_seqlen_q=None, max_seqlen_kv=None, **kwargs):
        if q.ndim == 3:
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # -> (B, H, S, D)
        if os.environ.get("CK_ATTN_LOG"):
            key = (tuple(q.shape), tuple(k.shape), str(q.dtype), None if attn_mask is None else (tuple(attn_mask.shape), str(attn_mask.dtype)), causal)
            if key not in _SEEN:
                _SEEN.add(key)
                with open(os.environ["CK_ATTN_LOG"], "a") as f:
                    f.write(repr(key) + "\n")
        if causal or q.shape[1] != k.shape[1] or q.dtype == torch.float32:
            if attn_mask is not None and attn_mask.dtype != torch.bool:
                attn_mask = attn_mask.to(q.dtype)
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=causal, enable_gqa=q.shape[1] != k.shape[1])
        else:
            if attn_mask is not None:
                attn_mask = attn_mask.unsqueeze(0) if attn_mask.ndim == 2 else attn_mask
                attn_mask = attn_mask.unsqueeze(1) if attn_mask.ndim == 3 else attn_mask
            x = comfy_kitchen.int8_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2)
        b, s, a, d = x.shape
        return x.reshape(b, s, -1).squeeze(0)
