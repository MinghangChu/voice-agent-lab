"""Launch EdgeIn server with math-SDPA fallback for pre-Ampere GPUs (sm < 8.0)."""

import torch
import edgeinstant.runtime.cuda_execution as cuda_execution

_orig_attention = cuda_execution.attention


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
    if query.is_cuda and torch.cuda.get_device_capability(query.device)[0] < 8:
        bias = attn_mask
        if bias is not None and bias.dtype == torch.bool:
            bias = query.new_zeros(bias.shape).masked_fill_(~bias, -torch.inf)
        return torch.ops.aten._scaled_dot_product_attention_math(
            query, key, value, bias, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa
        )[0]
    return _orig_attention(query, key, value, attn_mask, dropout_p, is_causal, scale=scale, enable_gqa=enable_gqa)


cuda_execution.attention = attention

from edgeinstant.server.app import main

if __name__ == "__main__":
    main()
