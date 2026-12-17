"""EdgeIn 子进程入口：安装 sm<8 的 math SDPA 回退后启动 EdgeIn 服务。

不修改外部源码：只在当前子进程里替换 edgeinstant.runtime.cuda_execution.attention。
"""

from __future__ import annotations


def attention_with_fallback(original, torch_module):
    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *,
                  scale=None, enable_gqa=False):
        if query.is_cuda and torch_module.cuda.get_device_capability(query.device)[0] < 8:
            bias = attn_mask
            if bias is not None and bias.dtype == torch_module.bool:
                bias = query.new_zeros(bias.shape).masked_fill_(~bias, -torch_module.inf)
            return torch_module.ops.aten._scaled_dot_product_attention_math(
                query, key, value, bias, dropout_p, is_causal, scale=scale,
                enable_gqa=enable_gqa)[0]
        return original(query, key, value, attn_mask, dropout_p, is_causal,
                        scale=scale, enable_gqa=enable_gqa)
    return attention


def install_sm75_fallback() -> None:
    import torch
    from edgeinstant.runtime import cuda_execution

    cuda_execution.attention = attention_with_fallback(cuda_execution.attention, torch)


def main() -> None:
    install_sm75_fallback()
    from edgeinstant.server.app import main as server_main

    server_main()


if __name__ == "__main__":
    main()
