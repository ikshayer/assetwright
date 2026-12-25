"""FlashAttention's entry points on top of PyTorch's own attention."""
import torch
from torch.nn.functional import scaled_dot_product_attention


def flash_attn_func(q, k, v):
    return scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v))).transpose(1, 2)


def flash_attn_qkvpacked_func(qkv):
    return flash_attn_func(*qkv.unbind(2))


def flash_attn_kvpacked_func(q, kv):
    return flash_attn_func(q, *kv.unbind(2))


def flash_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None):
    a, b = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    if set(torch.diff(cu_seqlens_q).tolist()) == {a[1]} and set(torch.diff(cu_seqlens_k).tolist()) == {b[1]}:
        n = len(a) - 1  # equal lengths, so one batch
        return flash_attn_func(*(t.reshape(n, -1, *t.shape[1:]) for t in (q, k, v))).flatten(0, 1)
    return torch.cat([flash_attn_func(q[None, a[i]:a[i + 1]], k[None, b[i]:b[i + 1]], v[None, b[i]:b[i + 1]])[0]
                      for i in range(len(a) - 1)])


def flash_attn_varlen_qkvpacked_func(qkv, cu_seqlens, max_seqlen=None):
    return flash_attn_varlen_func(*qkv.unbind(1), cu_seqlens, cu_seqlens)


def flash_attn_varlen_kvpacked_func(q, kv, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None, max_seqlen_k=None):
    return flash_attn_varlen_func(q, *kv.unbind(1), cu_seqlens_q, cu_seqlens_k)
