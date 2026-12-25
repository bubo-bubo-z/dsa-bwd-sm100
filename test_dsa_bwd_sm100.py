"""Basic correctness test for the repo's DSA SM100 backward kernel.

Compiles ``FlashAttentionDSABackwardSm100`` from this directory (not the copy
installed with cudnn-frontend) and checks dQ / dKV / dSink against a PyTorch
fp32 autograd reference of sparse MQA attention with K=V and an attention sink.

Run:  python test_dsa_bwd_sm100.py            (or: pytest -q test_dsa_bwd_sm100.py)
"""

import importlib.util
import math
import os
import sys

import torch

import cutlass
import cutlass.cute as cute
from cudnn.deepseek_sparse_attention.utils.compiler import compile_options
from cudnn.deepseek_sparse_attention.utils.runtime import resolve_stream
from cudnn.deepseek_sparse_attention.utils.tensor_conversion import to_cute_tensor

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG = "dsa_bwd_sm100_local"


def _load_kernel_cls():
    """Import the kernel as a package so its relative imports resolve (the dir name has a hyphen)."""
    if _PKG not in sys.modules:
        spec = importlib.util.spec_from_file_location(_PKG, os.path.join(_HERE, "__init__.py"), submodule_search_locations=[_HERE])
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PKG] = module
        spec.loader.exec_module(module)
    return importlib.import_module(f"{_PKG}.dsa_bwd_sm100").FlashAttentionDSABackwardSm100


def _gpu_arch():
    major, minor = torch.cuda.get_device_capability()
    return {(10, 0): "sm_100a", (10, 3): "sm_103a", (10, 7): "sm_107a"}[(major, minor)]


def _reference(q, kv, attn_sink, topk_idxs, dout, softmax_scale, head_dim_v):
    """FP32 forward with autograd; returns out, lse (sink excluded), dq, dkv, d_sink."""
    q = q.float().requires_grad_()
    kv = kv.float().requires_grad_()
    sink = attn_sink.clone().requires_grad_()
    valid = topk_idxs >= 0
    k = kv[topk_idxs.clamp(min=0).long()]  # (S_q, topk, D)
    s = torch.einsum("qhd,qkd->qhk", q, k) * softmax_scale
    s = s.masked_fill(~valid[:, None, :], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)  # (S_q, H), FlashMLA KV-only LSE
    lse_with_sink = torch.logaddexp(lse, sink[None, :])
    p = torch.exp(s - lse_with_sink[..., None])
    out = torch.einsum("qhk,qkd->qhd", p, k[..., :head_dim_v])
    out.backward(dout.float())
    return out.detach(), lse.detach(), q.grad, kv.grad, sink.grad


def _run_kernel(q, kv, out, dout, lse, attn_sink, topk_idxs, softmax_scale):
    kernel_cls = _load_kernel_cls()
    total_s_q, num_heads, head_dim = q.shape
    total_s_kv = kv.shape[0]
    head_dim_v = out.shape[-1]
    max_topk = topk_idxs.shape[1]
    block_tile = 64

    dq = torch.empty_like(q)
    dkv = torch.empty_like(kv)
    d_sink = torch.zeros_like(attn_sink)  # non-deterministic sum_dSink accumulates with atomics
    ws_lse_odo = torch.zeros(kernel_cls._get_workspace_size_LSE_OdO(total_s_q, head_dim, num_heads, 1, cutlass.Float32), dtype=torch.uint8, device=q.device)
    ws_dkv = torch.zeros(kernel_cls._get_workspace_size_dKV(total_s_kv, head_dim, 1, cutlass.Float32), dtype=torch.uint8, device=q.device)

    problem_shape = (total_s_q, total_s_kv, head_dim, (num_heads, 1))
    stream = resolve_stream(None)
    kernel = kernel_cls(
        element_dtype=cutlass.BFloat16,
        head_dim=head_dim,
        head_dim_v=head_dim_v,
        block_tile=block_tile,
        max_topk=max_topk,
    )
    compiled = cute.compile(
        kernel,
        problem_shape,
        to_cute_tensor(q, divisibility=head_dim),
        to_cute_tensor(kv, divisibility=head_dim),
        to_cute_tensor(out, divisibility=head_dim_v),
        to_cute_tensor(dout, divisibility=head_dim_v),
        to_cute_tensor(lse, assumed_align=8),
        to_cute_tensor(attn_sink),
        to_cute_tensor(topk_idxs),
        None,
        to_cute_tensor(dq, divisibility=head_dim),
        to_cute_tensor(dkv, divisibility=head_dim),
        to_cute_tensor(d_sink),
        to_cute_tensor(ws_lse_odo, fully_dynamic=True),
        to_cute_tensor(ws_dkv, fully_dynamic=True),
        softmax_scale,
        stream,
        options=compile_options(gpu_arch=_gpu_arch()),
    )
    compiled(problem_shape, q, kv, out, dout, lse, attn_sink, topk_idxs, None, dq, dkv, d_sink, ws_lse_odo, ws_dkv, softmax_scale, stream)
    torch.cuda.synchronize()
    return dq, dkv, d_sink


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


def test_dsa_bwd_sm100(total_s_q=256, total_s_kv=2048, num_heads=64, head_dim=576, head_dim_v=512, topk=256, seed=0):
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10, "requires an SM100-family GPU"
    torch.manual_seed(seed)
    device = "cuda"
    dtype = torch.bfloat16
    softmax_scale = 1.0 / math.sqrt(head_dim)

    q = torch.randn(total_s_q, num_heads, head_dim, device=device, dtype=dtype)
    kv = torch.randn(total_s_kv, head_dim, device=device, dtype=dtype)
    dout = torch.randn(total_s_q, num_heads, head_dim_v, device=device, dtype=dtype)
    attn_sink = torch.randn(num_heads, device=device, dtype=torch.float32)
    # Distinct global KV indices per query; mark the tail of every other row invalid (-1).
    topk_idxs = torch.stack([torch.randperm(total_s_kv, device=device)[:topk] for _ in range(total_s_q)]).to(torch.int32)
    topk_idxs[1::2, topk - 37 :] = -1
    topk_idxs = topk_idxs.contiguous()

    out_ref, lse_ref, dq_ref, dkv_ref, dsink_ref = _reference(q, kv, attn_sink, topk_idxs, dout, softmax_scale, head_dim_v)
    out = out_ref.to(dtype).contiguous()
    lse = lse_ref.contiguous()

    dq, dkv, d_sink = _run_kernel(q, kv, out, dout, lse, attn_sink, topk_idxs, softmax_scale)

    errs = {"dq": _rel_err(dq, dq_ref), "dkv": _rel_err(dkv, dkv_ref), "d_sink": _rel_err(d_sink, dsink_ref)}
    print(f"S_q={total_s_q} S_kv={total_s_kv} H={num_heads} D={head_dim} Dv={head_dim_v} topk={topk}  rel_err: " + ", ".join(f"{k}={v:.3e}" for k, v in errs.items()))
    for name, t in (("dq", dq), ("dkv", dkv), ("d_sink", d_sink)):
        assert torch.isfinite(t).all(), f"{name} has non-finite values"
    for name, err in errs.items():
        assert err < 2e-2, f"{name} relative error {err:.3e} exceeds 2e-2"


if __name__ == "__main__":
    test_dsa_bwd_sm100()
    test_dsa_bwd_sm100(head_dim=512, head_dim_v=512)
    print("PASS")
