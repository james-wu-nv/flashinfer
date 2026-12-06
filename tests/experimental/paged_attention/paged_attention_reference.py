"""Reference oracle (and the scratch workspace) for the unified paged-prefill tests.

Pure-torch fp32 implementation of paged batch prefill with bottom-right
causal masking, returning both the output and the contract-form LSE
(base-2, packed ``(total_q_tokens, num_qo_heads)``).  Deliberately written
request-by-request from first principles — slow and obvious beats fast and
kernel-shaped for an oracle.  Padding rows (kv_len 0) get a zero output and
LSE -inf; the library contract leaves them unspecified, so compare live rows.
"""

import math
from typing import Optional, Tuple

import torch

# ``PagedAttention`` runs on a caller-owned scratch workspace.  The tests take
# theirs from here: one buffer per device, reused by every instance (they run
# one at a time), of the size the engines allocate at the upper end.
SCRATCH_WORKSPACE_BYTES = 512 * 1024 * 1024
_scratch_workspaces = {}


def scratch_workspace(device=None, nbytes: int = SCRATCH_WORKSPACE_BYTES):
    """The tests' scratch workspace on ``device`` (default: the current CUDA
    device): a 1-D uint8 buffer of ``nbytes``, allocated once per device and
    size."""
    dev = torch.device(device) if device is not None else torch.device("cuda")
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (dev, nbytes)
    if key not in _scratch_workspaces:
        _scratch_workspaces[key] = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    return _scratch_workspaces[key]


def reference_paged_prefill(
    q: torch.Tensor,  # (total_q, Hq, Dqk) any float dtype
    k_cache: torch.Tensor,  # (pages, Hk, page_size, Dqk) HND / (pages, ps, Hk, D) NHD
    v_cache: torch.Tensor,
    qo_indptr_cpu: torch.Tensor,  # (b+1,) host
    kv_seq_lens_cpu: torch.Tensor,  # (b,) host
    block_tables: torch.Tensor,  # (b, max_pages) device, or None with kv_page_indices
    page_size: int,
    causal: bool,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    kv_layout: str = "HND",
    kv_page_indices: Optional[torch.Tensor] = None,  # flat CSR page ids
    lse_base: str = "2",  # "2" (FlashInfer contract) or "e"
    logits_soft_cap: Optional[float] = None,  # cap * tanh(score / cap), post-scale
    custom_mask: Optional[torch.Tensor] = None,  # flattened per-request bool masks
    sinks: Optional[torch.Tensor] = None,  # (num_qo_heads,) extra softmax logits
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bottom-right causal / sliding-window paged attention with the optional
    feature axes: a logits soft cap applied to the SCALED scores before
    masking, a custom mask (the legacy flattened layout: request-ordered
    concatenation of row-major ``(q_len_i, kv_len_i)`` boolean masks) ANDed
    into the allowed set, and per-head attention sinks -- one extra logit
    ``sinks[h]`` in head ``h``'s softmax denominator with no value
    contribution, so ``lse' = logaddexp(lse, sinks[h])`` and
    ``out' = out * exp(lse - lse')``; the returned LSE includes the sink."""
    if kv_layout == "NHD":
        k_cache = k_cache.permute(0, 2, 1, 3)
        v_cache = v_cache.permute(0, 2, 1, 3)
    total_q, num_qo_heads, head_dim_qk = q.shape
    num_kv_heads = k_cache.shape[1]
    head_dim_vo = v_cache.shape[3]
    group = num_qo_heads // num_kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim_qk)
    b = kv_seq_lens_cpu.shape[0]

    out = torch.empty(
        total_q, num_qo_heads, head_dim_vo, device=q.device, dtype=torch.float32
    )
    lse = torch.empty(total_q, num_qo_heads, device=q.device, dtype=torch.float32)

    mask_off = 0
    for i in range(b):
        s, e = int(qo_indptr_cpu[i]), int(qo_indptr_cpu[i + 1])
        lq, lkv = e - s, int(kv_seq_lens_cpu[i])
        if lq == 0:
            continue
        if lkv == 0:
            # Empty KV row: output is 0; LSE is -inf without sinks, or the
            # sink logit in the requested base when sinks are present (fa2 /
            # fa3 without sinks are guaranteed to write (0, -inf); other
            # backends leave padding rows unspecified).
            out[s:e] = 0.0
            if sinks is not None:
                sink_lse = (
                    sinks.float() / math.log(2.0) if lse_base == "2" else sinks.float()
                )
                lse[s:e] = sink_lse.unsqueeze(0)
            else:
                lse[s:e] = float("-inf")
            continue
        q_i = q[s:e].float()  # (lq, Hq, Dqk)
        n_pages = (lkv + page_size - 1) // page_size
        if block_tables is not None:
            page_ids = block_tables[i, :n_pages].to(torch.int64)
        else:
            start = int(torch.sum((kv_seq_lens_cpu[:i] + page_size - 1) // page_size))
            page_ids = kv_page_indices[start : start + n_pages].to(torch.int64)
        # (n_pages, Hk, ps, D) -> (Hk, n_pages*ps, D) -> trim to lkv
        k_i = (
            k_cache[page_ids]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim_qk)[:, :lkv]
            .float()
        )
        v_i = (
            v_cache[page_ids]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_dim_vo)[:, :lkv]
            .float()
        )
        # GQA head expansion
        k_i = k_i.repeat_interleave(group, dim=0)  # (Hq, lkv, Dqk)
        v_i = v_i.repeat_interleave(group, dim=0)
        # scores: (Hq, lq, lkv)
        scores = torch.einsum("qhd,hkd->hqk", q_i, k_i) * sm_scale
        if logits_soft_cap is not None and logits_soft_cap > 0:
            scores = logits_soft_cap * torch.tanh(scores / logits_soft_cap)
        qpos = torch.arange(lq, device=q.device).unsqueeze(1)
        kpos = torch.arange(lkv, device=q.device).unsqueeze(0)
        allowed = torch.ones(lq, lkv, dtype=torch.bool, device=q.device)
        if causal:
            # bottom-right causal: query at position p (0-based within its
            # sequence) may attend kv index j iff j <= (lkv - lq) + p
            allowed &= kpos <= (lkv - lq) + qpos  # (lq, lkv)
        if window_left >= 0:
            # sliding window: kv index j visible iff p - j <= window_left
            # where p = (lkv - lq) + qpos is the query's absolute kv position
            allowed &= kpos >= (lkv - lq) + qpos - window_left
        if custom_mask is not None:
            allowed &= custom_mask[mask_off : mask_off + lq * lkv].view(lq, lkv).bool()
            mask_off += lq * lkv
        if causal or window_left >= 0 or custom_mask is not None:
            scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        lse_i = torch.logsumexp(scores, dim=-1)  # (Hq, lq), natural log
        p = torch.softmax(scores, dim=-1)
        if causal or window_left >= 0 or custom_mask is not None:
            # Fully-masked rows (e.g. causal q_len > kv_len > 0) have all -inf
            # scores: softmax gives 0/0 = NaN while the empty-row contract is
            # out = 0, LSE = -inf (or LSE = sink when sinks are present).
            empty_row = ~allowed.any(dim=-1)  # (lq,)
            if empty_row.any():
                p = p.masked_fill(empty_row.unsqueeze(0).unsqueeze(-1), 0.0)
        o_i = torch.einsum("hqk,hkd->qhd", p, v_i)  # (lq, Hq, Dvo)
        if sinks is not None:
            lse_sink = torch.logaddexp(lse_i, sinks.float().unsqueeze(1))  # (Hq, lq)
            scale = torch.where(
                torch.isfinite(lse_sink),
                torch.exp(lse_i - lse_sink),
                torch.zeros_like(lse_i),
            )
            o_i = o_i * scale.transpose(0, 1).unsqueeze(-1)
            lse_i = lse_sink
        if lse_base == "2":
            lse_i = lse_i / math.log(2)
        out[s:e] = o_i
        lse[s:e] = lse_i.transpose(0, 1)
    return out, lse
