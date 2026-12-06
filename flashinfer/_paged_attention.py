"""Paged attention (PagedAttention) — EXPERIMENTAL public entry point.

Working prototype of ``PAGED_PREFILL_UNIFICATION_PROPOSAL.md``. This module is
the thin core entry point required by ``flashinfer/experimental/README.md``:
public signatures, the experimental marker, and a deferred handoff to
``flashinfer.experimental.paged_attention``, which owns contracts, planning,
selection, and the per-backend modules. Everything dispatches to *existing*
kernels — there is no new kernel.

Layers (see proposal §"Architecture" and the MLA precedent in
``docs/design_docs/batch_mla_backend_architecture.md``):

    entry       this module (exported from flashinfer.prefill):
                resolve_paged_attention() + PagedAttention + PagedAttentionMetadata
    controller  experimental.paged_attention._controller  (plan/run lifecycle)
    backends    experimental.paged_attention._backends    (fa2/fa3, cudnn, trtllm-gen, cake)
    kernels     the existing wrapper / standalone functions (untouched)

Design rules enforced (each traces to a documented failure mode):

1.  ONE canonical metadata form — token-unit ``qo_indptr``, per-request
    ``kv_seq_lens``, a dense ``block_tables`` or flat ``kv_page_indices``, and
    REQUIRED host maxes.  Everything any backend wants (CSR page indices for
    fa2/fa3, cumulative KV lens for trtllm-gen, ``(b,1,1,1)`` lens for cuDNN)
    is derived internally.
2.  Closed input set + loud errors.  Combinations outside the contract raise
    ``ValueError`` with the fix in the message.  We never guess a layout
    (cuDNN issue 3800 is what guessing looks like).
3.  Reject-or-correct.  Anything this API returns must match the reference
    semantics; anything it cannot address must raise.  The companion fuzzer
    (``tests/experimental/paged_attention/test_paged_attention_fuzzer.py``)
    enforces exactly this property with randomized valid and corrupted inputs.
4.  Two-level selection.  ``resolve_paged_attention()`` is a static, tensor-free
    query usable at engine init (before pool allocation / graph capture);
    passing the returned ``Resolution`` to ``plan(backend=...)`` pins the
    candidate set — plan() verifies the config matches, ranks the set for the
    batch and may only choose within it.
5.  One output contract.  LSE base is declared at plan time (``lse_mode`` =
    ``"none"`` / ``"base2"`` / ``"basee"``, the Batch MLA vocabulary), shape
    ``(total_q_tokens, num_qo_heads)``, fp32 — backends deliver the declared
    base natively where free (cuDNN: natural log) and with one fold otherwise;
    padded native stats are gathered inside the backend, not by callers.
6.  Layer constants are run-time.  ``sm_scale`` is a ``run()`` argument, so one
    plan serves layers with different scales; ``window_left`` stays plan-time
    because it selects a compiled kernel variant on the FA backends.

Prototype simplifications (documented, not hidden):
- dtypes: fp16/bf16 activations; an fp8 (e4m3 or e5m2) KV cache with
  per-tensor ``k_scale`` / ``v_scale`` at ``run()`` where the capability
  table declares it (fa2).  The same two scales multiply a fp16/bf16 KV
  cache on every backend (folded into the softmax scale / the output).
  An fp8 e4m3 Q over an e4m3 KV cache is declared for trtllm-gen, with an
  explicit ``output_dtype`` (bf16, fp16 or fp8) and the query's dequantization
  scale ``run(q_scale=)``.  nvfp4 is an undeclared axis.
- ``auto`` ranks the resolved candidates in ``plan()`` from host facts of
  the batch (``experimental/paged_attention/_auto_policy.py``): on every
  eager plan, and in CUDA-graph mode on the capacity's bounds and the
  planned batch's lengths until the first successful plan freezes the
  backend.  Exact sm_100 has a rule fitted to GB200 measurements; the
  other architectures have fixed orders, of which sm_90 (the legacy
  wrapper's short-query rule, without its H100 cuDNN admission) and the
  other sm_10x parts put fa2 first for short queries.  cake is never an
  auto candidate.  No order counts a build: ``plan(avoid_shape_builds=True)``
  is for callers whose shapes keep changing and moves cuDNN, which builds
  once per declared shape, behind the other candidates of an eager plan.
  ``auto`` never times anything;
  ``backend="autotune"`` (§5.4) selects within the same set by
  measurement, as the MLA wrapper's
  ``backend="autotune"`` does: ``plan()`` prepares every candidate that
  accepts the batch and the first ``run()`` selects one, from the autotuner
  cache or, inside ``flashinfer.autotune(True)``, by profiling them on the
  caller's tensors.  A workload that was never tuned raises outside the
  context.
- ``logits_soft_cap`` / ``custom_mask`` / ``use_sinks`` are explicit
  capability axes (fa2: all three; fa3: soft cap + sinks; trtllm-gen and
  cake: sinks; cuDNN: none) — a backend lacking a requested feature is excluded, never
  silently bypassed.  A CUDA-graph instance takes a custom mask too, under
  the rule and with the reserved storage of stage 2 below.

CUDA-graph lifecycle — three stages (``experimental/paged_attention/_graph.py``):

1.  Construct.  ``PagedAttention(workspace, graph_capacity=GraphCapacity(...))``
    reserves the metadata storage a captured ``run()`` reads, sized by the
    capacity (batch size, total query tokens, host maxes, page size, block
    table width or flat page-id capacity) — one instance per graph bucket.
    ``use_cuda_graph=True`` is the compatibility form: the capacity is
    inferred from the first plan.  A first plan that fails installs nothing.
2.  First ``plan()`` freezes.  The first successful graph-mode plan fixes the
    backend and every semantic ``plan()`` argument (causal, window, LSE base,
    dtypes, heads, head dims, layout, paging form, page size): the captured
    kernels bake them in.  A later ``plan()`` that changes one is rejected
    before anything is written — construct a new instance and recapture.
    Whether the plans pass a ``custom_mask`` is fixed the same way: the
    values are per batch, but an instance whose first plan had a mask needs
    one on every plan, and one whose first plan had none takes none.  The
    first masked plan reserves the storage a captured launch reads the mask
    from, one bit per mask position the capacity admits: about
    ``min(total_q_tokens * max_kv_len, max_q_len * flat_capacity *
    page_size) / 8`` bytes (``flat_capacity`` is ``batch_size *
    table_width`` in the dense form).  The storage belongs to the fa
    wrapper that plan builds: an instance holds the legacy wrapper of the
    plans it makes and no other, each with its own 8 MiB int workspace and
    pinned mirror.
3.  ``plan()`` again per step, with the same arguments.  Only the batch
    changes.  It is staged into the reserved storage (rolled back on failure) and must fit the
    capacity: batch size, paging form and page size exact; total query
    tokens, host maxes and flat page-id length at most the capacity's.
    Capacity substitution: backends are planned with, and the captured
    kernels keep reading, the CAPACITY ``max_q_len`` / ``max_kv_len``; a
    batch's own maxes are only validated against them.  ``q`` / ``out`` /
    ``lse`` are the capture buffers, at most the capacity's rows; the
    smallest row count a ``run()`` sees bounds every later batch (a graph
    captured on those buffers cannot reach past them).  Rows past the batch
    are not read; ``out`` / ``lse`` rows past it are unspecified and may be
    written (a backend's whole-buffer post-processing, cuDNN's base
    conversion, trtllm-gen's ``-inf`` fill).  ``plan()`` is
    rejected while the current stream is capturing.  A re-plan on another
    stream than the previous graph-mode plan inserts a non-blocking
    ``stream.wait_stream(prev_stream)`` before staging and rebinds to the
    new stream (the handoff itself adds no host sync, though fa2 / fa3 still
    wait if the previous plan's schedule upload is still in flight; capturing
    on a dedicated capture stream and re-planning / replaying on the serving
    stream works directly, and each re-plan and its ``graph.replay()`` still
    belong on one stream, or the caller orders them).
    ``sm_scale`` /
    ``q_scale`` / ``k_scale`` / ``v_scale`` are launch scalars: a captured graph keeps the
    values it was captured with.

An instance constructed without ``graph_capacity`` / ``use_cuda_graph=True``
is eager only: its ``run()`` raises ``RuntimeError`` while the current stream
is capturing.  Nothing it reads is reserved, so a graph captured around it
would keep launching one plan's kernels on that plan's buffers and never
follow a later ``plan()``.

Paging metadata comes in exactly one of two forms (never both):
- dense ``block_tables (b, max_pages)`` — vLLM-native; page_size >= 8
  (denser would blow the table up; token-CSR engines use the other form);
- flat ``kv_page_indices`` — sglang-style token/CSR-native, any page_size
  >= 1.  The page-unit indptr and last-page lengths are NOT accepted: they
  are derivable from ``kv_seq_lens`` + ``page_size``, and accepting them
  would create a second truth (see the PR 3921 mask-divergence class).
  Backends that need the dense table (cudnn, trtllm-gen, cake) get it
  derived by a zero-sync gather when page_size >= 8, and are
  capability-excluded below that.
- Trusted inputs (documented, not validated): host mirrors must match the
  device tensors; ``block_tables`` VALUES (page ids) must be in-pool —
  checking them costs a device-side pass the hot path cannot pay; a debug
  mode (FLASHINFER_VALIDATE_INPUTS-style) is the production answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import torch

from .api_logging import flashinfer_experimental_api

if TYPE_CHECKING:  # pragma: no cover — types only; the package is imported lazily
    from .experimental.paged_attention import (
        GraphCapacity,
        PagedAttentionMetadata,
        Resolution,
    )

__all__ = [
    "resolve_paged_attention",
    "PagedAttention",
]

_FEATURE = "PagedAttention"

# Value types users receive from / hand back to this API. Resolved lazily so
# that importing core never loads the experimental package.
_LAZY_EXPORTS = {
    "PagedAttentionMetadata": "PagedAttentionMetadata",
    "PagedAttentionUnsupportedError": "PagedAttentionUnsupportedError",
    "GraphCapacity": "GraphCapacity",
    "Resolution": "Resolution",
    "PagedAttentionCapabilities": "PagedAttentionCapabilities",
    "BackendCapability": "PagedAttentionCapabilities",  # pre-rename alias
    "CAPABILITIES": "CAPABILITIES",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        from .experimental import paged_attention

        value = getattr(paged_attention, _LAZY_EXPORTS[name])
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


@flashinfer_experimental_api(feature=_FEATURE)
def resolve_paged_attention(
    *,
    device: Optional[torch.device] = None,
    cc_major: Optional[int] = None,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    head_dim_vo: Optional[int] = None,
    q_data_type: torch.dtype,
    kv_data_type: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = None,
    page_size: int,
    kv_layout: str,
    causal: bool,
    lse_mode: str = "none",
    window_left: int = -1,
    kv_input_form: str = "block_tables",
    logits_soft_cap: Optional[float] = None,
    use_custom_mask: bool = False,
    use_sinks: bool = False,
    fixed_split_size: Optional[int] = None,
    disable_split_kv: bool = False,
    max_q_len: Optional[int] = None,
    backend: str = "auto",
) -> "Resolution":
    """Static backend resolution — no plan state, no tensors.

    Callable at engine init, before the KV pool is allocated and before any
    CUDA graph is captured (vLLM decides its cudagraph mode and Q dtype at
    that point).  Returns the candidate set plus a reason for every excluded
    backend; raises :class:`PagedAttentionUnsupportedError` (a ``ValueError``
    subclass) when every evaluated backend is excluded by capabilities or
    runtime probes, while argument and contract violations raise a plain
    ``ValueError``.  Pass the result to :meth:`PagedAttention.plan` as
    ``backend=`` to pin the candidate set.
    The order of the set is the estimate available without a batch;
    ``plan()`` ranks the set again for each batch.

    - ``device`` / ``cc_major``: the Resolution is pinned to ``device`` (its
      full compute capability and index; the default is the current CUDA
      device).  With only ``cc_major`` it is pinned to that major and to no
      device, so it can be prepared off-device.
    - ``kv_layout`` (``"HND"`` or ``"NHD"``) and ``causal``: required, here
      and in :meth:`PagedAttention.plan` and
      :meth:`PagedAttention.workspace_requirements`.  The existing entry
      points disagree on both defaults (``BatchPrefillWithPagedKVCacheWrapper``:
      ``"NHD"`` and ``causal=False``; ``trtllm_batch_context_with_kv_cache``:
      ``"HND"`` and ``causal=True``), so a default here would silently flip
      one of them for a caller porting from the other.
    - ``q_data_type`` / ``kv_data_type`` / ``output_dtype``: the dtypes the
      plans will use, as for :meth:`plan`.  An fp8 ``q_data_type`` needs
      ``output_dtype`` named, and only the backends that run the (q, KV,
      output) triple stay candidates (trtllm-gen: e4m3 q over an e4m3 KV
      cache, with a bf16, fp16 or e4m3 output); the others are excluded with
      the reason.
    - ``lse_mode``: the LSE the plans will request, with :meth:`plan`'s
      values (``"none"`` / ``"base2"`` / ``"basee"``).  Only whether an LSE
      is requested is pinned: every backend delivers either base, so one
      Resolution serves plans of both bases.
    - ``logits_soft_cap`` (``cap * tanh(score / cap)``; ``None``/``0`` = off),
      ``use_custom_mask`` and ``use_sinks``: the features the plans will
      request (``use_custom_mask=True`` declares that they pass a
      ``custom_mask`` tensor).  A backend that cannot apply a requested
      feature is excluded with the reason — ``auto`` never drops a feature
      silently.
    - ``fixed_split_size`` / ``disable_split_kv``: the split-KV controls the
      plans will pass (see :meth:`PagedAttention.plan`), with the values
      they will pass.  Either one excludes every backend whose planner does
      not take them; fa2 is the one that does.
    - ``max_q_len``: optional shape hint — the batches planned with this
      Resolution have at most this many query tokens per request (1 for
      plain decode, the draft length for speculative decode; leave ``None``
      for prefill or mixed batches).  It is a promise about the batches,
      not the thing that picks the backend: ``plan()`` ranks the candidates
      from each batch's own shape (in CUDA-graph mode: the capacity's bounds
      and the planned batch's lengths, until the first successful plan), so
      a hinted and an unhinted Resolution plan the same batch on the same
      backend.  The hint does two things.
      ``plan()`` checks the promise: a batch — in CUDA-graph mode, a
      capacity — with a larger ``max_q_len`` is rejected with a
      ``ValueError``; hold one Resolution per query-length bucket, as
      vLLM's decode / prefill split does.  And it orders
      ``Resolution.backends`` / ``chosen`` / ``explain()`` before a batch
      exists (a per-architecture table: on compute-capability major 10
      hints ``<= 16`` list fa2 first, where the paged context kernel behind
      trtllm-gen is 1.0-9.5x slower on B200).  It never changes the
      candidate set.  Nothing is timed.
      The hint is pinned in the Resolution (``explain()`` and
      ``Resolution.max_q_len`` show it, and two Resolutions of one model
      configuration with different hints compare unequal).
    - ``backend``: ``"auto"`` resolves the auto candidates (fa2, fa3,
      trtllm-gen, cuDNN) that can run the configuration; a name resolves
      that backend alone.  ``cake`` is never an auto candidate: name it.
      ``"autotune"`` resolves the ``"auto"`` set and marks the Resolution
      (``Resolution.autotune``, carried to ``plan(backend=res)``): the choice
      within the set is then measured -- see :meth:`PagedAttention.plan`.
    """
    from .experimental.paged_attention import resolve_paged_attention as _resolve

    return _resolve(
        device=device,
        cc_major=cc_major,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim_qk=head_dim_qk,
        head_dim_vo=head_dim_vo,
        q_data_type=q_data_type,
        kv_data_type=kv_data_type,
        output_dtype=output_dtype,
        page_size=page_size,
        kv_layout=kv_layout,
        causal=causal,
        lse_mode=lse_mode,
        window_left=window_left,
        kv_input_form=kv_input_form,
        logits_soft_cap=logits_soft_cap,
        use_custom_mask=use_custom_mask,
        use_sinks=use_sinks,
        fixed_split_size=fixed_split_size,
        disable_split_kv=disable_split_kv,
        max_q_len=max_q_len,
        backend=backend,
    )


class PagedAttention:
    """Paged attention over the existing fa2/fa3, cuDNN, trtllm-gen and cake
    kernels behind one contract (experimental).

    Usage (engine-shaped; see ``examples/experimental/paged_attention.py``)::

        res = resolve_paged_attention(cc_major=9, num_qo_heads=8, num_kv_heads=2,
                                      head_dim_qk=128, q_data_type=torch.bfloat16,
                                      page_size=16, kv_layout="HND", causal=True,
                                      lse_mode="base2")
        # ... engine allocates its KV pool in that layout, sets dtypes ...
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        attn = PagedAttention(workspace)   # caller-owned scratch, as the legacy wrappers
        for step in engine:
            md = PagedAttentionMetadata.dense(qo_indptr, kv_seq_lens, block_tables,
                                              page_size=16, max_q_len=..., max_kv_len=...,
                                              qo_indptr_cpu=..., kv_seq_lens_cpu=...)
            attn.plan(md, num_qo_heads=8, num_kv_heads=2, head_dim_qk=128,
                      q_data_type=torch.bfloat16, kv_layout="HND", causal=True,
                      lse_mode="base2",
                      backend=res)          # pinned candidate set (or a string)
            for layer in model:
                out, lse = attn.run(q, (k_cache, v_cache), sm_scale=layer.scale)

    One CUDA-graph bucket (the module docstring describes the lifecycle; the
    ``Resolution`` above was resolved with ``lse_mode="base2"``, so the plan
    must keep ``lse_mode != "none"``: whether an LSE is requested is part of
    the pinned config, its base is not)::

        cap = GraphCapacity(batch_size=256, total_q_tokens=1024, max_q_len=4,
                            max_kv_len=8192 * 16, page_size=16, table_width=8192)
        nbytes = PagedAttention.workspace_requirements(
            cap, device=device, num_qo_heads=8, num_kv_heads=2, head_dim_qk=128,
            q_data_type=torch.bfloat16, kv_layout="HND",
            causal=True)                         # scratch every plan in cap fits
        attn = PagedAttention(torch.empty(nbytes, dtype=torch.uint8, device=device),
                              graph_capacity=cap)
        attn.plan(md0, num_qo_heads=8, num_kv_heads=2, head_dim_qk=128,
                  q_data_type=torch.bfloat16, kv_layout="HND", causal=True,
                  lse_mode="base2",
                  backend=res)                           # freezes backend + semantics
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            attn.run(q_buf, (k_cache, v_cache), out=out_buf, lse=lse_buf)
        for step in engine:
            attn.plan(md_step, num_qo_heads=8, num_kv_heads=2, head_dim_qk=128,
                      q_data_type=torch.bfloat16, kv_layout="HND", causal=True,
                      lse_mode="base2",
                      backend=res)   # only the batch changes; must fit ``cap``
            g.replay()
    """

    def __init__(
        self,
        workspace_buffer: torch.Tensor,
        *,
        graph_capacity: Optional["GraphCapacity"] = None,
        use_cuda_graph: bool = False,
    ):
        """
        - ``workspace_buffer``: the caller-owned scratch workspace every
          backend's kernels run on, a contiguous 1-D uint8 (or int8) tensor —
          the role of the legacy wrappers' and the MLA wrapper's
          ``float_workspace_buffer``.  The instance runs on the buffer's
          device (:attr:`device`); the library allocates no workspace of its
          own.  Size it with :meth:`workspace_requirements` for the largest
          geometry the instance will plan, or pass the buffer the engine
          already shares with its legacy wrappers (128 MiB is their documented
          starting point).  One buffer may back several instances — one per
          graph bucket costs no workspace per bucket — but instances sharing
          a workspace must not run concurrently on different streams.  A
          backend whose planner allocation for a batch would not fit the
          buffer declines the batch in ``plan()``: ``"auto"`` moves on to a
          candidate that fits, and a named backend, or a candidate set in
          which none fits, raises ``ValueError`` naming the required bytes
          (``backend 'fa2' cannot plan this batch: needs N bytes of scratch
          workspace ...``).
        - ``graph_capacity``: a :class:`GraphCapacity` — the capture shapes of
          one CUDA-graph bucket (batch size, total query tokens, host maxes,
          page size, block-table width or flat page-id capacity).  The
          reserved metadata storage is allocated here, sized by it, so a
          captured ``run()`` can be re-planned and replayed; a plan that does
          not fit the capacity is rejected before anything is written, and a
          plan that fails midway restores the previous plan's buffers.  In
          the flat ``kv_page_indices`` form the dense block table is reserved
          only if the chosen backend needs it (never at ``page_size < 8``).
          Use one instance per graph bucket; this is the recommended form.
        - ``use_cuda_graph``: graph mode with the capacity inferred from the
          FIRST plan (compatibility form of ``graph_capacity``).

        With neither argument the instance is eager only: ``run()`` raises
        ``RuntimeError`` under CUDA graph capture.
        """
        from .experimental.paged_attention import PagedAttentionController

        self._impl = PagedAttentionController(
            workspace_buffer,
            graph_capacity=graph_capacity,
            use_cuda_graph=use_cuda_graph,
        )

    @property
    def device(self) -> torch.device:
        """The device of ``workspace_buffer``, which the instance runs on."""
        return self._impl.device

    @property
    def backend(self) -> Optional[str]:
        """Name of the backend chosen by the last successful ``plan()``;
        ``"autotune"`` for an autotune plan (``explain()`` names the candidate
        its first ``run()`` selected)."""
        return self._impl.backend

    @staticmethod
    @flashinfer_experimental_api(feature=_FEATURE)
    def workspace_requirements(
        capacity: "GraphCapacity",
        *,
        device: Optional[torch.device] = None,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: Optional[int] = None,
        q_data_type: torch.dtype,
        kv_data_type: Optional[torch.dtype] = None,
        output_dtype: Optional[torch.dtype] = None,
        kv_layout: str,
        causal: bool,
        lse_mode: Optional[str] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        use_custom_mask: bool = False,
        use_sinks: bool = False,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        use_cuda_graph: bool = True,
        backend: Union[str, "Resolution"] = "auto",
    ) -> int:
        """Scratch-workspace bytes that cover every plan within ``capacity``.

        A conservative upper bound on what the planners of the backends that
        can run this configuration carve out of ``workspace_buffer``, for an
        engine to size a caller-owned buffer (or deduct from its KV-pool
        budget) at init, before any capture.  Tensor-free and sync-free.

        - ``capacity``: the batch geometry as a :class:`GraphCapacity` (batch
          size, total query tokens, ``max_q_len`` / ``max_kv_len``, page size,
          paging form) — the bucket an instance will be built with, or the
          largest batch an eager instance will plan.
        - ``device``: the target device; its SM count bounds the split-KV
          work items (default: the current CUDA device).
        - model configuration and feature flags as for :meth:`plan`, with
          ``use_custom_mask`` declaring a ``custom_mask`` tensor.
          ``lse_mode`` defaults to ``None``: the bound then covers plans
          with and without an LSE output; pass the plans' mode for the bound
          of that mode alone.
        - ``fixed_split_size`` / ``disable_split_kv``: the split-KV controls
          the plans will pass.  They change what fa2 allocates (below), so a
          buffer sized without them does not cover a ``fixed_split_size``
          plan.
        - ``use_cuda_graph``: ``True`` (default) bounds a graph-mode instance
          planned with ``capacity``, which also covers any eager plan that
          fits it; ``False`` gives the tighter eager-only bound, which does
          not depend on the token counts.
        - ``backend``: ``"auto"`` / ``"autotune"`` take the maximum over every
          backend that resolves for the configuration (autotune plans them
          all on one shared workspace and runs one at a time); a name or a
          ``Resolution`` asks about that candidate set.  With a
          ``Resolution`` the configuration arguments are not compared with
          it (``plan()`` does that): the bound reads the geometry, the KV
          dtype, ``lse_mode``, ``window_left`` and the split-KV controls.

        Formulas (per backend; ``H`` query heads, ``H_kv`` KV heads, ``G =
        H / H_kv``, ``D`` = ``head_dim_vo``, ``SM`` = SM count, ``B`` =
        batch size, ``N`` = total query tokens, ``T`` = the fa2 query tile,
        a power of two in 16..128 chosen from the packed query length):

        - **fa2** (dominates): the split-KV planner allocates
          ``4 * H * ceil(P * T / G) * (D + 1)`` bytes with ``P`` work items.  Graph
          mode: ``P = max(2 * SM // H_kv, ceil(N * G / T) + B - 1)`` — exact
          for the capacity.  Eager mode: ``P <= 2 * SM // H_kv`` and ``T`` is
          bounded by its ceiling (128 below ``D = 256``, else 64), so the
          bound is independent of ``N`` and loose by the tile and work-item
          ratios.  Example (B200, 148 SMs, 32/8 heads, ``D = 128``): one
          request of 2048 tokens in graph mode needs 32.25 MiB; eager prefill
          of any batch needs at most 18.75 MiB.  With ``disable_split_kv``
          nothing is allocated.  With ``fixed_split_size = S`` (eager only)
          the work items are not capped by the SM count: ``P * T <= (N * G +
          B * (T - 1)) * ceil(ceil(max_kv_len / page_size) / S)``, with ``T``
          at its ceiling.
        - **trtllm-gen / cake**: with an LSE output, softmax stats of
          ``8 * H * B * round_up(max_q_len, 256)`` bytes plus a 1 MiB guard;
          nothing otherwise.
        - **cuDNN**: sizes its own graph workspace; carried as a 1 MiB
          allowance (not derived).  Measured 0 or 8960 bytes on cuDNN 9.25 /
          frontend 1.29; on cuDNN 9.27 / frontend 1.32 the SM100 prefill
          engine takes 2.4 to 16.9 MB where the buffer has the room and a
          plan within the buffer's size otherwise.
        - **fa3**: nothing from this buffer (its planner uses the wrapper's
          own int workspace).

        The reserved metadata storage, the generated-FA wrapper's 8 MiB int
        workspace and its pinned mirror (one wrapper per kind of plan the
        instance makes: plain, with sinks, with a graph-mode mask), and a
        masked graph instance's packed-mask storage are per-instance costs
        outside this buffer and not included.
        """
        from .experimental.paged_attention import (
            workspace_requirements as _workspace_requirements,
        )

        return _workspace_requirements(
            capacity,
            device=device,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            output_dtype=output_dtype,
            kv_layout=kv_layout,
            causal=causal,
            lse_mode=lse_mode,
            window_left=window_left,
            logits_soft_cap=logits_soft_cap,
            use_custom_mask=use_custom_mask,
            use_sinks=use_sinks,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            use_cuda_graph=use_cuda_graph,
            backend=backend,
        )

    @flashinfer_experimental_api(feature=_FEATURE)
    def plan(
        self,
        metadata: "PagedAttentionMetadata",
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: Optional[int] = None,
        q_data_type: torch.dtype,
        kv_data_type: Optional[torch.dtype] = None,
        output_dtype: Optional[torch.dtype] = None,
        kv_layout: str,
        causal: bool,
        window_left: int = -1,
        lse_mode: str = "none",
        logits_soft_cap: Optional[float] = None,
        custom_mask: Optional[torch.Tensor] = None,
        use_sinks: bool = False,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        backend: Union[str, "Resolution"] = "auto",
        avoid_shape_builds: bool = False,
    ) -> "PagedAttention":
        """Plan one batch.

        - ``metadata``: a :class:`PagedAttentionMetadata` built once per step
          with ``.dense(...)`` (vLLM-style block table, page_size >= 8) or
          ``.csr(...)`` (sglang-style flat page ids, any page_size >= 1).  It
          carries the device tensors, the required host maxes and the optional
          CPU mirrors; construction validates once, so plan() is zero-sync and
          several plans over the same batch derive their metadata once.
        - ``num_qo_heads / num_kv_heads / head_dim_qk / head_dim_vo / q_data_type /
          kv_data_type / output_dtype / kv_layout``: the static model configuration.  The head
          counts and head dims must be positive Python ints, whatever
          ``backend`` is (a ``bool`` or a numpy integer raises
          ``ValueError``); so must the metadata's ``page_size``,
          ``max_q_len`` and ``max_kv_len``.  ``kv_layout`` (``"HND"`` or
          ``"NHD"``) has no default.
        - ``output_dtype``: the dtype ``run()`` writes; ``None`` is q's own,
          the only output of a 16-bit q (any other value is excluded with
          the reason).  An fp8 ``q_data_type`` has no default output, so it
          needs ``output_dtype=torch.bfloat16`` / ``torch.float16`` / its own
          fp8 dtype (trtllm-gen with an e4m3 KV cache); for an fp8 output the
          output's quantization scale ``o_scale`` goes into ``run(v_scale=
          v_scale / o_scale)``, the legacy ``bmm2`` scale, so ``out *
          o_scale`` is the attention output.  ``output_dtype`` is frozen on a
          CUDA-graph instance like the input dtypes.
        - ``causal``: required, like ``kv_layout`` (see
          :func:`resolve_paged_attention`).  When ``True``, bottom-right
          causal rows with ``q_len_i > kv_len_i > 0`` leave the leading
          ``q_len_i - kv_len_i`` query rows fully masked: ``fa2`` (for
          ``kv_len_i < 16``; ``kv_len_i >= 16`` is declined because of the
          upstream ``prefill.cuh`` uint32 underflow, ledger M25) and ``fa3``
          (without sinks) accept them and write zero output and ``-inf`` LSE
          for those rows when ``use_sinks=False`` (with ``use_sinks=True``,
          ``fa2`` writes zero output and the sink logit in the planned LSE
          base), while ``trtllm-gen``, ``cake`` and ``cudnn`` decline such
          batches in preflight (so ``auto`` falls through to ``fa2`` / ``fa3``
          where accepted).  Padding rows (``kv_len_i == 0``, see
          :class:`PagedAttentionMetadata`) are legal on every backend except
          ``cake`` (which declines them because its kernel hangs on an empty
          KV range) and read no KV page: with ``use_sinks=False``, ``fa2``
          and ``fa3`` are guaranteed to write zero output and ``-inf`` LSE for
          them (with ``use_sinks=True``, ``fa2`` writes zero and the sink
          logit), while on ``trtllm-gen`` and ``cudnn`` their output and LSE
          remain unspecified by contract and may be left unwritten.
        - ``window_left``: sliding-window size (-1 = unlimited); backends
          without window support are capability-excluded.  Plan-time because
          it selects a compiled kernel variant on the FA backends.
        - ``lse_mode``: ``"none"``, ``"base2"`` or ``"basee"`` — the base of
          the LSE ``run()`` returns, delivered natively where the backend can
          and with one fold otherwise.
        - ``logits_soft_cap``: softmax logits soft cap ``cap * tanh(score /
          cap)`` applied to the scaled scores (Gemma-2 / Grok style);
          ``None`` or ``0`` = off.  Plan-time because it selects a compiled
          kernel variant.
        - ``custom_mask``: flattened boolean attention mask, the per-request
          ``(q_len_i, kv_len_i)`` masks flattened row-major and concatenated
          in request order (``sum(q_len_i * kv_len_i)`` elements, ``True`` =
          may attend), on this instance's device.  It is ANDed into the
          causal / sliding-window envelope, so ``causal=True`` plus a mask
          never widens the envelope.  On a CUDA-graph instance every plan
          passes the mask of its own batch, or none does (the first plan
          decides, see the lifecycle above); a masked instance runs a batch
          that needs no masking with an all-True mask of the batch's size
          (the causal / window envelope still applies).  The legacy wrapper's
          pre-packed uint8 ``packed_custom_mask`` is not accepted (its bit layout is a kernel
          detail; unpack it to bool once, see the design doc).
        - ``use_sinks``: declare that ``run()`` will pass per-head attention
          sinks (the backend plans its sink-aware kernel variant); ``run()``
          then requires ``sinks=``.
        - ``fixed_split_size`` / ``disable_split_kv``: fix how the planner
          splits a request's KV range across kernel blocks, as the arguments
          of the same names of ``BatchPrefillWithPagedKVCacheWrapper.plan()``
          do.  By default the planner chooses the split from the whole
          batch, so the order in which a request's partial results are
          merged, and with it the last bits of its output, depends on the
          other requests.  ``fixed_split_size=S`` splits every KV range into
          chunks of ``S`` pages; ``disable_split_kv=True`` never splits.
          Under either, a request's output and LSE are bitwise the same in
          every batch that the planner gives the same query tile.  The tile
          is not fixed by these arguments: an eager plan derives it from the
          batch's average ``q_len * (num_qo_heads // num_kv_heads)``
          (thresholds at 16 and 64 below head dim 512), so two batches on
          different sides of a threshold still differ in the last bits; a
          CUDA-graph instance derives it from its capacity, the same for
          every re-plan.  The two arguments are mutually exclusive
          (``ValueError``; the legacy wrapper lets ``disable_split_kv``
          win).  Only fa2 takes them: every other backend is excluded with
          the reason.  In CUDA-graph mode ``disable_split_kv`` is frozen by
          the first plan like every semantic argument, and
          ``fixed_split_size`` is rejected: whether a batch is split at all
          would then depend on its KV lengths, and a captured graph launches
          what the first plan decided.  A ``fixed_split_size`` plan launches
          one kernel block per query tile and KV chunk, so a small ``S``
          over a long KV range needs more scratch workspace than the default
          bound (:meth:`workspace_requirements` takes the same two
          arguments).
        - ``backend``: a backend name, ``"auto"``, or a ``Resolution`` from
          :func:`resolve_paged_attention` — the latter pins the candidate set
          decided at engine init (plan() verifies the config, including the
          feature flags and the split-KV controls, matches).  Backends that
          cannot apply a requested feature are excluded with a reason, never
          silently.
          With ``"auto"`` or a Resolution of several candidates, plan() ranks
          them for this batch from host facts (the rule is in
          ``experimental/paged_attention/_auto_policy.py``) and takes the
          first one that accepts the batch, so an eager instance may change
          :attr:`backend` between plans.  In CUDA-graph mode the ranking
          reads the capacity's bounds with this batch's per-request lengths,
          and the first successful plan freezes the backend.  ``"auto"``
          never ranks ``cake`` in: name it.  A backend name, or a Resolution
          resolved with one, pins the backend; a batch it cannot plan raises
          ``ValueError``.

          ``"autotune"`` (or a Resolution resolved with it) measures instead
          of trusting the rule, as the MLA wrapper's ``backend="autotune"``
          does.  plan() prepares every candidate that accepts the batch;
          the first ``run()`` selects one and keeps it until the next plan.
          :attr:`backend` stays ``"autotune"`` (``explain()`` names the
          selected candidate), and every ``run()`` of such a plan requires
          ``out=``.  That
          ``run()`` takes the result cached for the planned workload (the
          configuration, the planned bounds, the batch's lengths and page
          ids, the workspace size, the device, the prepared candidates) and its own
          tensor layouts and options -- from this process or a
          ``flashinfer.autotune(cache=...)`` file.  Without one, inside
          ``flashinfer.autotune(True)`` it launches each candidate once,
          profiles them on its own q / KV with private output buffers and
          caches the winner; outside the context it raises ``RuntimeError``:
          warm up first.  The selecting ``run()`` cannot be under CUDA graph
          capture; in CUDA-graph mode a re-plan is refused until it has
          run, and the selected backend is what the instance freezes.
        - ``avoid_shape_builds``: for a caller whose batch shapes keep
          changing, a serving loop.  cuDNN builds once for every shape an
          eager plan declares to it, inside the first ``run()`` of that
          shape.  The shape is the batch size, a query bound and a KV
          bound: the metadata's ``max_kv_len`` rounded up to a power of
          two, and its ``max_q_len``, which above 64 tokens and for a GQA
          group that divides 128 is rounded up to whole tiles of
          ``128 // group`` tokens, at least 128, and is exact otherwise.  A build
          takes about 0.8 s on GB200 with cuDNN 9.27 and about 54 ms on
          B200 with cuDNN 9.24, a ``run()`` of a shape already built 0.1 to
          0.4 ms, and the cuDNN frontend keeps the 256 graphs built last.
          ``"auto"`` ranks by the ``run()`` time of a built shape, as the
          legacy wrapper's ``auto`` does, and so puts cuDNN first in part
          of the SM100 shape space (the legacy wrapper's head-dim-128
          admission); that pays off where the shapes repeat.  ``True``
          moves cuDNN behind every other candidate of an eager ``"auto"``
          plan (or of a Resolution with several candidates) and changes
          nothing else in the order: cuDNN is taken only when the others
          decline the batch.  The batches it led go to trtllm-gen or fa2,
          which costs ``run()`` time once the shapes are built (the
          package README, "Backend selection", has the measurement).  No
          effect on a named backend, on ``"autotune"``, or in CUDA-graph
          mode, where the declared shape is the capacity's and is built
          once, before the capture.

        Publication is transactional: a failing ``plan()`` leaves the previous
        plan runnable (see ``experimental/paged_attention/_controller.py`` for
        the one generated-FA caveat).  In CUDA-graph mode the new batch is
        staged into reserved storage and rolled back on failure; it must fit
        the :class:`GraphCapacity` and keep the semantic arguments the first
        graph-mode plan froze; such a re-plan is how each step's batch reaches
        a captured graph.
        """
        self._impl.plan(
            metadata,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            q_data_type=q_data_type,
            kv_data_type=kv_data_type,
            output_dtype=output_dtype,
            kv_layout=kv_layout,
            causal=causal,
            window_left=window_left,
            lse_mode=lse_mode,
            logits_soft_cap=logits_soft_cap,
            custom_mask=custom_mask,
            use_sinks=use_sinks,
            fixed_split_size=fixed_split_size,
            disable_split_kv=disable_split_kv,
            backend=backend,
            avoid_shape_builds=avoid_shape_builds,
        )
        return self

    @flashinfer_experimental_api(feature=_FEATURE)
    def run(
        self,
        q: torch.Tensor,
        kv_cache: Sequence[torch.Tensor],
        *,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        sm_scale: Optional[float] = None,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        sinks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run the planned batch.

        - ``q``: ``(total_q_tokens, num_qo_heads, head_dim_qk)``, dtype as
          planned, dense along ``head_dim`` (``q.stride(-1) == 1``), stored
          token-major and 16-byte aligned: head stride ``>= head_dim_qk``,
          token stride ``>= (num_qo_heads - 1) * head stride +
          head_dim_qk``, both strides multiples of 16 bytes and the data
          pointer on a 16-byte boundary.  Any other layout raises
          ``ValueError`` for every backend (a permuted ``(H, T, D)``
          buffer, an expanded dim, an unaligned slice; overlapping strides
          are refused too, although fa2, cuDNN and trtllm-gen read them
          correctly when measured; the alignment rule was measured for
          bf16, head_dim 128 on SM100).  Every backend addresses any view
          that meets the rule (e.g. the head slice
          ``qkv[:, :num_qo_heads]`` of a fused QKV projection), so the
          backend ``"auto"`` chose at ``plan()`` does not restrict the
          layout of ``q``.  Nothing is copied here.  Each new stride layout
          of ``q`` costs one cuDNN graph build inside ``run()``: warm up
          with the layout that will be used.
          In CUDA-graph mode ``q`` is the capture buffer and may carry up to
          the capacity's rows; rows past the batch are not read, and the
          ``out`` / ``lse`` rows past it are unspecified (they may be written
          by whole-buffer post-processing).
        - ``kv_cache``: ``(k_cache, v_cache)`` pair, each paged in the planned
          layout — HND ``(pages, num_kv_heads, page_size, head_dim)`` or NHD
          ``(pages, page_size, num_kv_heads, head_dim)``.  fa3, trtllm-gen
          and cake read V with K's strides and raise ``ValueError`` for a
          pair whose strides differ; fa2 and cuDNN take each pool's own
          strides.  ``plan()`` does not see these tensors, so under
          ``"auto"`` the requirement is that of the backend planned for the
          batch and can change from batch to batch: give both pools one
          layout, or pin a backend.
        - ``out``: optional preallocated output, contiguous
          ``(q.shape[0], num_qo_heads, head_dim_vo)``, in the planned
          ``output_dtype`` (q's own unless the plan named another).
        - ``lse``: optional preallocated LSE buffer, contiguous fp32
          ``(q.shape[0], num_qo_heads)``; requires ``lse_mode != "none"``.
        - ``sm_scale``: softmax scale for this call (default
          ``1/sqrt(head_dim_qk)``); a per-layer value, so one plan serves
          layers with different scales.
        - ``q_scale``: per-tensor scale of ``q``, a positive host float; omitted
          means no scaling (1.0).  The dequantization scale of an fp8 query
          (``real = fp8_value * q_scale``); for a 16-bit query it multiplies
          q.  Every backend takes it through the softmax scale, as ``k_scale``
          is (``sm_scale * q_scale``: the returned LSE, ``logits_soft_cap``
          and ``sinks`` see the scaled logits).  A per-layer value; under a
          captured graph the captured value replays.
        - ``k_scale`` / ``v_scale``: per-tensor scales of the K and V caches,
          positive host floats so the call stays sync-free; an omitted scale
          means no scaling (1.0).  For an fp8 ``kv_data_type`` they are the
          dequantization scales (``real = fp8_value * scale``); for a fp16 /
          bf16 cache they multiply K and V (the legacy wrapper's semantics),
          which every backend applies alike: ``k_scale`` folds into the
          softmax scale (so ``logits_soft_cap``, ``sinks`` and the returned
          LSE see the scaled logits, as ``K * k_scale`` would give) and
          ``v_scale`` multiplies the output.  Per-layer values like
          ``sm_scale``; under a captured graph the captured values replay.
        - ``sinks``: per-head attention sinks, a contiguous fp32
          ``(num_qo_heads,)`` device tensor: head ``h`` gets one extra logit
          ``sinks[h]`` in its softmax denominator with no value contribution
          (the returned LSE includes it).  Required iff the plan declared
          ``use_sinks=True``; a per-layer value like ``sm_scale``.

        Returns ``(out, lse)``; ``lse`` is packed ``(total_q_tokens,
        num_qo_heads)`` fp32 in the planned base — identical for every backend
        (``None`` when ``lse_mode="none"``).  Rows of padding requests
        (``kv_len == 0``) are unspecified by contract and may be left
        unwritten (fa2/fa3 and cuDNN write a zero row and an LSE of -inf,
        trtllm-gen leaves them untouched; cake declines such batches at plan
        time); never read them.

        Raises ``RuntimeError`` when the current stream is capturing a CUDA
        graph and the instance was not constructed in CUDA-graph mode
        (``graph_capacity`` / ``use_cuda_graph=True``).
        """
        return self._impl.run(
            q,
            kv_cache,
            out=out,
            lse=lse,
            sm_scale=sm_scale,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            sinks=sinks,
        )

    def explain(self) -> str:
        """Chosen backend, the candidates the last plan could choose from in
        the order it walked them (the auto policy's order for that batch;
        the frozen backend alone on a CUDA-graph re-plan), the plan-time trace (every candidate tried and why
        it was accepted or declined; on such a re-plan the frozen backend's
        entry alone) and the resolve-time exclusion reasons, which on such
        a re-plan include the candidates the freeze left out.
        Raises ``ValueError`` before the first successful ``plan()``."""
        return self._impl.explain()
