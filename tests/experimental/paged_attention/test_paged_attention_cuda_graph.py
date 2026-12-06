"""CUDA-graph re-plan protocol for PagedAttention (experimental).

Contract under test (``PagedAttention(workspace, use_cuda_graph=True)``):

1. ``run()`` planned once can be captured into a ``torch.cuda.CUDAGraph``.
2. A later ``plan()`` with a new batch that FITS the capacity re-fills the
   reserved storage; replaying the captured graph then computes the new batch
   — no re-capture.  Batch size, paging form, page size and dense table width
   are exact; total query tokens, host maxes and flat page-id length are upper
   bounds (the kernels were planned with the capacity values: capacity
   substitution).
3. A plan outside the capacity is rejected before anything is written.
4. A plan that fails midway (here: the causal envelope) leaves the previously
   published plan runnable and the reserved buffers untouched — replay still
   produces the previous batch's answer.  This holds for a failure at ANY
   staging copy: Python never calls ``__exit__`` when ``__enter__`` raises,
   so ``Transaction.__enter__`` restores the destinations it already wrote.
5. Re-plan is sync-free when the host mirrors are supplied.
6. A FIRST plan that fails (backend construction or the backend's own plan)
   installs nothing: the next plan may fix any shape, including the batch
   size.
7. The first successful graph-mode plan freezes the semantic contract (the
   backend and every non-per-batch ``PlanMetadata`` field); a later plan that
   changes any of them is rejected before anything is written, because the
   captured graph would keep launching the old kernels.
8. ``PagedAttention(workspace, graph_capacity=GraphCapacity(...))`` allocates the
   reserved storage at construction; in the flat ``kv_page_indices`` form the
   dense block table is reserved only for a backend that reads it (never at
   ``page_size < 8``, where it would be ``(batch, max_context)``).
9. A graph-mode re-plan is ``plan()`` again with the same semantic kwargs;
   it is rejected during capture.
10. An instance built without ``graph_capacity`` / ``use_cuda_graph=True``
    cannot be captured: its ``run()`` raises ``RuntimeError`` under capture
    and the published plan stays runnable.
11. A custom mask (fa2): the first masked plan reserves the packed-mask
    storage, sized from the capacity, and every later plan refills it; the
    first graph-mode plan also fixes whether the instance takes a mask at
    all (capture, re-plan with another mask and replay are in
    ``test_paged_attention_fa_prepared.py``).
"""

import dataclasses
import gc

import pytest
import torch

from flashinfer.experimental.paged_attention._backends import fa_backend
from flashinfer.experimental.paged_attention._graph import GraphBuffers, Transaction
from flashinfer.prefill import (
    GraphCapacity,
    PagedAttention,
    PagedAttentionMetadata,
    resolve_paged_attention,
)

from .paged_attention_reference import reference_paged_prefill, scratch_workspace
from .test_paged_attention_coverage import build_problem
from .test_paged_attention_prototype import (
    BACKENDS,
    LSE_TOL,
    OUT_TOL,
    _padded_problem,
    _resolve_or_skip,
    make_metadata,
    make_problem,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

_SHAPE = dict(
    batch_size=4,
    max_q=32,
    max_kv=256,
    num_qo_heads=8,
    num_kv_heads=2,
    head_dim_qk=128,
    page_size=16,
    dtype=torch.bfloat16,
)


def _sibling_batch(p, seed, *, shrink=False):
    """A second batch with the SAME capture shapes as ``p`` (batch size, total
    query tokens, table width, maxes) but different per-request lengths, a
    different page permutation and fresh K/V/q contents — what a serving engine
    replays into one graph bucket.  With ``shrink=True`` the sibling has FEWER
    total query tokens and smaller actual maxes (the capacity-substitution
    case); the table width is unchanged."""
    g = torch.Generator().manual_seed(seed)
    dev = torch.device(p["device"])
    b = p["kv_seq_lens_cpu"].shape[0]
    q_lens = p["qo_indptr_cpu"].diff()
    if shrink:
        q_lens = torch.clamp(q_lens // 2, min=1)
        kv_cap = p["max_kv_len"] // 2
    else:
        q_lens = q_lens[torch.randperm(b, generator=g)]  # same multiset -> same total
        kv_cap = p["max_kv_len"] - 1
    kv_lens = torch.minimum(
        q_lens + torch.randint(0, kv_cap, (b,), generator=g),
        torch.tensor(kv_cap, dtype=torch.int32),
    ).to(torch.int32)
    kv_lens = torch.maximum(kv_lens, q_lens)  # causal envelope
    qo_indptr_cpu = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(q_lens, 0, dtype=torch.int32)]
    )
    page = p["page_size"]
    pages = (kv_lens + page - 1) // page
    width = p["block_tables"].shape[1]
    assert int(pages.max()) <= width
    pool = p["k_cache"].shape[0]
    perm = torch.randperm(pool, generator=g, dtype=torch.int32)
    bt = torch.zeros(b, width, dtype=torch.int32)
    off = 0
    for i in range(b):
        n = int(pages[i])
        bt[i, :n] = perm[off : off + n]
        off += n
    kv_page_indices = torch.cat([bt[i, : int(pages[i])] for i in range(b)])
    q = torch.randn(
        int(qo_indptr_cpu[-1]), *p["q"].shape[1:], dtype=p["q"].dtype, device=dev
    )
    k = torch.randn_like(p["k_cache"])
    v = torch.randn_like(p["v_cache"])
    return dict(
        p,
        q=q,
        k_cache=k,
        v_cache=v,
        k_ref=k,
        v_ref=v,
        qo_indptr=qo_indptr_cpu.to(dev),
        qo_indptr_cpu=qo_indptr_cpu,
        kv_seq_lens=kv_lens.to(dev),
        kv_seq_lens_cpu=kv_lens,
        block_tables=bt.to(dev),
        kv_page_indices=kv_page_indices.to(torch.int32).to(dev),
        max_q_len=int(q_lens.max()) if shrink else p["max_q_len"],
        max_kv_len=int(kv_lens.max()) if shrink else p["max_kv_len"],
    )


def _plan(attn, p, backend, metadata=None):
    attn.plan(
        make_metadata(p) if metadata is None else metadata,
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        causal=True,
        lse_mode="base2",
        backend=backend,
        kv_layout="HND",
    )


def _plan_with(attn, p, **overrides):
    kwargs = dict(
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        causal=True,
        lse_mode="base2",
        backend="fa2",
        kv_layout="HND",
    )
    kwargs.update(overrides)
    attn.plan(make_metadata(p), **kwargs)


def _graph_capacity_of(p, *, extra_rows=0, extra_q=0):
    """Explicit capacity for one make_problem() batch (dense form), optionally
    with headroom; ``max_kv_len`` is the table's full extent, as the width
    rule requires."""
    width = int(p["block_tables"].shape[1])
    return GraphCapacity(
        batch_size=int(p["kv_seq_lens_cpu"].shape[0]),
        total_q_tokens=int(p["qo_indptr_cpu"][-1]) + extra_rows,
        max_q_len=p["max_q_len"] + extra_q,
        max_kv_len=width * p["page_size"],
        page_size=p["page_size"],
        table_width=width,
    )


def _reference(p):
    return reference_paged_prefill(
        p["q"],
        p["k_ref"],
        p["v_ref"],
        p["qo_indptr_cpu"],
        p["kv_seq_lens_cpu"],
        p["block_tables"],
        p["page_size"],
        True,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_capture_replan_replay(backend):
    p1 = make_problem(seed=41, **_SHAPE)
    _resolve_or_skip(p1, backend)
    p2 = _sibling_batch(p1, seed=42)
    dev = torch.device(p1["device"])

    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    # static input/output storage the graph will read and write
    q = p1["q"].clone()
    k = p1["k_cache"].clone()
    v = p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)

    _plan(attn, p1, backend)
    # warm up on a side stream (module load / graph build), then capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)

    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)

    # re-plan the sibling batch into the reserved storage (sync-free), swap the
    # tensor CONTENTS the graph reads, replay: the captured graph computes p2
    q.copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _plan(attn, p2, backend)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_lse2 = _reference(p2)
    torch.testing.assert_close(out.float(), ref_out2, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse2, **LSE_TOL)
    assert not torch.allclose(ref_out, ref_out2)  # the two batches really differ


@pytest.mark.parametrize("backend", ["trtllm-gen", "cake"])
def test_capture_replan_replay_large_pages(backend):
    """The capture / re-plan / replay protocol at page size 1024 on the
    paged context kernels (declared by measurement, see _capabilities.py):
    the inferred capacity's dense width is ceil(max_kv_len / 1024), the
    sibling batch stages into the same reserved table and the replay
    computes it."""
    p1 = make_problem(
        seed=45,
        batch_size=3,
        max_q=200,
        max_kv=3 * 1024 + 37,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        page_size=1024,
        dtype=torch.bfloat16,
    )
    _resolve_or_skip(p1, backend)
    p2 = _sibling_batch(p1, seed=46)
    dev = torch.device(p1["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p1["q"].clone(), p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, backend)
    cap = attn._impl._graph.capacity
    assert cap.page_size == 1024
    width = -(-p1["max_kv_len"] // 1024)
    assert 2 <= width == cap.table_width == p1["block_tables"].shape[1]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)
    q.copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    _plan(attn, p2, backend)
    g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_lse2 = _reference(p2)
    torch.testing.assert_close(out.float(), ref_out2, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse2, **LSE_TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_replan_rejects_capture_shape_drift(backend):
    p1 = make_problem(seed=43, **_SHAPE)
    _resolve_or_skip(p1, backend)
    attn = PagedAttention(
        scratch_workspace(torch.device(p1["device"])), use_cuda_graph=True
    )
    _plan(attn, p1, backend)
    smaller = make_problem(seed=44, **dict(_SHAPE, batch_size=3))
    with pytest.raises(ValueError, match="CUDA graph re-plan: batch_size"):
        _plan(attn, smaller, backend)
    # the published plan is intact
    assert attn.backend is not None
    attn.run(p1["q"], (p1["k_cache"], p1["v_cache"]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_failed_replan_restores_previous_plan(backend):
    p1 = make_problem(seed=45, **_SHAPE)
    _resolve_or_skip(p1, backend)
    dev = torch.device(p1["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p1["q"].clone(), p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, backend)
    attn.run(q, (k, v), out=out, lse=lse)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)

    # a sibling batch rejected before staging must leave the previous plan
    # intact: causal q_len > kv_len > 0 is declined in preflight by
    # cudnn / trtllm-gen / cake; fa2 / fa3 accept it, so exercise semantic
    # drift for those two.
    if attn.backend in ("fa2", "fa3"):
        with pytest.raises(ValueError, match="CUDA graph re-plan"):
            _plan_with(attn, _sibling_batch(p1, seed=46), backend=backend, causal=False)
    else:
        bad = _sibling_batch(p1, seed=46)
        kv_bad = bad["kv_seq_lens_cpu"].clone()
        i = int(bad["qo_indptr_cpu"].diff().argmax())
        kv_bad[i] = max(1, int(bad["qo_indptr_cpu"].diff()[i]) - 1)
        bad["kv_seq_lens_cpu"] = kv_bad
        bad["kv_seq_lens"] = kv_bad.to(dev)
        with pytest.raises(ValueError, match="causal masking requires"):
            _plan(attn, bad, backend)

    # and a failure INSIDE the transaction (the backend's own plan raising
    # after the reserved buffers were already overwritten) must roll them back
    good_sibling = _sibling_batch(p1, seed=47)
    active = attn._impl._active
    real_plan = active.plan

    def boom(meta, derived):
        raise RuntimeError("injected backend plan failure")

    active.plan = boom
    try:
        with pytest.raises(RuntimeError, match="injected"):
            _plan(attn, good_sibling, backend)
    finally:
        active.plan = real_plan

    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


class _FakeBuffer:
    """CPU stand-in for a reserved tensor: records writes, fails on demand."""

    def __init__(self, value, fail=False):
        self.value, self.fail = value, fail

    def clone(self):
        return _FakeBuffer(self.value)

    def copy_(self, other, **kwargs):
        if self.fail:
            raise RuntimeError("injected copy failure")
        self.value = other.value


@pytest.mark.parametrize("fail_at", [0, 1, 2])
def test_transaction_enter_restores_earlier_copies(fail_at):
    """A copy that fails inside ``Transaction.__enter__`` must restore every
    destination written before it: Python does not call ``__exit__`` when
    ``__enter__`` raises, so the rollback has to happen right there."""
    dsts = [_FakeBuffer(i, fail=(i == fail_at)) for i in range(3)]
    srcs = [_FakeBuffer(10 + i) for i in range(3)]
    with (
        pytest.raises(RuntimeError, match="injected"),
        Transaction(list(zip(dsts, srcs, strict=True))),
    ):
        pass
    assert [d.value for d in dsts] == [0, 1, 2]


# dense form, fa2: qo_indptr, kv_seq_lens, block_tables, kv_page_indices (the
# forms fa2 does not read - q_seq_lens, cum_kv_seq_lens, kv_page_indptr - are
# not derived and not staged)
_DENSE_STAGING_POSITIONS = 4


@pytest.mark.parametrize("fail_at", range(_DENSE_STAGING_POSITIONS))
def test_failed_staging_copy_restores_previous_plan(fail_at):
    """Inject a synchronous copy failure (a source of the wrong shape) at each
    staging position of a graph re-plan: every reserved buffer must hold the
    previous plan's contents afterwards, the published plan must be the
    previous one, and the captured graph must still compute the previous
    batch."""
    p1 = make_problem(seed=48, **_SHAPE)
    _resolve_or_skip(p1, "fa2")
    dev = torch.device(p1["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p1["q"].clone(), p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, "fa2")
    attn.run(q, (k, v), out=out, lse=lse)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.synchronize()

    gb = attn._impl._graph
    meta_before = attn._impl._meta
    reserved = {
        name: getattr(gb, name).clone()
        for name in (
            "qo_indptr",
            "kv_seq_lens",
            "q_seq_lens",
            "cum_kv_seq_lens",
            "kv_page_indptr",
            "block_tables",
            "kv_page_indices",
        )
    }
    real_targets = gb.targets

    def bad_targets(metadata, fresh):
        pairs = real_targets(metadata, fresh)
        assert len(pairs) == _DENSE_STAGING_POSITIONS
        dst, _ = pairs[fail_at]
        wrong = torch.zeros(dst.numel() + 1, dtype=dst.dtype, device=dst.device)
        pairs[fail_at] = (dst, wrong)  # copy_ raises synchronously (no broadcast)
        return pairs

    gb.targets = bad_targets
    try:
        with pytest.raises(RuntimeError):
            _plan(attn, _sibling_batch(p1, seed=49), "fa2")
    finally:
        del gb.targets
    torch.cuda.synchronize()

    for name, snap in reserved.items():
        assert torch.equal(getattr(gb, name), snap), f"{name} not restored"
    assert attn._impl._meta is meta_before
    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


@pytest.mark.parametrize("stage", ["construct", "plan"])
def test_failed_first_plan_leaves_no_capacity(monkeypatch, stage):
    """A first graph-mode plan that fails while building the backend or inside
    the backend's own plan must not install a capacity: the next plan, with a
    different batch size, must succeed (mla-alignment F3: the capacity of a
    graph that was never captured locked the instance)."""
    from flashinfer.experimental.paged_attention import _controller
    from flashinfer.experimental.paged_attention._backends import fa_backend

    p2 = make_problem(seed=50, **_SHAPE)
    _resolve_or_skip(p2, "fa2")
    attn = PagedAttention(
        scratch_workspace(torch.device(p2["device"])), use_cuda_graph=True
    )

    failed = []
    if stage == "construct":
        real = _controller.make_backend

        def fail_once(*args, **kwargs):
            if not failed:
                failed.append(stage)
                raise RuntimeError("injected backend construction failure")
            return real(*args, **kwargs)

        monkeypatch.setattr(_controller, "make_backend", fail_once)
    else:
        real_plan = fa_backend._FaBackend.plan

        def fail_once(self, meta, derived):
            if not failed:
                failed.append(stage)
                raise RuntimeError("injected backend plan failure")
            return real_plan(self, meta, derived)

        monkeypatch.setattr(fa_backend._FaBackend, "plan", fail_once)

    with pytest.raises(RuntimeError, match="injected"):
        _plan(attn, p2, "fa2")
    assert failed == [stage]
    assert attn.backend is None
    assert attn._impl._graph is None, "a failed first plan installed a capacity"

    p3 = make_problem(seed=51, **dict(_SHAPE, batch_size=3))
    _plan(attn, p3, "fa2")  # a different batch size is still free to choose
    assert attn._impl._graph.capacity.batch_size == 3
    out, lse = attn.run(p3["q"], (p3["k_cache"], p3["v_cache"]))
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p3)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def test_frozen_contract_covers_every_semantic_field():
    """The frozen set is derived from PlanMetadata, so a semantic kwarg added
    later is frozen automatically; only the per-batch values are exempt."""
    from flashinfer.experimental.paged_attention import _controller
    from flashinfer.experimental.paged_attention._contracts import PlanMetadata

    names = {f.name for f in dataclasses.fields(PlanMetadata)}
    semantic = set(_controller._semantic_fields())
    assert semantic == names - _controller._PER_BATCH_FIELDS
    # of a custom mask the values are per batch and the presence is frozen
    # (test_graph_replan_rejects_custom_mask_drift)
    assert "custom_mask" in _controller._PER_BATCH_FIELDS
    assert semantic >= {
        "kv_input_form",
        "page_size",
        "num_qo_heads",
        "num_kv_heads",
        "head_dim_qk",
        "head_dim_vo",
        "q_data_type",
        "kv_data_type",
        "causal",
        "window_left",
        "kv_layout",
        "lse_mode",
    }


# (frozen field named in the error, plan() override that changes it)
_SEMANTIC_DRIFT = [
    ("causal", dict(causal=False)),  # mla-alignment F1
    ("window_left", dict(window_left=16)),
    ("lse_mode", dict(lse_mode="basee")),
    ("q_data_type", dict(q_data_type=torch.float16)),
    ("head_dim_qk", dict(head_dim_qk=64)),
    ("num_qo_heads", dict(num_qo_heads=4)),
    ("kv_layout", dict(kv_layout="NHD")),
    ("backend", dict(backend="cudnn")),
]


@pytest.mark.parametrize(
    "field,drift", _SEMANTIC_DRIFT, ids=[field for field, _ in _SEMANTIC_DRIFT]
)
def test_graph_replan_rejects_semantic_drift(field, drift):
    """Capture with one configuration, re-plan the SAME metadata with one
    semantic kwarg changed: the plan must be rejected naming the field, and
    the captured graph must still replay the captured configuration.  Before
    the frozen contract the causal=False re-plan was accepted and replay
    returned the stale causal result (mla-alignment F1)."""
    p = make_problem(seed=52, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    if field == "backend":
        _resolve_or_skip(p, drift["backend"])
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p["q"].clone(), p["k_cache"].clone(), p["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan_with(attn, p)
    attn.run(q, (k, v), out=out, lse=lse)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    torch.cuda.synchronize()
    before_out, before_lse = out.clone(), lse.clone()

    with pytest.raises(ValueError, match=rf"CUDA graph re-plan: {field} changed"):
        _plan_with(attn, p, **drift)

    # nothing moved: the published plan and the reserved buffers still
    # describe the captured configuration, and replay is still correct for it
    assert attn.backend == "fa2"
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, before_out) and torch.equal(lse, before_lse)
    ref_out, ref_lse = _reference(p)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def _mask_of(p, seed):
    """Random flattened per-request masks for ``p`` that keep every query's
    own position, so no row of a live request is fully masked."""
    g = torch.Generator().manual_seed(seed)
    blocks = [torch.zeros(0, dtype=torch.bool)]
    for lq, lkv in zip(
        p["qo_indptr_cpu"].diff().tolist(), p["kv_seq_lens_cpu"].tolist(), strict=True
    ):
        if lkv == 0:
            continue
        block = torch.rand(lq, lkv, generator=g) < 0.6
        rows = torch.arange(lq)
        block[rows, lkv - lq + rows] = True
        blocks.append(block.flatten())
    return torch.cat(blocks).to(p["device"])


def _masked_reference(p, mask):
    return reference_paged_prefill(
        p["q"],
        p["k_ref"],
        p["v_ref"],
        p["qo_indptr_cpu"],
        p["kv_seq_lens_cpu"],
        p["block_tables"],
        p["page_size"],
        True,
        custom_mask=mask,
    )


@pytest.mark.parametrize("captured", ["mask", "no_mask"])
def test_graph_replan_rejects_custom_mask_drift(captured):
    """The first graph-mode plan fixes whether the instance takes a custom
    mask: the captured graph launches the wrapper it was captured with --
    the one with the reserved mask storage, which launches MaskMode.CUSTOM
    on whatever it holds, or the one without -- and a plan of the other kind
    would plan the other wrapper, which the graph never launches.  Either
    change is rejected, naming ``custom_mask``, before anything is written,
    as is a mask of the wrong size, and the captured graph still replays the
    captured plan."""
    p = make_problem(seed=58, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    mask = _mask_of(p, 58)
    first, drift = (
        (dict(custom_mask=mask), {})
        if captured == "mask"
        else ({}, dict(custom_mask=mask))
    )
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p["q"].clone(), p["k_cache"].clone(), p["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan_with(attn, p, **first)
    attn.run(q, (k, v), out=out, lse=lse)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    torch.cuda.synchronize()
    before_out, before_lse = out.clone(), lse.clone()

    with pytest.raises(
        ValueError,
        match="CUDA graph re-plan: custom_mask was "
        + ("given" if captured == "mask" else "not given"),
    ) as e:
        _plan_with(attn, p, **drift)
    # a masked instance can run a batch that needs no masking: an all-True mask
    assert ("all-True mask" in str(e.value)) == (captured == "mask")
    if captured == "mask":
        with pytest.raises(ValueError, match=r"sum\(q_len_i \* kv_len_i\)"):
            _plan_with(attn, p, custom_mask=mask[:-1])

    assert attn.backend == "fa2"
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, before_out) and torch.equal(lse, before_lse)
    ref_out, ref_lse = _masked_reference(p, first.get("custom_mask"))
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)
    if captured == "mask":
        assert not torch.allclose(out.float(), _reference(p)[0], **OUT_TOL)


def test_masked_graph_plan_reserves_packed_mask_storage_for_the_capacity():
    """The first masked plan of a CUDA-graph instance reserves the fa
    wrapper's packed-mask storage, sized from the capacity and not from that
    batch, and later plans refill the same storage.  It holds the batch that
    spends the whole capacity (every query token, every request at
    ``max_kv_len``) and one whose requests all end in a partial byte."""
    shape = dict(
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        page_size=16,
        dtype=torch.bfloat16,
        table_width=4,
        pool_slack=0,
    )
    small = build_problem([1, 2, 3, 4], [16, 20, 33, 64], seed=71, **shape)
    _resolve_or_skip(small, "fa2")
    dev = torch.device(small["device"])
    cap = GraphCapacity(
        batch_size=4,
        total_q_tokens=40,
        max_q_len=16,
        max_kv_len=64,
        page_size=16,
        table_width=4,
    )
    reserved = fa_backend._packed_mask_bytes(cap)
    assert reserved == 40 * 64 // 8 + 4
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)
    # buffers of the capacity's rows: the batches are row prefixes of them
    rows, heads, dim = cap.total_q_tokens, shape["num_qo_heads"], shape["head_dim_qk"]
    q = torch.zeros(rows, heads, dim, dtype=shape["dtype"], device=dev)
    out = torch.empty_like(q)
    lse = torch.empty(rows, heads, dtype=torch.float32, device=dev)

    storage = None
    for seed, (q_lens, kv_lens) in enumerate(
        [
            ([1, 2, 3, 4], [16, 20, 33, 64]),
            ([16, 16, 4, 4], [64, 64, 64, 64]),  # the whole capacity
            ([3, 5, 7, 1], [61, 63, 59, 3]),  # no request packs to whole bytes
        ],
        start=71,
    ):
        p = build_problem(q_lens, kv_lens, seed=seed, **shape)
        mask = _mask_of(p, seed)
        packed = sum(
            (lq * lkv + 7) // 8 for lq, lkv in zip(q_lens, kv_lens, strict=True)
        )
        assert packed <= reserved
        _plan_with(attn, p, custom_mask=mask)
        backend = attn._impl._active
        wrapper = backend._active
        assert wrapper is backend._mask_wrapper
        # the wrapper of plans without a mask is built by the first plan that
        # needs it: a masked instance never does
        assert backend._wrapper is None
        if storage is None:
            storage = (wrapper._custom_mask_buf, wrapper._mask_indptr_buf)
            assert storage[0].numel() == reserved
            assert storage[0].dtype == torch.uint8
            assert tuple(storage[1].shape) == (cap.batch_size + 1,)
        assert wrapper._custom_mask_buf is storage[0]
        assert wrapper._mask_indptr_buf is storage[1]
        n = p["q"].shape[0]
        q[:n] = p["q"]
        attn.run(q, (p["k_cache"], p["v_cache"]), out=out, lse=lse)
        torch.cuda.synchronize()
        assert int(storage[1][-1]) == packed
        ref_out, ref_lse = _masked_reference(p, mask)
        torch.testing.assert_close(out[:n].float(), ref_out, **OUT_TOL)
        torch.testing.assert_close(lse[:n], ref_lse, **LSE_TOL)


def test_graph_capacity_validation():
    dense = dict(
        batch_size=2, total_q_tokens=8, max_q_len=4, max_kv_len=64, page_size=16
    )
    cap = GraphCapacity(**dense, table_width=4)
    assert cap.flat_capacity == 8 and cap.dense_table_width == 4
    with pytest.raises(ValueError, match="requires table_width"):
        GraphCapacity(**dense)
    with pytest.raises(ValueError, match="too narrow"):
        GraphCapacity(**dict(dense, max_kv_len=65), table_width=4)
    with pytest.raises(ValueError, match="CUDNN_STATUS_BAD_PARAM"):
        GraphCapacity(**dense, table_width=5)  # wider than ceil(64 / 16)
    assert GraphCapacity(**dict(dense, max_kv_len=49), table_width=4).max_kv_len == 49
    with pytest.raises(ValueError, match="leave it unset"):
        GraphCapacity(**dense, table_width=4, flat_capacity=9)
    with pytest.raises(ValueError, match="page_size"):
        GraphCapacity(**dict(dense, page_size=1), table_width=64)  # dense floor
    # fewer tokens than requests is legal (q_len == 0 padding rows); only the
    # longest request must fit
    assert GraphCapacity(**dict(dense, total_q_tokens=1, max_q_len=1), table_width=4)
    with pytest.raises(ValueError, match="max_q_len"):
        GraphCapacity(**dict(dense, total_q_tokens=1), table_width=4)
    with pytest.raises(ValueError, match="max_q_len"):
        GraphCapacity(**dict(dense, max_q_len=9), table_width=4)
    with pytest.raises(ValueError, match="positive host int"):
        GraphCapacity(**dict(dense, batch_size=0), table_width=4)

    flat = dict(dense, page_size=1, kv_input_form="page_indices")
    csr = GraphCapacity(**flat, flat_capacity=128)
    assert csr.dense_table_width == 64 and csr.table_width is None
    with pytest.raises(ValueError, match="requires flat_capacity"):
        GraphCapacity(**flat)
    with pytest.raises(ValueError, match="do not pass table_width"):
        GraphCapacity(**flat, flat_capacity=128, table_width=64)
    with pytest.raises(ValueError, match="cannot hold"):
        GraphCapacity(**flat, flat_capacity=63)
    with pytest.raises(ValueError, match="kv_input_form"):
        GraphCapacity(**dict(dense, kv_input_form="csr"), table_width=4)


def test_explicit_capacity_allocates_at_construction():
    """With graph_capacity= the reserved storage exists before the first plan,
    the first plan publishes that same storage, and a batch outside the
    capacity is rejected against it."""
    p = make_problem(seed=53, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    cap = _graph_capacity_of(p)
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)
    gb = attn._impl._graph
    assert gb is not None and gb.capacity == cap
    assert tuple(gb.block_tables.shape) == (cap.batch_size, cap.table_width)
    assert attn.backend is None

    _plan(attn, p, "fa2")
    assert attn._impl._graph is gb
    out, lse = attn.run(p["q"], (p["k_cache"], p["v_cache"]))
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)

    other = make_problem(seed=54, **dict(_SHAPE, batch_size=3))
    with pytest.raises(ValueError, match="CUDA graph re-plan: batch_size"):
        _plan(attn, other, "fa2")
    with pytest.raises(ValueError, match="must be a GraphCapacity"):
        PagedAttention(scratch_workspace(dev), graph_capacity=dict(batch_size=4))


@pytest.mark.parametrize("backend", ["fa2", "fa3", "cudnn", "trtllm-gen"])
def test_csr_graph_instance_reserves_dense_table_only_for_dense_backends(backend):
    """Flat page-id form at page_size 16: the dense table is reserved lazily
    at the first plan, only if the chosen backend reads it; the reserved
    table then carries the derived dense form through capture and re-plan."""
    p = make_problem(seed=55, **dict(_SHAPE, input_form="page_indices"))
    _resolve_or_skip(p, backend)
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    _plan(attn, p, backend)
    gb = attn._impl._graph
    needs_dense = backend in ("cudnn", "trtllm-gen")
    if needs_dense:
        width = (p["max_kv_len"] + p["page_size"] - 1) // p["page_size"]
        assert tuple(gb.block_tables.shape) == (gb.capacity.batch_size, width)
    else:
        assert gb.block_tables is None
    out, lse = attn.run(p["q"], (p["k_cache"], p["v_cache"]))
    torch.cuda.synchronize()
    ref_out, ref_lse = reference_paged_prefill(
        p["q"],
        p["k_ref"],
        p["v_ref"],
        p["qo_indptr_cpu"],
        p["kv_seq_lens_cpu"],
        None,
        p["page_size"],
        True,
        kv_page_indices=p["kv_page_indices"],
    )
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def test_dense_graph_instance_mirrors_the_caller_width_table():
    p = make_problem(seed=56, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    attn = PagedAttention(
        scratch_workspace(torch.device(p["device"])), use_cuda_graph=True
    )
    _plan(attn, p, "fa2")
    assert tuple(attn._impl._graph.block_tables.shape) == tuple(p["block_tables"].shape)


def test_csr_page_size_1_graph_instance_reserves_no_dense_table():
    """sglang shape: page_size=1 flat page ids, one 128K request in a batch of
    64.  A dense (batch, max_kv) table would be 32 MiB per bucket; a
    CSR-native backend must not pay for it (findings ledger M1)."""
    dev = torch.device("cuda:0")
    b, long_kv = 64, 128 * 1024
    kv_lens = torch.ones(b, dtype=torch.int32)
    kv_lens[0] = long_kv
    qo_indptr_cpu = torch.arange(b + 1, dtype=torch.int32)  # one query token each
    n_pages = int(kv_lens.sum())  # page_size=1: one page per token
    kv_page_indices = torch.arange(n_pages, dtype=torch.int32, device=dev)
    semantic = dict(
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        q_data_type=torch.bfloat16,
        causal=True,
        lse_mode="base2",
        kv_layout="HND",
    )
    try:
        resolve_paged_attention(
            device=dev,
            page_size=1,
            kv_input_form="page_indices",
            backend="fa2",
            **semantic,
        )
    except ValueError as e:
        pytest.skip(f"fa2 not runnable here: {e}")

    def metadata():
        return PagedAttentionMetadata.csr(
            qo_indptr_cpu.to(dev),
            kv_lens.to(dev),
            kv_page_indices,
            page_size=1,
            max_q_len=1,
            max_kv_len=long_kv,
            qo_indptr_cpu=qo_indptr_cpu,
            kv_seq_lens_cpu=kv_lens,
        )

    # one-time costs (JIT module, first scratch_workspace() allocation) on a warm instance
    warm = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    warm.plan(metadata(), backend="fa2", **semantic)
    torch.cuda.synchronize(dev)
    gc.collect()
    before = torch.cuda.memory_allocated(dev)

    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    attn.plan(metadata(), backend="fa2", **semantic)
    torch.cuda.synchronize(dev)
    gc.collect()
    growth = torch.cuda.memory_allocated(dev) - before

    assert attn._impl._graph.block_tables is None
    dense_bytes = b * long_kv * 4
    assert growth < dense_bytes // 2, (
        f"a page_size=1 CSR graph instance grew device memory by "
        f"{growth / 2**20:.1f} MiB; the dense (batch, max_kv) table it must not "
        f"reserve is {dense_bytes / 2**20:.0f} MiB"
    )


def test_inferred_dense_capacity_widens_max_kv_to_the_table():
    """use_cuda_graph=True: the inferred dense capacity spans the whole table
    (max_kv_len = width * page_size), so later batches may use any context
    the table can address and cuDNN's width rule holds."""
    p = make_problem(seed=61, **_SHAPE)
    md = make_metadata(p)
    cap = GraphCapacity.from_metadata(md)
    width = int(p["block_tables"].shape[1])
    assert cap.table_width == width
    assert cap.max_kv_len == width * p["page_size"] >= p["max_kv_len"]
    assert (cap.total_q_tokens, cap.max_q_len) == (md.total_q_tokens, p["max_q_len"])
    csr = GraphCapacity.from_metadata(make_metadata(dict(p, input_form="page_indices")))
    assert csr.max_kv_len == p["max_kv_len"] and csr.table_width is None
    assert csr.flat_capacity == int(p["kv_page_indices"].shape[0])


def test_replan_capacity_bounds():
    """Preflight rules: exact batch size / form / page size / dense width;
    total tokens, maxes and flat length bounded by the capacity."""
    dev = torch.device("cuda:0")
    page = 16

    def dense_md(q_lens, kv_lens, max_q, max_kv, width=4):
        q_lens = torch.tensor(q_lens, dtype=torch.int32)
        kv_lens = torch.tensor(kv_lens, dtype=torch.int32)
        qo = torch.cat([torch.zeros(1, dtype=torch.int32), q_lens.cumsum(0).int()])
        bt = torch.arange(len(kv_lens) * width, dtype=torch.int32).view(-1, width)
        return PagedAttentionMetadata.dense(
            qo.to(dev),
            kv_lens.to(dev),
            bt.to(dev),
            page_size=page,
            max_q_len=max_q,
            max_kv_len=max_kv,
            qo_indptr_cpu=qo,
            kv_seq_lens_cpu=kv_lens,
        )

    cap = GraphCapacity(
        batch_size=2,
        total_q_tokens=8,
        max_q_len=4,
        max_kv_len=64,
        page_size=page,
        table_width=4,
    )
    gb = GraphBuffers(cap, dev)
    gb.preflight(dense_md([4, 4], [64, 64], 4, 64))  # exactly the capacity
    gb.preflight(dense_md([1, 2], [10, 20], 2, 20))  # under it in every bound
    with pytest.raises(ValueError, match="total_q_tokens 9 exceeds"):
        gb.preflight(dense_md([4, 5], [64, 64], 5, 64))
    with pytest.raises(ValueError, match="max_q_len 5 exceeds"):
        gb.preflight(dense_md([3, 3], [64, 64], 5, 64))  # over-claimed max
    with pytest.raises(ValueError, match="block_tables width 5"):
        gb.preflight(dense_md([1, 1], [10, 10], 1, 10, width=5))
    with pytest.raises(ValueError, match="batch_size 3 differs"):
        gb.preflight(dense_md([1, 1, 1], [10, 10, 10], 1, 10))

    def csr_md(kv_lens, max_kv, n_ids):
        kv_lens = torch.tensor(kv_lens, dtype=torch.int32)
        qo = torch.arange(len(kv_lens) + 1, dtype=torch.int32)
        return PagedAttentionMetadata.csr(
            qo.to(dev),
            kv_lens.to(dev),
            torch.arange(n_ids, dtype=torch.int32, device=dev),
            page_size=page,
            max_q_len=1,
            max_kv_len=max_kv,
            qo_indptr_cpu=qo,
            kv_seq_lens_cpu=kv_lens,
        )

    flat = GraphCapacity(
        batch_size=2,
        total_q_tokens=8,
        max_q_len=4,
        max_kv_len=64,
        page_size=page,
        kv_input_form="page_indices",
        flat_capacity=8,
    )
    gb = GraphBuffers(flat, dev)
    assert gb.block_tables is None
    gb.preflight(csr_md([64, 64], 64, 8))
    gb.preflight(csr_md([10, 20], 20, 3))  # fewer page ids than reserved
    with pytest.raises(ValueError, match="max_kv_len 65 exceeds"):
        gb.preflight(csr_md([10, 20], 65, 8))
    with pytest.raises(ValueError, match="kv_page_indices has 9 entries"):
        gb.preflight(csr_md([64, 64], 64, 9))
    with pytest.raises(ValueError, match="kv_input_form"):
        gb.preflight(dense_md([1, 1], [10, 10], 1, 10))


@pytest.mark.parametrize("input_form", ["block_tables", "page_indices"])
@pytest.mark.parametrize("backend", BACKENDS)
def test_capture_replan_smaller_batch_replay(backend, input_form):
    """Capacity semantics: a re-plan may use fewer total query tokens and
    smaller actual maxes than the capture.  Backends keep seeing the capacity
    maxes (capacity substitution), so the captured kernels read consistent
    parameters and replay matches the oracle on the batch's rows."""
    p1 = make_problem(seed=57, **dict(_SHAPE, input_form=input_form))
    _resolve_or_skip(p1, backend)
    p2 = _sibling_batch(p1, seed=58, shrink=True)
    total1, total2 = int(p1["qo_indptr_cpu"][-1]), int(p2["qo_indptr_cpu"][-1])
    assert total2 < total1
    assert p2["max_q_len"] < p1["max_q_len"] and p2["max_kv_len"] < p1["max_kv_len"]
    dev = torch.device(p1["device"])

    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p1["q"].clone(), p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        total1, p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(total1, p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, backend)
    cap = attn._impl._graph.capacity
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)

    q[:total2].copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _plan(attn, p2, backend)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    meta = attn._impl._meta
    assert (meta.max_q_len, meta.max_kv_len) == (cap.max_q_len, cap.max_kv_len)
    assert meta.total_q_tokens == total2
    g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_lse2 = _reference(p2)
    torch.testing.assert_close(out[:total2].float(), ref_out2, **OUT_TOL)
    torch.testing.assert_close(lse[:total2], ref_lse2, **LSE_TOL)

    # an eager run on the capacity-sized buffers is accepted; too few rows are not
    out.zero_()
    attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.synchronize()
    torch.testing.assert_close(out[:total2].float(), ref_out2, **OUT_TOL)
    with pytest.raises(ValueError, match="tokens"):
        attn.run(q[: total2 - 1], (k, v))


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_capacity_headroom_replay(backend):
    """An explicit GraphCapacity larger than the first batch: capture buffers
    are sized to the capacity, the first and the re-planned batch both use
    less, and a batch outside the capacity is rejected before anything is
    written."""
    p1 = make_problem(seed=59, **_SHAPE)
    _resolve_or_skip(p1, backend)
    p2 = _sibling_batch(p1, seed=60, shrink=True)
    total1, total2 = int(p1["qo_indptr_cpu"][-1]), int(p2["qo_indptr_cpu"][-1])
    dev = torch.device(p1["device"])
    cap = _graph_capacity_of(p1, extra_rows=16, extra_q=8)
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)

    rows = cap.total_q_tokens
    q = torch.zeros(
        rows, p1["num_qo_heads"], p1["head_dim_qk"], dtype=p1["dtype"], device=dev
    )
    q[:total1] = p1["q"]
    k, v = p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        rows, p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(rows, p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, backend)
    meta = attn._impl._meta
    assert (meta.max_q_len, meta.max_kv_len) == (cap.max_q_len, cap.max_kv_len)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p1)
    torch.testing.assert_close(out[:total1].float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse[:total1], ref_lse, **LSE_TOL)

    q[:total2].copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    _plan(attn, p2, backend)
    g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_lse2 = _reference(p2)
    torch.testing.assert_close(out[:total2].float(), ref_out2, **OUT_TOL)
    torch.testing.assert_close(lse[:total2], ref_lse2, **LSE_TOL)

    md = make_metadata(p1)
    over = PagedAttentionMetadata.dense(
        md.qo_indptr,
        md.kv_seq_lens,
        md.block_tables,
        page_size=md.page_size,
        max_q_len=cap.max_q_len + 1,  # over-claimed beyond the capacity
        max_kv_len=md.max_kv_len,
        qo_indptr_cpu=md.qo_indptr_cpu,
        kv_seq_lens_cpu=md.kv_seq_lens_cpu,
    )
    with pytest.raises(ValueError, match="max_q_len .* exceeds"):
        attn.plan(
            over,
            num_qo_heads=p1["num_qo_heads"],
            num_kv_heads=p1["num_kv_heads"],
            head_dim_qk=p1["head_dim_qk"],
            q_data_type=p1["dtype"],
            causal=True,
            lse_mode="base2",
            backend=backend,
            kv_layout="HND",
        )
    g.replay()  # the rejected plan left the p2 plan in place
    torch.cuda.synchronize()
    torch.testing.assert_close(out[:total2].float(), ref_out2, **OUT_TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_replan_sibling_replay_without_sync(backend):
    """capture -> re-plan(sibling) -> replay matches the oracle, for a
    same-shape sibling and for a smaller one; the re-plan is the per-step
    host path and does not synchronize."""
    p1 = make_problem(seed=62, **_SHAPE)
    _resolve_or_skip(p1, backend)
    dev = torch.device(p1["device"])
    total1 = int(p1["qo_indptr_cpu"][-1])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p1["q"].clone(), p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.empty(
        total1, p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(total1, p1["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p1, backend)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)

    for seed, shrink in ((63, False), (64, True)):
        p2 = _sibling_batch(p1, seed=seed, shrink=shrink)
        total2 = int(p2["qo_indptr_cpu"][-1])
        q[:total2].copy_(p2["q"])
        k.copy_(p2["k_cache"])
        v.copy_(p2["v_cache"])
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _plan(attn, p2, backend)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        g.replay()
        torch.cuda.synchronize()
        ref_out, ref_lse = _reference(p2)
        torch.testing.assert_close(out[:total2].float(), ref_out, **OUT_TOL)
        torch.testing.assert_close(lse[:total2], ref_lse, **LSE_TOL)
    assert attn.backend == attn._impl._frozen["backend"]


def test_plan_during_capture_raises():
    """plan() may not run while the current stream is capturing: its
    metadata copies and backend planning would be recorded into the graph
    instead of executed."""
    p = make_problem(seed=66, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = p["q"], p["k_cache"], p["v_cache"]
    out = torch.empty(
        q.shape[0], p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p, "fa2")
    attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
        with pytest.raises(RuntimeError, match="during CUDA graph capture"):
            _plan(attn, p, "fa2")
    # the capture itself is intact and computes the planned batch
    g.replay()
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def test_eager_run_during_capture_raises():
    """An instance built without ``graph_capacity`` / ``use_cuda_graph=True``
    reserves nothing: a graph captured around its run() would keep launching
    that plan's kernels on that plan's buffers and never follow a later
    plan().  run() refuses the capture and the instance stays usable."""
    p = make_problem(seed=67, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev))
    q, k, v = p["q"], p["k_cache"], p["v_cache"]
    out = torch.empty(
        q.shape[0], p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p, "fa2")
    attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out.zero_()  # the capture itself is not empty
        with pytest.raises(RuntimeError, match="cannot run inside CUDA graph capture"):
            attn.run(q, (k, v), out=out, lse=lse)
    # no kernel of the instance went into the graph: replay only zeroes ``out``
    g.replay()
    torch.cuda.synchronize()
    assert not out.any()
    # and the published plan still runs eagerly
    attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def test_targets_skip_derived_forms_not_produced():
    """Derivation is per-backend demand: a form the chosen backend did not
    request may be None in the fresh Derived, and staging must skip it rather
    than copy None into the reserved buffer."""
    p = make_problem(seed=68, **_SHAPE)
    md = make_metadata(p)
    gb = GraphBuffers(GraphCapacity.from_metadata(md), torch.device(p["device"]))
    fresh = md.derived(
        needs={
            "q_seq_lens",
            "cum_kv_seq_lens",
            "kv_page_indptr",
            "kv_page_indices",
            "block_tables",
        },
        max_kv_len=gb.capacity.max_kv_len,
    )
    full = gb.targets(md, fresh)
    partial = gb.targets(md, dataclasses.replace(fresh, q_seq_lens=None))
    assert len(partial) == len(full) - 1
    assert all(src is not None for _, src in partial)
    assert not any(dst is gb.q_seq_lens for dst, _ in partial)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("input_form", ["block_tables", "page_indices"])
def test_replan_toggles_padding_rows(backend, input_form):
    """Graph mode: the capture batch stays fixed (batch size, total query
    tokens, maxes, table width) while a row toggles between live and padding
    (kv_len 0) across re-plans - what an engine's graph bucket sees as
    requests come and go.  Each replay computes the live rows of the batch
    it was re-planned for; padding rows are not read (their contents are
    unspecified and may be left unwritten)."""
    pool = 24
    a, live_a, pad_a = _padded_problem(
        seed=71,
        input_form=input_form,
        style="vllm",
        kv_lens=(37, 20, 64, 0, 9),
        pool=pool,
    )
    b, live_b, pad_b = _padded_problem(
        seed=73,
        input_form=input_form,
        style="vllm",
        kv_lens=(37, 0, 64, 12, 9),
        pool=pool,
    )
    assert int(pad_a[3]) and int(pad_b[1]) and a["max_kv_len"] == b["max_kv_len"]
    _resolve_or_skip(a, backend)
    dev = torch.device(a["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = a["q"].clone(), a["k_cache"].clone(), a["v_cache"].clone()
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], a["num_qo_heads"], dtype=torch.float32, device=dev)

    def plan(p):
        attn.plan(
            make_metadata(p),
            num_qo_heads=p["num_qo_heads"],
            num_kv_heads=p["num_kv_heads"],
            head_dim_qk=p["head_dim_qk"],
            q_data_type=p["dtype"],
            causal=True,
            lse_mode="base2",
            backend=backend,
            kv_layout="HND",
        )

    def reference(p):
        return reference_paged_prefill(
            p["q"],
            p["k_ref"],
            p["v_ref"],
            p["qo_indptr_cpu"],
            p["kv_seq_lens_cpu"],
            p["block_tables"] if input_form == "block_tables" else None,
            p["page_size"],
            True,
            kv_page_indices=p["kv_page_indices"],
        )

    def check(p, live):
        torch.cuda.synchronize()
        ref_out, ref_lse = reference(p)
        m = live.to(dev)
        assert torch.isfinite(out.float()[m]).all()
        torch.testing.assert_close(out.float()[m], ref_out[m], **OUT_TOL)
        torch.testing.assert_close(lse[m], ref_lse[m], **LSE_TOL)

    if backend == "cake":
        # ledger M19: the cake kernel hangs on a kv_len == 0 request, so the
        # backend declines padding rows (an explicit pin surfaces it)
        with pytest.raises(ValueError, match="kv_len == 0"):
            plan(a)
        return
    plan(a)
    assert attn.backend != "cake"
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    g.replay()
    check(a, live_a)

    # row 1 live -> padding, row 3 padding -> live; same capture shapes
    q.copy_(b["q"])
    k.copy_(b["k_cache"])
    v.copy_(b["v_cache"])
    plan(b)
    g.replay()
    check(b, live_b)

    # and back
    q.copy_(a["q"])
    k.copy_(a["k_cache"])
    v.copy_(a["v_cache"])
    plan(a)
    g.replay()
    check(a, live_a)


# ---------------------------------------------------------------------------
# Review follow-ups: schedule-upload ordering, capture-row binding, stream
# binding, the frozen resolution on a re-plan, padding rows in a flat first batch
# ---------------------------------------------------------------------------


def _capture(attn, p, backend, *, rows=None):
    """plan + warm-up + capture on ``rows``-sized buffers (default: the batch)."""
    dev = torch.device(p["device"])
    total = int(p["qo_indptr_cpu"][-1])
    rows = total if rows is None else rows
    q = torch.zeros(
        rows, p["num_qo_heads"], p["head_dim_qk"], dtype=p["dtype"], device=dev
    )
    q[:total] = p["q"]
    k, v = p["k_cache"].clone(), p["v_cache"].clone()
    out = torch.empty(
        rows, p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(rows, p["num_qo_heads"], dtype=torch.float32, device=dev)
    _plan(attn, p, backend)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    return g, q, k, v, out, lse


def test_replan_waits_for_the_previous_schedule_upload():
    """The fa wrapper uploads every plan's kernel schedule from ONE pinned
    host buffer with an asynchronous copy.  With the device lagging, the
    sequence plan(A); replay; plan(B); replay must not let B's plan
    rewrite the host buffer before A's upload executed — or replay A runs
    with B's schedule (request/tile indices, merge offsets) and is wrong."""
    p1 = make_problem(seed=90, **_SHAPE)
    _resolve_or_skip(p1, "fa2")
    attn = PagedAttention(
        scratch_workspace(torch.device(p1["device"])), use_cuda_graph=True
    )
    g, q, k, v, out, lse = _capture(attn, p1, "fa2")
    p2 = _sibling_batch(p1, seed=91)
    total = int(p1["qo_indptr_cpu"][-1])
    ref1, ref2 = _reference(p1), _reference(p2)
    for _ in range(3):
        q.copy_(p1["q"])
        k.copy_(p1["k_cache"])
        v.copy_(p1["v_cache"])
        torch.cuda.synchronize()
        torch.cuda._sleep(200_000_000)  # the device falls behind the host
        _plan(attn, p1, "fa2")
        g.replay()
        out_a, lse_a = out.clone(), lse.clone()  # stream-ordered snapshot of A
        q.copy_(p2["q"])
        k.copy_(p2["k_cache"])
        v.copy_(p2["v_cache"])
        _plan(attn, p2, "fa2")  # must wait for A's upload
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_a[:total].float(), ref1[0], **OUT_TOL)
        torch.testing.assert_close(lse_a[:total], ref1[1], **LSE_TOL)
        torch.testing.assert_close(out[:total].float(), ref2[0], **OUT_TOL)
        torch.testing.assert_close(lse[:total], ref2[1], **LSE_TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_capture_on_smaller_buffers_binds_the_row_count(backend):
    """Capture buffers smaller than the capacity are legal, but the graph
    captured on them must never replay a batch with more rows: the first
    run() binds the row count and a later re-plan past it is rejected
    before anything is staged."""
    p1 = make_problem(seed=92, **_SHAPE)
    _resolve_or_skip(p1, backend)
    dev = torch.device(p1["device"])
    cap = _graph_capacity_of(p1, extra_rows=16, extra_q=8)
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)
    total = int(p1["qo_indptr_cpu"][-1])
    g, q, k, v, out, lse = _capture(attn, p1, backend)  # rows == total < capacity
    assert attn._impl._graph.rows == total
    p2 = _sibling_batch(p1, seed=93)  # same row count: fine
    q.copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    _plan(attn, p2, backend)
    g.replay()
    torch.cuda.synchronize()
    ref = _reference(p2)
    torch.testing.assert_close(out.float(), ref[0], **OUT_TOL)
    # one more query token than the buffers hold, still inside the capacity
    q_lens = p1["qo_indptr_cpu"].diff().clone()
    q_lens[0] += 1
    kv_lens = torch.maximum(p1["kv_seq_lens_cpu"], q_lens)
    qo = torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(q_lens, 0, dtype=torch.int32)]
    )
    md = make_metadata(p1)
    bigger = PagedAttentionMetadata.dense(
        qo.to(dev),
        kv_lens.to(dev),
        md.block_tables,
        page_size=md.page_size,
        max_q_len=int(q_lens.max()),
        max_kv_len=int(kv_lens.max()),
        qo_indptr_cpu=qo,
        kv_seq_lens_cpu=kv_lens,
    )
    assert bigger.total_q_tokens == total + 1 <= cap.total_q_tokens
    assert bigger.max_q_len <= cap.max_q_len
    with pytest.raises(ValueError, match="rows"):
        _plan(attn, p1, backend, bigger)
    g.replay()  # the rejected re-plan left p2's plan in place
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref[0], **OUT_TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_replan_on_another_stream_orders_and_replays(backend):
    """Capture on a dedicated capture stream, then re-plan and replay on a
    serving stream (and a third stream): each cross-stream re-plan orders its
    staging copies after the previous plan's stream via wait_stream() without
    host synchronization, rebinds gb.stream, and replays the new batch."""
    p1 = make_problem(seed=94, **_SHAPE)
    _resolve_or_skip(p1, backend)
    p2 = _sibling_batch(p1, seed=95, shrink=True)
    p3 = _sibling_batch(p1, seed=96, shrink=True)
    dev = torch.device(p1["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)

    q = p1["q"].clone()
    k = p1["k_cache"].clone()
    v = p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)

    # First plan, warm-up and capture on a dedicated capture stream (engine pattern).
    capture_stream = torch.cuda.Stream(device=dev)
    capture_stream.wait_stream(torch.cuda.current_stream(dev))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(capture_stream):
        _plan(attn, p1, backend)
        assert attn._impl._graph.stream == capture_stream
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
        with torch.cuda.graph(g, stream=capture_stream):
            attn.run(q, (k, v), out=out, lse=lse)

    # Serve on the default stream: cross-stream re-plan orders after
    # capture_stream via wait_stream() without host sync.
    default_stream = torch.cuda.current_stream(dev)
    assert default_stream != capture_stream
    torch.cuda.synchronize()
    rows2 = p2["q"].shape[0]
    q[:rows2].copy_(p2["q"])
    k.copy_(p2["k_cache"])
    v.copy_(p2["v_cache"])
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _plan(attn, p2, backend)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert attn._impl._graph.stream == default_stream

    # Drain p2's plan upload (so fa2's upload-event check is already complete),
    # then test REAL cross-stream overlap with NO host sync between streams:
    # stall default_stream before g.replay() + snapshot, immediately re-plan p3
    # and replay on third_stream, and verify the handoff did not host-sync and
    # neither batch's output was corrupted by the other stream.
    torch.cuda.synchronize()
    torch.cuda._sleep(100_000_000)
    g.replay()
    out2_snap = out[:rows2].clone()
    lse2_snap = lse[:rows2].clone()
    busy = torch.cuda.Event()
    busy.record(default_stream)

    third_stream = torch.cuda.Stream(device=dev)
    rows3 = p3["q"].shape[0]
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.stream(third_stream):
            _plan(attn, p3, backend)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert not busy.query(), "cross-stream re-plan synchronized the host"
    assert attn._impl._graph.stream == third_stream
    with torch.cuda.stream(third_stream):
        # _plan() already ordered third_stream after default_stream via
        # wait_stream(), so overwriting the shared inputs and replaying here
        # executes strictly after default_stream's g.replay() + snapshots.
        q[:rows3].copy_(p3["q"])
        k.copy_(p3["k_cache"])
        v.copy_(p3["v_cache"])
        g.replay()
    torch.cuda.synchronize()
    ref_out2, ref_lse2 = _reference(p2)
    ref_out3, ref_lse3 = _reference(p3)
    assert not torch.allclose(
        ref_out2[: min(rows2, rows3)], ref_out3[: min(rows2, rows3)]
    )
    torch.testing.assert_close(out2_snap.float(), ref_out2, **OUT_TOL)
    torch.testing.assert_close(lse2_snap, ref_lse2, **LSE_TOL)
    torch.testing.assert_close(out[:rows3].float(), ref_out3, **OUT_TOL)
    torch.testing.assert_close(lse[:rows3], ref_lse3, **LSE_TOL)


def test_failed_cross_stream_replan_rolls_back_and_orders_previous_stream(monkeypatch):
    """If staging / backend.plan() fails during a cross-stream re-plan on s2,
    Transaction rolls back on s2, prev_stream (s1) waits on s2, gb.stream is
    restored to s1, and an immediate replay on s1 computes the previous batch."""
    p1 = make_problem(seed=98, **_SHAPE)
    _resolve_or_skip(p1, "trtllm-gen")
    p2 = _sibling_batch(p1, seed=99, shrink=True)
    dev = torch.device(p1["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)

    q = p1["q"].clone()
    k = p1["k_cache"].clone()
    v = p1["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p1["num_qo_heads"], p1["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p1["num_qo_heads"], dtype=torch.float32, device=dev)

    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    s1.wait_stream(torch.cuda.current_stream(dev))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s1):
        _plan(attn, p1, "trtllm-gen")
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
        with torch.cuda.graph(g, stream=s1):
            attn.run(q, (k, v), out=out, lse=lse)
    assert attn._impl._graph.stream == s1

    def boom(*args, **kwargs):
        raise RuntimeError("injected cross-stream plan failure")

    monkeypatch.setattr(attn._impl._active, "plan", boom)
    with (
        torch.cuda.stream(s2),
        pytest.raises(RuntimeError, match="injected cross-stream plan failure"),
    ):
        _plan(attn, p2, "trtllm-gen")
    assert attn._impl._graph.stream == s1
    with torch.cuda.stream(s1):
        g.replay()
    torch.cuda.synchronize()
    ref_out1, ref_lse1 = _reference(p1)
    torch.testing.assert_close(out.float(), ref_out1, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse1, **LSE_TOL)


def test_failed_replan_before_staging_keeps_previous_stream():
    """A rejected cross-stream re-plan that fails before staging (e.g.
    semantic drift) leaves gb.stream bound to the previous plan's stream."""
    p = make_problem(seed=97, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s1):
        _plan(attn, p, "fa2")
    assert attn._impl._graph.stream == s1
    with (
        torch.cuda.stream(s2),
        pytest.raises(ValueError, match="CUDA graph re-plan"),
    ):
        _plan_with(attn, p, backend="fa2", causal=False)
    assert attn._impl._graph.stream == s1


def test_replan_reuses_the_pinned_resolution(monkeypatch):
    """A re-plan with the pinned Resolution stays inside it, narrowed to the
    frozen backend: no level-1 resolution per step, and explain() keeps the
    resolve-time exclusions and marks the other candidates frozen out."""
    from flashinfer.experimental.paged_attention import _controller

    p = make_problem(seed=95, **_SHAPE)
    attn = PagedAttention(
        scratch_workspace(torch.device(p["device"])), use_cuda_graph=True
    )
    pinned = _resolve_or_skip(p, "auto")
    _plan(attn, p, pinned)
    before = attn.explain()
    frozen = attn._impl._frozen["backend"]
    candidates = attn._impl._resolution.backends

    def boom(*args, **kwargs):
        raise AssertionError("level-1 resolution re-run by a pinned re-plan")

    monkeypatch.setattr(_controller, "resolve_paged_attention", boom)
    _plan(attn, _sibling_batch(p, seed=96, shrink=True), pinned)
    after = attn.explain()
    assert f"chosen: {frozen}" in after
    for line in before.splitlines():
        if line.startswith("excluded "):
            assert line in after
    assert attn._impl._resolution.backends == (frozen,)
    if len(candidates) > 1:
        assert "froze" in after


def test_flat_first_batch_with_padding_rows_infers_a_capacity():
    """A flat first batch whose padding rows (kv_len == 0) own no page has
    fewer page ids than requests; inferring the capacity from it must hold."""
    dev = torch.device("cuda:0")
    qo = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
    kv = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
    ids = torch.tensor([5, 6, 7], dtype=torch.int32)
    md = PagedAttentionMetadata.csr(
        qo.to(dev),
        kv.to(dev),
        ids.to(dev),
        page_size=1,
        max_q_len=1,
        max_kv_len=1,
        qo_indptr_cpu=qo,
        kv_seq_lens_cpu=kv,
    )
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    attn.plan(
        md,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        q_data_type=torch.bfloat16,
        causal=True,
        lse_mode="base2",
        backend="fa2",
        kv_layout="HND",
    )
    cap = attn._impl._graph.capacity
    assert (cap.batch_size, cap.flat_capacity) == (4, 3)


# ---------------------------------------------------------------------------
# Ledger M17: q_len == 0 rows across graph re-plans
# ---------------------------------------------------------------------------

_HEADS = dict(num_qo_heads=8, num_kv_heads=2, head_dim_qk=128, dtype=torch.bfloat16)


def _lengths_problem(seed, q_lens, kv_lens, *, page_size=16, pool=24):
    """build_problem() with explicit lengths and a fixed KV pool size (graph
    tests swap pools of equal size); q_len 0 rows are legal."""
    pages = sum((kv + page_size - 1) // page_size for kv in kv_lens)
    assert pages < pool
    return build_problem(
        list(q_lens),
        list(kv_lens),
        page_size=page_size,
        seed=seed,
        pool_slack=pool - pages,
        **_HEADS,
    )


def _capture_run(attn, q, k, v, out, lse):
    """warm-up on a side stream, then capture one run()."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q, (k, v), out=out, lse=lse)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q, (k, v), out=out, lse=lse)
    return g


def _check_rows(p, out, lse, rows):
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(p)
    torch.testing.assert_close(out[:rows].float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse[:rows], ref_lse, **LSE_TOL)


@pytest.mark.parametrize("backend", BACKENDS)
def test_replan_toggles_zero_q_rows(backend):
    """Graph mode: a request toggles between live and q_len 0 across re-plans
    while the capture shapes stay fixed (batch size, total query tokens, table
    width, maxes).  Rows with q_len 0 own no output row, so every output row
    of each batch is live and compared."""
    a = _lengths_problem(81, (5, 1, 7, 1, 3), (37, 20, 64, 12, 9))
    b = _lengths_problem(83, (5, 0, 7, 2, 3), (37, 20, 64, 12, 9))
    c = _lengths_problem(85, (5, 2, 7, 0, 3), (37, 20, 64, 12, 9))
    assert a["qo_indptr_cpu"][-1] == b["qo_indptr_cpu"][-1] == c["qo_indptr_cpu"][-1]
    assert b["block_tables"].shape == a["block_tables"].shape
    _resolve_or_skip(a, backend)
    dev = torch.device(a["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = a["q"].clone(), a["k_cache"].clone(), a["v_cache"].clone()
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], a["num_qo_heads"], dtype=torch.float32, device=dev)
    rows = q.shape[0]

    _plan(attn, a, backend)
    g = _capture_run(attn, q, k, v, out, lse)
    g.replay()
    _check_rows(a, out, lse, rows)
    for p in (b, c, a):
        q.copy_(p["q"])
        k.copy_(p["k_cache"])
        v.copy_(p["v_cache"])
        _plan(attn, p, backend)
        g.replay()
        _check_rows(p, out, lse, rows)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("style", ["q_zero", "vllm"])
def test_decode_bucket_replan_with_zero_q_tail_rows(backend, style):
    """A decode graph bucket (max_q_len 1, one token per request) captured
    full, then re-planned with its last two requests padded out: q_len 0
    (``style="q_zero"``: KV kept; ``"vllm"``: KV 0 as well, vLLM's padded
    tail).  The batch now has fewer tokens than the capture buffers hold; the
    live prefix must match.  Pins the cuDNN LSE layout at max_q_len 1: the
    padded (b, 1, h) stats are request-indexed, the packed rows token-indexed,
    and they differ once a q_len 0 row precedes a live one - so the graph-mode
    plan must not take the ``view`` path."""
    kv = (20, 40, 9, 33)
    full = _lengths_problem(91, (1, 1, 1, 1), kv)
    padded = _lengths_problem(
        93, (1, 1, 0, 0), kv if style == "q_zero" else (20, 40, 0, 0)
    )
    mixed = _lengths_problem(95, (1, 0, 1, 0), kv)  # a q_len 0 row before a live one
    if backend == "cake" and style == "vllm":
        pytest.skip("cake declines kv_len == 0 rows (ledger M19)")
    _resolve_or_skip(full, backend)
    dev = torch.device(full["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    q, k, v = full["q"].clone(), full["k_cache"].clone(), full["v_cache"].clone()
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], full["num_qo_heads"], dtype=torch.float32, device=dev)

    _plan(attn, full, backend)
    g = _capture_run(attn, q, k, v, out, lse)
    g.replay()
    _check_rows(full, out, lse, 4)
    for p in (padded, mixed, full):
        n = int(p["qo_indptr_cpu"][-1])
        q[:n].copy_(p["q"])
        k.copy_(p["k_cache"])
        v.copy_(p["v_cache"])
        _plan(attn, p, backend)
        g.replay()
        _check_rows(p, out, lse, n)


def test_fa2_graph_replan_accepts_causal_q_gt_kv_fill_rows():
    """SGLang DRAFT_EXTEND_V2 fill-row shape on a graph instance: causal rows
    with q_len = 4 > kv_len = 1 at page_size = 1 (flat form) are accepted by
    fa2 at capture and across re-plans, writing (0, -inf) for the 3 fully
    masked rows of each fill request while live requests match the oracle."""
    dev = torch.device("cuda:0")
    hq, hk, d, page_size, b, draft = 8, 2, 128, 1, 4, 4
    cap = GraphCapacity(
        batch_size=b,
        total_q_tokens=b * draft,
        max_q_len=draft,
        max_kv_len=64,
        page_size=page_size,
        kv_input_form="page_indices",
        flat_capacity=b * 64,
    )
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)
    gen = torch.Generator(device=dev).manual_seed(710)
    num_pages = 300
    k_cache = torch.randn(
        num_pages, page_size, hk, d, dtype=torch.bfloat16, device=dev, generator=gen
    )
    v_cache = torch.randn(
        num_pages, page_size, hk, d, dtype=torch.bfloat16, device=dev, generator=gen
    )
    q = torch.randn(b * draft, hq, d, dtype=torch.bfloat16, device=dev, generator=gen)
    out = torch.full_like(q, float("nan"))
    lse = torch.full((b * draft, hq), float("nan"), dtype=torch.float32, device=dev)

    def _plan_lens(kv_lens_list):
        qo_cpu = torch.arange(b + 1, dtype=torch.int32) * draft
        kv_cpu = torch.tensor(kv_lens_list, dtype=torch.int32)
        total_pages = int(kv_cpu.sum())
        page_ids = torch.arange(total_pages, dtype=torch.int32, device=dev)
        md = PagedAttentionMetadata.csr(
            qo_indptr=qo_cpu.to(dev),
            kv_seq_lens=kv_cpu.to(dev),
            kv_page_indices=page_ids,
            page_size=page_size,
            max_q_len=draft,
            max_kv_len=int(kv_cpu.max()),
            qo_indptr_cpu=qo_cpu,
            kv_seq_lens_cpu=kv_cpu,
        )
        attn.plan(
            md,
            num_qo_heads=hq,
            num_kv_heads=hk,
            head_dim_qk=d,
            q_data_type=torch.bfloat16,
            kv_layout="NHD",
            causal=True,
            lse_mode="base2",
            backend="fa2",
        )
        return qo_cpu, kv_cpu, page_ids

    # Capture with every row as a fill row (q_len=4 > kv_len=1).
    qo1, kv1, ids1 = _plan_lens([1, 1, 1, 1])
    g = _capture_run(attn, q, k_cache, v_cache, out, lse)

    # Replay with mixed live and fill rows.
    qo2, kv2, ids2 = _plan_lens([32, 16, 1, 1])
    out.fill_(float("nan"))
    lse.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()

    ref_out, ref_lse = reference_paged_prefill(
        q,
        k_cache,
        v_cache,
        qo2,
        kv2,
        None,
        page_size,
        True,
        kv_layout="NHD",
        kv_page_indices=ids2,
    )
    # Requests 0 and 1 (live) and last row of fill requests 2 and 3 match oracle;
    # first 3 rows of each fill request are fully masked -> (0, -inf).
    for req_idx in (2, 3):
        s = req_idx * draft
        assert (out[s : s + draft - 1] == 0).all()
        assert torch.isneginf(lse[s : s + draft - 1]).all()
    live_rows = list(range(0, 2 * draft)) + [
        2 * draft + draft - 1,
        3 * draft + draft - 1,
    ]
    torch.testing.assert_close(out[live_rows].float(), ref_out[live_rows], **OUT_TOL)
    torch.testing.assert_close(lse[live_rows], ref_lse[live_rows], **LSE_TOL)


# ---------------------------------------------------------------------------
# Ledger M18: cake binds q / k_cache / v_cache through TMA descriptors that are
# created eagerly and pinned at capture; a binding first seen inside capture
# is refused by the kernel ("prewarm each Cake FMHA tensor/layout binding
# before CUDA Graph capture").  The rule: run() the exact q, k_cache and
# v_cache tensors (storage, shape, strides) once eagerly before capturing
# them; out and lse are ordinary pointers and may be fresh.
# ---------------------------------------------------------------------------


def _cake_buffers(p):
    dev = torch.device(p["device"])
    q, k, v = p["q"].clone(), p["k_cache"].clone(), p["v_cache"].clone()
    out = torch.empty(
        q.shape[0], p["num_qo_heads"], p["head_dim_vo"], dtype=q.dtype, device=dev
    )
    lse = torch.empty(q.shape[0], p["num_qo_heads"], dtype=torch.float32, device=dev)
    return q, k, v, out, lse


def test_cake_capture_requires_an_eager_run_on_the_captured_tensors():
    """Cake under capture (ledger M18).  A Cake program that is built on first
    use refuses a run() on q/k/v never seen eagerly, inside the capture, with
    the kernel's prewarm message, and leaves the instance, the stream and the
    device usable; after one eager run() on those tensors the capture succeeds.
    A program that ships prebuilt (the BF16 causal LSE form since the upstream
    AOT context programs) captures directly.  Either way the replay is correct.
    Two buffer sets stand in for a benchmark's cold-L2 rotation: each follows
    the same rule."""
    p = make_problem(seed=41, **_SHAPE)
    _resolve_or_skip(p, "cake")
    dev = torch.device(p["device"])
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    _plan(attn, p, "cake")
    assert attn.backend == "cake"
    ref_out, ref_lse = _reference(p)
    first, second = _cake_buffers(p), _cake_buffers(p)

    def capture(bufs):
        q, k, v, out, lse = bufs
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            attn.run(q, (k, v), out=out, lse=lse)
        return g

    def check(bufs, g):
        _, _, _, out, lse = bufs
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
        torch.testing.assert_close(lse, ref_lse, **LSE_TOL)

    def capture_cold(bufs):
        # never run eagerly: either the program is prebuilt and captures, or
        # the capture is refused cleanly and one eager run() on the exact
        # tensors is the prewarm
        try:
            return capture(bufs)
        except RuntimeError as exc:
            assert "prewarm each Cake FMHA" in str(exc)
        assert not torch.cuda.is_current_stream_capturing()
        torch.cuda.synchronize()
        q, k, v, out, lse = bufs
        attn.run(q, (k, v), out=out, lse=lse)
        torch.cuda.synchronize()
        return capture(bufs)

    g1 = capture_cold(first)
    check(first, g1)

    # the second buffer set is a new binding: same rule
    g2 = capture_cold(second)
    check(second, g2)
    check(first, g1)  # the first graph is unaffected

    # out / lse are not part of the binding: fresh ones capture fine
    q, k, v, _, _ = first
    fresh = (q, k, v, torch.empty_like(first[3]), torch.empty_like(first[4]))
    check(fresh, capture(fresh))


# ---------------------------------------------------------------------------
# Review round 3 (Codex R1 / R2): post-processing after the live rows grow,
# capacity inference for zero-query and over-declared first batches
# ---------------------------------------------------------------------------


def _single_request_metadata(p, n, dev):
    qo = torch.tensor([0, n], dtype=torch.int32)
    kv = p["kv_seq_lens_cpu"][:1].clone()
    return PagedAttentionMetadata.dense(
        qo.to(dev),
        kv.to(dev),
        p["block_tables"][:1],
        page_size=p["page_size"],
        max_q_len=n,
        max_kv_len=int(kv.max()),
        qo_indptr_cpu=qo,
        kv_seq_lens_cpu=kv,
    )


def _one_request_pool(seed, *, kv_len, pages, page_size, hq, hk, d, dtype, kv_dtype):
    """One request over ``pages`` physical pages (all referenced), K/V random;
    fp8 KV quantized per tensor the way make_problem() does."""
    g = torch.Generator(device="cuda:0").manual_seed(seed)
    dev = torch.device("cuda:0")
    k = torch.randn(pages, hk, page_size, d, dtype=dtype, device=dev, generator=g)
    v = torch.randn(pages, hk, page_size, d, dtype=dtype, device=dev, generator=g)
    k_ref, v_ref, k_scale, v_scale = k, v, None, None
    if kv_dtype is not None:
        k_scale = float(k.abs().amax().item()) / 448.0
        v_scale = 2.0  # a descale the eye can see
        k = (k.float() / k_scale).to(kv_dtype)
        v = (v.float() / v_scale).to(kv_dtype)
        k_ref, v_ref = k.float() * k_scale, v.float() * v_scale
    kv = torch.tensor([kv_len], dtype=torch.int32)
    return dict(
        device="cuda:0",
        num_qo_heads=hq,
        num_kv_heads=hk,
        head_dim_qk=d,
        head_dim_vo=d,
        page_size=page_size,
        dtype=dtype,
        kv_dtype=kv_dtype,
        k_cache=k,
        v_cache=v,
        k_ref=k_ref,
        v_ref=v_ref,
        k_scale=k_scale,
        v_scale=v_scale,
        kv_seq_lens_cpu=kv,
        kv_seq_lens=kv.to(dev),
        block_tables=torch.arange(pages, dtype=torch.int32, device=dev).view(1, pages),
    )


@pytest.mark.parametrize("lse_mode", ["base2", "basee"])
@pytest.mark.parametrize("kv", ["bf16", "fp8"])
def test_graph_growth_covers_lse_fold_and_v_scale(kv, lse_mode):
    """Capture with 2 live rows out of a capacity of 8, re-plan to 8 rows,
    replay, then back to 2 and 5: every live row must carry the LSE base fold
    and the fp8 V descale.  Before the fix both were captured for the first
    batch's row prefix only, so rows 2..7 came back in base 2 and unscaled
    (review R1)."""
    kv_dtype = torch.float8_e4m3fn if kv == "fp8" else None
    p = _one_request_pool(
        200,
        kv_len=64,
        pages=4,
        page_size=16,
        hq=8,
        hk=2,
        d=128,
        dtype=torch.bfloat16,
        kv_dtype=kv_dtype,
    )
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    q8 = torch.randn(
        8, p["num_qo_heads"], p["head_dim_qk"], dtype=p["dtype"], device=dev
    )
    cap = GraphCapacity(
        batch_size=1,
        total_q_tokens=8,
        max_q_len=8,
        max_kv_len=64,
        page_size=16,
        table_width=4,
    )
    attn = PagedAttention(scratch_workspace(dev), graph_capacity=cap)
    plan_kw = dict(
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        kv_data_type=p.get("kv_dtype"),
        causal=True,
        lse_mode=lse_mode,
        backend="fa2",
        kv_layout="HND",
    )
    attn.plan(_single_request_metadata(p, 2, dev), **plan_kw)
    out = torch.full(
        (8, p["num_qo_heads"], p["head_dim_vo"]), 7.0, dtype=q8.dtype, device=dev
    )
    lse = torch.full((8, p["num_qo_heads"]), 7.0, dtype=torch.float32, device=dev)
    k, v = p["k_cache"], p["v_cache"]
    run_kw = dict(out=out, lse=lse, k_scale=p.get("k_scale"), v_scale=p.get("v_scale"))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            attn.run(q8, (k, v), **run_kw)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn.run(q8, (k, v), **run_kw)
    for n in (2, 8, 2, 5):
        md = _single_request_metadata(p, n, dev)
        attn.plan(md, **plan_kw)
        g.replay()
        torch.cuda.synchronize()
        ref_out, ref_lse = reference_paged_prefill(
            q8[:n],
            p["k_ref"],
            p["v_ref"],
            md.qo_indptr_cpu,
            md.kv_seq_lens_cpu,
            p["block_tables"],
            p["page_size"],
            True,
            lse_base="e" if lse_mode == "basee" else "2",
        )
        torch.testing.assert_close(out[:n].float(), ref_out, **OUT_TOL)
        torch.testing.assert_close(lse[:n], ref_lse, **LSE_TOL)


def test_inferred_capacity_accepts_a_zero_query_first_batch():
    """use_cuda_graph=True with q_lens=[1, 0] (a padded decode capture) must
    infer a capacity and run; total_q_tokens < batch_size is legal (R2)."""
    p = make_problem(seed=201, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    qo = torch.tensor([0, 1, 1], dtype=torch.int32)
    kv = torch.tensor([16, 16], dtype=torch.int32)
    md = PagedAttentionMetadata.dense(
        qo.to(dev),
        kv.to(dev),
        p["block_tables"][:2],
        page_size=p["page_size"],
        max_q_len=1,
        max_kv_len=16,
        qo_indptr_cpu=qo,
        kv_seq_lens_cpu=kv,
    )
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    attn.plan(
        md,
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        causal=True,
        lse_mode="base2",
        backend="fa2",
        kv_layout="HND",
    )
    cap = attn._impl._graph.capacity
    assert (cap.batch_size, cap.total_q_tokens, cap.max_q_len) == (2, 1, 1)
    out, lse = attn.run(p["q"][:1], (p["k_cache"], p["v_cache"]))
    torch.cuda.synchronize()
    ref_out, ref_lse = reference_paged_prefill(
        p["q"][:1],
        p["k_ref"],
        p["v_ref"],
        qo,
        kv,
        p["block_tables"][:2],
        p["page_size"],
        True,
    )
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


def test_inferred_capacity_covers_a_declared_max_q_len():
    """A first batch that declares max_q_len above its own longest request
    (a bucket sized for speculative drafts) infers total_q_tokens >= max_q_len
    instead of failing the capacity invariant (R2 / CR03)."""
    p = make_problem(seed=202, **_SHAPE)
    _resolve_or_skip(p, "fa2")
    dev = torch.device(p["device"])
    qo = torch.tensor([0, 1, 2], dtype=torch.int32)
    kv = torch.tensor([32, 48], dtype=torch.int32)
    md = PagedAttentionMetadata.dense(
        qo.to(dev),
        kv.to(dev),
        p["block_tables"][:2],
        page_size=p["page_size"],
        max_q_len=8,
        max_kv_len=48,
        qo_indptr_cpu=qo,
        kv_seq_lens_cpu=kv,
    )
    attn = PagedAttention(scratch_workspace(dev), use_cuda_graph=True)
    attn.plan(
        md,
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        causal=True,
        lse_mode="base2",
        backend="fa2",
        kv_layout="HND",
    )
    cap = attn._impl._graph.capacity
    assert (cap.total_q_tokens, cap.max_q_len) == (8, 8)
