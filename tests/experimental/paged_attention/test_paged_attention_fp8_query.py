"""An fp8 query through PagedAttention (experimental): fp8 e4m3 q over an fp8
e4m3 KV cache, with a bf16, fp16 or fp8 output (``plan(output_dtype=...)``)
and the query's dequantization scale (``run(q_scale=...)``).

trtllm-gen is the backend that declares the three (q, KV, output) dtype
triples; every GPU test here pins it and skips where it is not runnable.  The
oracle reads the dequantized q, K and V, so what it measures is the kernel:
the fp8 kernel multiplies in fp8, and the output tolerances are the ones the
legacy test of the same kernel uses for an fp8 q
(``tests/attention/test_trtllm_gen_attention_prefill.py``: rtol 4e-2 / atol
6e-2 for a 16-bit output, 5e-2 / 7e-2 for an fp8 output).  The LSE is checked
with the tolerance of every other test.

1.  the three output dtypes against the oracle: causal, non-causal, sliding
    window; HND and NHD; head dims 64 and 128; the library's own output and a
    caller buffer;
2.  the LSE in both bases, and no LSE;
3.  attention sinks;
4.  every declared page size above 16 and the flat page-id form;
5.  a strided q (a head slice of a fused QKV buffer);
6.  a CUDA-graph capture replayed across re-plans;
7.  ``backend="auto"`` resolves an fp8 q to trtllm-gen on SM100;
8.  the contract: an fp8 q needs an explicit ``output_dtype``, a 16-bit q
    takes its own dtype only, ``out`` must have the planned dtype, a pinned
    Resolution and a captured graph pin the output dtype, ``q_scale`` is
    validated and folds into the softmax scale for a 16-bit q too.
"""

import math

import pytest
import torch

from flashinfer.prefill import (
    GraphCapacity,
    PagedAttention,
    resolve_paged_attention,
)

from .paged_attention_reference import reference_paged_prefill, scratch_workspace
from .test_paged_attention_coverage import build_problem
from .test_paged_attention_prototype import LSE_TOL, OUT_TOL, make_metadata

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = "cuda:0"
E4M3 = torch.float8_e4m3fn
BACKEND = "trtllm-gen"
OUTPUT_DTYPES = [torch.bfloat16, torch.float16, E4M3]
_IDS = {torch.bfloat16: "bf16", torch.float16: "fp16", E4M3: "fp8"}

# the legacy tolerances of the fp8-q rows of this kernel
FP8_Q_OUT_TOL = {
    torch.bfloat16: dict(rtol=4e-2, atol=6e-2),
    torch.float16: dict(rtol=4e-2, atol=6e-2),
    E4M3: dict(rtol=5e-2, atol=7e-2),
}

_RAGGED = ([5, 17, 1, 9], [40, 17, 70, 33])
_ENVELOPES = {
    "causal": dict(causal=True),
    "noncausal": dict(causal=False),
    "window": dict(causal=True, window_left=16),
}


def _quantize(x, scale=None):
    """Per-tensor e4m3 quantization: the quantized tensor, the dequantized
    values the oracle reads, and the scale ``run()`` takes (``amax / 448``
    unless given)."""
    if scale is None:
        scale = float(x.abs().amax().item()) / torch.finfo(E4M3).max
    x8 = (x.float() / scale).to(E4M3)
    return x8, x8.float() * scale, scale


def _fp8_problem(q_lens, kv_lens, *, seed, scale=None, **kw):
    """``build_problem()`` in bf16 with q, K and V quantized to e4m3.  With
    ``scale`` the three share it (a captured graph bakes the scales, so the
    batches replayed through one graph must)."""
    shape = dict(num_qo_heads=8, num_kv_heads=2, head_dim_qk=128, page_size=16)
    shape.update(kw)
    p = build_problem(q_lens, kv_lens, dtype=torch.bfloat16, seed=seed, **shape)
    q, q_ref, q_scale = _quantize(p["q"], scale)
    k, k_ref, k_scale = _quantize(p["k_cache"], scale)
    v, v_ref, v_scale = _quantize(p["v_cache"], scale)
    return dict(
        p,
        q=q,
        q_ref=q_ref,
        q_scale=q_scale,
        k_cache=k,
        k_ref=k_ref,
        k_scale=k_scale,
        v_cache=v,
        v_ref=v_ref,
        v_scale=v_scale,
        dtype=E4M3,
        kv_dtype=E4M3,
    )


def _model_kw(p, **extra):
    kw = dict(
        num_qo_heads=p["num_qo_heads"],
        num_kv_heads=p["num_kv_heads"],
        head_dim_qk=p["head_dim_qk"],
        q_data_type=p["dtype"],
        kv_data_type=p["kv_dtype"],
        kv_layout=p.get("kv_layout", "HND"),
        causal=True,
    )
    kw.update(extra)
    return kw


def _resolve(p, backend=BACKEND, **extra):
    return resolve_paged_attention(
        device=torch.device(DEVICE),
        page_size=p["page_size"],
        kv_input_form=p.get("input_form", "block_tables"),
        backend=backend,
        **_model_kw(p, **extra),
    )


def _skip_unless_runnable(p, **extra):
    if torch.cuda.get_device_capability(DEVICE)[0] != 10:
        pytest.skip(f"{BACKEND} requires sm_10x")
    return _resolve(p, **extra)


def _plan(p, *, attn=None, backend=BACKEND, **extra):
    if attn is None:
        attn = PagedAttention(scratch_workspace(torch.device(DEVICE)))
    attn.plan(make_metadata(p), backend=backend, **_model_kw(p, **extra))
    return attn


def _run_kw(p, output_dtype, *, o_scale=1.0, **extra):
    """The scales of one fp8 launch: q's and K's dequantization scales, and
    V's with the output's quantization scale folded in (the legacy wrapper's
    convention: an fp8 output holds ``value / o_scale``)."""
    return dict(
        q_scale=p["q_scale"],
        k_scale=p["k_scale"],
        v_scale=p["v_scale"] / o_scale,
        **extra,
    )


def _reference(p, **kw):
    return reference_paged_prefill(
        p.get("q_ref", p["q"]),
        p["k_ref"],
        p["v_ref"],
        p["qo_indptr_cpu"],
        p["kv_seq_lens_cpu"],
        p["block_tables"],
        p["page_size"],
        kw.pop("causal", True),
        kv_layout=p.get("kv_layout", "HND"),
        **kw,
    )


def _assert_out(out, ref_out, output_dtype, *, o_scale=1.0):
    assert out.dtype == output_dtype
    torch.testing.assert_close(
        out.float() * o_scale, ref_out, **FP8_Q_OUT_TOL[output_dtype]
    )


def _o_scale(output_dtype):
    # a 16-bit output is written unscaled; an fp8 output gets a scale that
    # keeps the values inside the format's range
    return 0.75 if output_dtype == E4M3 else 1.0


# ---------------------------------------------------------------------------
# 1: the three output dtypes against the oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_dtype", OUTPUT_DTYPES, ids=_IDS.get)
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("envelope", list(_ENVELOPES))
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
@pytest.mark.parametrize("caller_out", [False, True], ids=["own_out", "caller_out"])
def test_fp8_query_matches_oracle(
    output_dtype, head_dim, envelope, kv_layout, caller_out
):
    env = _ENVELOPES[envelope]
    p = _fp8_problem(
        *_RAGGED,
        seed=11 + head_dim + len(envelope),
        head_dim_qk=head_dim,
        kv_layout=kv_layout,
    )
    plan_kw = dict(env, output_dtype=output_dtype, lse_mode="base2")
    res = _skip_unless_runnable(p, **plan_kw)
    assert res.backends == (BACKEND,)
    attn = _plan(p, **plan_kw)
    assert attn.backend == BACKEND
    o_scale = _o_scale(output_dtype)
    out_buf = (
        torch.empty(
            p["q"].shape[0],
            p["num_qo_heads"],
            head_dim,
            dtype=output_dtype,
            device=DEVICE,
        )
        if caller_out
        else None
    )
    out, lse = attn.run(
        p["q"],
        (p["k_cache"], p["v_cache"]),
        out=out_buf,
        **_run_kw(p, output_dtype, o_scale=o_scale),
    )
    assert (out is out_buf) == caller_out
    ref_out, ref_lse = _reference(p, **env)
    _assert_out(out, ref_out, output_dtype, o_scale=o_scale)
    assert lse.dtype == torch.float32
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


# ---------------------------------------------------------------------------
# 2: the LSE modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lse_mode", ["none", "base2", "basee"])
@pytest.mark.parametrize("output_dtype", OUTPUT_DTYPES, ids=_IDS.get)
def test_fp8_query_lse_modes(lse_mode, output_dtype):
    p = _fp8_problem(*_RAGGED, seed=23)
    plan_kw = dict(output_dtype=output_dtype, lse_mode=lse_mode)
    _skip_unless_runnable(p, **plan_kw)
    attn = _plan(p, **plan_kw)
    o_scale = _o_scale(output_dtype)
    out, lse = attn.run(
        p["q"],
        (p["k_cache"], p["v_cache"]),
        **_run_kw(p, output_dtype, o_scale=o_scale),
    )
    ref_out, ref_lse = _reference(p, lse_base="e" if lse_mode == "basee" else "2")
    _assert_out(out, ref_out, output_dtype, o_scale=o_scale)
    if lse_mode == "none":
        assert lse is None
    else:
        torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


# ---------------------------------------------------------------------------
# 3: attention sinks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_dtype", OUTPUT_DTYPES, ids=_IDS.get)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_fp8_query_with_sinks(output_dtype, head_dim):
    p = _fp8_problem(*_RAGGED, seed=31 + head_dim, head_dim_qk=head_dim)
    plan_kw = dict(output_dtype=output_dtype, lse_mode="base2", use_sinks=True)
    _skip_unless_runnable(p, **plan_kw)
    g = torch.Generator(device=DEVICE).manual_seed(31)
    sinks = torch.rand(p["num_qo_heads"], device=DEVICE, generator=g) * 5
    attn = _plan(p, **plan_kw)
    o_scale = _o_scale(output_dtype)
    out, lse = attn.run(
        p["q"],
        (p["k_cache"], p["v_cache"]),
        **_run_kw(p, output_dtype, o_scale=o_scale, sinks=sinks),
    )
    ref_out, ref_lse = _reference(p, sinks=sinks)
    _assert_out(out, ref_out, output_dtype, o_scale=o_scale)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)
    # the sinks really took softmax mass
    plain_out, _ = _reference(p)
    assert not torch.allclose(ref_out, plain_out, **OUT_TOL)


# ---------------------------------------------------------------------------
# 4: larger pages and the flat page-id form
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("page_size", [32, 64, 128, 256, 512, 1024])
@pytest.mark.parametrize("input_form", ["block_tables", "page_indices"])
def test_fp8_query_page_sizes_and_paging_forms(page_size, input_form):
    """Every page size trtllm-gen declares above the default 16: a long
    prefill with a history, a one-token request, a request of exactly one
    page (100 tokens where a page is shorter than its query) and one a token
    short of three pages; every query length within its KV length
    (causal)."""
    p = _fp8_problem(
        [257, 1, 100, 40],
        [2 * page_size + 300, 300, max(page_size, 100), 3 * page_size - 1],
        seed=41 + page_size,
        page_size=page_size,
        input_form=input_form,
        num_qo_heads=32,
        num_kv_heads=8,
    )
    plan_kw = dict(output_dtype=torch.bfloat16, lse_mode="base2")
    _skip_unless_runnable(p, **plan_kw)
    attn = _plan(p, **plan_kw)
    out, lse = attn.run(
        p["q"], (p["k_cache"], p["v_cache"]), **_run_kw(p, torch.bfloat16)
    )
    ref_out, ref_lse = _reference(p)
    _assert_out(out, ref_out, torch.bfloat16)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


# ---------------------------------------------------------------------------
# 5: a strided q
# ---------------------------------------------------------------------------


def test_fp8_query_head_slice_of_a_fused_buffer():
    """q as the head slice of a fused (tokens, 3 * heads, head_dim) fp8
    buffer: token stride 3 * H * D, the layout an engine's fused QKV
    projection gives."""
    p = _fp8_problem(*_RAGGED, seed=51)
    plan_kw = dict(output_dtype=torch.bfloat16, lse_mode="base2")
    _skip_unless_runnable(p, **plan_kw)
    h = p["num_qo_heads"]
    fused = torch.zeros(
        p["q"].shape[0], 3 * h, p["head_dim_qk"], dtype=E4M3, device=DEVICE
    )
    fused[:, :h] = p["q"]
    q_view = fused[:, :h]
    assert not q_view.is_contiguous()
    attn = _plan(p, **plan_kw)
    out, lse = attn.run(
        q_view, (p["k_cache"], p["v_cache"]), **_run_kw(p, torch.bfloat16)
    )
    ref_out, ref_lse = _reference(p)
    _assert_out(out, ref_out, torch.bfloat16)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)


# ---------------------------------------------------------------------------
# 6: CUDA-graph capture, replayed across re-plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("output_dtype", OUTPUT_DTYPES, ids=_IDS.get)
def test_fp8_query_graph_capture_replan_replay(output_dtype):
    """Capture one fp8-q launch on buffers of the capacity's rows, replay;
    re-plan without a synchronization with other query partitions, KV
    lengths and page ids, replay.  The three batches share one quantization
    scale: the captured launch keeps the scales of the captured run()."""
    rows, pool, width = 48, 24, 6
    scale = 8.0 / torch.finfo(E4M3).max
    batches = [
        _fp8_problem(
            q,
            kv,
            seed=seed,
            scale=scale,
            table_width=width,
            # one pool size for every batch: the captured K / V buffers
            pool_slack=pool - sum(-(-n // 16) for n in kv),
        )
        for q, kv, seed in (
            (*_RAGGED, 61),
            ([9, 2, 12, 6], [64, 30, 20, 80], 62),
            ([5, 1, 17, 9], [40, 0, 17, 33], 63),
        )
    ]
    assert {p["k_cache"].shape[0] for p in batches} == {pool}
    p1 = batches[0]
    plan_kw = dict(output_dtype=output_dtype, lse_mode="base2")
    _skip_unless_runnable(p1, **plan_kw)
    capacity = GraphCapacity(
        batch_size=4,
        total_q_tokens=rows,
        max_q_len=32,
        max_kv_len=width * p1["page_size"],
        page_size=p1["page_size"],
        table_width=width,
    )
    attn = PagedAttention(
        scratch_workspace(torch.device(DEVICE)), graph_capacity=capacity
    )
    _plan(p1, attn=attn, **plan_kw)
    assert attn.backend == BACKEND

    hq, d = p1["num_qo_heads"], p1["head_dim_qk"]
    q = torch.zeros(rows, hq, d, dtype=E4M3, device=DEVICE)
    k, v = p1["k_cache"].clone(), p1["v_cache"].clone()
    out = torch.zeros(rows, hq, d, dtype=output_dtype, device=DEVICE)
    lse = torch.zeros(rows, hq, dtype=torch.float32, device=DEVICE)
    o_scale = _o_scale(output_dtype)
    run_kw = _run_kw(p1, output_dtype, o_scale=o_scale)

    def load(p):
        n = p["q"].shape[0]
        q[:n].copy_(p["q"])
        k.copy_(p["k_cache"])
        v.copy_(p["v_cache"])
        return n

    load(p1)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):  # module load outside the capture
            attn.run(q, (k, v), out=out, lse=lse, **run_kw)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attn.run(q, (k, v), out=out, lse=lse, **run_kw)

    previous = None
    for p in batches:
        n = load(p)
        if p is not p1:
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                _plan(p, attn=attn, **plan_kw)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        graph.replay()
        torch.cuda.synchronize()
        ref_out, ref_lse = _reference(p)
        live = p["kv_seq_lens_cpu"].repeat_interleave(p["qo_indptr_cpu"].diff()) > 0
        live = live.to(DEVICE)
        _assert_out(out[:n][live], ref_out[live], output_dtype, o_scale=o_scale)
        torch.testing.assert_close(lse[:n][live], ref_lse[live], **LSE_TOL)
        if previous is not None:
            assert not torch.equal(previous, ref_out)  # the batches really differ
        previous = ref_out


# ---------------------------------------------------------------------------
# 7: auto
# ---------------------------------------------------------------------------


def test_fp8_query_auto_resolves_to_trtllm_gen():
    p = _fp8_problem(*_RAGGED, seed=71)
    plan_kw = dict(output_dtype=torch.bfloat16, lse_mode="base2")
    _skip_unless_runnable(p, **plan_kw)
    res = _resolve(p, backend="auto", **plan_kw)
    assert res.backends == (BACKEND,)
    for name in ("fa2", "cudnn"):
        assert res.excluded[name] == f"unsupported q dtype {E4M3}"
    attn = _plan(p, backend="auto", **plan_kw)
    assert attn.backend == BACKEND
    out, lse = attn.run(
        p["q"], (p["k_cache"], p["v_cache"]), **_run_kw(p, torch.bfloat16)
    )
    ref_out, ref_lse = _reference(p)
    _assert_out(out, ref_out, torch.bfloat16)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)
    # the pinned Resolution plans the same way
    pinned = _plan(p, backend=res, **plan_kw)
    assert pinned.backend == BACKEND


# ---------------------------------------------------------------------------
# 8: the contract
# ---------------------------------------------------------------------------


def test_fp8_query_needs_an_explicit_output_dtype():
    p = _fp8_problem(*_RAGGED, seed=81)
    _skip_unless_runnable(p, output_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="explicit output_dtype"):
        _resolve(p)
    with pytest.raises(ValueError, match="explicit output_dtype"):
        _plan(p)
    with pytest.raises(ValueError, match="explicit output_dtype"):
        PagedAttention.workspace_requirements(
            GraphCapacity.from_metadata(make_metadata(p)),
            device=torch.device(DEVICE),
            **_model_kw(p),
        )
    with pytest.raises(ValueError, match="output_dtype must be a torch.dtype"):
        _resolve(p, output_dtype="bf16")
    # an output dtype outside the declared triples
    with pytest.raises(ValueError, match=r"unsupported \(q, kv, output\) dtypes"):
        _resolve(p, output_dtype=torch.float8_e5m2)
    with pytest.raises(ValueError, match=r"unsupported \(q, kv, output\) dtypes"):
        _resolve(p, output_dtype=torch.float32)
    # and a 16-bit KV cache under an fp8 q
    with pytest.raises(ValueError, match=r"unsupported \(q, kv, output\) dtypes"):
        _resolve(dict(p, kv_dtype=torch.bfloat16), output_dtype=torch.bfloat16)


@pytest.mark.parametrize("backend", ["fa2", "cudnn", "trtllm-gen"])
def test_16bit_query_takes_its_own_output_dtype_only(backend):
    p = build_problem(
        *_RAGGED,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        page_size=16,
        dtype=torch.bfloat16,
        seed=83,
    )
    p["kv_dtype"] = torch.bfloat16
    try:
        _resolve(p, backend=backend)
    except ValueError as e:
        pytest.skip(f"{backend} not runnable here: {e}")
    # naming q's dtype is the default spelled out
    assert _resolve(p, backend=backend, output_dtype=torch.bfloat16) == _resolve(
        p, backend=backend
    )
    for other in (torch.float16, E4M3, torch.float32):
        with pytest.raises(ValueError, match="unsupported output dtype"):
            _resolve(p, backend=backend, output_dtype=other)
        with pytest.raises(ValueError, match="unsupported output dtype"):
            _plan(p, backend=backend, output_dtype=other)


def test_out_buffer_must_have_the_planned_output_dtype():
    p = _fp8_problem(*_RAGGED, seed=85)
    _skip_unless_runnable(p, output_dtype=torch.bfloat16)
    attn = _plan(p, output_dtype=torch.bfloat16)
    shape = (p["q"].shape[0], p["num_qo_heads"], p["head_dim_qk"])
    kv = (p["k_cache"], p["v_cache"])
    for wrong in (E4M3, torch.float16):
        with pytest.raises(ValueError, match="planned output dtype"):
            attn.run(
                p["q"],
                kv,
                out=torch.empty(shape, dtype=wrong, device=DEVICE),
                **_run_kw(p, torch.bfloat16),
            )
    out, _ = attn.run(
        p["q"],
        kv,
        out=torch.empty(shape, dtype=torch.bfloat16, device=DEVICE),
        **_run_kw(p, torch.bfloat16),
    )
    ref_out, _ = _reference(p)
    _assert_out(out, ref_out, torch.bfloat16)


def test_pinned_resolution_pins_the_output_dtype():
    p = _fp8_problem(*_RAGGED, seed=87)
    res = _skip_unless_runnable(p, output_dtype=torch.bfloat16)
    assert "output_dtype: 'torch.bfloat16'" in res.explain()
    assert res != _resolve(p, output_dtype=torch.float16)
    with pytest.raises(
        ValueError,
        match="output_dtype was resolved as 'torch.bfloat16', this plan has "
        "'torch.float16'",
    ):
        _plan(p, backend=res, output_dtype=torch.float16)
    assert _plan(p, backend=res, output_dtype=torch.bfloat16).backend == BACKEND


def test_graph_replan_rejects_output_dtype_drift():
    p = _fp8_problem(*_RAGGED, seed=89)
    _skip_unless_runnable(p, output_dtype=torch.bfloat16)
    attn = PagedAttention(scratch_workspace(torch.device(DEVICE)), use_cuda_graph=True)
    _plan(p, attn=attn, output_dtype=torch.bfloat16)
    with pytest.raises(
        ValueError, match="CUDA graph re-plan: output_dtype changed from"
    ):
        _plan(p, attn=attn, output_dtype=torch.float16)
    # the captured plan is still the active one
    out, _ = attn.run(
        p["q"], (p["k_cache"], p["v_cache"]), **_run_kw(p, torch.bfloat16)
    )
    ref_out, _ = _reference(p)
    _assert_out(out, ref_out, torch.bfloat16)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan"), 1, "1.0"])
def test_q_scale_is_validated(bad):
    p = _fp8_problem(*_RAGGED, seed=91)
    _skip_unless_runnable(p, output_dtype=torch.bfloat16)
    attn = _plan(p, output_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="q_scale must be a positive finite host"):
        attn.run(p["q"], (p["k_cache"], p["v_cache"]), q_scale=bad)


@pytest.mark.parametrize("backend", ["fa2", "fa3", "cudnn", "trtllm-gen"])
def test_q_scale_folds_into_the_softmax_scale_for_a_16bit_query(backend):
    """``q_scale`` multiplies q whatever its dtype (as ``k_scale`` multiplies
    a 16-bit K): the output and the LSE are those of ``q * q_scale``."""
    p = build_problem(
        *_RAGGED,
        num_qo_heads=8,
        num_kv_heads=2,
        head_dim_qk=128,
        page_size=16,
        dtype=torch.bfloat16,
        seed=93,
    )
    p["kv_dtype"] = torch.bfloat16
    try:
        _resolve(p, backend=backend, lse_mode="base2")
    except ValueError as e:
        pytest.skip(f"{backend} not runnable here: {e}")
    attn = _plan(p, backend=backend, lse_mode="base2")
    out, lse = attn.run(p["q"], (p["k_cache"], p["v_cache"]), q_scale=0.5)
    s = 1.0 / math.sqrt(p["head_dim_qk"])
    ref_out, ref_lse = _reference(p, sm_scale=s * 0.5)
    torch.testing.assert_close(out.float(), ref_out, **OUT_TOL)
    torch.testing.assert_close(lse, ref_lse, **LSE_TOL)
    plain_out, _ = _reference(p)
    assert not torch.allclose(ref_out, plain_out, **OUT_TOL)
