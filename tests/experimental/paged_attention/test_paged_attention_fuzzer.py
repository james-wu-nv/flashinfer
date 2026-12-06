"""Reject-or-correct fuzzer for the unified paged-prefill prototype.

THE PROPERTY (the whole point of this file):

    For ANY input — valid, structurally malformed, or value-corrupted —
    a call either (a) raises a clean, actionable error, or (b) returns
    results that match the reference semantics.  Silent garbage is the
    only failure mode, and it always fails this suite.

This is the property whose absence produced cuDNN issue #3800 (plausible
finite garbage for batch > 0), the 4-D-KV-silently-dropped-offsets trap,
and the mask-divergence class from the #3921 review.  A unified API is
only trustworthy if this property is machine-checked, not promised.

Mechanics:
- VALID trials: random configs inside the declared capability envelope —
  every semantic axis is drawn: causal / non-causal, sliding window, LSE
  base, KV layout, paging form (dense table or flat page ids), fp8 KV, and
  one optional feature (logits soft cap, custom mask or attention sinks;
  the FA kernels do not combine sinks with the other two or with fp8 KV, so
  the sampler never does).  ``resolve_paged_attention`` filters each trial
  per backend (the capability matrix is the only filter).  The run must
  succeed AND match the oracle (a capability matrix that admits configs it
  cannot run fails here — capability honesty).
- CORRUPTED trials: one mutation applied to a valid config.
    * ``comparable=True`` mutations leave the ground truth well-defined
      (e.g. an under-claimed max): the call may either raise or still
      return the correct result.
    * ``comparable=False`` mutations make the input self-contradictory
      (e.g. non-monotonic indptr): the ONLY acceptable outcome is a raise.
- Every failure prints a standalone repro line (seed + mutation).

Trials per backend via FI_UNIFIED_FUZZ_TRIALS (default 30).  Each test prints
its effective counts (sampled / filtered by resolve / executed / outcome) so a
report can tell a 30-trial run from a run where resolve() filtered everything
(``pytest -s`` or ``-rP`` shows them).  ``make_problem`` seeds both the host
and the device generator, so the printed ``seed=`` reproduces Q/K/V bitwise.

Known gaps (documented caller contract; the corresponding mutations are
marked xfail rather than dropped, so the gap stays visible in reports):
- host mirrors are trusted to match the device tensors (engines own both
  copies; validating equality would cost the sync the API removes);
- block_tables VALUES (page ids) are trusted to be in-pool — a negative or
  stale id returns finite plausible garbage on every backend; the production
  answer is an opt-in debug validation pass (FLASHINFER_VALIDATE_INPUTS).
Causal ``q_len > kv_len > 0`` on live rows is declined in preflight by
``trtllm-gen``, ``cake`` and ``cudnn`` (and on ``fa2`` for ``kv_len >= 16``,
ledger M25; ``fa2`` accepts ``0 < kv_len < 16``); ``kv_len == 0`` rows are
padding rows (guaranteed ``(0, -inf)`` on ``fa2`` / ``fa3`` without sinks,
unspecified on other backends) and are covered by the prototype suite (the
valid-config sampler never draws them).
"""

import os
import random

import pytest
import torch

from flashinfer.prefill import resolve_paged_attention

from .test_paged_attention_prototype import make_problem, run_unified
from .paged_attention_reference import reference_paged_prefill

TRIALS = int(os.environ.get("FI_UNIFIED_FUZZ_TRIALS", "30"))
BACKENDS = ["fa2", "fa3", "cudnn", "trtllm-gen", "cake", "auto"]

OUT_TOL = dict(atol=2e-2, rtol=2e-2)
LSE_TOL = dict(atol=3e-2, rtol=2e-2)

# Exceptions that count as a *clean rejection*. Anything else (or silence
# with wrong numbers) is a property violation.
CLEAN = (ValueError, NotImplementedError, TypeError)


# One optional feature per trial: the FA AttentionSink kernel variant has no
# soft-cap hook and its combination with a custom mask or fp8 KV is not
# verified, so the facade declines those pairs at plan time; sampling them
# would make the valid-config test flag a documented exclusion.
FEATURES = (None, None, None, "soft_cap", "custom_mask", "sinks")


def _sample_config(rng: random.Random):
    input_form = rng.choice(["block_tables", "block_tables", "page_indices"])
    kv_dtype = rng.choice([None, None, torch.float8_e4m3fn, torch.float8_e5m2])
    feature = rng.choice(FEATURES)
    if feature == "sinks" and kv_dtype is not None:
        feature = None
    return dict(
        batch_size=rng.randint(1, 8),
        max_q=rng.choice([1, 8, 33, 64]),
        max_kv=rng.choice([64, 130, 300, 512]),
        heads=rng.choice([(8, 8), (8, 2), (8, 1), (4, 4)]),
        # page_size=1 only via the flat-indices form (dense input rejects it)
        page_size=rng.choice(
            [16, 32, 64] + ([1] if input_form == "page_indices" else [])
        ),
        causal=rng.choice([True, True, False]),
        dtype=rng.choice([torch.bfloat16, torch.bfloat16, torch.float16]),
        kv_layout=rng.choice(["HND", "HND", "NHD"]),
        window_left=rng.choice([-1, -1, -1, 16]),
        input_form=input_form,
        lse_mode=rng.choice(["base2", "base2", "basee"]),
        kv_dtype=kv_dtype,
        logits_soft_cap=30.0 if feature == "soft_cap" else None,
        custom_mask=feature == "custom_mask",
        sinks=feature == "sinks",
    )


def _random_custom_mask(p, seed):
    """Flattened per-request masks (the legacy layout) with the bottom-right
    diagonal kept allowed, so no query row is fully masked (a fully masked
    row has backend-divergent LSE semantics and nothing to compare)."""
    g = torch.Generator().manual_seed(seed)
    parts = []
    for i in range(p["kv_seq_lens_cpu"].shape[0]):
        lq = int(p["qo_indptr_cpu"][i + 1] - p["qo_indptr_cpu"][i])
        lkv = int(p["kv_seq_lens_cpu"][i])
        m = torch.rand(lq, lkv, generator=g) < 0.7
        qpos = torch.arange(lq).unsqueeze(1) + (lkv - lq)
        m |= torch.arange(lkv).unsqueeze(0) == qpos
        parts.append(m.flatten())
    return torch.cat(parts).to(p["device"])


def _sinks(p, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(p["num_qo_heads"], generator=g) * 5).to(
        device=p["device"], dtype=torch.float32
    )


def _build(seed, cfg):
    p = make_problem(
        seed=seed,
        batch_size=cfg["batch_size"],
        max_q=cfg["max_q"],
        max_kv=cfg["max_kv"],
        num_qo_heads=cfg["heads"][0],
        num_kv_heads=cfg["heads"][1],
        head_dim_qk=128,
        page_size=cfg["page_size"],
        dtype=cfg["dtype"],
        kv_layout=cfg["kv_layout"],
        input_form=cfg["input_form"],
        kv_dtype=cfg.get("kv_dtype"),
    )
    if cfg.get("logits_soft_cap") is not None:
        p["q"] = p["q"] * 4  # push the scores toward the cap so the tanh matters
    p["custom_mask"] = _random_custom_mask(p, seed) if cfg.get("custom_mask") else None
    p["sinks"] = _sinks(p, seed) if cfg.get("sinks") else None
    return p


def _features(p, cfg):
    return dict(
        logits_soft_cap=cfg.get("logits_soft_cap"),
        custom_mask=p.get("custom_mask"),
        sinks=p.get("sinks"),
    )


def _backend_runnable(p, backend, cfg, window_left=None):
    """The capability matrix's verdict for this trial (resolve-time filter)."""
    try:
        resolve_paged_attention(
            device=torch.device(p["device"]),
            num_qo_heads=p["num_qo_heads"],
            num_kv_heads=p["num_kv_heads"],
            head_dim_qk=p["head_dim_qk"],
            head_dim_vo=p["head_dim_vo"],
            q_data_type=p["dtype"],
            kv_data_type=p.get("kv_dtype"),
            page_size=p["page_size"],
            kv_layout=p.get("kv_layout", "HND"),
            causal=cfg["causal"],
            lse_mode="base2",
            window_left=cfg["window_left"] if window_left is None else window_left,
            logits_soft_cap=cfg.get("logits_soft_cap"),
            use_custom_mask=bool(cfg.get("custom_mask")),
            use_sinks=bool(cfg.get("sinks")),
            kv_input_form=(
                "page_indices"
                if p.get("input_form") == "page_indices"
                else "block_tables"
            ),
            backend=backend,
        )
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Mutation catalog.  Each entry: (name, comparable, mutate(p) -> p') where p'
# is a shallow-modified copy of the problem dict.  ``comparable`` == the
# TRUE config still defines the correct answer (so correct output is an
# acceptable outcome); otherwise only a clean raise is acceptable.
# ---------------------------------------------------------------------------


def _clone(p):
    return dict(p)


def m_max_q_underclaim(p):
    p = _clone(p)
    p["max_q_len"] = max(1, p["max_q_len"] - 1)
    return p


def m_max_kv_underclaim(p):
    p = _clone(p)
    p["max_kv_len"] = max(1, p["max_kv_len"] // 2)
    return p


def m_q_rows_chopped(p):
    p = _clone(p)
    p["q"] = p["q"][:-1]
    return p


def m_indptr_nonmonotonic(p):
    p = _clone(p)
    if p["qo_indptr_cpu"].shape[0] < 4:
        pytest.skip("needs batch >= 3")
    ip = p["qo_indptr_cpu"].clone()
    ip[1], ip[2] = ip[2].clone(), ip[1].clone()
    p["qo_indptr_cpu"] = ip
    p["qo_indptr"] = ip.to(p["qo_indptr"].device)
    return p


def m_indptr_total_mismatch(p):
    p = _clone(p)
    ip = p["qo_indptr_cpu"].clone()
    ip[-1] += 1
    p["qo_indptr_cpu"] = ip
    p["qo_indptr"] = ip.to(p["qo_indptr"].device)
    return p


def m_kv_lens_exceed_capacity(p):
    p = _clone(p)
    cap = p["block_tables"].shape[1] * p["page_size"]
    lens = p["kv_seq_lens_cpu"].clone()
    lens[0] = cap + 3
    p["kv_seq_lens_cpu"] = lens
    p["kv_seq_lens"] = lens.to(p["kv_seq_lens"].device)
    p["max_kv_len"] = int(lens.max())
    return p


def m_int64_indptr(p):
    p = _clone(p)
    p["qo_indptr"] = p["qo_indptr"].to(torch.int64)
    return p


def m_cpu_indptr(p):
    p = _clone(p)
    p["qo_indptr"] = p["qo_indptr_cpu"]
    return p


def m_kv_lens_bad_shape(p):
    p = _clone(p)
    lens = torch.cat([p["kv_seq_lens_cpu"], torch.ones(1, dtype=torch.int32)])
    p["kv_seq_lens"] = lens.to(p["kv_seq_lens"].device)
    p["kv_seq_lens_cpu"] = lens
    return p


def m_block_tables_1d(p):
    p = _clone(p)
    p["block_tables"] = p["block_tables"].flatten()
    return p


def m_page_size_mismatch(p):
    p = _clone(p)
    p["page_size"] = p["page_size"] * 2  # cache pages remain the old size
    return p


def m_out_wrong_dtype(p):
    p = _clone(p)
    total, h, _ = p["q"].shape
    p["_out_override"] = torch.zeros(
        total, h, p["head_dim_vo"], dtype=torch.float32, device=p["q"].device
    )
    return p


def m_lse_wrong_dtype(p):
    p = _clone(p)
    total, h, _ = p["q"].shape
    p["_lse_override"] = torch.zeros(
        total, h, dtype=torch.float16, device=p["q"].device
    )
    return p


def m_block_tables_negative(p):
    # KNOWN GAP: page-id values are a documented trusted input; this mutation
    # is expected to FAIL the property today and is marked xfail in the test.
    p = _clone(p)
    bt = p["block_tables"].clone()
    bt[0, 0] = -1
    p["block_tables"] = bt
    return p


def m_q_noncontig(p):
    # fused-QKV-style slice: valid semantics, strided storage.  Every
    # backend addresses it (cuDNN scales its token offsets by q's token
    # stride since the graph refactor; the #3921 multiplier trap is gone)
    # and must be correct.
    p = _clone(p)
    total, h, d = p["q"].shape
    fused = torch.randn(total, 3 * h, d, dtype=p["q"].dtype, device=p["q"].device)
    fused[:, :h, :] = p["q"]
    p["q"] = fused[:, :h, :]
    assert not p["q"].is_contiguous()
    return p


def m_q_inner_stride_2(p):
    # head_dim interleaved: buf[..., ::2].  The FA and trtllm-gen bindings pass
    # token/head strides only and misread it silently (native probe in
    # test_paged_attention_strides.py), so the controller must REJECT it for
    # every backend before any launch; the ground truth stays well-defined.
    p = _clone(p)
    q = p["q"]
    buf = torch.randn(*q.shape[:-1], 2 * q.shape[-1], dtype=q.dtype, device=q.device)
    buf[..., ::2] = q
    p["q"] = buf[..., ::2]
    assert p["q"].stride(-1) == 2
    return p


def m_block_tables_row_stride_view(p):
    # block_tables[:, :w] of a wider capacity table (row stride > width), the
    # view an engine takes to trim its table: trtllm-gen walks the table as a
    # packed array and must reject; cuDNN's stride-driven graph and the FA
    # derivation address it correctly.
    p = _clone(p)
    bt = p["block_tables"]
    b, w = bt.shape
    wide = torch.zeros(b, w + 3, dtype=bt.dtype, device=bt.device)
    wide[:, :w] = bt
    p["block_tables"] = wide[:, :w]
    assert p["block_tables"].stride(0) == w + 3
    return p


def m_kv_page_indices_noncontiguous(p):
    # a strided view as the flat page-id list: the FA kernels walk it as a
    # raw pointer and must reject; dense-needing backends gather and stay
    # correct.
    p = _clone(p)
    p["input_form"] = "page_indices"
    live = p["kv_page_indices"]
    inter = torch.stack([live, torch.full_like(live, -7)], dim=1).flatten()
    p["kv_page_indices"] = inter[::2]
    assert p["kv_page_indices"].stride(0) == 2
    return p


def m_csr_overallocated_nan_tail(p):
    # Regression for the CSR->dense per-row clamp: an over-allocated
    # kv_page_indices whose tail points at a NaN-filled pool page must not
    # leak into any output (cuDNN gathers K/V pages by dense-table width).
    p = _clone(p)
    p["input_form"] = "page_indices"
    pool = p["k_cache"].shape[0]
    live = p["kv_page_indices"]
    # pick a pool page NOT referenced by any request (make_problem keeps >= 8
    # slack pages, but which ids are unused depends on the permutation)
    live_set = set(live.cpu().tolist())
    nan_page = next(i for i in range(pool) if i not in live_set)
    p["k_cache"] = p["k_cache"].clone()
    p["v_cache"] = p["v_cache"].clone()
    p["k_cache"][nan_page] = float("nan")
    p["v_cache"][nan_page] = float("nan")
    tail = torch.full((256,), nan_page, dtype=torch.int32, device=live.device)
    p["kv_page_indices"] = torch.cat([live, tail])
    return p


def m_window_left_below_minus_one(p):
    p = _clone(p)
    p["_window_left_override"] = -2
    return p


def m_both_paging_forms(p):
    # passing dense AND flat indices together is a second-truth hazard and
    # must be rejected (exactly-one contract)
    p = _clone(p)
    p["input_form"] = "both"
    return p


def m_csr_indices_too_short(p):
    p = _clone(p)
    p["input_form"] = "page_indices"
    p["kv_page_indices"] = p["kv_page_indices"][:-2]
    return p


MUTATIONS = [
    ("max_q_underclaim", True, m_max_q_underclaim),
    ("max_kv_underclaim", True, m_max_kv_underclaim),
    ("q_rows_chopped", False, m_q_rows_chopped),
    ("indptr_nonmonotonic", False, m_indptr_nonmonotonic),
    ("indptr_total_mismatch", False, m_indptr_total_mismatch),
    ("kv_lens_exceed_capacity", False, m_kv_lens_exceed_capacity),
    ("int64_indptr", True, m_int64_indptr),
    ("cpu_indptr", False, m_cpu_indptr),
    ("kv_lens_bad_shape", False, m_kv_lens_bad_shape),
    ("block_tables_1d", False, m_block_tables_1d),
    ("page_size_mismatch", False, m_page_size_mismatch),
    ("q_noncontig", True, m_q_noncontig),
    ("q_inner_stride_2", True, m_q_inner_stride_2),
    ("block_tables_row_stride_view", True, m_block_tables_row_stride_view),
    ("kv_page_indices_noncontiguous", True, m_kv_page_indices_noncontiguous),
    ("out_wrong_dtype", False, m_out_wrong_dtype),
    ("lse_wrong_dtype", False, m_lse_wrong_dtype),
    ("block_tables_negative", False, m_block_tables_negative),
    ("both_paging_forms", False, m_both_paging_forms),
    ("csr_indices_too_short", False, m_csr_indices_too_short),
    ("csr_overallocated_nan_tail", True, m_csr_overallocated_nan_tail),
    ("window_left_below_minus_one", False, m_window_left_below_minus_one),
]

# documented trusted inputs: expected to fail reject-or-correct today
KNOWN_GAP_MUTATIONS = {"block_tables_negative"}

# mutations that corrupt the dense table itself: the call must READ that
# table, so these trials are pinned to the dense form (page_size >= 8)
DENSE_TABLE_MUTATIONS = {
    "kv_lens_exceed_capacity",
    "block_tables_1d",
    "block_tables_negative",
    "block_tables_row_stride_view",
}


def _run_and_check(p, backend, cfg, repro, window_left=None):
    """Run one call and enforce reject-or-correct against the TRUE oracle.

    ``cfg`` carries the sampled semantics (causal, window, LSE base, feature);
    ``window_left`` overrides the sampled window (mutation).
    """
    causal, lse_mode = cfg["causal"], cfg.get("lse_mode", "base2")
    if window_left is None:
        window_left = cfg["window_left"]
    features = _features(p, cfg)
    try:
        _, out, lse = run_unified(
            p,
            backend,
            causal=causal,
            window_left=window_left,
            lse_mode=lse_mode,
            **features,
        )
    except CLEAN as e:
        assert str(e), f"empty error message is not a clean rejection [{repro}]"
        return "rejected", str(e)
    ref_out, ref_lse = reference_paged_prefill(
        p["q"].contiguous(),
        p["k_ref"],
        p["v_ref"],
        p["qo_indptr_cpu"],
        p["kv_seq_lens_cpu"],
        p["block_tables"] if p.get("input_form") != "page_indices" else None,
        p["page_size"],
        causal,
        window_left=window_left,
        kv_layout=p.get("kv_layout", "HND"),
        kv_page_indices=p.get("kv_page_indices"),
        lse_base="e" if lse_mode == "basee" else "2",
        **features,
    )
    torch.testing.assert_close(
        out.float(),
        ref_out,
        **OUT_TOL,
        msg=lambda m: f"SILENT WRONG OUTPUT [{repro}]\n{m}",
    )
    torch.testing.assert_close(
        lse,
        ref_lse,
        **LSE_TOL,
        msg=lambda m: f"SILENT WRONG LSE [{repro}]\n{m}",
    )
    return "correct", None


@pytest.mark.parametrize("backend", BACKENDS)
def test_fuzz_valid_configs(backend):
    """Valid configs must run AND be correct — capability honesty included:
    if resolve() admits it, no excuse is accepted at run time."""
    ran = filtered = 0
    for trial in range(TRIALS):
        seed = 10_000 + trial
        rng = random.Random(seed)
        cfg = _sample_config(rng)
        p = _build(seed, cfg)
        if not _backend_runnable(p, backend, cfg):
            filtered += 1
            continue
        repro = f"backend={backend} seed={seed} cfg={cfg}"
        outcome, _ = _run_and_check(p, backend, cfg, repro)
        assert outcome == "correct", (
            f"valid config was rejected — capability matrix admits a config "
            f"the backend cannot run [{repro}]"
        )
        ran += 1
    print(
        f"[fuzz valid] backend={backend} sampled={TRIALS} filtered={filtered} ran={ran}"
    )
    if ran == 0:
        pytest.skip(f"no valid trial runnable for backend {backend} on this GPU")


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("mutation", [m[0] for m in MUTATIONS])
def test_fuzz_reject_or_correct(backend, mutation):
    """Corrupted inputs: clean raise, or (when semantics remain defined)
    a correct result.  Silent wrong numbers fail, always."""
    name, comparable, mutate = next(m for m in MUTATIONS if m[0] == mutation)
    if name in KNOWN_GAP_MUTATIONS:
        pytest.xfail(
            "documented trusted input (see module docstring Known gaps): "
            "value-level block-table validation needs a device-side pass"
        )
    checked = filtered = 0
    outcomes = {"rejected": 0, "rejected_runtime": 0, "correct": 0}
    n_trials = max(3, TRIALS // 5)
    for trial in range(n_trials):
        seed = 20_000 + trial
        rng = random.Random(seed)
        cfg = _sample_config(rng)  # layout, form, causal, window, LSE, feature
        cfg["batch_size"] = max(cfg["batch_size"], 3)
        if name in DENSE_TABLE_MUTATIONS:
            cfg["input_form"] = "block_tables"
            cfg["page_size"] = max(cfg["page_size"], 16)
        p = _build(seed, cfg)
        if not _backend_runnable(p, backend, cfg):
            filtered += 1
            continue
        mutated = mutate(p)
        wl = mutated.get("_window_left_override", cfg["window_left"])
        repro = f"backend={backend} seed={seed} mutation={name} cfg={cfg}"
        if comparable:
            # ground truth is still the TRUE problem `p`; hand the oracle the
            # true metadata but the call the mutated one
            merged = dict(mutated)
            merged["qo_indptr_cpu"] = p["qo_indptr_cpu"]
            merged["kv_seq_lens_cpu"] = (
                p["kv_seq_lens_cpu"]
                if mutation != "q_noncontig"
                else mutated["kv_seq_lens_cpu"]
            )
            outcome, _ = _run_and_check(merged, backend, cfg, repro, window_left=wl)
            assert outcome in ("rejected", "correct")
            outcomes[outcome] += 1
        else:
            try:
                run_unified(
                    mutated,
                    backend,
                    causal=cfg["causal"],
                    window_left=wl,
                    lse_mode=cfg["lse_mode"],
                    **_features(mutated, cfg),
                )
            except CLEAN as e:
                assert str(e), f"empty error message [{repro}]"
                outcomes["rejected"] += 1
            except RuntimeError as e:
                # kernel-level rejection is acceptable only if it is loud and
                # synchronous; record it distinctly so we can tighten later.
                assert str(e), f"empty RuntimeError [{repro}]"
                outcomes["rejected_runtime"] += 1
            else:
                raise AssertionError(
                    f"self-contradictory input was ACCEPTED silently [{repro}]"
                )
        checked += 1
    print(
        f"[fuzz mutation] backend={backend} mutation={name} sampled={n_trials} "
        f"filtered={filtered} checked={checked} "
        + " ".join(f"{k}={v}" for k, v in outcomes.items())
    )
    if checked == 0:
        pytest.skip(f"no runnable trial for backend {backend}")


# ---------------------------------------------------------------------------
# Deterministic oracle test for the declared fa2 row the sampler cannot
# guarantee to draw: non-causal attention with a sliding window (trtllm-gen
# and cake declare no kernel for it and must be filtered, not run).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("input_form", ["block_tables", "page_indices"])
@pytest.mark.parametrize("kv_layout", ["HND", "NHD"])
def test_noncausal_sliding_window_is_excluded_everywhere(kv_layout, input_form):
    """Non-causal + sliding window has no runnable backend: trtllm-gen and
    cake declare no kernel, this API's cuDNN backend declares no window, and
    the fa2 kernel computes it wrong for requests longer than 128 tokens with
    a history (ledger M20; see the strict xfail in
    test_paged_attention_features.py), so fa2/fa3 declare it unsupported
    until the kernel is fixed.  The fuzzer's sampler must therefore never
    draw it as a runnable row."""
    cfg = dict(
        batch_size=4,
        max_q=33,
        max_kv=300,
        heads=(8, 2),
        page_size=16,
        causal=False,
        dtype=torch.bfloat16,
        kv_layout=kv_layout,
        window_left=16,
        input_form=input_form,
        lse_mode="basee",
    )
    p = _build(31_000, cfg)
    for backend in ("fa2", "fa3", "trtllm-gen", "cake", "cudnn", "auto"):
        assert not _backend_runnable(p, backend, cfg), (
            f"{backend} admits non-causal + sliding window; M20 says the fa2 "
            "kernel is wrong there and no other backend has a kernel"
        )
