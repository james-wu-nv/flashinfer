"""Unified paged-prefill — experimental implementation package.

The public entry points live in core (``flashinfer.prefill``,
marked ``@flashinfer_experimental_api``); everything backend-facing lives
here so the feature can be removed or graduated as one directory, per
``flashinfer/experimental/README.md``.

Layout (mirrors ``flashinfer/mla/_batch_mla/``):

    _contracts.py    PlanMetadata, Resolution, loud-error helpers
    _planning.py     structural/value validation, canonical -> derived forms
    _selection.py    tensor-free resolve_paged_attention() (level-1 selection:
                     the candidate set and its resolve-time order)
    _auto_policy.py  plan-time ranking of the auto candidates for one batch
                     (level-2 order); ranks only, never decides support
    _controller.py   plan()/run() lifecycle, the candidate walk in
                     the policy's order, transactional publication
    _graph.py        GraphCapacity, reserved storage and staging for CUDA graphs
    _backends/       one module per backend + declarative capabilities

``README.md`` in this directory is the user-facing reference (status, opt-in,
contract, limitations, backend selection and benchmark).

Reject-or-correct is the property the whole package is built around: any
call either raises a clean, actionable error or returns results matching an
independent reference.
``tests/experimental/paged_attention/test_paged_attention_fuzzer.py``
enforces it with randomized valid and corrupted inputs.
"""

from ._backends import (
    CAPABILITIES,
    MIN_DENSE_PAGE_SIZE,
    PagedAttentionCapabilities,
    derived_needs,
)
from ._contracts import (
    PagedAttentionMetadata,
    PagedAttentionUnsupportedError,
    PlanMetadata,
    Resolution,
)
from ._controller import PagedAttentionController, workspace_requirements
from ._graph import GraphBuffers, GraphCapacity
from ._planning import DERIVED_FORMS, Derived, HostArrays, derive
from ._selection import HEURISTIC_ORDER, heuristic_order, resolve_paged_attention

__all__ = [
    "CAPABILITIES",
    "DERIVED_FORMS",
    "Derived",
    "GraphBuffers",
    "GraphCapacity",
    "HEURISTIC_ORDER",
    "HostArrays",
    "MIN_DENSE_PAGE_SIZE",
    "PagedAttentionCapabilities",
    "PagedAttentionController",
    "PagedAttentionMetadata",
    "PagedAttentionUnsupportedError",
    "PlanMetadata",
    "Resolution",
    "derive",
    "derived_needs",
    "heuristic_order",
    "resolve_paged_attention",
    "workspace_requirements",
]
