"""Sparse CSR / Edgelist JSON input loaders and O(V+E) sparse certification entrypoints.

Supports three JSON input representations without allocating dense n x n matrices for sparse inputs:
  - Dense matrix: ``[[...]]``, ``{"matrix": [[...]]}``, or ``{"format": "dense", "matrix": [[...]]}``
  - Sparse CSR: ``{"format": "csr", "n": int, "indptr": [...], "indices": [...], "data": [...]}``
    (auto-detected when ``indptr``, ``indices``, and ``data`` are present)
  - Sparse Edgelist: ``{"format": "edgelist", "n": int, "edges": [[u, v, w], ...]}``
    (auto-detected when ``n`` and ``edges`` are present)
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .core import (
    AdjList,
    CertResult,
    FloatSensitivity,
    build_float_sensitivity,
    certify_matrix,
    certify_sparse,
    is_exact_scalar,
    is_strict_int,
    validate_tol,
)


@dataclass(frozen=True)
class ParsedKernel:
    """Normalized representation of a JSON/Python kernel ready for certification & verification."""

    format: str  # "dense" | "csr" | "edgelist"
    n: int
    adj: Optional[AdjList]
    float_sensitivity: Optional[FloatSensitivity] = None
    early_result: Optional[CertResult] = None


def parse_json_scalar(val: Any) -> Any:
    """Parse a JSON-decoded scalar into int, Fraction, float, None (+inf), or 2-int tuple (LexNat)."""
    if val is None:
        return None
    if isinstance(val, bool):
        raise TypeError("Boolean values are not valid tropical weights")
    if isinstance(val, int):
        return val
    if isinstance(val, Fraction):
        return val
    if isinstance(val, float):
        return val
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("inf", "+inf", "infinity", "+infinity", "none"):
            return None
        if "/" in s:
            parts = s.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid rational string: {val!r}")
            num = int(parts[0].strip())
            den = int(parts[1].strip())
            if den <= 0:
                raise ValueError(f"Rational denominator must be positive: {val!r}")
            return Fraction(num, den)
        try:
            return int(s)
        except ValueError:
            return float(s)
    if isinstance(val, (list, tuple)):
        if len(val) == 2 and is_strict_int(val[0]) and is_strict_int(val[1]):
            return (val[0], val[1])
        raise TypeError(f"Unsupported sequence entry {val!r}; expected 2-int tuple for non-Archimedean pair")
    raise TypeError(f"Unsupported scalar type: {type(val).__name__}")


def _preprocess_sparse_raw(
    n: int,
    raw_adj: List[List[Tuple[int, Any]]],
    *,
    tol: Optional[float],
    has_non_arch: bool,
) -> Tuple[Optional[AdjList], Optional[FloatSensitivity], Optional[CertResult]]:
    """O(V+E) sparse float/exact preprocessing without allocating an n x n matrix."""
    if has_non_arch:
        return (
            None,
            None,
            CertResult(
                converges=False,
                status="OUT_OF_SCOPE_NON_ARCH",
                n=n,
                m_total=0,
                m_zero=0,
                critical_scc=None,
                period=None,
                kappa_star=None,
                bounds=None,
                witness=None,
                reason="Tuple/lexicographic weights detected (non-Archimedean; see T_nonarch Lean 4 counterexample).",
            ),
        )

    has_float = any(isinstance(w, float) for row in raw_adj for _, w in row)
    if not has_float:
        exact_adj: AdjList = [[] for _ in range(n)]
        for u in range(n):
            for v, w in raw_adj[u]:
                if w is None:
                    continue
                if not is_exact_scalar(w):
                    raise TypeError(f"Expected int/Fraction weight on edge ({u}, {v}), got {type(w).__name__}")
                if w < 0:
                    raise ValueError(f"Negative weight {w} on edge ({u}, {v})")
                exact_adj[u].append((v, w))
        return exact_adj, None, None

    if tol is None:
        raise TypeError(
            "Float entries require explicit `tol` (e.g. tol=1e-9); prefer exact int or fractions.Fraction."
        )
    ftol = validate_tol(tol)

    delta_min: Optional[float] = None
    eta_max = 0.0
    exact_adj = [[] for _ in range(n)]
    for u in range(n):
        for v, w in raw_adj[u]:
            if w is None or (isinstance(w, float) and math.isinf(w) and w > 0):
                continue
            if isinstance(w, (int, float)) and not isinstance(w, bool):
                fv = float(w)
                if math.isnan(fv):
                    raise ValueError(f"NaN weight on edge ({u}, {v})")
                if fv < -ftol:
                    raise ValueError(f"Negative weight {fv} < -tol on edge ({u}, {v})")
                if abs(fv) <= ftol:
                    eta_max = max(eta_max, abs(fv))
                    exact_adj[u].append((v, 0))
                else:
                    delta_min = fv if delta_min is None else min(delta_min, fv)
                    exact_adj[u].append((v, Fraction(fv)))
            elif isinstance(w, Fraction):
                fv = float(w)
                if w < 0 and fv < -ftol:
                    raise ValueError(f"Negative weight {w} < -tol on edge ({u}, {v})")
                if abs(fv) <= ftol:
                    eta_max = max(eta_max, abs(fv))
                    exact_adj[u].append((v, 0))
                else:
                    delta_min = fv if delta_min is None else min(delta_min, fv)
                    exact_adj[u].append((v, w))
            else:
                raise TypeError(f"Unsupported weight type {type(w).__name__} on edge ({u}, {v})")

    return exact_adj, build_float_sensitivity(ftol, delta_min, eta_max), None


def parse_csr_to_kernel(
    n: int,
    indptr: Sequence[Any],
    indices: Sequence[Any],
    data: Sequence[Any],
    *,
    tol: Optional[float] = None,
    parse_strings: bool = False,
) -> ParsedKernel:
    """Validate and convert CSR arrays into a ``ParsedKernel`` in O(V+E)."""
    if not is_strict_int(n) or n <= 0:
        raise ValueError("n must be a positive integer")
    if not isinstance(indptr, (list, tuple)):
        raise TypeError("indptr must be a sequence")
    if not isinstance(indices, (list, tuple)):
        raise TypeError("indices must be a sequence")
    if not isinstance(data, (list, tuple)):
        raise TypeError("data must be a sequence")

    if len(indptr) != n + 1:
        raise ValueError(f"len(indptr)={len(indptr)} must equal n + 1 ({n + 1})")
    if len(indices) != len(data):
        raise ValueError(f"len(indices)={len(indices)} != len(data)={len(data)}")

    for idx, p in enumerate(indptr):
        if not is_strict_int(p):
            raise TypeError(f"indptr[{idx}] must be an integer, got {type(p).__name__}")
        if idx == 0 and p != 0:
            raise ValueError(f"indptr[0] must be 0, got {p}")
        if idx > 0 and p < indptr[idx - 1]:
            raise ValueError(f"indptr must be non-decreasing: indptr[{idx - 1}]={indptr[idx - 1]} > indptr[{idx}]={p}")
    if indptr[-1] != len(indices):
        raise ValueError(f"indptr[-1]={indptr[-1]} must equal len(indices)={len(indices)}")

    raw_adj: List[List[Tuple[int, Any]]] = [[] for _ in range(n)]
    has_non_arch = False
    for u in range(n):
        start = indptr[u]
        end = indptr[u + 1]
        seen: set[int] = set()
        row = raw_adj[u]
        for k in range(start, end):
            v = indices[k]
            if not is_strict_int(v) or not (0 <= v < n):
                raise ValueError(f"CSR column index {v!r} at position {k} out of bounds [0, {n})")
            if v in seen:
                raise ValueError(f"Duplicate edge ({u}, {v}) in CSR input; aggregate min-plus weights explicitly")
            seen.add(v)
            raw_w = parse_json_scalar(data[k]) if parse_strings else data[k]
            if isinstance(raw_w, bool):
                raise TypeError(f"Boolean weight on edge ({u}, {v}) is not allowed")
            if isinstance(raw_w, tuple):
                if len(raw_w) == 2 and is_strict_int(raw_w[0]) and is_strict_int(raw_w[1]):
                    has_non_arch = True
                    continue
                raise TypeError(f"Unsupported tuple weight {raw_w!r} on edge ({u}, {v})")
            if raw_w is None:
                continue
            row.append((v, raw_w))

    adj, float_sens, early = _preprocess_sparse_raw(n, raw_adj, tol=tol, has_non_arch=has_non_arch)
    return ParsedKernel(format="csr", n=n, adj=adj, float_sensitivity=float_sens, early_result=early)


def parse_edgelist_to_kernel(
    n: int,
    edges: Sequence[Any],
    *,
    tol: Optional[float] = None,
    parse_strings: bool = False,
) -> ParsedKernel:
    """Validate and convert ``[[u, v, w], ...]`` edgelist into a ``ParsedKernel`` in O(V+E)."""
    if not is_strict_int(n) or n <= 0:
        raise ValueError("n must be a positive integer")
    if not isinstance(edges, (list, tuple)):
        raise TypeError("edges must be a sequence of [u, v, w] triples")

    raw_adj: List[List[Tuple[int, Any]]] = [[] for _ in range(n)]
    seen: List[set[int]] = [set() for _ in range(n)]
    has_non_arch = False

    for idx, edge in enumerate(edges):
        if not isinstance(edge, (list, tuple)) or len(edge) != 3:
            raise ValueError(f"Edge at index {idx} must be a 3-element [u, v, w] triple")
        u, v, raw_val = edge
        if not is_strict_int(u) or not (0 <= u < n):
            raise ValueError(f"Edge source {u!r} at index {idx} out of bounds [0, {n})")
        if not is_strict_int(v) or not (0 <= v < n):
            raise ValueError(f"Edge target {v!r} at index {idx} out of bounds [0, {n})")
        if v in seen[u]:
            raise ValueError(f"Duplicate edge ({u}, {v}) in edgelist input; aggregate min-plus weights explicitly")
        seen[u].add(v)

        raw_w = parse_json_scalar(raw_val) if parse_strings else raw_val
        if isinstance(raw_w, bool):
            raise TypeError(f"Boolean weight on edge ({u}, {v}) is not allowed")
        if isinstance(raw_w, tuple):
            if len(raw_w) == 2 and is_strict_int(raw_w[0]) and is_strict_int(raw_w[1]):
                has_non_arch = True
                continue
            raise TypeError(f"Unsupported tuple weight {raw_w!r} on edge ({u}, {v})")
        if raw_w is None:
            continue
        raw_adj[u].append((v, raw_w))

    adj, float_sens, early = _preprocess_sparse_raw(n, raw_adj, tol=tol, has_non_arch=has_non_arch)
    return ParsedKernel(format="edgelist", n=n, adj=adj, float_sensitivity=float_sens, early_result=early)


def certify_csr(
    n: int,
    indptr: Sequence[Any],
    indices: Sequence[Any],
    data: Sequence[Any],
    *,
    tol: Optional[float] = None,
    validate: bool = True,
) -> CertResult:
    """Validate CSR sparse tropical kernel, preprocess floats if tol given, and certify in O(V+E)."""
    parsed = parse_csr_to_kernel(n, indptr, indices, data, tol=tol, parse_strings=False)
    if parsed.early_result is not None:
        return parsed.early_result
    if parsed.adj is None:
        raise RuntimeError("Parsed CSR kernel missing adjacency list")
    return certify_sparse(
        parsed.n,
        parsed.adj,
        validate=validate,
        float_sensitivity=parsed.float_sensitivity,
    )


def certify_edgelist(
    n: int,
    edges: Sequence[Any],
    *,
    tol: Optional[float] = None,
    validate: bool = True,
) -> CertResult:
    """Validate edgelist ``[[u, v, w], ...]`` tropical kernel and certify in O(V+E)."""
    parsed = parse_edgelist_to_kernel(n, edges, tol=tol, parse_strings=False)
    if parsed.early_result is not None:
        return parsed.early_result
    if parsed.adj is None:
        raise RuntimeError("Parsed edgelist kernel missing adjacency list")
    return certify_sparse(
        parsed.n,
        parsed.adj,
        validate=validate,
        float_sensitivity=parsed.float_sensitivity,
    )


def load_kernel_from_json(
    data: Union[str, bytes, Dict[str, Any], List[Any]],
    *,
    tol: Optional[float] = None,
) -> ParsedKernel:
    """Parse a JSON string/bytes or decoded object (dense, CSR, or edgelist) into ``ParsedKernel``.

    For CSR and edgelist inputs, stays O(V+E) memory (never allocates an n x n dense matrix).
    """
    obj: Any = json.loads(data) if isinstance(data, (str, bytes)) else data

    if isinstance(obj, list):
        return _parse_dense_json_to_kernel(obj, tol=tol)

    if not isinstance(obj, dict):
        raise ValueError("JSON input must be a 2D matrix list or an object with dense/csr/edgelist keys")

    fmt_raw = obj.get("format")
    if fmt_raw is not None:
        if not isinstance(fmt_raw, str):
            raise ValueError("'format' field must be a string ('dense', 'csr', or 'edgelist')")
        fmt = fmt_raw.strip().lower()
    else:
        has_matrix = "matrix" in obj
        has_csr = any(k in obj for k in ("indptr", "indices", "data"))
        has_edges = "edges" in obj
        matches = sum((has_matrix, has_csr, has_edges))
        if matches == 0:
            raise ValueError(
                "Could not detect input format; expected 'matrix', CSR ('n','indptr','indices','data'), or 'edges'"
            )
        if matches > 1:
            raise ValueError("Ambiguous JSON input mixing dense/csr/edgelist keys")
        if has_matrix:
            fmt = "dense"
        elif has_csr:
            fmt = "csr"
        else:
            fmt = "edgelist"

    if fmt == "dense":
        if "matrix" not in obj or not isinstance(obj["matrix"], list):
            raise ValueError("Dense JSON object must contain a 'matrix' 2D list")
        if any(k in obj for k in ("indptr", "indices", "data", "edges")):
            raise ValueError("Dense JSON object cannot also contain sparse CSR/edgelist keys")
        return _parse_dense_json_to_kernel(obj["matrix"], tol=tol)

    if fmt == "csr":
        if any(k in obj for k in ("matrix", "edges")):
            raise ValueError("CSR JSON object cannot also contain 'matrix' or 'edges'")
        for req in ("n", "indptr", "indices", "data"):
            if req not in obj:
                raise ValueError(f"CSR JSON object missing required field {req!r}")
        return parse_csr_to_kernel(
            obj["n"],
            obj["indptr"],
            obj["indices"],
            obj["data"],
            tol=tol,
            parse_strings=True,
        )

    if fmt == "edgelist":
        if any(k in obj for k in ("matrix", "indptr", "indices", "data")):
            raise ValueError("Edgelist JSON object cannot also contain 'matrix' or CSR keys")
        for req in ("n", "edges"):
            if req not in obj:
                raise ValueError(f"Edgelist JSON object missing required field {req!r}")
        return parse_edgelist_to_kernel(
            obj["n"],
            obj["edges"],
            tol=tol,
            parse_strings=True,
        )

    raise ValueError(f"Unsupported format {fmt!r}; expected 'dense', 'csr', or 'edgelist'")


def _parse_dense_json_to_kernel(raw_mat: List[Any], *, tol: Optional[float]) -> ParsedKernel:
    n = len(raw_mat)
    if n == 0:
        raise ValueError("Matrix must be non-empty")
    parsed_mat: List[List[Any]] = []
    for i, row in enumerate(raw_mat):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(f"Non-square matrix: row {i} must be a list of length {n}")
        parsed_mat.append([parse_json_scalar(v) for v in row])

    res_check = certify_matrix(parsed_mat, tol=tol)
    if res_check.status == "OUT_OF_SCOPE_NON_ARCH":
        return ParsedKernel(format="dense", n=n, adj=None, float_sensitivity=None, early_result=res_check)

    raw_adj: List[List[Tuple[int, Any]]] = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = parsed_mat[i][j]
            if v is not None:
                raw_adj[i].append((j, v))
    adj, float_sens, early = _preprocess_sparse_raw(n, raw_adj, tol=tol, has_non_arch=False)
    return ParsedKernel(format="dense", n=n, adj=adj, float_sensitivity=float_sens, early_result=early)


def certify_json(
    data: Union[str, bytes, Dict[str, Any], List[Any]],
    *,
    tol: Optional[float] = None,
    validate: bool = True,
) -> Tuple[CertResult, ParsedKernel]:
    """Load a dense, CSR, or edgelist JSON payload and certify it in O(V+E) for sparse inputs."""
    parsed = load_kernel_from_json(data, tol=tol)
    if parsed.early_result is not None:
        return parsed.early_result, parsed
    if parsed.adj is None:
        raise RuntimeError("Parsed JSON kernel missing adjacency list")
    res = certify_sparse(
        parsed.n,
        parsed.adj,
        validate=validate,
        float_sensitivity=parsed.float_sensitivity,
    )
    return res, parsed
