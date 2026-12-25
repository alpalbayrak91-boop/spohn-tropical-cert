"""Independent O(V+E) certificate and counterexample witness verifier.

All verification checks use explicit ``CertificateError`` exceptions (never ``assert``),
so fail-closed verification remains fully active under ``python -O`` / ``PYTHONOPTIMIZE=1``.

Independently reclassifies every kernel from scratch using an iterative Kosaraju SCC
algorithm (zero dependency on ``core.tarjan_scc``), independent BFS-gcd period
computation, and Kahn topological cycle detection, enforcing strict status precedence:
  OUT_OF_SCOPE_NON_ARCH -> OUT_OF_SCOPE_SINK / OUT_OF_SCOPE_NOT_ROW_NORMALIZED
  -> FAIL_MULTI_SCC -> FAIL_PERIODIC -> FAIL_UNREACHABLE_CYCLE -> CONVERGES.

Verifies both:
  1. In-memory ``CertResult`` objects against dense matrices (``verify_witness_independent``)
     or sparse adjacency lists (``verify_witness_sparse``).
  2. Serialized JSON certificate payloads against raw JSON kernel inputs
     (``verify_json_certificate``), with zero dense n x n allocation for sparse inputs.
"""

from __future__ import annotations

from collections import deque
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from .core import (
    AdjList,
    CertResult,
    ExactScalar,
    Weight,
    WitnessMultiSCC,
    WitnessPeriodic,
    WitnessUnreachableCycle,
    ceil_div_exact,
    is_exact_scalar,
    is_strict_int,
)
from .sparse import ParsedKernel, load_kernel_from_json, parse_json_scalar


class CertificateError(ValueError):
    """Raised when a convergence certificate or counterexample witness fails independent verification."""


_OUT_OF_SCOPE_STATUSES = frozenset(
    {
        "OUT_OF_SCOPE_SINK",
        "OUT_OF_SCOPE_NOT_ROW_NORMALIZED",
        "OUT_OF_SCOPE_NON_ARCH",
    }
)


def _check(condition: bool, message: str) -> None:
    """Fail-closed invariant check immune to ``python -O`` / ``PYTHONOPTIMIZE``."""
    if not condition:
        raise CertificateError(message)


def _has_non_arch_tuple_dense(T: Sequence[Sequence[Any]]) -> bool:
    for row in T:
        for val in row:
            if isinstance(val, tuple) and len(val) == 2 and is_strict_int(val[0]) and is_strict_int(val[1]):
                return True
    return False


def _recompute_scope_gate_sparse(
    n: int, adj: AdjList
) -> Tuple[Optional[str], int, int]:
    """Independently recompute SINK / NOT_ROW_NORMALIZED scope gate and exact edge counters.

    Returns ``(scope_status_or_None, m_total, m_zero)``.
    """
    m_total = 0
    m_zero = 0
    for u in range(n):
        row = adj[u]
        if not row:
            return ("OUT_OF_SCOPE_SINK", m_total, m_zero)
        has_zero = False
        for v, w in row:
            _check(is_strict_int(v) and 0 <= v < n, f"Invalid edge target {v!r} in row {u}")
            _check(is_exact_scalar(w) and w >= 0, f"Invalid edge weight {w!r} on ({u},{v})")
            m_total += 1
            if w == 0:
                has_zero = True
                m_zero += 1
        if not has_zero:
            return ("OUT_OF_SCOPE_NOT_ROW_NORMALIZED", m_total, m_zero)
    return (None, m_total, m_zero)


def _verify_out_of_scope_result(
    res: CertResult,
    expected_status: str,
    expected_n: int,
    expected_m_total: int,
    expected_m_zero: int,
) -> None:
    _check(res.status == expected_status, f"Expected {expected_status}, got {res.status!r}")
    _check(res.converges is False, f"{expected_status} result must have converges=False")
    _check(is_strict_int(res.n) and res.n == expected_n, f"Result n={res.n!r} != kernel n={expected_n}")
    _check(
        is_strict_int(res.m_total) and res.m_total == expected_m_total,
        f"{expected_status} m_total={res.m_total!r} != expected {expected_m_total}",
    )
    _check(
        is_strict_int(res.m_zero) and res.m_zero == expected_m_zero,
        f"{expected_status} m_zero={res.m_zero!r} != expected {expected_m_zero}",
    )
    for field_name in ("critical_scc", "period", "kappa_star", "bounds", "witness"):
        val = getattr(res, field_name)
        _check(val is None, f"{expected_status} result must have {field_name}=None, got {val!r}")


def _verify_out_of_scope_json(
    cert: Dict[str, Any],
    expected_status: str,
    expected_n: int,
    expected_m_total: int,
    expected_m_zero: int,
) -> None:
    status = cert.get("status")
    _check(status == expected_status, f"Expected {expected_status}, got {status!r}")
    _check(cert.get("converges") is False, f"{expected_status} certificate must have converges=false")
    cert_n = cert.get("n")
    _check(is_strict_int(cert_n) and cert_n == expected_n, f"Certificate n={cert_n!r} != kernel n={expected_n}")
    m_total = cert.get("m_total")
    _check(
        is_strict_int(m_total) and m_total == expected_m_total,
        f"{expected_status} m_total={m_total!r} != expected {expected_m_total}",
    )
    m_zero = cert.get("m_zero")
    _check(
        is_strict_int(m_zero) and m_zero == expected_m_zero,
        f"{expected_status} m_zero={m_zero!r} != expected {expected_m_zero}",
    )
    for field_name in ("critical_scc", "period", "kappa_star", "bounds", "witness"):
        _check(
            cert.get(field_name) is None,
            f"{expected_status} certificate must have {field_name}=null, got {cert.get(field_name)!r}",
        )


def _build_adj_maps(
    n: int, adj: AdjList
) -> Tuple[List[Dict[int, ExactScalar]], List[List[int]], List[List[int]]]:
    """Build O(V+E) edge lookup map, forward 0-edge adjacency, and reverse 0-edge adjacency."""
    adj_map: List[Dict[int, ExactScalar]] = [{} for _ in range(n)]
    g0_fwd: List[List[int]] = [[] for _ in range(n)]
    g0_bwd: List[List[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v, w in adj[u]:
            if v not in adj_map[u] or w < adj_map[u][v]:
                adj_map[u][v] = w
            if w == 0:
                g0_fwd[u].append(v)
                g0_bwd[v].append(u)
    return adj_map, g0_fwd, g0_bwd


def _kosaraju_scc_independent(
    n: int, fwd: List[List[int]], bwd: List[List[int]]
) -> List[List[int]]:
    """Iterative O(V+E) Kosaraju strongly connected components (independent of ``core.tarjan_scc``)."""
    visited = [False] * n
    order: List[int] = []
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        stack: List[Tuple[int, int]] = [(start, 0)]
        while stack:
            u, idx = stack[-1]
            nbrs = fwd[u]
            if idx < len(nbrs):
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if not visited[v]:
                    visited[v] = True
                    stack.append((v, 0))
            else:
                stack.pop()
                order.append(u)

    assigned = [False] * n
    sccs: List[List[int]] = []
    for start in reversed(order):
        if assigned[start]:
            continue
        assigned[start] = True
        comp: List[int] = []
        rstack: List[int] = [start]
        while rstack:
            u = rstack.pop()
            comp.append(u)
            for v in bwd[u]:
                if not assigned[v]:
                    assigned[v] = True
                    rstack.append(v)
        comp.sort()
        sccs.append(comp)
    sccs.sort(key=lambda c: c[0])
    return sccs


def _bfs_reachable(start: int, adj_list: List[List[int]]) -> Set[int]:
    vis: Set[int] = {start}
    q: deque[int] = deque([start])
    while q:
        u = q.popleft()
        for v in adj_list[u]:
            if v not in vis:
                vis.add(v)
                q.append(v)
    return vis


def _check_same_vertex_set(seq: Any, expected: Set[int], n: int, label: str) -> None:
    """Verify ``seq`` is a duplicate-free sequence of valid vertices matching ``expected``."""
    _check(isinstance(seq, (list, tuple)) and len(seq) >= 1, f"{label} must be a non-empty sequence")
    seen: Set[int] = set()
    for u in seq:
        _check(is_strict_int(u) and 0 <= u < n, f"Invalid vertex {u!r} in {label}")
        _check(u not in seen, f"Duplicate vertex {u} in {label}")
        seen.add(u)
    _check(
        seen == expected,
        f"{label} mismatch: expected {sorted(expected)}, got {sorted(seen)}",
    )


def _check_maximal_critical_scc(
    scc: Any, n: int, g0_fwd: List[List[int]], g0_bwd: List[List[int]], label: str
) -> Set[int]:
    """Verify ``scc`` is non-empty, contains at least one 0-edge inside it, and is maximal in G_0."""
    _check(isinstance(scc, (list, tuple)) and len(scc) >= 1, f"{label} must be a non-empty sequence")
    scc_set: Set[int] = set()
    for u in scc:
        _check(is_strict_int(u) and 0 <= u < n, f"Invalid vertex {u!r} in {label}")
        _check(u not in scc_set, f"Duplicate vertex {u} in {label}")
        scc_set.add(u)

    has_internal_zero_edge = any(v in scc_set for u in scc_set for v in g0_fwd[u])
    _check(has_internal_zero_edge, f"{label} has no internal 0-edge (not a critical SCC)")

    rep = next(iter(scc_set))
    fwd = _bfs_reachable(rep, g0_fwd)
    bwd = _bfs_reachable(rep, g0_bwd)
    actual_scc = fwd & bwd
    _check(
        actual_scc == scc_set,
        f"{label} is not a maximal strongly connected component in G_0 "
        f"(expected {sorted(actual_scc)}, got {sorted(scc_set)})",
    )
    return scc_set


def _compute_scc_period_independent(c_set: Set[int], g0_fwd: List[List[int]]) -> int:
    """Independently compute the exact period of a maximal critical 0-SCC via BFS-gcd."""
    root = min(c_set)
    depth: Dict[int, int] = {root: 0}
    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        for v in g0_fwd[u]:
            if v in c_set and v not in depth:
                depth[v] = depth[u] + 1
                q.append(v)
    _check(len(depth) == len(c_set), "critical_scc not connected in G_0")
    g = 0
    for u in c_set:
        for v in g0_fwd[u]:
            if v in c_set:
                diff = abs(depth[u] + 1 - depth[v])
                if diff:
                    g = math.gcd(g, diff)
    _check(g >= 1, "critical_scc has no 0-cycle (computed period 0)")
    return g


def _classify_in_scope_independent(
    n: int,
    adj: AdjList,
    g0_fwd: List[List[int]],
    g0_bwd: List[List[int]],
) -> Tuple[str, Optional[Set[int]], Optional[int], Optional[Set[int]]]:
    """Independently classify an in-scope kernel with strict priority:
    FAIL_MULTI_SCC -> FAIL_PERIODIC -> FAIL_UNREACHABLE_CYCLE -> CONVERGES.

    Returns ``(expected_status, unique_critical_scc_or_None, true_period_or_None, reach_or_None)``.
    """
    all_sccs = _kosaraju_scc_independent(n, g0_fwd, g0_bwd)
    crit_sccs = [
        comp
        for comp in all_sccs
        if len(comp) >= 2 or (len(comp) == 1 and comp[0] in g0_fwd[comp[0]])
    ]
    _check(len(crit_sccs) >= 1, "Row-normalized finite kernel must have >= 1 critical SCC")
    if len(crit_sccs) >= 2:
        return ("FAIL_MULTI_SCC", None, None, None)

    c_set = set(crit_sccs[0])
    true_period = _compute_scc_period_independent(c_set, g0_fwd)
    if true_period >= 2:
        return ("FAIL_PERIODIC", c_set, true_period, None)

    reach: Set[int] = set(c_set)
    rq: deque[int] = deque(c_set)
    while rq:
        u = rq.popleft()
        for v, _ in adj[u]:
            if v not in reach:
                reach.add(v)
                rq.append(v)
    unreach = [u for u in range(n) if u not in reach]
    if unreach:
        unreach_set = set(unreach)
        indeg: Dict[int, int] = {u: 0 for u in unreach}
        for u in unreach:
            for v, _ in adj[u]:
                if v in unreach_set:
                    indeg[v] += 1
        kq: deque[int] = deque(u for u, d in indeg.items() if d == 0)
        visited_cnt = 0
        while kq:
            u = kq.popleft()
            visited_cnt += 1
            for v, _ in adj[u]:
                if v in unreach_set:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        kq.append(v)
        if visited_cnt < len(unreach):
            return ("FAIL_UNREACHABLE_CYCLE", c_set, 1, reach)

    return ("CONVERGES", c_set, 1, reach)


def _check_zero_cycle_in_set(
    cycle: Any, allowed: Set[int], adj_map: List[Dict[int, ExactScalar]], label: str
) -> None:
    _check(isinstance(cycle, (list, tuple)) and len(cycle) >= 1, f"{label} must be a non-empty sequence")
    for u in cycle:
        _check(is_strict_int(u) and u in allowed, f"Vertex {u!r} in {label} not in claimed SCC")
    m = len(cycle)
    for idx in range(m):
        u = cycle[idx]
        v = cycle[(idx + 1) % m]
        _check(v in adj_map[u] and adj_map[u][v] == 0, f"Non-zero or missing edge ({u},{v}) in {label}")


def _verify_converges_payload(
    n: int,
    adj: AdjList,
    c_set: Set[int],
    reach: Set[int],
    critical_scc: Any,
    kappa_star: Sequence[Weight],
    t_cert: int,
) -> None:
    is_binary_01 = True
    min_pos_weight: Optional[ExactScalar] = None
    for u in range(n):
        for _, w in adj[u]:
            if w != 0:
                if w != 1:
                    is_binary_01 = False
                if min_pos_weight is None or w < min_pos_weight:
                    min_pos_weight = w

    _check_same_vertex_set(critical_scc, c_set, n, "critical_scc")
    _check(len(kappa_star) == n, f"kappa_star length {len(kappa_star)} != n={n}")
    for c in c_set:
        _check(kappa_star[c] == 0, f"kappa_star[{c}]={kappa_star[c]} must be 0 on critical SCC")
    for v in range(n):
        kv = kappa_star[v]
        if v in reach:
            _check(
                kv is not None and is_exact_scalar(kv) and kv >= 0,
                f"Reachable vertex {v} must have finite non-negative kappa_star, got {kv!r}",
            )
        else:
            _check(kv is None, f"Unreachable vertex {v} must have kappa_star=None, got {kv!r}")

    lhs: List[Weight] = [None] * n
    for u in range(n):
        ku = kappa_star[u]
        if ku is None:
            continue
        for v, w in adj[u]:
            cand = ku + w
            cur = lhs[v]
            if cur is None or cand < cur:
                lhs[v] = cand
    for v in range(n):
        _check(
            lhs[v] == kappa_star[v],
            f"Fixed-point violation at vertex {v}: (kappa* T)[{v}]={lhs[v]} != kappa*[{v}]={kappa_star[v]}",
        )

    _check(is_strict_int(t_cert) and t_cert >= 1, f"t_cert must be an integer >= 1, got {t_cert!r}")
    finite_dists = [d for d in kappa_star if d is not None]
    max_finite_dist: ExactScalar = max(finite_dists) if finite_dists else 0
    k = len(c_set)
    k_cert = 0 if k == 1 else (k - 1) ** 2 + 1
    upper_path_bound = 2 * (n - k) + k_cert
    if min_pos_weight is None or max_finite_dist == 0:
        avoid_bound = n - k
    else:
        avoid_bound = ceil_div_exact(max_finite_dist, min_pos_weight) * (n - k)
    arch_bound = max(1, upper_path_bound, avoid_bound, n - k)
    wielandt_bound: Optional[int] = (
        ((n - 1) ** 2 + 1)
        if (is_binary_01 and n >= 2)
        else (1 if (is_binary_01 and n == 1) else None)
    )
    expected_t_cert = min(arch_bound, wielandt_bound) if wielandt_bound is not None else arch_bound
    _check(t_cert == expected_t_cert, f"t_cert mismatch: got {t_cert}, expected {expected_t_cert}")


def verify_witness_sparse(n: int, adj: AdjList, res: CertResult) -> None:
    """Independently reclassify ``(n, adj)`` and verify ``CertResult`` in O(V+E)."""
    _check(is_strict_int(res.n) and res.n == n, f"Result n={res.n!r} != kernel n={n}")
    scope_status, exp_m_total, exp_m_zero = _recompute_scope_gate_sparse(n, adj)
    if scope_status is not None:
        _verify_out_of_scope_result(res, scope_status, n, exp_m_total, exp_m_zero)
        return
    if res.status in _OUT_OF_SCOPE_STATUSES:
        raise CertificateError(f"Kernel is in scope; {res.status} certificate rejected")

    _check(
        is_strict_int(res.m_total) and res.m_total == exp_m_total,
        f"Result m_total={res.m_total!r} != kernel m_total={exp_m_total}",
    )
    _check(
        is_strict_int(res.m_zero) and res.m_zero == exp_m_zero,
        f"Result m_zero={res.m_zero!r} != kernel m_zero={exp_m_zero}",
    )

    adj_map, g0_fwd, g0_bwd = _build_adj_maps(n, adj)
    expected_status, expected_c_set, expected_period, expected_reach = _classify_in_scope_independent(
        n, adj, g0_fwd, g0_bwd
    )
    _check(
        res.status == expected_status,
        f"Status mismatch: result claims {res.status!r}, independent classification is {expected_status!r}",
    )

    if expected_status == "CONVERGES":
        _check(res.converges is True, "CONVERGES result must have converges=True")
        _check(is_strict_int(res.period) and res.period == 1, f"CONVERGES period={res.period!r} != 1")
        _check(res.witness is None, f"CONVERGES result must have witness=None, got {res.witness!r}")
        _check(res.critical_scc is not None, "CONVERGES result missing critical_scc")
        _check(res.kappa_star is not None, "CONVERGES result missing kappa_star")
        _check(res.bounds is not None, "CONVERGES result missing bounds")
        if (
            expected_c_set is None
            or expected_reach is None
            or res.kappa_star is None
            or res.bounds is None
        ):
            raise CertificateError("CONVERGES result incomplete")
        _verify_converges_payload(
            n, adj, expected_c_set, expected_reach, res.critical_scc, res.kappa_star, res.bounds.t_cert
        )
        return

    if expected_status == "FAIL_MULTI_SCC":
        _check(res.converges is False, "FAIL_MULTI_SCC result must have converges=False")
        _check(res.critical_scc is None, f"FAIL_MULTI_SCC must have critical_scc=None, got {res.critical_scc!r}")
        _check(res.period is None, f"FAIL_MULTI_SCC must have period=None, got {res.period!r}")
        _check(res.kappa_star is None, f"FAIL_MULTI_SCC must have kappa_star=None, got {res.kappa_star!r}")
        _check(res.bounds is None, f"FAIL_MULTI_SCC must have bounds=None, got {res.bounds!r}")
        w = res.witness
        _check(isinstance(w, WitnessMultiSCC), "FAIL_MULTI_SCC requires WitnessMultiSCC")
        if not isinstance(w, WitnessMultiSCC):
            raise CertificateError("FAIL_MULTI_SCC requires WitnessMultiSCC")
        scc_a = _check_maximal_critical_scc(w.scc_a, n, g0_fwd, g0_bwd, "scc_a")
        scc_b = _check_maximal_critical_scc(w.scc_b, n, g0_fwd, g0_bwd, "scc_b")
        _check(scc_a.isdisjoint(scc_b), "scc_a and scc_b are not disjoint")
        _check_zero_cycle_in_set(w.cycle_a, scc_a, adj_map, "cycle_a")
        _check_zero_cycle_in_set(w.cycle_b, scc_b, adj_map, "cycle_b")
        return

    if expected_status == "FAIL_PERIODIC":
        _check(res.converges is False, "FAIL_PERIODIC result must have converges=False")
        _check(res.kappa_star is None, f"FAIL_PERIODIC must have kappa_star=None, got {res.kappa_star!r}")
        _check(res.bounds is None, f"FAIL_PERIODIC must have bounds=None, got {res.bounds!r}")
        w = res.witness
        _check(isinstance(w, WitnessPeriodic), "FAIL_PERIODIC requires WitnessPeriodic")
        if not isinstance(w, WitnessPeriodic) or expected_c_set is None or expected_period is None:
            raise CertificateError("FAIL_PERIODIC requires WitnessPeriodic")
        _check_same_vertex_set(w.critical_scc, expected_c_set, n, "witness.critical_scc")
        _check_same_vertex_set(res.critical_scc, expected_c_set, n, "top-level critical_scc")
        _check(
            is_strict_int(w.period) and w.period == expected_period,
            f"Witness period {w.period!r} != true SCC period {expected_period}",
        )
        _check(
            is_strict_int(res.period) and res.period == expected_period,
            f"Top-level period {res.period!r} != true SCC period {expected_period}",
        )
        _check(set(w.coloring.keys()) == expected_c_set, "Coloring keys must match critical_scc")
        for u, col in w.coloring.items():
            _check(
                is_strict_int(col) and 0 <= col < expected_period,
                f"Invalid color {col!r} for vertex {u}",
            )
        for u in expected_c_set:
            for v in g0_fwd[u]:
                if v in expected_c_set:
                    _check(
                        (w.coloring[u] + 1) % expected_period == w.coloring[v],
                        f"d-coloring violated on 0-edge ({u},{v})",
                    )
        return

    if expected_status == "FAIL_UNREACHABLE_CYCLE":
        _check(res.converges is False, "FAIL_UNREACHABLE_CYCLE result must have converges=False")
        _check(is_strict_int(res.period) and res.period == 1, f"FAIL_UNREACHABLE_CYCLE period={res.period!r} != 1")
        _check(res.kappa_star is None, f"FAIL_UNREACHABLE_CYCLE must have kappa_star=None, got {res.kappa_star!r}")
        _check(res.bounds is None, f"FAIL_UNREACHABLE_CYCLE must have bounds=None, got {res.bounds!r}")
        w = res.witness
        _check(isinstance(w, WitnessUnreachableCycle), "FAIL_UNREACHABLE_CYCLE requires WitnessUnreachableCycle")
        if not isinstance(w, WitnessUnreachableCycle) or expected_c_set is None or expected_reach is None:
            raise CertificateError("FAIL_UNREACHABLE_CYCLE requires WitnessUnreachableCycle")
        _check_same_vertex_set(w.critical_scc, expected_c_set, n, "witness.critical_scc")
        _check_same_vertex_set(res.critical_scc, expected_c_set, n, "top-level critical_scc")
        _check(len(w.cycle_edges) >= 1, "Unreachable cycle witness must be non-empty")
        m = len(w.cycle_edges)
        for idx, (u, v, wt) in enumerate(w.cycle_edges):
            _check(is_strict_int(u) and is_strict_int(v), "Cycle vertices must be integers")
            _check(0 <= u < n and 0 <= v < n, f"Cycle edge ({u},{v}) out of bounds")
            _check(u not in expected_reach and v not in expected_reach, f"Cycle edge ({u},{v}) touches Reach(C)")
            _check(v in adj_map[u] and adj_map[u][v] == wt, f"Cycle edge ({u},{v},{wt}) mismatch")
            next_u = w.cycle_edges[(idx + 1) % m][0]
            _check(v == next_u, "Cycle edges not contiguous")
        return

    raise CertificateError(f"Unexpected classification status: {expected_status!r}")


def verify_witness_independent(T: Sequence[Sequence[Any]], res: CertResult) -> None:
    """Independently reclassify dense T and verify ``CertResult``."""
    n = len(T)
    if _has_non_arch_tuple_dense(T):
        _verify_out_of_scope_result(res, "OUT_OF_SCOPE_NON_ARCH", n, 0, 0)
        return
    adj: AdjList = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = T[i][j]
            if v is not None:
                adj[i].append((j, v))
    verify_witness_sparse(n, adj, res)


def _parse_canonical_int_key(k: Any) -> int:
    if is_strict_int(k):
        return k
    if isinstance(k, str) and k.isdigit() and (len(k) == 1 or not k.startswith("0")):
        return int(k)
    raise CertificateError(f"Non-canonical integer key in JSON coloring: {k!r}")


def verify_json_certificate(
    kernel_input: Union[str, bytes, Dict[str, Any], List[Any], ParsedKernel],
    cert_json: Union[str, bytes, Dict[str, Any]],
    *,
    tol: Optional[float] = None,
) -> None:
    """Independently reclassify a JSON kernel (dense/CSR/edgelist) and verify its JSON certificate.

    Raises ``CertificateError`` if status, top-level fields, scope gate, or witness fails verification.
    """
    parsed = (
        kernel_input
        if isinstance(kernel_input, ParsedKernel)
        else load_kernel_from_json(kernel_input, tol=tol)
    )
    if isinstance(cert_json, (str, bytes)):
        try:
            cert_raw = json.loads(cert_json)
        except json.JSONDecodeError as exc:
            raise CertificateError(f"Malformed certificate JSON: {exc}") from exc
    else:
        cert_raw = cert_json

    _check(isinstance(cert_raw, dict), "Certificate JSON must be an object")
    cert: Dict[str, Any] = cert_raw
    status = cert.get("status")
    _check(isinstance(status, str), "Certificate missing 'status'")

    if parsed.early_result is not None:
        er = parsed.early_result
        _verify_out_of_scope_json(cert, er.status, er.n, er.m_total, er.m_zero)
        return

    if parsed.adj is None:
        raise CertificateError("Parsed kernel has no adjacency list")
    n = parsed.n
    scope_status, exp_m_total, exp_m_zero = _recompute_scope_gate_sparse(n, parsed.adj)
    if scope_status is not None:
        _verify_out_of_scope_json(cert, scope_status, n, exp_m_total, exp_m_zero)
        return
    if status in _OUT_OF_SCOPE_STATUSES:
        raise CertificateError(f"Kernel is in scope; {status} certificate rejected")

    cert_n = cert.get("n")
    _check(is_strict_int(cert_n) and cert_n == n, f"Certificate n={cert_n!r} != kernel n={n}")
    if "m_total" in cert:
        _check(
            is_strict_int(cert["m_total"]) and cert["m_total"] == exp_m_total,
            f"Certificate m_total={cert['m_total']!r} != kernel m_total={exp_m_total}",
        )
    if "m_zero" in cert:
        _check(
            is_strict_int(cert["m_zero"]) and cert["m_zero"] == exp_m_zero,
            f"Certificate m_zero={cert['m_zero']!r} != kernel m_zero={exp_m_zero}",
        )

    adj_map, g0_fwd, g0_bwd = _build_adj_maps(n, parsed.adj)
    expected_status, expected_c_set, expected_period, expected_reach = _classify_in_scope_independent(
        n, parsed.adj, g0_fwd, g0_bwd
    )
    _check(
        status == expected_status,
        f"Status mismatch: certificate claims {status!r}, independent classification is {expected_status!r}",
    )

    if expected_status == "CONVERGES":
        _check(cert.get("converges") is True, "CONVERGES certificate must have converges=true")
        _check(cert.get("witness") is None, f"CONVERGES certificate must have witness=null, got {cert.get('witness')!r}")
        if "period" in cert:
            _check(
                is_strict_int(cert["period"]) and cert["period"] == 1,
                f"CONVERGES certificate period={cert['period']!r} != 1",
            )
        crit = cert.get("critical_scc")
        raw_kappa = cert.get("kappa_star")
        bounds = cert.get("bounds")
        _check(isinstance(crit, list), "CONVERGES requires critical_scc list")
        _check(isinstance(raw_kappa, list), "CONVERGES requires kappa_star list")
        _check(isinstance(bounds, dict), "CONVERGES requires bounds object")
        kappa_star: List[Weight] = []
        for entry in raw_kappa:
            try:
                val = parse_json_scalar(entry)
            except (TypeError, ValueError) as exc:
                raise CertificateError(f"Invalid kappa_star entry {entry!r}: {exc}") from exc
            _check(val is None or is_exact_scalar(val), f"Invalid kappa_star entry {entry!r}")
            kappa_star.append(val)
        t_cert = bounds.get("t_cert")
        _check(is_strict_int(t_cert), f"Invalid bounds.t_cert {t_cert!r}")
        if expected_c_set is None or expected_reach is None:
            raise CertificateError("CONVERGES classification incomplete")
        _verify_converges_payload(n, parsed.adj, expected_c_set, expected_reach, crit, kappa_star, t_cert)
        return

    if expected_status == "FAIL_MULTI_SCC":
        _check(cert.get("converges") is False, "FAIL_MULTI_SCC certificate must have converges=false")
        for empty_field in ("critical_scc", "period", "kappa_star", "bounds"):
            _check(
                cert.get(empty_field) is None,
                f"FAIL_MULTI_SCC certificate must have {empty_field}=null, got {cert.get(empty_field)!r}",
            )
        w = cert.get("witness")
        _check(isinstance(w, dict), "FAIL_MULTI_SCC requires witness object")
        for req in ("scc_a", "scc_b", "cycle_a", "cycle_b"):
            _check(req in w, f"FAIL_MULTI_SCC witness missing field {req!r}")
        scc_a = _check_maximal_critical_scc(w["scc_a"], n, g0_fwd, g0_bwd, "scc_a")
        scc_b = _check_maximal_critical_scc(w["scc_b"], n, g0_fwd, g0_bwd, "scc_b")
        _check(scc_a.isdisjoint(scc_b), "scc_a and scc_b are not disjoint")
        _check_zero_cycle_in_set(w["cycle_a"], scc_a, adj_map, "cycle_a")
        _check_zero_cycle_in_set(w["cycle_b"], scc_b, adj_map, "cycle_b")
        return

    if expected_status == "FAIL_PERIODIC":
        _check(cert.get("converges") is False, "FAIL_PERIODIC certificate must have converges=false")
        for empty_field in ("kappa_star", "bounds"):
            _check(
                cert.get(empty_field) is None,
                f"FAIL_PERIODIC certificate must have {empty_field}=null, got {cert.get(empty_field)!r}",
            )
        w = cert.get("witness")
        _check(isinstance(w, dict), "FAIL_PERIODIC requires witness object")
        if expected_c_set is None or expected_period is None:
            raise CertificateError("FAIL_PERIODIC classification incomplete")
        period = w.get("period")
        _check(
            is_strict_int(period) and period == expected_period,
            f"Witness period {period!r} != true SCC period {expected_period}",
        )
        top_period = cert.get("period")
        _check(
            is_strict_int(top_period) and top_period == expected_period,
            f"Top-level period {top_period!r} != true SCC period {expected_period}",
        )
        _check("critical_scc" in w, "FAIL_PERIODIC witness missing 'critical_scc'")
        _check_same_vertex_set(w["critical_scc"], expected_c_set, n, "witness.critical_scc")
        _check_same_vertex_set(cert.get("critical_scc"), expected_c_set, n, "top-level critical_scc")
        raw_col = w.get("coloring")
        _check(isinstance(raw_col, dict), "FAIL_PERIODIC requires coloring dict")
        coloring: Dict[int, int] = {}
        for k, col in raw_col.items():
            u = _parse_canonical_int_key(k)
            _check(is_strict_int(col) and 0 <= col < expected_period, f"Invalid color {col!r} for {u}")
            coloring[u] = col
        _check(set(coloring.keys()) == expected_c_set, "Coloring keys must match critical_scc")
        for u in expected_c_set:
            for v in g0_fwd[u]:
                if v in expected_c_set:
                    _check(
                        (coloring[u] + 1) % expected_period == coloring[v],
                        f"d-coloring violated on 0-edge ({u},{v})",
                    )
        return

    if expected_status == "FAIL_UNREACHABLE_CYCLE":
        _check(cert.get("converges") is False, "FAIL_UNREACHABLE_CYCLE certificate must have converges=false")
        if "period" in cert:
            _check(
                is_strict_int(cert["period"]) and cert["period"] == 1,
                f"FAIL_UNREACHABLE_CYCLE period={cert['period']!r} != 1",
            )
        for empty_field in ("kappa_star", "bounds"):
            _check(
                cert.get(empty_field) is None,
                f"FAIL_UNREACHABLE_CYCLE certificate must have {empty_field}=null, got {cert.get(empty_field)!r}",
            )
        w = cert.get("witness")
        _check(isinstance(w, dict), "FAIL_UNREACHABLE_CYCLE requires witness object")
        if expected_c_set is None or expected_reach is None:
            raise CertificateError("FAIL_UNREACHABLE_CYCLE classification incomplete")
        _check("critical_scc" in w, "FAIL_UNREACHABLE_CYCLE witness missing 'critical_scc'")
        _check_same_vertex_set(w["critical_scc"], expected_c_set, n, "witness.critical_scc")
        _check_same_vertex_set(cert.get("critical_scc"), expected_c_set, n, "top-level critical_scc")
        raw_edges = w.get("cycle_edges")
        _check(isinstance(raw_edges, list) and len(raw_edges) >= 1, "cycle_edges must be non-empty list")
        m = len(raw_edges)
        parsed_edges: List[Tuple[int, int, ExactScalar]] = []
        for edge in raw_edges:
            _check(isinstance(edge, (list, tuple)) and len(edge) == 3, "Each cycle edge must be [u, v, w]")
            u, v, raw_wt = edge
            _check(is_strict_int(u) and is_strict_int(v), "Cycle edge endpoints must be integers")
            try:
                wt = parse_json_scalar(raw_wt)
            except (TypeError, ValueError) as exc:
                raise CertificateError(f"Invalid cycle weight {raw_wt!r}: {exc}") from exc
            _check(is_exact_scalar(wt) and wt >= 0, f"Invalid cycle weight {raw_wt!r}")
            parsed_edges.append((u, v, wt))
        for idx, (u, v, wt) in enumerate(parsed_edges):
            _check(0 <= u < n and 0 <= v < n, f"Cycle edge ({u},{v}) out of bounds")
            _check(u not in expected_reach and v not in expected_reach, f"Cycle edge ({u},{v}) touches Reach(C)")
            _check(v in adj_map[u] and adj_map[u][v] == wt, f"Cycle edge ({u},{v},{wt}) mismatch")
            next_u = parsed_edges[(idx + 1) % m][0]
            _check(v == next_u, "Cycle edges not contiguous")
        return

    raise CertificateError(f"Unsupported certificate status for verification: {expected_status!r}")
