"""Core Spohn-Tropical O(V+E) finite-time convergence certifier & witness generator.

Backed by Pure-Init Lean 4 Core theorems (0 sorryAx, standard axioms only,
https://github.com/alpalbayrak91-boop/spohn-ranking-lean):
  - ``global_finite_conv_iff_arch`` (``lean/spohn_archimedean.lean``)
  - ``global_finite_conv_iff_uniform`` (``lean/spohn_archimedean.lean``)
  - ``T_nonarch_not_global_conv`` (``lean/spohn_archimedean.lean``)
  - ``WielandtClassification.tropical_wielandt_classification`` (``lean/wielandt_classification.lean``)

Stdlib-only. Exact arithmetic (``int`` and ``fractions.Fraction``) by default.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import heapq
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

ExactScalar = Union[int, Fraction]
Weight = Optional[ExactScalar]  # None represents +infinity
AdjList = List[List[Tuple[int, ExactScalar]]]


@dataclass(frozen=True)
class WitnessMultiSCC:
    scc_a: Tuple[int, ...]
    scc_b: Tuple[int, ...]
    cycle_a: Tuple[int, ...]
    cycle_b: Tuple[int, ...]
    all_critical_sccs: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class WitnessPeriodic:
    period: int
    critical_scc: Tuple[int, ...]
    coloring: Dict[int, int]
    color_classes: Tuple[Tuple[int, ...], ...]


@dataclass(frozen=True)
class WitnessUnreachableCycle:
    critical_scc: Tuple[int, ...]
    unreachable_nodes: Tuple[int, ...]
    cycle_edges: Tuple[Tuple[int, int, ExactScalar], ...]


@dataclass(frozen=True)
class BoundsInfo:
    is_binary_01: bool
    critical_scc_size: int
    k_cert: int
    wielandt_bound: Optional[int]
    arch_bound: int
    t_cert: int
    max_finite_dist: ExactScalar
    min_pos_weight: Optional[ExactScalar]
    ceil_m_over_eps: int


@dataclass(frozen=True)
class FloatSensitivity:
    tol: float
    delta_min: Optional[float]
    eta_max: float
    ambiguous: bool
    warning: Optional[str]


@dataclass(frozen=True)
class CertResult:
    converges: bool
    status: str  # CONVERGES | FAIL_MULTI_SCC | FAIL_PERIODIC | FAIL_UNREACHABLE_CYCLE | OUT_OF_SCOPE_*
    n: int
    m_total: int
    m_zero: int
    critical_scc: Optional[Tuple[int, ...]]
    period: Optional[int]
    kappa_star: Optional[Tuple[Weight, ...]]
    bounds: Optional[BoundsInfo]
    witness: Optional[Union[WitnessMultiSCC, WitnessPeriodic, WitnessUnreachableCycle]]
    float_sensitivity: Optional[FloatSensitivity] = None
    reason: Optional[str] = None


def is_strict_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_exact_scalar(x: Any) -> bool:
    return is_strict_int(x) or isinstance(x, Fraction)


def ceil_div_exact(m: ExactScalar, eps: ExactScalar) -> int:
    """Exact ceil(m / eps) for m >= 0, eps > 0 without float truncation."""
    if m == 0:
        return 0
    if isinstance(m, int) and isinstance(eps, int):
        return (m + eps - 1) // eps
    q = Fraction(m) / Fraction(eps)
    return (q.numerator + q.denominator - 1) // q.denominator


def validate_tol(tol: Any) -> float:
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise TypeError(f"tol must be a positive finite number, got {type(tol).__name__}")
    ftol = float(tol)
    if not math.isfinite(ftol) or ftol <= 0.0:
        raise ValueError("tol must be positive and finite for float matrices")
    return ftol


def build_float_sensitivity(
    tol: float,
    delta_min: Optional[float],
    eta_max: float,
) -> FloatSensitivity:
    ambiguous = False
    reasons: List[str] = []
    if delta_min is not None and delta_min / tol < 100.0:
        ambiguous = True
        reasons.append(f"delta_min/tol={delta_min / tol:.2f} < 100")
    if eta_max / tol > 0.01:
        ambiguous = True
        reasons.append(f"eta_max/tol={eta_max / tol:.4f} > 0.01")
    warning = (
        f"Spectral-gap sensitivity warning: {'; '.join(reasons)}. "
        "Critical graph may be numerically ambiguous; prefer exact int/Fraction."
        if ambiguous
        else None
    )
    return FloatSensitivity(
        tol=tol,
        delta_min=delta_min,
        eta_max=eta_max,
        ambiguous=ambiguous,
        warning=warning,
    )


def tarjan_scc(nodes: Iterable[int], adj_fn: Callable[[int], Iterable[int]]) -> List[List[int]]:
    """Iterative Tarjan's strongly connected components algorithm. O(V + E)."""
    node_set = set(nodes)
    index_counter = 0
    index: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    on_stack: set[int] = set()
    stack: List[int] = []
    sccs: List[List[int]] = []

    for start in sorted(node_set):
        if start in index:
            continue
        call_stack: List[Tuple[int, List[int], int]] = []
        index[start] = lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)
        nbrs = [v for v in adj_fn(start) if v in node_set]
        call_stack.append((start, nbrs, 0))

        while call_stack:
            u, u_nbrs, pos = call_stack[-1]
            if pos < len(u_nbrs):
                v = u_nbrs[pos]
                call_stack[-1] = (u, u_nbrs, pos + 1)
                if v not in index:
                    index[v] = lowlink[v] = index_counter
                    index_counter += 1
                    stack.append(v)
                    on_stack.add(v)
                    v_nbrs = [w for w in adj_fn(v) if w in node_set]
                    call_stack.append((v, v_nbrs, 0))
                elif v in on_stack:
                    if index[v] < lowlink[u]:
                        lowlink[u] = index[v]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[u] < lowlink[parent]:
                        lowlink[parent] = lowlink[u]
                if lowlink[u] == index[u]:
                    comp: List[int] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == u:
                            break
                    comp.sort()
                    sccs.append(comp)
    sccs.sort(key=lambda c: c[0])
    return sccs


def _extract_zero_cycle_in_scc(scc: Sequence[int], zero_adj: List[List[int]]) -> Tuple[int, ...]:
    """Return a simple directed 0-cycle (u0, u1, ..., uk-1) inside ``scc``."""
    scc_set = set(scc)
    start = scc[0]
    if start in zero_adj[start]:
        return (start,)
    parent: Dict[int, int] = {}
    q: deque[int] = deque()
    for v in zero_adj[start]:
        if v in scc_set:
            if v == start:
                return (start,)
            if v not in parent:
                parent[v] = start
                q.append(v)
    while q:
        u = q.popleft()
        for v in zero_adj[u]:
            if v not in scc_set:
                continue
            if v == start:
                path = [u]
                cur = u
                while cur != start:
                    cur = parent[cur]
                    path.append(cur)
                path.reverse()
                return tuple(path)
            if v not in parent:
                parent[v] = u
                q.append(v)
    raise RuntimeError("Critical SCC must contain a 0-cycle")


def _extract_weighted_cycle_in_scc(
    scc: Sequence[int], adj: AdjList
) -> Tuple[Tuple[int, int, ExactScalar], ...]:
    """Return a simple directed finite-weight cycle as (u, v, w) edges inside ``scc``."""
    scc_set = set(scc)
    start = scc[0]
    for v, w in adj[start]:
        if v == start:
            return ((start, start, w),)
    parent: Dict[int, Tuple[int, ExactScalar]] = {}
    q: deque[int] = deque()
    for v, w in adj[start]:
        if v in scc_set and v not in parent:
            parent[v] = (start, w)
            q.append(v)
    while q:
        u = q.popleft()
        for v, w in adj[u]:
            if v not in scc_set:
                continue
            if v == start:
                edges: List[Tuple[int, int, ExactScalar]] = [(u, start, w)]
                cur = u
                while cur != start:
                    p, pw = parent[cur]
                    edges.append((p, cur, pw))
                    cur = p
                edges.reverse()
                return tuple(edges)
            if v not in parent:
                parent[v] = (u, w)
                q.append(v)
    raise RuntimeError("Cycle-bearing SCC must contain a directed cycle")


def compute_scc_period(crit_scc: Sequence[int], zero_adj: List[List[int]]) -> Tuple[int, Dict[int, int]]:
    """Compute period d = gcd of cycle lengths in strongly connected ``crit_scc`` in O(V+E)."""
    scc_set = set(crit_scc)
    root = crit_scc[0]
    depth: Dict[int, int] = {root: 0}
    q: deque[int] = deque([root])
    while q:
        u = q.popleft()
        du = depth[u]
        for v in zero_adj[u]:
            if v in scc_set and v not in depth:
                depth[v] = du + 1
                q.append(v)
    d = 0
    for u in crit_scc:
        du = depth[u]
        for v in zero_adj[u]:
            if v in scc_set:
                diff = abs(du + 1 - depth[v])
                if diff:
                    d = math.gcd(d, diff)
                    if d == 1:
                        return 1, {}
    coloring = {u: depth[u] % d for u in crit_scc}
    return d, coloring


def dijkstra_from(n: int, adj: AdjList, c0: int) -> Tuple[Weight, ...]:
    """Exact Dijkstra shortest paths from c0 in O((V + E) log V) over int/Fraction."""
    dist: List[Weight] = [None] * n
    dist[c0] = 0
    heap: List[Tuple[ExactScalar, int]] = [(0, c0)]
    while heap:
        d, u = heapq.heappop(heap)
        du = dist[u]
        if du is None or d > du:
            continue
        for v, w in adj[u]:
            nd = d + w
            dv = dist[v]
            if dv is None or nd < dv:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return tuple(dist)


def _detect_non_arch_tuple(T: Sequence[Sequence[Any]]) -> bool:
    for row in T:
        for val in row:
            if isinstance(val, tuple):
                return True
    return False


def _preprocess_float_matrix(
    T: Sequence[Sequence[Any]], tol: float
) -> Tuple[List[List[Weight]], FloatSensitivity]:
    ftol = validate_tol(tol)
    n = len(T)
    delta_min: Optional[float] = None
    eta_max = 0.0
    out: List[List[Weight]] = []
    for i in range(n):
        row_out: List[Weight] = []
        for j in range(n):
            v = T[i][j]
            if v is None or (isinstance(v, float) and math.isinf(v) and v > 0):
                row_out.append(None)
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if math.isnan(fv):
                    raise ValueError(f"NaN entry at ({i},{j})")
                if fv < -ftol:
                    raise ValueError(f"Negative weight {fv} < -tol at ({i},{j})")
                if abs(fv) <= ftol:
                    eta_max = max(eta_max, abs(fv))
                    row_out.append(0)
                else:
                    delta_min = fv if delta_min is None else min(delta_min, fv)
                    row_out.append(Fraction(fv))
            else:
                raise TypeError(f"Unsupported entry type {type(v).__name__} at ({i},{j})")
        out.append(row_out)

    return out, build_float_sensitivity(ftol, delta_min, eta_max)


def certify_sparse(
    n: int,
    adj: AdjList,
    *,
    validate: bool = True,
    float_sensitivity: Optional[FloatSensitivity] = None,
) -> CertResult:
    """Certify global finite-time convergence of a row-normalized min-plus kernel in O(V+E)."""
    if not is_strict_int(n) or n <= 0:
        raise ValueError("n must be a positive integer")
    if len(adj) != n:
        raise ValueError(f"adj length {len(adj)} != n={n}")

    m_total = 0
    m_zero = 0
    zero_adj: List[List[int]] = [[] for _ in range(n)]
    is_binary_01 = True
    min_pos_weight: Optional[ExactScalar] = None

    for u in range(n):
        row = adj[u]
        if not row:
            return CertResult(
                converges=False,
                status="OUT_OF_SCOPE_SINK",
                n=n,
                m_total=m_total,
                m_zero=m_zero,
                critical_scc=None,
                period=None,
                kappa_star=None,
                bounds=None,
                witness=None,
                float_sensitivity=float_sensitivity,
                reason=f"Row {u} has no finite outgoing edges (sink / all +inf).",
            )
        has_zero = False
        for v, w in row:
            if validate:
                if not is_strict_int(v) or not (0 <= v < n):
                    raise ValueError(f"Vertex {v!r} out of bounds [0, {n})")
                if not is_exact_scalar(w):
                    raise TypeError(f"Expected int/Fraction weight, got {type(w).__name__}")
                if w < 0:
                    raise ValueError(f"Negative weight {w} on edge ({u}, {v})")
            m_total += 1
            if w == 0:
                has_zero = True
                m_zero += 1
                zero_adj[u].append(v)
            else:
                if w != 1:
                    is_binary_01 = False
                if min_pos_weight is None or w < min_pos_weight:
                    min_pos_weight = w
        if not has_zero:
            return CertResult(
                converges=False,
                status="OUT_OF_SCOPE_NOT_ROW_NORMALIZED",
                n=n,
                m_total=m_total,
                m_zero=m_zero,
                critical_scc=None,
                period=None,
                kappa_star=None,
                bounds=None,
                witness=None,
                float_sensitivity=float_sensitivity,
                reason=f"Row {u} has no 0-weight outgoing edge; matrix is not row-normalized.",
            )

    # Condition (i): SingleCriticalSCC on G_0
    zero_sccs = tarjan_scc(range(n), lambda u: zero_adj[u])
    crit_sccs: List[List[int]] = []
    for comp in zero_sccs:
        if len(comp) >= 2 or (len(comp) == 1 and comp[0] in zero_adj[comp[0]]):
            crit_sccs.append(comp)

    if len(crit_sccs) == 0:
        raise RuntimeError("Row-normalized finite kernel must have >= 1 critical SCC")

    if len(crit_sccs) >= 2:
        cyc_a = _extract_zero_cycle_in_scc(crit_sccs[0], zero_adj)
        cyc_b = _extract_zero_cycle_in_scc(crit_sccs[1], zero_adj)
        return CertResult(
            converges=False,
            status="FAIL_MULTI_SCC",
            n=n,
            m_total=m_total,
            m_zero=m_zero,
            critical_scc=None,
            period=None,
            kappa_star=None,
            bounds=None,
            witness=WitnessMultiSCC(
                scc_a=tuple(crit_sccs[0]),
                scc_b=tuple(crit_sccs[1]),
                cycle_a=cyc_a,
                cycle_b=cyc_b,
                all_critical_sccs=tuple(tuple(c) for c in crit_sccs),
            ),
            float_sensitivity=float_sensitivity,
        )

    C = tuple(crit_sccs[0])

    # Condition (ii): CriticalAperiodic
    period, coloring = compute_scc_period(C, zero_adj)
    if period > 1:
        classes: List[List[int]] = [[] for _ in range(period)]
        for u in C:
            classes[coloring[u]].append(u)
        return CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=n,
            m_total=m_total,
            m_zero=m_zero,
            critical_scc=C,
            period=period,
            kappa_star=None,
            bounds=None,
            witness=WitnessPeriodic(
                period=period,
                critical_scc=C,
                coloring=coloring,
                color_classes=tuple(tuple(cl) for cl in classes),
            ),
            float_sensitivity=float_sensitivity,
        )

    # Condition (iii): NoUnreachableFiniteCycle
    reach: set[int] = set(C)
    q: deque[int] = deque(C)
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if v not in reach:
                reach.add(v)
                q.append(v)

    unreach = [u for u in range(n) if u not in reach]
    if unreach:
        unreach_sccs = tarjan_scc(unreach, lambda u: (v for v, _ in adj[u]))
        for comp in unreach_sccs:
            has_self = len(comp) == 1 and any(v == comp[0] for v, _ in adj[comp[0]])
            if len(comp) >= 2 or has_self:
                cyc_edges = _extract_weighted_cycle_in_scc(comp, adj)
                return CertResult(
                    converges=False,
                    status="FAIL_UNREACHABLE_CYCLE",
                    n=n,
                    m_total=m_total,
                    m_zero=m_zero,
                    critical_scc=C,
                    period=1,
                    kappa_star=None,
                    bounds=None,
                    witness=WitnessUnreachableCycle(
                        critical_scc=C,
                        unreachable_nodes=tuple(unreach),
                        cycle_edges=cyc_edges,
                    ),
                    float_sensitivity=float_sensitivity,
                )

    # All 3 conditions hold: compute exact equilibrium kappa* and certified transient upper bound
    kappa_star = dijkstra_from(n, adj, C[0])
    finite_dists = [d for d in kappa_star if d is not None]
    max_finite_dist: ExactScalar = max(finite_dists) if finite_dists else 0

    k = len(C)
    k_cert = 0 if k == 1 else (k - 1) ** 2 + 1
    upper_path_bound = 2 * (n - k) + k_cert

    if min_pos_weight is None or max_finite_dist == 0:
        ceil_m_over_eps = 0
        avoid_bound = n - k
    else:
        ceil_m_over_eps = ceil_div_exact(max_finite_dist, min_pos_weight)
        avoid_bound = ceil_m_over_eps * (n - k)

    arch_bound = max(1, upper_path_bound, avoid_bound, n - k)
    wielandt_bound: Optional[int] = (
        ((n - 1) ** 2 + 1)
        if (is_binary_01 and n >= 2)
        else (1 if (is_binary_01 and n == 1) else None)
    )
    t_cert = min(arch_bound, wielandt_bound) if wielandt_bound is not None else arch_bound

    return CertResult(
        converges=True,
        status="CONVERGES",
        n=n,
        m_total=m_total,
        m_zero=m_zero,
        critical_scc=C,
        period=1,
        kappa_star=kappa_star,
        bounds=BoundsInfo(
            is_binary_01=is_binary_01,
            critical_scc_size=k,
            k_cert=k_cert,
            wielandt_bound=wielandt_bound,
            arch_bound=arch_bound,
            t_cert=t_cert,
            max_finite_dist=max_finite_dist,
            min_pos_weight=min_pos_weight,
            ceil_m_over_eps=ceil_m_over_eps,
        ),
        witness=None,
        float_sensitivity=float_sensitivity,
    )


def certify_matrix(
    T: Sequence[Sequence[Any]],
    *,
    tol: Optional[float] = None,
    validate: bool = True,
) -> CertResult:
    """Certify a dense n x n matrix T (None = +inf)."""
    n = len(T)
    if n == 0:
        raise ValueError("Matrix must be non-empty")
    for i, row in enumerate(T):
        if len(row) != n:
            raise ValueError(f"Non-square matrix: row {i} has len {len(row)} != {n}")

    if _detect_non_arch_tuple(T):
        return CertResult(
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
        )

    has_float = any(isinstance(v, float) for row in T for v in row)
    float_sens: Optional[FloatSensitivity] = None
    mat: Sequence[Sequence[Weight]]
    if has_float:
        if tol is None:
            raise TypeError(
                "Float entries require explicit `tol` (e.g. tol=1e-9); prefer exact int or fractions.Fraction."
            )
        mat, float_sens = _preprocess_float_matrix(T, tol)
    else:
        mat = T  # type: ignore[assignment]

    adj: AdjList = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = mat[i][j]
            if v is not None:
                adj[i].append((j, v))
    return certify_sparse(n, adj, validate=validate, float_sensitivity=float_sens)


def tropical_matmul_dense(
    A: Sequence[Sequence[Weight]], B: Sequence[Sequence[Weight]]
) -> List[List[Weight]]:
    n = len(A)
    C: List[List[Weight]] = [[None] * n for _ in range(n)]
    for i in range(n):
        row_a = A[i]
        row_c = C[i]
        for j in range(n):
            best: Weight = None
            for k in range(n):
                a = row_a[k]
                b = B[k][j]
                if a is not None and b is not None:
                    s = a + b
                    if best is None or s < best:
                        best = s
            row_c[j] = best
    return C


def exact_convergence_time_dense(
    T: Sequence[Sequence[Weight]], max_steps: int = 300
) -> Tuple[Optional[int], Optional[Tuple[Weight, ...]]]:
    """Independent brute-force tropical matrix powering.

    Returns ``(t*, kappa*)`` where ``t* >= 1`` is the smallest ``t`` such that all rows
    of ``T^t`` are equal and ``T^(t+1) == T^t``. Returns ``(None, None)`` if not
    converged within ``max_steps``.
    """
    n = len(T)
    cur: List[List[Weight]] = [list(row) for row in T]
    for t in range(1, max_steps + 1):
        first = cur[0]
        if all(cur[i] == first for i in range(1, n)):
            nxt = tropical_matmul_dense(cur, T)
            if all(nxt[i] == first for i in range(n)):
                return t, tuple(first)
        cur = tropical_matmul_dense(cur, T)
    return None, None
