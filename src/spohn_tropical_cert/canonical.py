"""Canonical & adversarial test matrices for ``spohn_tropical_cert``.

Matches the Lean 4 verified examples in https://github.com/alpalbayrak91-boop/spohn-ranking-lean:
  - ``lean/spohn_archimedean.lean``
  - ``lean/wielandt_classification.lean``
"""

from __future__ import annotations

from fractions import Fraction
from typing import Callable, Dict, List, Optional, Tuple, Union

Scalar = Union[int, Fraction]
Weight = Optional[Scalar]


def make_wielandt(n: int, off_weight: Weight = 1) -> List[List[Weight]]:
    """Canonical Wielandt 0-graph W_n (n >= 2): 0->1->...->n-1->0 and n-1->1 with weight 0.

    Exact convergence time t*(W_n) = (n - 1)^2 + 1 for any off_weight in {1, None}.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    T: List[List[Weight]] = [[off_weight] * n for _ in range(n)]
    for i in range(n - 1):
        T[i][i + 1] = 0
    T[n - 1][0] = 0
    T[n - 1][1] = 0
    return T


def make_t_delay(n: int, B: int) -> List[List[Weight]]:
    """Lean 4 verified delay family T_delay(n, B) (n >= 2, B >= 1).

    Unique critical SCC {0}, kappa* = (0, B, ..., B), exact t* = B * (n - 1) for B >= 2.
    """
    if n < 2 or B < 1:
        raise ValueError("Require n >= 2 and B >= 1")
    T: List[List[Weight]] = [[None] * n for _ in range(n)]
    T[0][0] = 0
    T[0][1] = B
    for i in range(1, n - 1):
        T[i][i + 1] = 0
    T[n - 1][0] = 0
    T[n - 1][1] = 1
    return T


# Example A (n=3): Single critical SCC {0,1} with period d=2 -> permanent oscillation
T_OSC3: List[List[Weight]] = [
    [2, 0, 1],
    [0, 2, 1],
    [0, 1, 2],
]

# Example B (n=2): Dogmatic (+inf) unreachable finite cycle 1->1 of weight 1
T_DOG: List[List[Weight]] = [
    [0, None],
    [0, 1],
]

# Example C (n=3, row-normalized): Two disjoint critical SCCs {0} and {1} -> epistemic polarization
T_POL3: List[List[Weight]] = [
    [0, 2, 1],
    [2, 0, 1],
    [0, 0, 1],
]

# Sharp n=2 {0,1,inf} reducible extremal (|C|=1, t*=2=(2-1)^2+1)
T_EX2: List[List[Weight]] = [
    [0, 1],
    [0, None],
]

# Non-Archimedean LexNat counterexample (us5_spohn_arch_iff.lean: T_nonarch)
T_NONARCH: List[List[Tuple[int, int]]] = [
    [(0, 0), (1, 0)],
    [(0, 0), (0, 1)],
]

# Exact rational (QNonneg) converging kernel with Fraction(1,3) and Fraction(1,7)
T_FRAC3: List[List[Weight]] = [
    [0, Fraction(1, 3), None],
    [0, Fraction(1, 7), Fraction(1, 7)],
    [0, None, Fraction(1, 3)],
]

# Coprime 0-cycles of lengths 2 and 3 sharing vertex 0 (gcd(2,3) = 1 -> aperiodic)
T_COPRIME_2_3: List[List[Weight]] = [
    [1, 0, 0, 1],
    [0, 1, 1, 1],
    [1, 1, 1, 0],
    [0, 1, 1, 1],
]

# Disconnected unreachable finite cycle on {1, 2}
T_DISCONN_UNREACH: List[List[Weight]] = [
    [0, None, None],
    [0, None, 2],
    [0, 3, None],
]

# Scope guard: sink row (all +inf)
T_SINK: List[List[Weight]] = [
    [0, 1],
    [None, None],
]

# Scope guard: not row-normalized (multichain C1(1)->C2(3))
T_NOT_NORMALIZED_MULTICHAIN: List[List[Weight]] = [
    [1, 0],
    [None, 3],
]

CANONICAL_REGISTRY: Dict[str, Callable[[], List[List[object]]]] = {
    "W_3": lambda: make_wielandt(3, 1),
    "W_4": lambda: make_wielandt(4, 1),
    "W_5": lambda: make_wielandt(5, 1),
    "T_delay_4_5": lambda: make_t_delay(4, 5),
    "T_ex2": lambda: T_EX2,
    "T_osc3": lambda: T_OSC3,
    "T_dog": lambda: T_DOG,
    "T_pol3": lambda: T_POL3,
    "T_frac3": lambda: T_FRAC3,
    "T_coprime": lambda: T_COPRIME_2_3,
    "T_disconn": lambda: T_DISCONN_UNREACH,
    "T_nonarch": lambda: T_NONARCH,
    "T_sink": lambda: T_SINK,
    "T_not_normalized": lambda: T_NOT_NORMALIZED_MULTICHAIN,
}
