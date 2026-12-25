# spohn-tropical-cert

Zero-dependency (Python stdlib-only) $O(V+E)$ static convergence certifier, machine-checkable counterexample witness generator, independent JSON certificate verifier, and certified transient upper bound for row-normalized min-plus (tropical / Spohn ranking) transition kernels.

Backed by Pure-Init Lean 4 theorems (`0 sorryAx`, standard axioms only):
- `global_finite_conv_iff_arch`, `global_finite_conv_iff_uniform`, `T_nonarch_not_global_conv` (`lean/spohn_archimedean.lean` in [spohn-ranking-lean](https://github.com/alpalbayrak91-boop/spohn-ranking-lean))
- `WielandtClassification.tropical_wielandt_classification` (`lean/wielandt_classification.lean` in [spohn-ranking-lean](https://github.com/alpalbayrak91-boop/spohn-ranking-lean))

## Installation

Python 3.9+ with **zero external runtime dependencies**:

```bash
pip install git+https://github.com/alpalbayrak91-boop/spohn-tropical-cert.git@v0.2.3
# or from a local checkout:
pip install .
```

## Quick Start (CLI)

```bash
# 1. Built-in canonical Wielandt extremal W_5 (t_cert = t* = 17)
spohn-tropical-cert --canonical W_5 --verify-witness --pretty

# 2. Certify a periodic kernel and independently verify its d-coloring witness (exit code 1)
spohn-tropical-cert --canonical T_osc3 --verify-witness --pretty

# 3. End-to-end stdin ('--input -') -> '--out cert.json' -> '--verify-cert' (works anywhere after pip install)
printf '{"format":"csr","n":3,"indptr":[0,2,4,6],"indices":[0,1,0,2,0,2],"data":[0,"1/3",0,"1/7",0,"1/3"]}\n' \
  | spohn-tropical-cert --input - --verify-witness --pretty --out cert.json
printf '{"format":"csr","n":3,"indptr":[0,2,4,6],"indices":[0,1,0,2,0,2],"data":[0,"1/3",0,"1/7",0,"1/3"]}\n' \
  | spohn-tropical-cert --input - --verify-cert cert.json

# 4. From a repository checkout using bundled sparse CSR and float matrix examples
spohn-tropical-cert --input examples/sparse_csr.json --verify-witness --pretty --out cert.json
spohn-tropical-cert --input examples/sparse_csr.json --verify-cert cert.json
python -m spohn_tropical_cert --input examples/float_matrix.json --tol 1e-9 --verify-witness
```

Exit codes: `0` = `CONVERGES` (or `--verify-cert` valid), `1` = `FAIL_*` (non-convergent with witness), `2` = `OUT_OF_SCOPE_*`, `3` = `--verify-cert` invalid/forged certificate (`{"verified": false, "error": "..."}`). All fail-closed checks raise `CertificateError` explicitly (zero `assert` statements in `src/`), so verification stays active under `python -O` / `PYTHONOPTIMIZE=1`.

## JSON Input Formats

Exact arithmetic (`int` and `fractions.Fraction`) is used by default. Strings `"1/3"` parse as exact `Fraction(1, 3)`, `null` / `"inf"` parse as $+\infty$, and 2-integer pairs `[a, b]` trigger `OUT_OF_SCOPE_NON_ARCH`. Floats require explicit `--tol`.

1. **Dense matrix:** `[[0, "1/3", "inf"], [0, "1/7", "1/7"], [0, "inf", "1/3"]]` or `{"format": "dense", "matrix": [...]}`
2. **Sparse CSR:** `{"format": "csr", "n": 3, "indptr": [0, 2, 4, 6], "indices": [0, 1, 0, 2, 0, 2], "data": [0, "1/3", 0, "1/7", 0, "1/3"]}`
3. **Sparse Edgelist:** `{"format": "edgelist", "n": 3, "edges": [[0, 0, 0], [0, 1, "1/3"], [1, 0, 0], [1, 2, "1/7"], [2, 0, 0], [2, 2, "1/3"]]}`

Duplicate `(u, v)` coordinates in CSR or edgelist inputs are rejected fail-closed (`ValueError`) to prevent silent min-plus ambiguity.

## Python API

```python
from fractions import Fraction
from spohn_tropical_cert import (
    CertificateError,
    certify_csr,
    certify_edgelist,
    certify_matrix,
    verify_json_certificate,
    verify_witness_sparse,
)

res = certify_edgelist(
    3,
    [(0, 0, 0), (0, 1, Fraction(1, 3)), (1, 0, 0), (1, 2, Fraction(1, 7)), (2, 0, 0), (2, 2, Fraction(1, 3))],
)
assert res.converges and res.status == "CONVERGES"
```

## Mathematical Scope & Guarantees

For an $n \times n$ row-normalized, non-negative Archimedean min-plus kernel $T$ (exact `int` or `fractions.Fraction`; `None` = $+\infty$):

1. **Exact $O(V+E)$ Decision + Machine-Checkable Witness:**
   - `FAIL_MULTI_SCC`: at least 2 critical `0`-SCCs, with two disjoint `0`-cycles inside maximal critical SCCs.
   - `FAIL_PERIODIC`: unique critical `0`-SCC with period `d > 1`, with explicit `d`-coloring.
   - `FAIL_UNREACHABLE_CYCLE`: finite-weight directed cycle outside $\operatorname{Reach}(C)$, with explicit cycle edges.
2. **Exact Equilibrium & Certified Upper Bound ($O((V+E)\log V)$):**
   - $\kappa^* = \operatorname{dist}_T(c_0, \cdot)$ via exact Dijkstra, independently verifiable via $\min_u (\kappa^*(u) + T_{u,v}) = \kappa^*(v)$.
   - $K_{\text{cert}} = 0$ if $|C|=1$, else $(|C|-1)^2 + 1$.
   - $t_{\text{arch}} = \max\!\bigl(1,\; 2(n-|C|) + K_{\text{cert}},\; \lceil M/\varepsilon \rceil (n-|C|)\bigr)$, refined to $\min(t_{\text{arch}}, (n-1)^2+1)$ for binary $\{0,1,\infty\}$ kernels ($n \ge 2$).
3. **Explicit Scope Guards (Fail-Closed):**
   - `OUT_OF_SCOPE_SINK`: row with no finite outgoing edges.
   - `OUT_OF_SCOPE_NON_ARCH`: lexicographic / tuple weights (where Archimedean characterization fails; see Lean 4 `T_nonarch` counterexample).
   - `OUT_OF_SCOPE_NOT_ROW_NORMALIZED`: rejects non-row-normalized inputs instead of naively subtracting row minima.
   - Float inputs require explicit `tol` and emit a spectral-gap sensitivity warning when $\delta_{\min}/\text{tol} < 100$ or $\eta_{\max}/\text{tol} > 0.01$.

## Running Tests

```bash
python3 -W error -m unittest discover -s tests -v
python3 -O -W error -m unittest discover -s tests -v
```

Includes the full 18-test golden conformance suite (all `37^3 = 50,653` exhaustive `n=3` `{0, 1, 2, inf}` kernels, `1,600` randomized/rational `n=2..5` kernels, `397` adversarial `n=6..8` small-epsilon high-`t_cert` kernels, `W_3=5`, `W_4=10`, `W_5=17`, `T_delay(4,5)=15`) plus sparse CSR/edgelist, $n=200$ `< 5 ms` performance, and independent JSON witness forgery-resistance tests verified in both normal and `-O` modes.

## AI Assistance Disclosure

This package, its test suite, and documentation were developed by Alp Albayrak (Istanbul, Turkey) with AI coding and theorem-proving assistance; all underlying theorems are machine-checked in Lean 4 (`0 sorryAx`), and all algorithmic claims are verified by the included brute-force differential and independent witness test suites.
