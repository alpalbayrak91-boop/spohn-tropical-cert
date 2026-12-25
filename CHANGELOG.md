# Changelog

## 0.2.4 — 2026-12-26
- Added `--out` / `-o` CLI option to write generated JSON certificates directly to disk.
- Hardened `--verify-cert` CLI file I/O: catches `OSError` (such as missing or unreadable certificate files) and rejects double-`stdin` (`--input - --verify-cert -`) fail-closed with structured `{"verified": false, "error": "..."}` JSON and exit code `3` instead of an uncaught traceback or silent empty read.
- Updated `README.md` Quick Start with zero-file copy-pasteable `stdin` (`--input -`) -> `--out cert.json` -> `--verify-cert cert.json` workflows and bundled `examples/sparse_csr.json` and `examples/float_matrix.json`.
- Enforced tag (`vX.Y.Z`), `pyproject.toml`, `__version__`, `README.md` install tag, and `CHANGELOG.md` version parity in CI and unit tests.


## 0.2.3 — 2026-12-24
- Upgraded `witness.py` to perform full independent kernel reclassification using a standalone iterative Kosaraju SCC implementation (`_kosaraju_scc_independent`, removing the `core.tarjan_scc` dependency), independent BFS-gcd period calculation, and Kahn cycle detection.
- Strictly enforces status precedence (`OUT_OF_SCOPE_*` → `FAIL_MULTI_SCC` → `FAIL_PERIODIC` → `FAIL_UNREACHABLE_CYCLE` → `CONVERGES`) and exact top-level fields (`converges`, `n`, `m_total`, `m_zero`, `critical_scc`, `period`, `kappa_star`, `bounds`, `witness`), rejecting status-spoofing forgeries such as claiming `FAIL_PERIODIC` (`d=2`) on a `FAIL_MULTI_SCC` kernel (`0↔1` + `2→2`).
- Added API/JSON/CLI (`RC=3`) regression tests, AST independence check (`witness.py` does not import `tarjan_scc`), exhaustive 343 row-normalized `n=3` binary kernel differential acceptance + status/field mutation rejection tests, and normal/`-O` CI smoke checks.

## 0.2.2 — 2026-12-24
- Extended independent certificate verification (`witness.py`, `verify_witness_independent`, `verify_witness_sparse`, `verify_json_certificate`) and CLI `--verify-witness` / `--verify-cert` to cover all three scope-gate statuses: `OUT_OF_SCOPE_SINK`, `OUT_OF_SCOPE_NOT_ROW_NORMALIZED`, and `OUT_OF_SCOPE_NON_ARCH`.
- Recomputes the exact scope-gate decision and edge counters (`m_total`, `m_zero`) directly from the kernel input and enforces `n`, `converges=false`, exact `m_total`/`m_zero`, and `null`/`None` values for `critical_scc`, `period`, `kappa_star`, `bounds`, and `witness` (rejecting contradictory or tampered scope-gate certificates with `CertificateError` / CLI `RC=3`).
- Added dense/CSR/edgelist round-trip tests and forged `OUT_OF_SCOPE_*` rejection regressions across normal and `-O` modes in `tests/test_witness_and_cli.py` and `.github/workflows/ci.yml`.

## 0.2.1 — 2026-12-24
- Hardened `FAIL_PERIODIC` independent witness verification (`witness.py`): now independently computes the exact SCC period via BFS-gcd (`_compute_scc_period_independent`) and enforces `witness.period == top-level period == true_period` and `top-level critical_scc == witness.critical_scc`, rejecting proper-divisor period forgeries (e.g., claiming `period=2` with a valid 2-coloring on a pure 0-weight 4-cycle whose true period is `4`) and top-level metadata mismatches.
- Enforced top-level `converges=false` across all `FAIL_*` branches and `top-level critical_scc == witness.critical_scc` on `FAIL_UNREACHABLE_CYCLE` in both in-memory and JSON verification.
- Added in-memory, JSON, and CLI `--verify-cert` `RC=3` regression tests and normal/`-O` CI smoke checks for the 4-cycle proper-divisor `period=2` forgery and top-level `period`/`critical_scc` mismatches.

## 0.2.0 — 2026-12-24
- Reorganized package into standard `src/spohn_tropical_cert/` layout with PEP 561 `py.typed` marker and `python -m spohn_tropical_cert` entrypoint.
- Added zero-dependency sparse CSR (`certify_csr`) and edgelist (`certify_edgelist`) Python APIs and JSON auto-detection (`load_kernel_from_json`, `certify_json`) with O(V+E) memory and runtime (no dense $n \times n$ allocation).
- Added fail-closed sparse validation (rejects duplicate `(u, v)` edges, `bool` values, malformed `indptr`, and negative/NaN weights) while preserving exact `OUT_OF_SCOPE_SINK`, `OUT_OF_SCOPE_NON_ARCH`, `OUT_OF_SCOPE_NOT_ROW_NORMALIZED`, and float spectral-gap sensitivity warnings (`delta_min/tol < 100` or `eta_max/tol > 0.01`).
- Strengthened independent witness verification (`CertificateError`, `verify_witness_sparse`, `verify_json_certificate`, CLI `--verify-witness` and `--verify-cert`) with zero `assert` statements across `src/` so fail-closed verification remains fully enforced under `python -O` / `PYTHONOPTIMIZE=1`. `--verify-cert` returns `{"verified": false, "error": "..."}` with documented exit code `3` (no traceback) on invalid or forged certificates.
- Added GitHub Actions CI matrix across Python 3.9–3.13 with zero-dependency verification, zero-`assert` AST gate in `src/`, normal and `-O` `-W error` unittest runs, and CLI smoke tests including forged `--verify-cert` RC=`3`.
- Preserved 18/18 golden conformance tests (50,653 exhaustive $n=3$, 1,600 $n=2\dots 5$, 397 adversarial $n=6\dots 8$ small-$\varepsilon$, $W_3=5, W_4=10, W_5=17$, $T_{\text{delay}}(4,5)=15$).

## 0.1.0 — 2026-12-23
- Initial golden seed (`spohn_tropical_cert_seed/`) with exact `int`/`Fraction` O(V+E) certification, dense matrix CLI, and 18/18 conformance suite.
