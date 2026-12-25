"""Tests for independent O(V+E)/JSON witness verification, forgery resistance, -O safety, and CLI."""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
import io
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest

from spohn_tropical_cert import (
    CertResult,
    CertificateError,
    T_NONARCH,
    T_NOT_NORMALIZED_MULTICHAIN,
    T_SINK,
    WitnessMultiSCC,
    WitnessPeriodic,
    WitnessUnreachableCycle,
    __version__,
    certify_json,
    certify_matrix,
    verify_json_certificate,
    verify_witness_independent,
    verify_witness_sparse,
)
from spohn_tropical_cert.cli import (
    EXIT_OUT_OF_SCOPE,
    EXIT_VERIFY_CERT_FAILED,
    _json_default,
    main as cli_main,
    result_to_dict,
)


class TestIndependentWitnessForgeryResistance(unittest.TestCase):
    def test_no_assert_statements_in_src_package(self) -> None:
        """Fail-closed checks in src/ must never rely on `assert` (which python -O strips)."""
        import spohn_tropical_cert

        pkg_dir = Path(spohn_tropical_cert.__file__).resolve().parent
        assert_hits = []
        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    assert_hits.append(f"{py_file.name}:{node.lineno}")
        self.assertEqual(assert_hits, [], f"Found assert statements in src/: {assert_hits}")

    def test_converges_with_unreachable_dag_node_kappa_none(self) -> None:
        kernel = {"format": "edgelist", "n": 2, "edges": [[0, 0, 0], [1, 0, 0]]}
        res, parsed = certify_json(kernel)
        self.assertTrue(res.converges)
        self.assertEqual(res.kappa_star, (0, None))
        self.assertIsNotNone(parsed.adj)
        if parsed.adj is not None:
            verify_witness_sparse(2, parsed.adj, res)
        cert_json = json.dumps(result_to_dict(res), default=_json_default)
        verify_json_certificate(kernel, cert_json)

    def test_forgery_multi_scc_swapped_cycles_rejected(self) -> None:
        T = [[0, 1], [1, 0]]
        forged = CertResult(
            converges=False,
            status="FAIL_MULTI_SCC",
            n=2,
            m_total=4,
            m_zero=2,
            critical_scc=None,
            period=None,
            kappa_star=None,
            bounds=None,
            witness=WitnessMultiSCC(
                scc_a=(0,),
                scc_b=(1,),
                cycle_a=(1,),
                cycle_b=(0,),
                all_critical_sccs=((0,), (1,)),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(T, json.dumps(result_to_dict(forged), default=_json_default))

    def test_forgery_multi_scc_split_single_scc_rejected(self) -> None:
        T = [
            [1, 0, 1, 1],
            [0, 1, 0, 1],
            [1, 1, 1, 0],
            [0, 1, 0, 1],
        ]
        forged = CertResult(
            converges=False,
            status="FAIL_MULTI_SCC",
            n=4,
            m_total=16,
            m_zero=6,
            critical_scc=None,
            period=None,
            kappa_star=None,
            bounds=None,
            witness=WitnessMultiSCC(
                scc_a=(0, 1),
                scc_b=(2, 3),
                cycle_a=(0, 1),
                cycle_b=(2, 3),
                all_critical_sccs=((0, 1), (2, 3)),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(T, json.dumps(result_to_dict(forged), default=_json_default))

    def test_forgery_periodic_trivial_singleton_rejected(self) -> None:
        T = [[0, 1], [0, 1]]
        forged = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=2,
            m_total=4,
            m_zero=2,
            critical_scc=(1,),
            period=2,
            kappa_star=None,
            bounds=None,
            witness=WitnessPeriodic(
                period=2,
                critical_scc=(1,),
                coloring={1: 0},
                color_classes=((1,), ()),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(T, json.dumps(result_to_dict(forged), default=_json_default))

    def test_forgery_periodic_subset_inside_aperiodic_scc_rejected(self) -> None:
        T = [
            [1, 0, 1],
            [0, 1, 0],
            [0, 1, 1],
        ]
        forged = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=3,
            m_total=9,
            m_zero=4,
            critical_scc=(0, 1),
            period=2,
            kappa_star=None,
            bounds=None,
            witness=WitnessPeriodic(
                period=2,
                critical_scc=(0, 1),
                coloring={0: 0, 1: 1},
                color_classes=((0,), (1,)),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(T, json.dumps(result_to_dict(forged), default=_json_default))

    def test_forgery_periodic_proper_divisor_on_4_cycle_rejected(self) -> None:
        """A pure 0-weight 4-cycle has true period d=4; claiming period=2 with valid 2-coloring must fail."""
        T = [
            [None, 0, None, None],
            [None, None, 0, None],
            [None, None, None, 0],
            [0, None, None, None],
        ]
        kernel_json = {"format": "edgelist", "n": 4, "edges": [[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 0, 0]]}
        adj = [[(1, 0)], [(2, 0)], [(3, 0)], [(0, 0)]]

        forged = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=4,
            m_total=4,
            m_zero=4,
            critical_scc=(0, 1, 2, 3),
            period=2,
            kappa_star=None,
            bounds=None,
            witness=WitnessPeriodic(
                period=2,
                critical_scc=(0, 1, 2, 3),
                coloring={0: 0, 1: 1, 2: 0, 3: 1},
                color_classes=((0, 2), (1, 3)),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_witness_sparse(4, adj, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(kernel_json, json.dumps(result_to_dict(forged), default=_json_default))

        # True d=4 certificate must pass
        true_res, _ = certify_json(kernel_json)
        self.assertEqual(true_res.status, "FAIL_PERIODIC")
        self.assertEqual(true_res.period, 4)
        verify_witness_sparse(4, adj, true_res)
        verify_json_certificate(kernel_json, json.dumps(result_to_dict(true_res), default=_json_default))

    def test_forgery_periodic_top_level_period_and_scc_mismatch_rejected(self) -> None:
        """Top-level period and critical_scc must match witness and true BFS-gcd period."""
        T = [
            [None, 0, None, None],
            [None, None, 0, None],
            [None, None, None, 0],
            [0, None, None, None],
        ]
        kernel_json = {"format": "edgelist", "n": 4, "edges": [[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 0, 0]]}
        valid_witness = WitnessPeriodic(
            period=4,
            critical_scc=(0, 1, 2, 3),
            coloring={0: 0, 1: 1, 2: 2, 3: 3},
            color_classes=((0,), (1,), (2,), (3,)),
        )
        bad_top_period = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=4,
            m_total=4,
            m_zero=4,
            critical_scc=(0, 1, 2, 3),
            period=2,
            kappa_star=None,
            bounds=None,
            witness=valid_witness,
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, bad_top_period)
        with self.assertRaises(CertificateError):
            verify_json_certificate(kernel_json, json.dumps(result_to_dict(bad_top_period), default=_json_default))

        bad_top_scc = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=4,
            m_total=4,
            m_zero=4,
            critical_scc=(0, 1),
            period=4,
            kappa_star=None,
            bounds=None,
            witness=valid_witness,
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, bad_top_scc)
        with self.assertRaises(CertificateError):
            verify_json_certificate(kernel_json, json.dumps(result_to_dict(bad_top_scc), default=_json_default))

    def test_forgery_unreachable_empty_critical_scc_rejected(self) -> None:
        T = [[0, 1], [0, 1]]
        forged = CertResult(
            converges=False,
            status="FAIL_UNREACHABLE_CYCLE",
            n=2,
            m_total=4,
            m_zero=2,
            critical_scc=(),
            period=1,
            kappa_star=None,
            bounds=None,
            witness=WitnessUnreachableCycle(
                critical_scc=(),
                unreachable_nodes=(0, 1),
                cycle_edges=((0, 0, 0),),
            ),
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(T, json.dumps(result_to_dict(forged), default=_json_default))

    def test_unreachable_cycle_fraction_json_roundtrip(self) -> None:
        kernel = {
            "format": "edgelist",
            "n": 2,
            "edges": [[0, 0, 0], [1, 0, 0], [1, 1, "1/3"]],
        }
        res, _ = certify_json(kernel)
        self.assertEqual(res.status, "FAIL_UNREACHABLE_CYCLE")
        cert_json = json.dumps(result_to_dict(res), default=_json_default)
        parsed_cert = json.loads(cert_json)
        self.assertEqual(parsed_cert["witness"]["cycle_edges"], [[1, 1, "1/3"]])
        verify_json_certificate(kernel, cert_json)

    def test_out_of_scope_roundtrip_dense_csr_edgelist_api_and_cli(self) -> None:
        """All 3 OUT_OF_SCOPE statuses round-trip cleanly across dense, CSR, and edgelist in API and CLI."""
        cases = [
            # SINK: row 1 empty (n=2, m_total=2, m_zero=1)
            ("OUT_OF_SCOPE_SINK", [[0, 1], [None, None]]),
            (
                "OUT_OF_SCOPE_SINK",
                {"format": "csr", "n": 2, "indptr": [0, 2, 2], "indices": [0, 1], "data": [0, 1]},
            ),
            (
                "OUT_OF_SCOPE_SINK",
                {"format": "edgelist", "n": 2, "edges": [[0, 0, 0], [0, 1, 1]]},
            ),
            # NOT_ROW_NORMALIZED: row 1 has no 0-edge (n=2, m_total=3, m_zero=1)
            ("OUT_OF_SCOPE_NOT_ROW_NORMALIZED", [[0, 1], [None, 2]]),
            (
                "OUT_OF_SCOPE_NOT_ROW_NORMALIZED",
                {"format": "csr", "n": 2, "indptr": [0, 2, 3], "indices": [0, 1, 1], "data": [0, 1, 2]},
            ),
            (
                "OUT_OF_SCOPE_NOT_ROW_NORMALIZED",
                {"format": "edgelist", "n": 2, "edges": [[0, 0, 0], [0, 1, 1], [1, 1, 2]]},
            ),
            # NON_ARCH: 2-int tuple weights (n=2, m_total=0, m_zero=0)
            ("OUT_OF_SCOPE_NON_ARCH", [[[0, 0], [0, 1]], [[1, 0], [0, 0]]]),
            (
                "OUT_OF_SCOPE_NON_ARCH",
                {
                    "format": "csr",
                    "n": 2,
                    "indptr": [0, 2, 4],
                    "indices": [0, 1, 0, 1],
                    "data": [[0, 0], [0, 1], [1, 0], [0, 0]],
                },
            ),
            (
                "OUT_OF_SCOPE_NON_ARCH",
                {
                    "format": "edgelist",
                    "n": 2,
                    "edges": [[0, 0, [0, 0]], [0, 1, [0, 1]], [1, 0, [1, 0]], [1, 1, [0, 0]]],
                },
            ),
        ]
        for expected_status, kernel in cases:
            res, parsed = certify_json(kernel)
            self.assertEqual(res.status, expected_status)
            self.assertFalse(res.converges)
            cert_text = json.dumps(result_to_dict(res), default=_json_default)
            verify_json_certificate(kernel, cert_text)
            if parsed.adj is not None:
                verify_witness_sparse(parsed.n, parsed.adj, res)

            # CLI round-trip: --verify-witness (RC=2) then --verify-cert (RC=0, verified=true)
            fd_k, path_k = tempfile.mkstemp(suffix=".json")
            fd_c, path_c = tempfile.mkstemp(suffix=".json")
            try:
                with os.fdopen(fd_k, "w", encoding="utf-8") as fh:
                    json.dump(kernel, fh)
                buf1 = io.StringIO()
                with redirect_stdout(buf1):
                    rc1 = cli_main(["--input", path_k, "--verify-witness"])
                self.assertEqual(rc1, EXIT_OUT_OF_SCOPE)
                out1 = json.loads(buf1.getvalue())
                self.assertEqual(out1["status"], expected_status)
                self.assertTrue(out1["witness_verified"])

                with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                    fh.write(buf1.getvalue())
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(["--input", path_k, "--verify-cert", path_c])
                self.assertEqual(rc2, 0)
                self.assertEqual(json.loads(buf2.getvalue()), {"verified": True})
            finally:
                if os.path.exists(path_k):
                    os.remove(path_k)
                if os.path.exists(path_c):
                    os.remove(path_c)

        # In-memory dense canonical OUT_OF_SCOPE_* verification
        for canonical_name, mat in (
            ("T_sink", T_SINK),
            ("T_not_normalized", T_NOT_NORMALIZED_MULTICHAIN),
            ("T_nonarch", T_NONARCH),
        ):
            res = certify_matrix(mat)
            verify_witness_independent(mat, res)
            verify_json_certificate(mat, json.dumps(result_to_dict(res), default=_json_default))

            fd_c, path_c = tempfile.mkstemp(suffix=".json")
            try:
                buf1 = io.StringIO()
                with redirect_stdout(buf1):
                    rc1 = cli_main(["--canonical", canonical_name, "--verify-witness"])
                self.assertEqual(rc1, EXIT_OUT_OF_SCOPE)
                with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                    fh.write(buf1.getvalue())
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    rc2 = cli_main(["--canonical", canonical_name, "--verify-cert", path_c])
                self.assertEqual(rc2, 0)
                self.assertEqual(json.loads(buf2.getvalue()), {"verified": True})
            finally:
                if os.path.exists(path_c):
                    os.remove(path_c)

    def test_out_of_scope_forgeries_rejected_api_and_cli_rc3(self) -> None:
        """Contradictory status, wrong n/counters, converges=True, or non-null fields must fail fail-closed."""
        # 1. Forged NON_ARCH variants (wrong n, converges=True, wrong counters, non-null bounds/witness)
        base_nonarch = result_to_dict(certify_matrix(T_NONARCH))
        nonarch_mutations = [
            {"n": 999},
            {"converges": True},
            {"m_total": 1},
            {"m_zero": 1},
            {"critical_scc": [0]},
            {"period": 1},
            {"kappa_star": [0, 0]},
            {"bounds": {"t_cert": 1}},
            {"witness": {"fake": True}},
            {"status": "OUT_OF_SCOPE_SINK"},
        ]
        for mut in nonarch_mutations:
            forged = dict(base_nonarch, **mut)
            with self.assertRaises(CertificateError):
                verify_json_certificate(T_NONARCH, forged)

        # In-memory forged NON_ARCH CertResult
        bad_nonarch_res = CertResult(
            converges=True,
            status="OUT_OF_SCOPE_NON_ARCH",
            n=2,
            m_total=0,
            m_zero=0,
            critical_scc=None,
            period=None,
            kappa_star=None,
            bounds=certify_matrix([[0]]).bounds,
            witness=None,
        )
        with self.assertRaises(CertificateError):
            verify_witness_independent(T_NONARCH, bad_nonarch_res)

        # 2. Cross-status / counter / non-null forgeries on SINK, NOT_ROW_NORMALIZED, and in-scope kernels
        base_sink = result_to_dict(certify_matrix(T_SINK))
        base_notnorm = result_to_dict(certify_matrix(T_NOT_NORMALIZED_MULTICHAIN))
        in_scope_T = [[0, 1], [0, 1]]

        cross_cases = [
            ("T_sink", T_SINK, dict(base_sink, status="OUT_OF_SCOPE_NOT_ROW_NORMALIZED")),
            ("T_sink", T_SINK, dict(base_sink, m_total=99)),
            ("T_sink", T_SINK, dict(base_sink, m_zero=99)),
            ("T_sink", T_SINK, dict(base_sink, converges=True)),
            ("T_sink", T_SINK, dict(base_sink, witness={"fake": 1})),
            ("T_not_normalized", T_NOT_NORMALIZED_MULTICHAIN, dict(base_notnorm, status="OUT_OF_SCOPE_SINK")),
            ("T_not_normalized", T_NOT_NORMALIZED_MULTICHAIN, dict(base_notnorm, m_total=0)),
            ("T_not_normalized", T_NOT_NORMALIZED_MULTICHAIN, dict(base_notnorm, period=2)),
            ("T_nonarch", T_NONARCH, dict(base_nonarch, n=999, converges=True, bounds={"t_cert": 1})),
        ]
        for canonical_name, mat, forged in cross_cases:
            with self.assertRaises(CertificateError):
                verify_json_certificate(mat, forged)
            fd_c, path_c = tempfile.mkstemp(suffix=".json")
            try:
                with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                    json.dump(forged, fh)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["--canonical", canonical_name, "--verify-cert", path_c])
                self.assertEqual(rc, EXIT_VERIFY_CERT_FAILED)
                out = json.loads(buf.getvalue())
                self.assertIs(out["verified"], False)
                self.assertTrue(len(out["error"]) > 0)
            finally:
                if os.path.exists(path_c):
                    os.remove(path_c)

        # Claiming OUT_OF_SCOPE_* on a valid in-scope kernel must fail
        for fake_status in ("OUT_OF_SCOPE_SINK", "OUT_OF_SCOPE_NOT_ROW_NORMALIZED", "OUT_OF_SCOPE_NON_ARCH"):
            forged_in_scope = {
                "status": fake_status,
                "converges": False,
                "n": 2,
                "m_total": 4,
                "m_zero": 2,
                "critical_scc": None,
                "period": None,
                "kappa_star": None,
                "bounds": None,
                "witness": None,
            }
            with self.assertRaises(CertificateError):
                verify_json_certificate(in_scope_T, forged_in_scope)



    def test_witness_module_independent_of_tarjan_scc(self) -> None:
        """witness.py must use its own iterative Kosaraju SCC and never import core.tarjan_scc."""
        import spohn_tropical_cert.witness as wmod

        src_text = Path(wmod.__file__).resolve().read_text(encoding="utf-8")
        tree = ast.parse(src_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "tarjan_scc")
            elif isinstance(node, ast.Name):
                self.assertNotEqual(node.id, "tarjan_scc")

    def test_forgery_periodic_on_multi_scc_kernel_rejected_api_json_and_cli_rc3(self) -> None:
        """0<->1 + 2->2 is FAIL_MULTI_SCC; claiming FAIL_PERIODIC (d=2 on {0,1}) must be rejected."""
        T = [
            [None, 0, None],
            [0, None, None],
            [None, None, 0],
        ]
        adj = [[(1, 0)], [(0, 0)], [(2, 0)]]
        kernel_json = {"format": "edgelist", "n": 3, "edges": [[0, 1, 0], [1, 0, 0], [2, 2, 0]]}

        forged = CertResult(
            converges=False,
            status="FAIL_PERIODIC",
            n=3,
            m_total=3,
            m_zero=3,
            critical_scc=(0, 1),
            period=2,
            kappa_star=None,
            bounds=None,
            witness=WitnessPeriodic(
                period=2,
                critical_scc=(0, 1),
                coloring={0: 0, 1: 1},
                color_classes=((0,), (1,)),
            ),
        )
        forged_json = json.dumps(result_to_dict(forged), default=_json_default)

        with self.assertRaises(CertificateError):
            verify_witness_independent(T, forged)
        with self.assertRaises(CertificateError):
            verify_witness_sparse(3, adj, forged)
        with self.assertRaises(CertificateError):
            verify_json_certificate(kernel_json, forged_json)

        # CLI --verify-cert must return RC=3 and verified=false
        fd_k, path_k = tempfile.mkstemp(suffix=".json")
        fd_c, path_c = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd_k, "w", encoding="utf-8") as fh:
                json.dump(kernel_json, fh)
            with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                fh.write(forged_json)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--input", path_k, "--verify-cert", path_c])
            self.assertEqual(rc, EXIT_VERIFY_CERT_FAILED)
            out = json.loads(buf.getvalue())
            self.assertIs(out["verified"], False)
            self.assertIn("FAIL_MULTI_SCC", out["error"])
        finally:
            if os.path.exists(path_k):
                os.remove(path_k)
            if os.path.exists(path_c):
                os.remove(path_c)

        # True FAIL_MULTI_SCC certificate must pass
        true_res, _ = certify_json(kernel_json)
        self.assertEqual(true_res.status, "FAIL_MULTI_SCC")
        verify_witness_sparse(3, adj, true_res)
        verify_json_certificate(kernel_json, json.dumps(result_to_dict(true_res), default=_json_default))

    def test_differential_343_n3_binary_kernels_accept_valid_and_reject_mutations(self) -> None:
        """Exhaustively test all 7^3 = 343 row-normalized n=3 {0,1} kernels:
        valid certificates pass; every status mutation and top-level field mutation fails."""
        valid_rows = [row for row in itertools.product((0, 1), repeat=3) if 0 in row]
        self.assertEqual(len(valid_rows), 7)
        all_statuses = (
            "CONVERGES",
            "FAIL_MULTI_SCC",
            "FAIL_PERIODIC",
            "FAIL_UNREACHABLE_CYCLE",
            "OUT_OF_SCOPE_SINK",
        )
        seen_statuses = set()
        count = 0
        for r0, r1, r2 in itertools.product(valid_rows, repeat=3):
            T = [list(r0), list(r1), list(r2)]
            count += 1
            res = certify_matrix(T)
            seen_statuses.add(res.status)
            cert_dict = json.loads(json.dumps(result_to_dict(res), default=_json_default))

            # 1. Valid certificate accepted in-memory and JSON
            verify_witness_independent(T, res)
            verify_json_certificate(T, cert_dict)

            # 2. Every other status claim rejected
            for bad_status in all_statuses:
                if bad_status == res.status:
                    continue
                with self.assertRaises(CertificateError):
                    verify_json_certificate(T, dict(cert_dict, status=bad_status))

            # 3. Field mutations rejected
            mutations = [
                {"converges": not cert_dict["converges"]},
                {"m_total": cert_dict["m_total"] + 1},
                {"m_zero": cert_dict["m_zero"] + 1},
                {"n": 4},
            ]
            if res.status == "CONVERGES":
                mutations.extend([
                    {"period": 2},
                    {"witness": {"fake": True}},
                    {"bounds": dict(cert_dict["bounds"], t_cert=cert_dict["bounds"]["t_cert"] + 1)},
                ])
            elif res.status == "FAIL_MULTI_SCC":
                mutations.extend([
                    {"period": 2},
                    {"critical_scc": [0]},
                    {"bounds": {"t_cert": 1}},
                ])
            elif res.status == "FAIL_PERIODIC":
                mutations.extend([
                    {"period": cert_dict["period"] + 1},
                    {"bounds": {"t_cert": 1}},
                    {"kappa_star": [0, 0, 0]},
                ])
            for mut in mutations:
                with self.assertRaises(CertificateError):
                    verify_json_certificate(T, dict(cert_dict, **mut))

        self.assertEqual(count, 343)
        self.assertEqual(seen_statuses, {"CONVERGES", "FAIL_MULTI_SCC", "FAIL_PERIODIC"})


class TestCLISparseAndVerifyCert(unittest.TestCase):
    def test_cli_csr_edgelist_and_verify_cert_file(self) -> None:
        csr_payload = {
            "format": "csr",
            "n": 4,
            "indptr": [0, 2, 3, 4, 6],
            "indices": [0, 1, 2, 3, 0, 1],
            "data": [0, 5, 0, 0, 0, 1],
        }
        fd_in, path_in = tempfile.mkstemp(suffix=".json")
        fd_cert, path_cert = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd_in, "w", encoding="utf-8") as fh:
                json.dump(csr_payload, fh)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--input", path_in, "--verify-witness"])
            self.assertEqual(rc, 0)
            cert_text = buf.getvalue()
            out = json.loads(cert_text)
            self.assertEqual(out["status"], "CONVERGES")
            self.assertEqual(out["bounds"]["t_cert"], 15)
            self.assertTrue(out["witness_verified"])

            with os.fdopen(fd_cert, "w", encoding="utf-8") as fh:
                fh.write(cert_text)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", path_in, "--verify-cert", path_cert])
            self.assertEqual(rc2, 0)
            self.assertTrue(json.loads(buf2.getvalue())["verified"])
        finally:
            if os.path.exists(path_in):
                os.remove(path_in)
            if os.path.exists(path_cert):
                os.remove(path_cert)

    def test_cli_verify_cert_rejects_forged_and_malformed_json_with_rc3(self) -> None:
        forged_cases = [
            json.dumps(
                {
                    "status": "CONVERGES",
                    "converges": True,
                    "n": 5,
                    "critical_scc": [0, 1, 2, 3, 4],
                    "kappa_star": [0, 0, 0, 0, 0],
                    "bounds": {"t_cert": 16},  # W_5 requires 17
                }
            ),
            json.dumps(
                {
                    "status": "FAIL_PERIODIC",
                    "converges": False,
                    "n": 5,
                    "critical_scc": [0, 1],
                    "period": 2,
                    "witness": {
                        "period": 2,
                        "critical_scc": [0, 1],
                        "coloring": {"0": 0, "1": 1},
                    },
                }
            ),
            "{malformed json",
        ]
        for payload in forged_cases:
            fd_cert, path_cert = tempfile.mkstemp(suffix=".json")
            try:
                with os.fdopen(fd_cert, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = cli_main(["--canonical", "W_5", "--verify-cert", path_cert])
                self.assertEqual(rc, EXIT_VERIFY_CERT_FAILED)
                out = json.loads(buf.getvalue())
                self.assertIs(out["verified"], False)
                self.assertIsInstance(out["error"], str)
                self.assertTrue(len(out["error"]) > 0)
            finally:
                if os.path.exists(path_cert):
                    os.remove(path_cert)

    def test_cli_verify_cert_rejects_4_cycle_proper_divisor_period_with_rc3(self) -> None:
        kernel_payload = {"format": "edgelist", "n": 4, "edges": [[0, 1, 0], [1, 2, 0], [2, 3, 0], [3, 0, 0]]}
        forged_payload = {
            "status": "FAIL_PERIODIC",
            "converges": False,
            "n": 4,
            "critical_scc": [0, 1, 2, 3],
            "period": 2,
            "witness": {
                "period": 2,
                "critical_scc": [0, 1, 2, 3],
                "coloring": {"0": 0, "1": 1, "2": 0, "3": 1},
            },
        }
        fd_k, path_k = tempfile.mkstemp(suffix=".json")
        fd_c, path_c = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd_k, "w", encoding="utf-8") as fh:
                json.dump(kernel_payload, fh)
            with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                json.dump(forged_payload, fh)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--input", path_k, "--verify-cert", path_c])
            self.assertEqual(rc, EXIT_VERIFY_CERT_FAILED)
            out = json.loads(buf.getvalue())
            self.assertIs(out["verified"], False)
            self.assertIn("period", out["error"].lower())
        finally:
            if os.path.exists(path_k):
                os.remove(path_k)
            if os.path.exists(path_c):
                os.remove(path_c)

    def test_package_version_defined(self) -> None:
        self.assertEqual(__version__, "0.2.4")


if __name__ == "__main__":
    unittest.main()
