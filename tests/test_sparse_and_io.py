"""Tests for sparse CSR / edgelist APIs, JSON auto-detection, edge cases, and n=200 < 5ms latency."""

from __future__ import annotations

from fractions import Fraction
import json
import random
import statistics
import time
import unittest

from spohn_tropical_cert import (
    T_DOG,
    T_FRAC3,
    T_OSC3,
    T_POL3,
    certify_csr,
    certify_edgelist,
    certify_json,
    certify_matrix,
    certify_sparse,
    make_t_delay,
    make_wielandt,
    verify_json_certificate,
    verify_witness_sparse,
)
from spohn_tropical_cert.cli import _json_default, result_to_dict


def _dense_to_csr_and_edgelist(T):
    n = len(T)
    indptr = [0]
    indices = []
    data = []
    edges = []
    for u in range(n):
        for v in range(n):
            w = T[u][v]
            if w is not None:
                indices.append(v)
                data.append(w)
                edges.append([u, v, w])
        indptr.append(len(indices))
    return indptr, indices, data, edges


def _make_sparse_n200_converging(n: int = 200, avg_deg: int = 6, seed: int = 20261224):
    """Build a sparse n-vertex row-normalized converging kernel with ~avg_deg edges/row."""
    rng = random.Random(seed)
    indptr = [0]
    indices = []
    data = []
    edges = []
    for u in range(n):
        nbrs = {}
        if u == 0:
            nbrs[0] = 0
            nbrs[1] = 1
        else:
            nbrs[u - 1] = 0
            if u + 1 < n:
                nbrs[u + 1] = 2
        while len(nbrs) < avg_deg:
            v = rng.randrange(n)
            if v not in nbrs:
                nbrs[v] = rng.randint(1, 5)
        for v in sorted(nbrs):
            w = nbrs[v]
            indices.append(v)
            data.append(w)
            edges.append([u, v, w])
        indptr.append(len(indices))
    csr_obj = {"format": "csr", "n": n, "indptr": indptr, "indices": indices, "data": data}
    edgelist_obj = {"format": "edgelist", "n": n, "edges": edges}
    return csr_obj, edgelist_obj


def _make_sparse_n200_periodic(n: int = 200, avg_deg: int = 6, seed: int = 20261225):
    """Build a sparse n-vertex kernel with a period-2 critical SCC {0, 1}."""
    rng = random.Random(seed)
    indptr = [0]
    indices = []
    data = []
    for u in range(n):
        nbrs = {}
        if u == 0:
            nbrs[1] = 0
        elif u == 1:
            nbrs[0] = 0
        else:
            nbrs[u - 1] = 0
        while len(nbrs) < avg_deg:
            v = rng.randrange(n)
            if v not in nbrs:
                nbrs[v] = rng.randint(1, 4)
        for v in sorted(nbrs):
            indices.append(v)
            data.append(nbrs[v])
        indptr.append(len(indices))
    return {"format": "csr", "n": n, "indptr": indptr, "indices": indices, "data": data}


class TestSparseCSRAndEdgelist(unittest.TestCase):
    def test_dense_csr_edgelist_equivalence(self) -> None:
        cases = [
            make_wielandt(5, None),
            make_t_delay(4, 5),
            T_FRAC3,
            T_OSC3,
            T_DOG,
            T_POL3,
        ]
        for T in cases:
            n = len(T)
            indptr, indices, data, edges = _dense_to_csr_and_edgelist(T)
            r_dense = certify_matrix(T)
            r_csr = certify_csr(n, indptr, indices, data)
            r_edge = certify_edgelist(n, edges)
            self.assertEqual(r_csr, r_dense)
            self.assertEqual(r_edge, r_dense)

    def test_json_auto_detection_and_inf_skipping(self) -> None:
        csr_no_fmt = {
            "n": 3,
            "indptr": [0, 3, 6, 8],
            "indices": [0, 1, 2, 0, 1, 2, 0, 2],
            "data": [0, "1/3", "inf", 0, "1/7", "1/7", 0, "1/3"],
        }
        res_csr, parsed_csr = certify_json(json.dumps(csr_no_fmt))
        self.assertEqual(parsed_csr.format, "csr")
        self.assertEqual(res_csr.status, "CONVERGES")
        self.assertEqual(res_csr.kappa_star, (0, Fraction(1, 3), Fraction(10, 21)))

        edge_no_fmt = {
            "n": 3,
            "edges": [
                [0, 0, 0],
                [0, 1, "1/3"],
                [0, 2, None],
                [1, 0, 0],
                [1, 1, "1/7"],
                [1, 2, "1/7"],
                [2, 0, 0],
                [2, 2, "1/3"],
            ],
        }
        res_edge, parsed_edge = certify_json(edge_no_fmt)
        self.assertEqual(parsed_edge.format, "edgelist")
        self.assertEqual(res_edge, res_csr)

    def test_sparse_scope_guards_and_float_sensitivity(self) -> None:
        r_na_csr = certify_csr(2, [0, 2, 4], [0, 1, 0, 1], [(0, 0), (1, 0), (0, 0), (0, 1)])
        self.assertEqual(r_na_csr.status, "OUT_OF_SCOPE_NON_ARCH")
        r_na_edge, _ = certify_json(
            {"format": "edgelist", "n": 2, "edges": [[0, 0, [0, 0]], [0, 1, [1, 0]], [1, 0, [0, 0]]]}
        )
        self.assertEqual(r_na_edge.status, "OUT_OF_SCOPE_NON_ARCH")

        r_sink = certify_csr(2, [0, 2, 2], [0, 1], [0, 1])
        self.assertEqual(r_sink.status, "OUT_OF_SCOPE_SINK")

        r_nn = certify_edgelist(2, [[0, 0, 0], [1, 1, 3]])
        self.assertEqual(r_nn.status, "OUT_OF_SCOPE_NOT_ROW_NORMALIZED")

        with self.assertRaises(TypeError):
            certify_csr(2, [0, 2, 4], [0, 1, 0, 1], [0.0, 1.0, 0.0, 2.0])

        r_ok = certify_csr(2, [0, 2, 4], [0, 1, 0, 1], [0.0, 1.0, 0.0, 2.0], tol=1e-9)
        self.assertTrue(r_ok.converges)
        assert r_ok.float_sensitivity is not None
        self.assertFalse(r_ok.float_sensitivity.ambiguous)

        r_delta = certify_edgelist(2, [[0, 0, 0.0], [0, 1, 5e-9], [1, 0, 0.0]], tol=1e-9)
        assert r_delta.float_sensitivity is not None
        self.assertTrue(r_delta.float_sensitivity.ambiguous)
        self.assertIn("delta_min/tol", r_delta.float_sensitivity.warning or "")

        r_eta = certify_edgelist(2, [[0, 0, 5e-10], [0, 1, 1.0], [1, 0, 0.0]], tol=1e-9)
        assert r_eta.float_sensitivity is not None
        self.assertTrue(r_eta.float_sensitivity.ambiguous)
        self.assertIn("eta_max/tol", r_eta.float_sensitivity.warning or "")

    def test_fail_closed_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            certify_csr(2, [0, 2, 3], [0, 0, 0], [0, 1, 0])
        with self.assertRaises(ValueError):
            certify_edgelist(2, [[0, 0, 0], [0, 0, 1], [1, 0, 0]])
        with self.assertRaises(TypeError):
            certify_edgelist(2, [[0, 0, False], [1, 0, 0]])
        with self.assertRaises(ValueError):
            certify_edgelist(True, [[0, 0, 0]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            certify_csr(2, [1, 2, 2], [0], [0])
        with self.assertRaises(ValueError):
            certify_csr(2, [0, 2, 1], [0, 1], [0, 0])
        with self.assertRaises(ValueError):
            certify_json({"matrix": [[0]], "edges": [[0, 0, 0]], "n": 1})
        with self.assertRaises(ValueError):
            certify_edgelist(2, [[0, 0, 0.0], [0, 1, float("nan")], [1, 0, 0.0]], tol=1e-9)
        with self.assertRaises(ValueError):
            certify_edgelist(2, [[0, 0, 0.0], [0, 1, -1.0], [1, 0, 0.0]], tol=1e-9)

    def test_n200_sparse_performance_under_5ms_and_json_witness_verified(self) -> None:
        csr_conv, edge_conv = _make_sparse_n200_converging(200, avg_deg=6)
        csr_per = _make_sparse_n200_periodic(200, avg_deg=6)

        res_conv, parsed_conv = certify_json(csr_conv)
        self.assertEqual(res_conv.status, "CONVERGES")
        assert parsed_conv.adj is not None
        verify_witness_sparse(parsed_conv.n, parsed_conv.adj, res_conv)

        cert_json_conv = json.dumps(result_to_dict(res_conv), default=_json_default)
        verify_json_certificate(csr_conv, cert_json_conv)
        verify_json_certificate(edge_conv, cert_json_conv)

        res_per, parsed_per = certify_json(csr_per)
        self.assertEqual(res_per.status, "FAIL_PERIODIC")
        self.assertEqual(res_per.period, 2)
        cert_json_per = json.dumps(result_to_dict(res_per), default=_json_default)
        verify_json_certificate(csr_per, cert_json_per)

        times_conv_ms = []
        times_per_ms = []
        assert parsed_per.adj is not None
        for _ in range(25):
            t0 = time.perf_counter()
            certify_sparse(parsed_conv.n, parsed_conv.adj)
            times_conv_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            certify_sparse(parsed_per.n, parsed_per.adj)
            times_per_ms.append((time.perf_counter() - t0) * 1000.0)

        med_conv = statistics.median(times_conv_ms)
        med_per = statistics.median(times_per_ms)
        self.assertLess(med_conv, 5.0, f"n=200 converging median {med_conv:.3f} ms >= 5.0 ms")
        self.assertLess(med_per, 5.0, f"n=200 periodic median {med_per:.3f} ms >= 5.0 ms")


if __name__ == "__main__":
    unittest.main()
