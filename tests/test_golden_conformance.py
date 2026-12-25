"""Golden 18-test conformance & differential test suite for Spohn-Tropical convergence certification.

Covers:
  - 50,653 exhaustive n=3 {0,1,2,inf} row-normalized kernels
  - 1,600 randomized & rational n=2..5 kernels (seed=20261223)
  - 397 adversarial n=6..8 small-eps / high-t_cert kernels (seed=2026122303)
  - Wielandt W_3=5, W_4=10, W_5=17 and T_delay(4,5)=15 regressions
  - Scope guards, float spectral-gap warnings, and CLI RC 0/1/2
"""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
import os
import random
import tempfile
import unittest

from spohn_tropical_cert import (
    T_COPRIME_2_3,
    T_DISCONN_UNREACH,
    T_DOG,
    T_EX2,
    T_FRAC3,
    T_NONARCH,
    T_NOT_NORMALIZED_MULTICHAIN,
    T_OSC3,
    T_POL3,
    T_SINK,
    WitnessMultiSCC,
    WitnessPeriodic,
    WitnessUnreachableCycle,
    certify_matrix,
    exact_convergence_time_dense,
    make_t_delay,
    make_wielandt,
    verify_witness_independent,
)
from spohn_tropical_cert.cli import main as cli_main


def _gen_rows(n: int, vals):
    if n == 0:
        yield ()
        return
    for rest in _gen_rows(n - 1, vals):
        for v in vals:
            yield (v,) + rest


def _make_adversarial_tail_kernel(n: int, c_size: int, eps: Fraction, rng: random.Random, mode: str):
    T = [[None] * n for _ in range(n)]
    if c_size == 1:
        T[0][0] = 0
    elif c_size == 2:
        T[0][0] = 0
        T[0][1] = 0
        T[1][0] = 0
    else:
        raise ValueError("c_size must be 1 or 2")

    tail = list(range(c_size, n))
    m = len(tail)

    if mode == "sharp_delay":
        M_edge = rng.choice([Fraction(1, 1), Fraction(3, 2), Fraction(2, 1), Fraction(7, 5)])
        T[c_size - 1][tail[0]] = M_edge
        for idx in range(m - 1):
            T[tail[idx]][tail[idx + 1]] = 0
        T[tail[-1]][0] = 0
        T[tail[-1]][tail[0]] = eps
        if rng.random() < 0.5:
            u = rng.choice(tail[:-1])
            T[u][0] = rng.choice([eps, Fraction(1, 10), Fraction(1, 2)])
    elif mode == "long_M_chain":
        T[c_size - 1][tail[0]] = rng.choice([Fraction(1, 2), Fraction(1, 1), Fraction(3, 4)])
        for idx in range(m - 1):
            T[tail[idx]][tail[idx + 1]] = rng.choice(
                [Fraction(1, 5), Fraction(1, 3), Fraction(1, 2), Fraction(2, 5)]
            )
        if rng.random() < 0.5:
            T[tail[0]][0] = 0
            for idx in range(1, m):
                T[tail[idx]][tail[idx - 1]] = 0
            T[tail[0]][tail[-1]] = eps
            for _ in range(rng.randint(1, 3)):
                u = rng.choice(tail)
                v = rng.choice(tail)
                if T[u][v] is None:
                    T[u][v] = rng.choice([eps, 2 * eps, Fraction(1, 20)])
        else:
            T[tail[-1]][0] = 0
            for idx in range(m - 1):
                if rng.random() < 0.7:
                    T[tail[idx]][tail[idx + 1]] = 0
                else:
                    T[tail[idx]][0] = 0
            T[tail[-1]][tail[0]] = eps
            for _ in range(rng.randint(1, 4)):
                u = rng.choice(tail)
                v = rng.choice(tail)
                if T[u][v] is None:
                    T[u][v] = rng.choice([eps, 2 * eps, Fraction(1, 10), Fraction(1, 2)])
    else:
        perm = list(tail)
        rng.shuffle(perm)
        for pos, u in enumerate(perm):
            targets = list(range(c_size)) + perm[:pos]
            for v in rng.sample(targets, k=min(len(targets), rng.choice([1, 1, 2]))):
                T[u][v] = 0
        for v in rng.sample(tail, k=rng.randint(1, min(2, m))):
            T[rng.randrange(c_size)][v] = rng.choice(
                [Fraction(1, 2), Fraction(1, 1), Fraction(3, 2), Fraction(2, 1)]
            )
        pos_pool = [eps, eps, 2 * eps, Fraction(1, 25), Fraction(1, 10), Fraction(1, 3), Fraction(1, 1)]
        for u in tail:
            for v in tail:
                if T[u][v] is None and rng.random() < 0.35:
                    T[u][v] = rng.choice(pos_pool)
        T[perm[0]][perm[-1]] = eps

    return T


class TestCanonicalAndScopeGuards(unittest.TestCase):
    def test_T_osc3_periodic(self) -> None:
        res = certify_matrix(T_OSC3)
        self.assertFalse(res.converges)
        self.assertEqual(res.status, "FAIL_PERIODIC")
        self.assertEqual(res.period, 2)
        self.assertEqual(res.critical_scc, (0, 1))
        self.assertIsInstance(res.witness, WitnessPeriodic)
        verify_witness_independent(T_OSC3, res)
        tstar, _ = exact_convergence_time_dense(T_OSC3, max_steps=40)
        self.assertIsNone(tstar)

    def test_T_dog_unreachable_cycle(self) -> None:
        res = certify_matrix(T_DOG)
        self.assertFalse(res.converges)
        self.assertEqual(res.status, "FAIL_UNREACHABLE_CYCLE")
        self.assertIsInstance(res.witness, WitnessUnreachableCycle)
        self.assertEqual(res.witness.cycle_edges, ((1, 1, 1),))
        verify_witness_independent(T_DOG, res)
        tstar, _ = exact_convergence_time_dense(T_DOG, max_steps=40)
        self.assertIsNone(tstar)

    def test_T_pol3_multi_scc(self) -> None:
        res = certify_matrix(T_POL3)
        self.assertFalse(res.converges)
        self.assertEqual(res.status, "FAIL_MULTI_SCC")
        self.assertIsInstance(res.witness, WitnessMultiSCC)
        verify_witness_independent(T_POL3, res)
        tstar, _ = exact_convergence_time_dense(T_POL3, max_steps=40)
        self.assertIsNone(tstar)

    def test_wielandt_extremals_W3_W4_W5_regression(self) -> None:
        for n, expected_tstar in ((3, 5), (4, 10), (5, 17)):
            for off in (1, None):
                T = make_wielandt(n, off_weight=off)
                res = certify_matrix(T)
                self.assertTrue(res.converges)
                self.assertEqual(res.status, "CONVERGES")
                self.assertEqual(res.kappa_star, tuple([0] * n))
                assert res.bounds is not None
                self.assertEqual(res.bounds.k_cert, expected_tstar)
                self.assertEqual(res.bounds.t_cert, expected_tstar)
                self.assertGreaterEqual(res.bounds.arch_bound, expected_tstar)
                tstar, kstar = exact_convergence_time_dense(T, max_steps=expected_tstar + 5)
                self.assertEqual(tstar, expected_tstar)
                self.assertEqual(kstar, res.kappa_star)

    def test_T_delay_4_5_sharp(self) -> None:
        T = make_t_delay(4, 5)
        res = certify_matrix(T)
        self.assertTrue(res.converges)
        self.assertEqual(res.kappa_star, (0, 5, 5, 5))
        assert res.bounds is not None
        self.assertEqual(res.bounds.t_cert, 15)
        tstar, kstar = exact_convergence_time_dense(T, max_steps=25)
        self.assertEqual(tstar, 15)
        self.assertEqual(kstar, res.kappa_star)

    def test_T_ex2_reducible_exception(self) -> None:
        res = certify_matrix(T_EX2)
        self.assertTrue(res.converges)
        self.assertEqual(res.critical_scc, (0,))
        self.assertEqual(res.kappa_star, (0, 1))
        assert res.bounds is not None
        self.assertEqual(res.bounds.t_cert, 2)
        tstar, _ = exact_convergence_time_dense(T_EX2, max_steps=10)
        self.assertEqual(tstar, 2)

    def test_exact_fraction_weights(self) -> None:
        res = certify_matrix(T_FRAC3)
        self.assertTrue(res.converges)
        self.assertEqual(res.kappa_star, (0, Fraction(1, 3), Fraction(10, 21)))
        tstar, kstar = exact_convergence_time_dense(T_FRAC3, max_steps=20)
        self.assertIsNotNone(tstar)
        self.assertEqual(kstar, res.kappa_star)
        assert res.bounds is not None and tstar is not None
        self.assertGreaterEqual(res.bounds.t_cert, tstar)

    def test_coprime_cycles_2_and_3(self) -> None:
        res = certify_matrix(T_COPRIME_2_3)
        self.assertTrue(res.converges)
        self.assertEqual(res.period, 1)
        tstar, kstar = exact_convergence_time_dense(T_COPRIME_2_3, max_steps=30)
        self.assertIsNotNone(tstar)
        self.assertEqual(kstar, res.kappa_star)
        assert res.bounds is not None and tstar is not None
        self.assertGreaterEqual(res.bounds.t_cert, tstar)

    def test_disconnected_unreachable_cycle(self) -> None:
        res = certify_matrix(T_DISCONN_UNREACH)
        self.assertFalse(res.converges)
        self.assertEqual(res.status, "FAIL_UNREACHABLE_CYCLE")
        verify_witness_independent(T_DISCONN_UNREACH, res)

    def test_n1_trivial_kernel(self) -> None:
        res = certify_matrix([[0]])
        self.assertTrue(res.converges)
        self.assertEqual(res.kappa_star, (0,))
        assert res.bounds is not None
        self.assertGreaterEqual(res.bounds.t_cert, 1)

    def test_scope_guards_nonarch_sink_not_normalized(self) -> None:
        r_na = certify_matrix(T_NONARCH)
        self.assertFalse(r_na.converges)
        self.assertEqual(r_na.status, "OUT_OF_SCOPE_NON_ARCH")

        r_sink = certify_matrix(T_SINK)
        self.assertFalse(r_sink.converges)
        self.assertEqual(r_sink.status, "OUT_OF_SCOPE_SINK")

        r_nn = certify_matrix(T_NOT_NORMALIZED_MULTICHAIN)
        self.assertFalse(r_nn.converges)
        self.assertEqual(r_nn.status, "OUT_OF_SCOPE_NOT_ROW_NORMALIZED")

    def test_float_requires_tol_and_spectral_gap_warning(self) -> None:
        T_float_ok = [[0.0, 1.0], [0.0, 2.0]]
        with self.assertRaises(TypeError):
            certify_matrix(T_float_ok)
        r_ok = certify_matrix(T_float_ok, tol=1e-9)
        self.assertTrue(r_ok.converges)
        assert r_ok.float_sensitivity is not None
        self.assertFalse(r_ok.float_sensitivity.ambiguous)

        T_float_ambig = [[0.0, 5e-9], [0.0, 1.0]]
        r_amb = certify_matrix(T_float_ambig, tol=1e-9)
        assert r_amb.float_sensitivity is not None
        self.assertTrue(r_amb.float_sensitivity.ambiguous)
        self.assertIsNotNone(r_amb.float_sensitivity.warning)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            certify_matrix([])
        with self.assertRaises(ValueError):
            certify_matrix([[0, 1]])
        with self.assertRaises(ValueError):
            certify_matrix([[0, -1], [0, 0]])


class TestDifferentialBruteForce(unittest.TestCase):
    def test_exhaustive_n3_0_1_2_inf(self) -> None:
        """Exhaustive differential test on all 37^3 = 50,653 row-normalized 3x3 {0,1,2,inf} kernels."""
        rows = [r for r in _gen_rows(3, (0, 1, 2, None)) if 0 in r]
        self.assertEqual(len(rows), 37)
        for r0 in rows:
            for r1 in rows:
                for r2 in rows:
                    T = [r0, r1, r2]
                    res = certify_matrix(T)
                    tstar, kstar = exact_convergence_time_dense(T, max_steps=60)
                    if res.converges:
                        self.assertIsNotNone(tstar, f"False positive on {T}")
                        self.assertEqual(kstar, res.kappa_star, f"kappa* mismatch on {T}")
                        assert res.bounds is not None and tstar is not None
                        self.assertGreaterEqual(
                            res.bounds.t_cert,
                            tstar,
                            f"Bound violation on {T}: t_cert={res.bounds.t_cert} < t*={tstar}",
                        )
                    else:
                        self.assertIsNone(tstar, f"False negative on {T}: {res.status}")
                        verify_witness_independent(T, res)

    def test_random_and_rational_n2_to_n5(self) -> None:
        """Differential test across 1,600 random/rational/large-weight kernels (n=2..5, seed=20261223)."""
        rng = random.Random(20261223)
        pools = [
            [0, 1, 2, 5, 10, None],
            [0, 1, 3, 7, 15, None],
            [0, Fraction(1, 7), Fraction(1, 3), Fraction(5, 2), None],
            [0, 1, 100, None],
        ]
        for n in (2, 3, 4, 5):
            for trial in range(400):
                pool = pools[trial % len(pools)]
                T = []
                for _ in range(n):
                    row = [rng.choice(pool) for _ in range(n)]
                    if 0 not in row:
                        row[rng.randrange(n)] = 0
                    T.append(row)
                res = certify_matrix(T)
                if res.converges:
                    assert res.bounds is not None
                    if res.bounds.t_cert <= 500:
                        tstar, kstar = exact_convergence_time_dense(
                            T, max_steps=max(res.bounds.t_cert + 5, 60)
                        )
                        self.assertIsNotNone(tstar, f"DNF within t_cert on {T}")
                        self.assertEqual(kstar, res.kappa_star)
                        assert tstar is not None
                        self.assertGreaterEqual(
                            res.bounds.t_cert,
                            tstar,
                            f"Bound violation n={n}: t_cert={res.bounds.t_cert} < t*={tstar} on {T}",
                        )
                else:
                    tstar, _ = exact_convergence_time_dense(T, max_steps=60)
                    self.assertIsNone(tstar, f"False negative n={n} on {T}")
                    verify_witness_independent(T, res)

    def test_adversarial_hybrid_wielandt_plus_delay(self) -> None:
        """Adversarial hybrid: W_k critical SCC + large-weight delay tail."""
        T = [
            [1, 0, 1, 12, None],
            [1, 1, 0, None, None],
            [0, 0, 1, None, None],
            [None, None, None, None, 0],
            [0, None, None, 1, None],
        ]
        res = certify_matrix(T)
        self.assertTrue(res.converges)
        assert res.bounds is not None
        tstar, kstar = exact_convergence_time_dense(T, max_steps=res.bounds.t_cert + 10)
        self.assertIsNotNone(tstar)
        self.assertEqual(kstar, res.kappa_star)
        assert tstar is not None
        self.assertGreaterEqual(res.bounds.t_cert, tstar)

    def test_adversarial_n6_to_n8_small_eps_high_tcert(self) -> None:
        """Adversarial campaign targeting ceil(M/eps)*(n-|C|) on n=6..8 (397 kernels, seed=2026122303)."""
        rng = random.Random(2026122303)
        modes = ("sharp_delay", "long_M_chain", "random_tail")
        eps_pool = (
            Fraction(1, 50),
            Fraction(1, 75),
            Fraction(1, 100),
            Fraction(1, 37),
            Fraction(1, 60),
        )

        over_500 = 0
        sharp_over_500 = 0

        for trial in range(360):
            n = rng.choice((6, 7, 8))
            c_size = rng.choice((1, 2))
            eps = rng.choice(eps_pool)
            mode = modes[trial % len(modes)]
            T = _make_adversarial_tail_kernel(n, c_size, eps, rng, mode)
            res = certify_matrix(T)
            if res.converges:
                assert res.bounds is not None
                tc = res.bounds.t_cert
                if tc > 500:
                    over_500 += 1
                tstar, kstar = exact_convergence_time_dense(T, max_steps=tc + 5)
                self.assertIsNotNone(tstar, f"DNF within t_cert={tc} on trial={trial}, n={n}, mode={mode}")
                self.assertEqual(kstar, res.kappa_star, f"kappa* mismatch on trial={trial}")
                assert tstar is not None
                self.assertGreaterEqual(
                    tc,
                    tstar,
                    f"Bound violation on trial={trial}: t_cert={tc} < t*={tstar}",
                )
                if tc > 500 and tstar == tc:
                    sharp_over_500 += 1
            else:
                verify_witness_independent(T, res)

        structured = []
        for n in (7, 8):
            for c_size in (1, 2):
                for eps in (Fraction(1, 50), Fraction(1, 100)):
                    T = [[None] * n for _ in range(n)]
                    if c_size == 1:
                        T[0][0] = 0
                    else:
                        T[0][0] = 0
                        T[0][1] = 0
                        T[1][0] = 0
                    u1, u2 = n - 2, n - 1
                    r_nodes = list(range(c_size, n - 2))
                    T[c_size - 1][r_nodes[0]] = Fraction(3, 2)
                    for i in range(len(r_nodes) - 1):
                        T[r_nodes[i]][r_nodes[i + 1]] = 0
                    T[r_nodes[-1]][0] = 0
                    T[r_nodes[-1]][r_nodes[0]] = eps
                    T[u2][u1] = 0
                    T[u1][r_nodes[0]] = 0
                    structured.append(T)

        for n in (6, 7, 8):
            for c_size in (1, 2):
                for eps in (Fraction(1, 50), Fraction(1, 100), Fraction(1, 73)):
                    T = [[None] * n for _ in range(n)]
                    if c_size == 1:
                        T[0][0] = 0
                    else:
                        T[0][0] = 0
                        T[0][1] = 0
                        T[1][0] = 0
                    tail = list(range(c_size, n))
                    T[c_size - 1][tail[0]] = Fraction(1, 3)
                    for i in range(len(tail) - 1):
                        T[tail[i]][tail[i + 1]] = Fraction(1, 3)
                    for u in tail:
                        T[u][0] = 0
                    T[tail[0]][tail[0]] = eps
                    T[tail[-1]][tail[0]] = eps
                    structured.append(T)

        for eps in (Fraction(1, 50), Fraction(1, 100)):
            T = [[None] * 8 for _ in range(8)]
            T[0][1] = 0
            T[1][2] = 0
            T[2][0] = 0
            T[2][1] = 0
            T[2][3] = Fraction(5, 4)
            for i in range(3, 7):
                T[i][i + 1] = 0
            T[7][0] = 0
            T[7][3] = eps
            structured.append(T)

        for eps in (Fraction(1, 53), Fraction(1, 97), Fraction(2, 101)):
            for M_val in (Fraction(100, 99), Fraction(7, 3), Fraction(11, 5)):
                T = [[None] * 7 for _ in range(7)]
                T[0][0] = 0
                T[0][1] = M_val
                for i in range(1, 6):
                    T[i][i + 1] = 0
                T[6][0] = 0
                T[6][1] = eps
                structured.append(T)

        self.assertEqual(len(structured), 37)
        for T in structured:
            res = certify_matrix(T)
            self.assertTrue(res.converges)
            assert res.bounds is not None
            tc = res.bounds.t_cert
            if tc > 500:
                over_500 += 1
            tstar, kstar = exact_convergence_time_dense(T, max_steps=tc + 5)
            self.assertIsNotNone(tstar)
            self.assertEqual(kstar, res.kappa_star)
            assert tstar is not None
            self.assertGreaterEqual(tc, tstar)

        self.assertGreaterEqual(over_500, 150)
        self.assertGreaterEqual(sharp_over_500, 40)


class TestCLI(unittest.TestCase):
    def test_cli_canonical_and_json_file(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--canonical", "W_5"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "CONVERGES")
        self.assertEqual(out["bounds"]["t_cert"], 17)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--canonical", "T_osc3", "--verify-witness"])
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "FAIL_PERIODIC")
        self.assertTrue(out["witness_verified"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--canonical", "T_nonarch"])
        self.assertEqual(rc, 2)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "OUT_OF_SCOPE_NON_ARCH")

        fd, path = tempfile.mkstemp(suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(
                    {"matrix": [["0", "1/3", "inf"], ["0", "1/7", "1/7"], ["0", "inf", "1/3"]]},
                    fh,
                )
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--input", path])
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out["status"], "CONVERGES")
            self.assertEqual(out["kappa_star"], [0, "1/3", "10/21"])
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
