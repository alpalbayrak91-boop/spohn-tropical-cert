"""End-to-end regression tests for README Quick Start examples, stdin ('-'), --out, and --verify-cert IO errors."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from spohn_tropical_cert.cli import EXIT_CONVERGES, EXIT_VERIFY_CERT_FAILED, main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestQuickstartAndCliIo(unittest.TestCase):
    def test_bundled_examples_roundtrip_and_out_flag(self) -> None:
        csr_path = REPO_ROOT / "examples" / "sparse_csr.json"
        float_path = REPO_ROOT / "examples" / "float_matrix.json"
        self.assertTrue(csr_path.is_file())
        self.assertTrue(float_path.is_file())

        with tempfile.TemporaryDirectory() as td:
            cert_path = Path(td) / "cert.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_emit = cli_main([
                    "--input",
                    str(csr_path),
                    "--verify-witness",
                    "--pretty",
                    "--out",
                    str(cert_path),
                ])
            self.assertEqual(rc_emit, EXIT_CONVERGES)
            self.assertEqual(buf.getvalue(), "")
            emitted = json.loads(cert_path.read_text(encoding="utf-8"))
            self.assertEqual(emitted["status"], "CONVERGES")
            self.assertIs(emitted["witness_verified"], True)

            buf_ver = io.StringIO()
            with redirect_stdout(buf_ver):
                rc_ver = cli_main(["--input", str(csr_path), "--verify-cert", str(cert_path)])
            self.assertEqual(rc_ver, EXIT_CONVERGES)
            self.assertIs(json.loads(buf_ver.getvalue())["verified"], True)

        buf_flt = io.StringIO()
        with redirect_stdout(buf_flt):
            rc_flt = cli_main(["--input", str(float_path), "--tol", "1e-9", "--verify-witness"])
        self.assertEqual(rc_flt, EXIT_CONVERGES)
        flt_out = json.loads(buf_flt.getvalue())
        self.assertEqual(flt_out["status"], "CONVERGES")
        self.assertIs(flt_out["witness_verified"], True)

    def test_stdin_dash_emit_and_verify_cert_roundtrip(self) -> None:
        csr_text = (REPO_ROOT / "examples" / "sparse_csr.json").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            cert_path = Path(td) / "stdin_cert.json"
            with patch("sys.stdin", io.StringIO(csr_text)):
                rc_emit = cli_main(["--input", "-", "--verify-witness", "--out", str(cert_path)])
            self.assertEqual(rc_emit, EXIT_CONVERGES)

            buf_ver = io.StringIO()
            with patch("sys.stdin", io.StringIO(csr_text)), redirect_stdout(buf_ver):
                rc_ver = cli_main(["--input", "-", "--verify-cert", str(cert_path)])
            self.assertEqual(rc_ver, EXIT_CONVERGES)
            self.assertIs(json.loads(buf_ver.getvalue())["verified"], True)

    def test_double_stdin_and_missing_files_fail_closed_with_rc3(self) -> None:
        buf_dbl = io.StringIO()
        with patch("sys.stdin", io.StringIO("{}")), redirect_stdout(buf_dbl):
            rc_dbl = cli_main(["--input", "-", "--verify-cert", "-"])
        self.assertEqual(rc_dbl, EXIT_VERIFY_CERT_FAILED)
        dbl_payload = json.loads(buf_dbl.getvalue())
        self.assertIs(dbl_payload["verified"], False)
        self.assertIn("stdin", dbl_payload["error"])

        buf_miss_cert = io.StringIO()
        with redirect_stdout(buf_miss_cert):
            rc_mc = cli_main(["--canonical", "W_5", "--verify-cert", "/nonexistent/cert_404.json"])
        self.assertEqual(rc_mc, EXIT_VERIFY_CERT_FAILED)
        self.assertIs(json.loads(buf_miss_cert.getvalue())["verified"], False)

        with tempfile.TemporaryDirectory() as td:
            cert_path = Path(td) / "w5.json"
            cli_main(["--canonical", "W_5", "--out", str(cert_path)])
            buf_miss_in = io.StringIO()
            with redirect_stdout(buf_miss_in):
                rc_mi = cli_main(["--input", "/nonexistent/kernel_404.json", "--verify-cert", str(cert_path)])
            self.assertEqual(rc_mi, EXIT_VERIFY_CERT_FAILED)
            self.assertIs(json.loads(buf_miss_in.getvalue())["verified"], False)



    def test_version_parity_across_metadata_docs_and_cli(self) -> None:
        import os
        import subprocess
        import sys
        import spohn_tropical_cert

        ver = spohn_tropical_cert.__version__
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(f'version = "{ver}"', pyproject)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"spohn-tropical-cert.git@v{ver}", readme)

        changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        headings = [ln.split()[1] for ln in changelog.splitlines() if ln.startswith("## ")]
        self.assertTrue(headings)
        self.assertEqual(headings[0], ver)

        proc = subprocess.run(
            [sys.executable, "-m", "spohn_tropical_cert", "--version"],
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout.strip(), f"spohn-tropical-cert {ver}")


if __name__ == "__main__":
    unittest.main()
