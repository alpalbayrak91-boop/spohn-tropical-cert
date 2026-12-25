"""Stdlib-only JSON CLI for ``spohn-tropical-cert``.

Supports dense matrices, sparse CSR JSON, sparse edgelist JSON, and built-in canonical matrices.

Exit codes:
    0: ``CONVERGES`` (or ``--verify-cert`` succeeded with ``{"verified": true}``)
    1: ``FAIL_*`` (non-convergent with machine-checkable witness)
    2: ``OUT_OF_SCOPE_*`` (sink, non-Archimedean, or non-row-normalized)
    3: ``--verify-cert`` failed (invalid or forged certificate; outputs ``{"verified": false, "error": ...}``)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from fractions import Fraction
import json
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .canonical import CANONICAL_REGISTRY
from .core import CertResult, certify_matrix
from .sparse import certify_json, load_kernel_from_json
from .witness import (
    CertificateError,
    verify_json_certificate,
    verify_witness_independent,
    verify_witness_sparse,
)

EXIT_CONVERGES = 0
EXIT_FAIL = 1
EXIT_OUT_OF_SCOPE = 2
EXIT_VERIFY_CERT_FAILED = 3


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}" if obj.denominator != 1 else obj.numerator
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def result_to_dict(res: CertResult, witness_verified: Optional[bool] = None) -> Dict[str, Any]:
    d = asdict(res)
    if witness_verified is not None:
        d["witness_verified"] = witness_verified
    return d


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    with open(path, "r", encoding="utf-8") as fh:
        return fh.read()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="spohn-tropical-cert",
        description="O(V+E) Spohn-Tropical finite-time convergence certifier & witness generator.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input",
        "-i",
        help="Path to JSON file containing a dense matrix, CSR object, or edgelist object (use '-' for stdin).",
    )
    src.add_argument(
        "--canonical",
        "-c",
        choices=sorted(CANONICAL_REGISTRY.keys()),
        help="Run on a built-in canonical matrix.",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=None,
        help="Explicit zero-threshold tolerance required when input has float entries.",
    )
    parser.add_argument(
        "--verify-witness",
        action="store_true",
        help="Independently verify any emitted certificate (CONVERGES, FAIL_*, or OUT_OF_SCOPE_*) in O(V+E) before returning.",
    )
    parser.add_argument(
        "--verify-cert",
        metavar="CERT_JSON",
        default=None,
        help="Verify an existing JSON certificate file against --input or --canonical (returns RC=3 and verified=false on failure).",
    )
    parser.add_argument(
        "--out",
        "-o",
        metavar="OUT_JSON",
        default=None,
        help="Optional file path to write the JSON output (UTF-8) instead of stdout.",
    )
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    args = parser.parse_args(argv)

    indent = 2 if args.pretty else None

    def _emit_output(text: str) -> None:
        if args.out is not None:
            with open(args.out, "w", encoding="utf-8") as out_fh:
                out_fh.write(text + "\n")
        else:
            print(text)

    if args.verify_cert is not None:
        try:
            if args.input == "-" and args.verify_cert == "-":
                raise CertificateError(
                    "Cannot read both --input and --verify-cert from stdin ('-'); save one to a file."
                )
            cert_raw = _read_text(args.verify_cert)
            if args.canonical:
                kernel_obj: Any = CANONICAL_REGISTRY[args.canonical]()
            else:
                kernel_obj = load_kernel_from_json(_read_text(args.input), tol=args.tol)
            verify_json_certificate(kernel_obj, cert_raw, tol=args.tol)
        except (CertificateError, OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
            _emit_output(json.dumps({"verified": False, "error": str(exc)}, indent=indent))
            return EXIT_VERIFY_CERT_FAILED
        _emit_output(json.dumps({"verified": True}, indent=indent))
        return EXIT_CONVERGES

    witness_ok: Optional[bool] = None
    if args.canonical:
        T = CANONICAL_REGISTRY[args.canonical]()
        res = certify_matrix(T, tol=args.tol)
        if args.verify_witness:
            verify_witness_independent(T, res)
            witness_ok = True
    else:
        raw_text = _read_text(args.input)
        res, parsed = certify_json(raw_text, tol=args.tol)
        if args.verify_witness:
            if parsed.early_result is not None:
                verify_json_certificate(parsed, result_to_dict(res))
            else:
                if parsed.adj is None:
                    raise RuntimeError("Parsed kernel missing adjacency list for witness verification")
                verify_witness_sparse(parsed.n, parsed.adj, res)
            witness_ok = True

    payload = result_to_dict(res, witness_verified=witness_ok)
    _emit_output(json.dumps(payload, default=_json_default, indent=indent))

    if res.converges:
        return EXIT_CONVERGES
    if res.status.startswith("FAIL_"):
        return EXIT_FAIL
    return EXIT_OUT_OF_SCOPE


if __name__ == "__main__":
    raise SystemExit(main())
