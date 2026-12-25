"""Allow ``python -m spohn_tropical_cert`` invocation."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
