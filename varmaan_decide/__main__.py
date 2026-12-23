"""Allow running via `python -m varmaan_decide`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
