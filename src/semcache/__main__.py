"""Allow ``python -m semcache`` to behave like the ``semcache`` console script."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())

