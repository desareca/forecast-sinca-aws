"""Entrada del runner: `python -m sinca.train --data ... --out ...`."""
from __future__ import annotations

import sys

from .runner import main

if __name__ == "__main__":
    sys.exit(main())
