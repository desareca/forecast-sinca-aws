"""Runner del smoke test: renderiza una página del registro (id en `DASH_PAGE`).

`tests/dashboard/test_smoke.py` lo ejecuta con `AppTest.from_file` una vez por
página. No es un módulo de test: no empieza con `test_`.
"""
from __future__ import annotations

import os

from sinca.dashboard.registry import find

find(os.environ["DASH_PAGE"]).render()
