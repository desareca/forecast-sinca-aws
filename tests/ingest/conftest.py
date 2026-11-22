"""Fixtures de la ingesta: sesiones falsas, sin red."""
from __future__ import annotations

import pytest


class FakeResponse:
    def __init__(self, text: str = "", payload=None, status_code: int = 200):
        self.text = text
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    """Session falsa: enruta por subcadena de URL y registra las llamadas."""

    def __init__(self, routes):
        self.routes = list(routes)
        self.calls = []
        self.headers = {}

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        for needle, route in self.routes:
            if needle in url:
                if isinstance(route, Exception):
                    raise route
                return route
        raise AssertionError(f"URL no esperada: {url}")


@pytest.fixture
def make_response():
    def _make(text: str = "", payload=None, status_code: int = 200):
        return FakeResponse(text=text, payload=payload, status_code=status_code)

    return _make


@pytest.fixture
def make_session():
    def _make(routes):
        return FakeSession(routes)

    return _make
