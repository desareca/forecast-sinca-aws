"""Tests de `scripts/campaign.py` (sin docker ni git reales)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeRun:
    def __init__(self):
        self.calls = []

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        return None


def test_arbol_sucio_falla_sin_construir():
    script = _load_script()
    fake = _FakeRun()

    with pytest.raises(script.CampaignError, match="sucio"):
        script.build(sha="abc123def456", dirty=True, run=fake)

    assert fake.calls == []


def test_arbol_sucio_sale_1(monkeypatch, capsys):
    script = _load_script()

    def dirty(*args, **kwargs):
        raise script.CampaignError("arbol git sucio")

    monkeypatch.setattr(script, "build", dirty)

    code = script.main(["build"])

    assert code == 1
    assert "sucio" in capsys.readouterr().err


def test_build_usa_sha_y_git_sha(capsys):
    script = _load_script()
    fake = _FakeRun()

    sha = script.build(sha="abc123def456", dirty=False, run=fake)

    assert sha == "abc123def456"
    assert fake.calls == [
        [
            "docker", "build",
            "-f", "docker/train.Dockerfile",
            "--build-arg", "GIT_SHA=abc123def456",
            "-t", "sinca-train:abc123def456",
            ".",
        ]
    ]


def test_push_imprime_los_comandos(capsys):
    script = _load_script()

    lines = script.push_commands("abc123def456")

    assert any("ecr_train_url" in line for line in lines)
    assert any("docker push" in line and "abc123def456" in line for line in lines)
