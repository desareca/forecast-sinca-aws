"""Tests estáticos de los permisos de `sinca-local` (D48, D54)."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IAM_LOCAL = ROOT / "infra" / "iam-local.tf"


def _sentencia(texto: str, sid: str) -> str:
    bloque = re.split(rf'sid\s*=\s*"{sid}"', texto, maxsplit=1)[1]
    return bloque.split("statement {", 1)[0]


def test_push_ecr_train_solo_lo_aprobado():
    texto = IAM_LOCAL.read_text(encoding="utf-8")

    for prohibido in ("ecr:DeleteImage", "ecr:GetDownloadUrlForLayer", "ecr:*"):
        assert prohibido not in texto

    sentencia = _sentencia(texto, "PushEcrTrain")
    acciones = set(re.findall(r'"(ecr:[^"]+)"', sentencia))
    assert acciones == {
        "ecr:BatchCheckLayerAvailability",
        "ecr:BatchGetImage",
        "ecr:InitiateLayerUpload",
        "ecr:UploadLayerPart",
        "ecr:CompleteLayerUpload",
        "ecr:PutImage",
    }
    assert "resources = [aws_ecr_repository.train.arn]" in sentencia


def test_detener_ejecuciones_solo_lo_acotado():
    texto = IAM_LOCAL.read_text(encoding="utf-8")
    sentencia = _sentencia(texto, "DetenerEjecuciones")

    acciones = set(re.findall(r'"(states:[^"]+)"', sentencia))
    assert acciones == {"states:StopExecution"}
    assert re.findall(r'"(arn:aws:states:[^"]+)"', sentencia) == [
        "arn:aws:states:${data.aws_region.current.region}"
        ":${data.aws_caller_identity.current.account_id}"
        ":execution:sinca-campaign:*",
        "arn:aws:states:${data.aws_region.current.region}"
        ":${data.aws_caller_identity.current.account_id}"
        ":execution:sinca-lote:*",
    ]
    assert "states:*" not in texto
    assert "states:ListExecutions" not in texto
