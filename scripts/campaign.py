"""CLI de campanas de entrenamiento (`build`; design 9).

Solo libreria estandar: `build` corre en el host, sin dependencias del
proyecto. Construye `sinca-train:<sha>` con `GIT_SHA` y falla si el arbol de
git tiene cambios sin commitear. Los comandos de push quedan para el operador.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

IMAGE = "sinca-train"
DOCKERFILE = "docker/train.Dockerfile"
TAG_LENGTH = 12
ROOT = Path(__file__).resolve().parents[1]


class CampaignError(RuntimeError):
    """Falla previa a construir (arbol sucio, sin git)."""


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def head_sha() -> str:
    """SHA corto (12) del HEAD: el tag de la imagen."""
    return git("rev-parse", f"--short={TAG_LENGTH}", "HEAD")


def tree_dirty() -> bool:
    return bool(git("status", "--porcelain"))


def build_command(sha: str) -> list[str]:
    return [
        "docker", "build",
        "-f", DOCKERFILE,
        "--build-arg", f"GIT_SHA={sha}",
        "-t", f"{IMAGE}:{sha}",
        ".",
    ]


def push_commands(sha: str) -> list[str]:
    """Comandos de push (los corre el operador; sin Account ID en archivos)."""
    return [
        "$repo = terraform -chdir=infra output -raw ecr_train_url",
        "aws ecr get-login-password --region us-east-1 --profile desareca_dev"
        " | docker login --username AWS --password-stdin $repo.Split('/')[0]",
        f"docker tag {IMAGE}:{sha} \"${{repo}}:{sha}\"",
        f"docker push \"${{repo}}:{sha}\"",
    ]


def build(sha: str | None = None, dirty: bool | None = None, run=subprocess.run) -> str:
    """Construye la imagen y devuelve el tag; falla con el arbol sucio."""
    sha = sha or head_sha()
    if dirty is None:
        dirty = tree_dirty()
    if dirty:
        raise CampaignError("arbol git sucio: commitea o descarta antes de construir")
    run(build_command(sha), cwd=ROOT, check=True)
    return sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campanas de entrenamiento.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="construye sinca-train:<sha> y imprime el push")
    args = parser.parse_args(argv)

    if args.command == "build":
        try:
            sha = build()
        except (CampaignError, OSError, subprocess.CalledProcessError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"imagen {IMAGE}:{sha}")
        print("push (operador):")
        for line in push_commands(sha):
            print(f"  {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
