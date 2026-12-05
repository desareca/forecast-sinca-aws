"""Definicion de la state machine de campanas (`infra/sfn/campaign.asl.json.tftpl`).

Se renderiza la plantilla con valores falsos y se revisa la estructura que
Terraform no valida: destinos existentes y el resumen del estado global.
"""

import json
import re
from pathlib import Path

TEMPLATE = (
    Path(__file__).resolve().parents[1] / "infra" / "sfn" / "campaign.asl.json.tftpl"
)
PLACEHOLDER = re.compile(r"\$\{[a-z_]+\}")


def render() -> dict:
    """Plantilla con los `${...}` reemplazados por un texto cualquiera."""
    return json.loads(PLACEHOLDER.sub("x", TEMPLATE.read_text(encoding="utf-8")))


def scopes(doc: dict) -> list[tuple[str, dict]]:
    """Cada bloque `States` con su `StartAt`: el principal y los anidados."""
    found = [(doc["StartAt"], doc["States"])]
    for estado in doc["States"].values():
        processor = estado.get("ItemProcessor")
        if processor:
            found += scopes(processor)
    return found


def destinos(estado: dict) -> list[str]:
    """Nombres a los que apunta un estado."""
    out = []
    for key in ("Next", "Default"):
        if isinstance(estado.get(key), str):
            out.append(estado[key])
    for item in estado.get("Catch") or []:
        out.append(item["Next"])
    for choice in estado.get("Choices") or []:
        out += _destinos_choice(choice)
    return out


def _destinos_choice(choice: dict) -> list[str]:
    out = []
    if choice.get("Next"):
        out.append(choice["Next"])
    for item in choice.get("And") or []:
        out += _destinos_choice(item)
    for item in choice.get("Or") or []:
        out += _destinos_choice(item)
    return out


def test_plantilla_carga():
    doc = render()

    assert doc["StartAt"] == "Corridas"
    assert len(scopes(doc)) == 2
    for start_at, block in scopes(doc):
        assert start_at in block


def test_destinos_existen():
    for _, block in scopes(render()):
        nombres = set(block)
        for nombre, estado in block.items():
            faltan = [destino for destino in destinos(estado) if destino not in nombres]
            assert not faltan, f"{nombre} apunta a {faltan}"
            if estado["Type"] not in ("Succeed", "Fail"):
                assert destinos(estado) or estado.get("End"), f"{nombre} sin salida"


def test_resumen_desde_corridas():
    estados = render()["States"]

    assert estados["Corridas"]["Next"] == "Estados"
    estados_sfn = estados["Estados"]
    assert estados_sfn["Type"] == "Pass"
    assert estados_sfn["QueryLanguage"] == "JSONata"
    assert estados_sfn["Next"] == "EscribirResumen"
    assert "Banderas" not in estados and "PorEstado" not in estados

    expresion = estados_sfn["Output"]["resumen"]["estado"]
    for etiqueta in ("FALLIDA", "PARCIAL", "COMPLETA"):
        assert etiqueta in expresion
    assert "$count(" in expresion

    assert estados["EscribirResumen"]["Parameters"]["Body.$"] == (
        "States.JsonToString($.resumen)"
    )
    assert estados["EscribirResumen"]["ResultPath"] == "$.s3"
    assert estados["EscribirResumen"]["Next"] == "SUCCEEDED"
    assert estados["SUCCEEDED"]["Type"] == "Succeed"


def test_retry_de_cuota():
    bloque = render()["States"]["Corridas"]["ItemProcessor"]

    for nombre in ("OnDemand", "Spot"):
        retry = bloque["States"][nombre]["Retry"]
        cuota = retry[0]
        assert cuota["ErrorEquals"] == ["SageMaker.ResourceLimitExceededException"]
        assert cuota["IntervalSeconds"] == 300
        assert cuota["BackoffRate"] == 1.5
        assert cuota["MaxDelaySeconds"] == 1800
        assert cuota["MaxAttempts"] == 20

        generico = retry[1]
        assert "SageMaker.ResourceLimitExceededException" not in generico["ErrorEquals"]
        assert generico["ErrorEquals"] == [
            "SageMaker.AmazonSageMakerException",
            "SageMaker.ThrottlingException",
        ]
        assert generico["IntervalSeconds"] == 10
        assert generico["MaxAttempts"] == 4
        assert generico["BackoffRate"] == 2
