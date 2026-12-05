"""Definicion de la state machine de lotes (`infra/sfn/lote.asl.json.tftpl`).

Se renderiza la plantilla con valores falsos y se revisa la estructura que
Terraform no valida: destinos, concurrencia, lanzamiento de la campana y el
resumen del lote.
"""

import json
import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parents[1] / "infra" / "sfn" / "lote.asl.json.tftpl"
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

    assert doc["StartAt"] == "Campanas"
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


def test_map_con_concurrencia():
    map_estado = render()["States"]["Campanas"]

    assert map_estado["Type"] == "Map"
    assert map_estado["ItemsPath"] == "$.campanas"
    assert map_estado["MaxConcurrencyPath"] == "$.concurrencia"
    assert map_estado["ItemProcessor"]["ProcessorConfig"]["Mode"] == "INLINE"
    assert map_estado["ResultPath"] == "$.resultados"
    assert map_estado["Next"] == "Resumen"


def test_lanza_campana():
    lanzar = render()["States"]["Campanas"]["ItemProcessor"]["States"]["LanzarCampana"]

    assert lanzar["Type"] == "Task"
    assert lanzar["Resource"] == "arn:aws:states:::states:startExecution.sync:2"
    assert lanzar["Parameters"]["Name.$"] == "$.campana"
    assert lanzar["Parameters"]["Input.$"] == "$"
    assert set(lanzar["Parameters"]) == {"StateMachineArn", "Name.$", "Input.$"}
    assert lanzar["ResultPath"] == "$.hija"

    catch = lanzar["Catch"][0]
    assert catch["ErrorEquals"] == ["States.ALL"]
    assert catch["Next"] == "CampanaError"


def test_registro_de_error():
    estados = render()["States"]["Campanas"]["ItemProcessor"]["States"]

    assert estados["CampanaError"]["Output"]["estado"] == "ERROR"
    assert estados["CampanaOk"]["Output"]["estado"].startswith("{%")
    assert "hija.Output.resumen.estado" in estados["CampanaOk"]["Output"]["estado"]


def test_resumen_del_lote():
    estados = render()["States"]

    resumen = estados["Resumen"]
    assert resumen["Type"] == "Pass"
    assert resumen["QueryLanguage"] == "JSONata"
    assert resumen["Next"] == "EscribirResumen"
    expresion = resumen["Output"]["estado"]
    for etiqueta in ("COMPLETA", "PARCIAL", "FALLIDA"):
        assert etiqueta in expresion

    escribir = estados["EscribirResumen"]
    assert escribir["Resource"] == "arn:aws:states:::aws-sdk:s3:putObject"
    assert "lotes/" in escribir["Arguments"]["Key"]
    assert "/resumen.json" in escribir["Arguments"]["Key"]
    assert escribir["Arguments"]["Body"] == "{% $string($states.input) %}"
    assert escribir["Next"] == "SUCCEEDED"
    assert estados["SUCCEEDED"]["Type"] == "Succeed"
