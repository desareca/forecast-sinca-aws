"""Tests de `scripts/campaign.py` (sin docker, git ni AWS reales)."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from sinca.ingest.store import Store, write_sinca
from sinca.train.config import ALL_SERIES

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Santiago"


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


class _FakeSts:
    def __init__(self, account="123456789012"):
        self.account = account
        self.calls = 0

    def get_caller_identity(self):
        self.calls += 1
        return {"Account": self.account}


class _FakeSfn:
    def __init__(self, estado="RUNNING"):
        self.calls = []
        self.estado = estado

    def start_execution(self, **kwargs):
        self.calls.append(kwargs)
        arn = (
            "arn:aws:states:us-east-1:123456789012"
            f":execution:sinca-campaign:{kwargs['name']}"
        )
        return {"executionArn": arn}

    def describe_execution(self, **kwargs):
        self.calls.append(kwargs)
        return {"status": self.estado}


class _AwsError(Exception):
    def __init__(self, code="ValidationException"):
        super().__init__(code)
        self.response = {"Error": {"Code": code}}


class _FakeSagemaker:
    def __init__(self, estados=None, faltantes=()):
        self.estados = dict(estados or {})
        self.faltantes = set(faltantes)
        self.calls = []

    def describe_training_job(self, TrainingJobName):
        self.calls.append(TrainingJobName)
        if TrainingJobName in self.faltantes:
            raise _AwsError()
        return {"TrainingJobStatus": self.estados.get(TrainingJobName, "InProgress")}


def _spec(tmp_path: Path, name: str = "persistencia", **extra) -> Path:
    doc = {
        "nombre": name,
        "modelo": "persistencia",
        "params": {},
        "series": "todas",
        "instancia": "ml.m5.large",
        "spot": False,
        "max_runtime_s": 1800,
    }
    doc.update(extra)
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def _sinca(estacion: str, start: str, days: int = 1) -> pd.DataFrame:
    ts = pd.date_range(start, periods=days * 24, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": estacion,
            "timestamp": ts,
            "pm25": [10.0] * len(ts),
            "pm10": [20.0] * len(ts),
        }
    )


def _start(script, spec, store, now, sfn=None, sts=None):
    return script.start(
        spec,
        "abc123def456",
        store=store,
        sfn_client=sfn or _FakeSfn(),
        sts_client=sts or _FakeSts(),
        region="us-east-1",
        now=now,
    )


# --- build -------------------------------------------------------------------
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


# --- nombres -----------------------------------------------------------------
def test_campaign_id_con_fecha_y_hora():
    script = _load_script()

    ident = script.campaign_id("persistencia", now=datetime(2026, 11, 27, 21, 30))

    assert ident == "persistencia-20261127-2130"


def test_campaign_id_rechaza_caracteres_y_largo():
    script = _load_script()

    with pytest.raises(script.CampaignError, match="minusculas"):
        script.campaign_id("Persistencia")
    with pytest.raises(script.CampaignError, match="supera"):
        script.campaign_id("x" * 27, now=datetime(2026, 11, 27, 21, 30))


def test_job_name_valida_el_largo():
    script = _load_script()

    name = script.job_name("persistencia-20261127-2130", "pm25-plc2")

    assert name == "sinca-persistencia-20261127-2130-pm25-plc2"
    with pytest.raises(script.CampaignError, match="63"):
        script.job_name("c" * 40, "x" * 30)


# --- start -------------------------------------------------------------------
def test_start_escribe_campana_y_lanza(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", _sinca("Padre Las Casas II", "2024-09-01", days=3))
    sfn = _FakeSfn()
    sts = _FakeSts()

    result = _start(
        script, _spec(tmp_path), store, datetime(2026, 11, 27, 21, 30), sfn, sts
    )

    campana = "persistencia-20261127-2130"
    assert result["campana"] == campana
    assert result["state_machine"].endswith(":stateMachine:sinca-campaign")
    assert result["ejecucion"].endswith(f":execution:sinca-campaign:{campana}")

    doc = store.read_json(f"training/{campana}/campaign.json")
    assert doc["campana"] == campana
    assert doc["image_tag"] == "abc123def456"
    assert doc["modelo"] == "persistencia"
    assert doc["series"] == "todas"
    assert doc["validated"]["pm25-plc2"] == {
        "ultimo": pd.Timestamp("2024-09-03 23:00", tz=TZ).isoformat(),
        "filas": 72,
    }
    assert doc["validated"]["pm10-plc2"]["filas"] == 72
    assert doc["validated"]["pm25-nie"] == {"ultimo": None, "filas": 0}

    table = store.read_parquet(f"training/{campana}/partition.parquet")
    assert len(table) == 75

    execution = sfn.calls[0]
    assert execution["name"] == campana
    payload = json.loads(execution["input"])
    assert payload["campana"] == campana
    assert payload["image_tag"] == "abc123def456"
    assert len(payload["corridas"]) == 6
    assert payload["corridas"][0] == {
        "run": "pm25-plc2",
        "instancia": "ml.m5.large",
        "spot": False,
        "max_runtime_s": 1800,
    }


def test_start_rechaza_prefijo_existente(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    campana = "persistencia-20261127-2130"
    store.write_json(f"training/{campana}/campaign.json", {"campana": campana})
    sfn = _FakeSfn()

    with pytest.raises(script.CampaignError, match="ya existe"):
        _start(
            script, _spec(tmp_path), store, datetime(2026, 11, 27, 21, 30), sfn
        )

    assert sfn.calls == []


def test_start_expande_las_corridas_explicitas(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    spec = _spec(
        tmp_path,
        name="fallo",
        corridas=[
            {"run": "pm25-plc2", "modelo": "persistencia"},
            {"run": "pm10-plc2", "modelo": "inexistente"},
        ],
    )
    sfn = _FakeSfn()

    result = _start(
        script, spec, store, datetime(2026, 11, 27, 21, 31), sfn
    )

    assert [item["run"] for item in result["corridas"]] == ["pm25-plc2", "pm10-plc2"]
    doc = store.read_json(f"training/{result['campana']}/campaign.json")
    assert doc["corridas"][1]["modelo"] == "inexistente"
    assert len(json.loads(sfn.calls[0]["input"])["corridas"]) == 2


def test_start_falla_si_la_spec_no_tiene_nombre(tmp_path):
    script = _load_script()
    path = tmp_path / "sin-nombre.json"
    path.write_text(json.dumps({"modelo": "persistencia"}), encoding="utf-8")

    with pytest.raises(script.CampaignError, match="nombre"):
        script.load_spec(path)


# --- Multiserie (Tramo 5) ----------------------------------------------------
def test_start_multiserie_lanza_una_corrida_y_foto_por_serie(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", _sinca("Padre Las Casas II", "2024-09-01", days=2))
    spec = _spec(
        tmp_path,
        name="dmd-sin-pesos",
        modelo="dmd",
        params={"pesos": False, "seed": 0, "n_boot": 0, "boot_seed": 0},
        series="zona",
        instancia="ml.m5.2xlarge",
    )
    sfn = _FakeSfn()

    result = _start(
        script, spec, store, datetime(2026, 11, 29, 10, 0), sfn
    )

    assert [item["run"] for item in result["corridas"]] == ["zona"]
    doc = store.read_json(f"training/{result['campana']}/campaign.json")
    assert doc["series"] == "zona" and doc["modelo"] == "dmd"
    assert set(doc["validated"]) == set(ALL_SERIES)
    assert doc["validated"]["pm25-plc2"] == {
        "ultimo": pd.Timestamp("2024-09-02 23:00", tz=TZ).isoformat(),
        "filas": 48,
    }
    assert doc["validated"]["pm10-enc"] == {"ultimo": None, "filas": 0}
    payload = json.loads(sfn.calls[0]["input"])
    assert [item["run"] for item in payload["corridas"]] == ["zona"]


def test_specs_dmd_entradas_validan_con_campaign():
    """Las 6 campañas de D38: nombre corto (D18), params, runtime del 3c.2."""
    script = _load_script()
    esperadas = {
        "dmd-base-sin-pesos": ([], False),
        "dmd-meteo-sin-pesos": (["meteo"], False),
        "dmd-meteo-con-pesos": (["meteo"], True),
        "dmd-cal-sin-pesos": (["calendario"], False),
        "dmd-cal-con-pesos": (["calendario"], True),
        "dmd-meteo-cal-sin-pesos": (["meteo", "calendario"], False),
    }
    for nombre, (entradas, pesos) in esperadas.items():
        spec = script.load_spec(ROOT / "campaigns" / f"{nombre}.json")

        assert spec["nombre"] == nombre and len(nombre) <= 26
        assert spec["modelo"] == "dmd_entradas" and spec["series"] == "zona"
        assert spec["params"] == {
            "entradas": entradas,
            "pesos": pesos,
            "seed": 0,
            "n_boot": 100,
            "boot_seed": 0,
        }
        assert spec["instancia"] == "ml.m5.2xlarge" and spec["spot"] is False
        assert spec["max_runtime_s"] == 9000
        # El id con fecha cabe en 40 (D18) y la corrida es la de `zona`.
        assert len(script.campaign_id(nombre, now=datetime(2026, 12, 1, 0, 0))) <= 40
        assert [item["run"] for item in script.spec_corridas(spec)] == ["zona"]


def test_specs_dmd_son_multiserie():
    for nombre, pesos in (("dmd-sin-pesos", False), ("dmd-con-pesos", True)):
        doc = json.loads((ROOT / "campaigns" / f"{nombre}.json").read_text("utf-8"))

        assert doc["nombre"] == nombre
        assert doc["modelo"] == "dmd" and doc["series"] == "zona"
        assert doc["params"] == {
            "pesos": pesos,
            "seed": 0,
            "n_boot": 100,
            "boot_seed": 0,
        }
        assert doc["instancia"] == "ml.m5.2xlarge" and doc["spot"] is False
        assert doc["max_runtime_s"] == 1200



# --- status ------------------------------------------------------------------
def _campaign_doc(campana: str, runs: list[str]) -> dict:
    return {"campana": campana, "modelo": "persistencia", "series": runs}


def test_status_lista_la_ejecucion_y_los_jobs(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    campana = "persistencia-20261127-2130"
    store.write_json(
        f"training/{campana}/campaign.json",
        _campaign_doc(campana, ["pm25-plc2", "pm10-plc2"]),
    )
    sfn = _FakeSfn(estado="RUNNING")
    sagemaker = _FakeSagemaker(
        {
            f"sinca-{campana}-pm25-plc2": "Completed",
            f"sinca-{campana}-pm10-plc2": "InProgress",
        }
    )

    result = script.status(
        campana,
        store=store,
        sfn_client=sfn,
        sagemaker_client=sagemaker,
        sts_client=_FakeSts(),
        region="us-east-1",
    )

    assert result["estado"] == "RUNNING"
    assert [item["estado"] for item in result["corridas"]] == [
        "Completed",
        "InProgress",
    ]
    assert sfn.calls[0]["executionArn"].endswith(
        f":execution:sinca-campaign:{campana}"
    )


def test_status_marca_no_iniciado_si_el_job_no_existe(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    campana = "fallo-20261127-2131"
    store.write_json(
        f"training/{campana}/campaign.json",
        _campaign_doc(campana, ["pm25-plc2", "pm10-plc2"]),
    )
    sagemaker = _FakeSagemaker(
        {f"sinca-{campana}-pm25-plc2": "Completed"},
        faltantes={f"sinca-{campana}-pm10-plc2"},
    )

    result = script.status(
        campana,
        store=store,
        sfn_client=_FakeSfn(),
        sagemaker_client=sagemaker,
        sts_client=_FakeSts(),
        region="us-east-1",
    )

    assert result["corridas"][1]["estado"] == "no_iniciado"


def test_status_sin_campaign_json_falla(tmp_path):
    script = _load_script()

    with pytest.raises(script.CampaignError, match="campaign.json"):
        script.status(
            "no-existe-20261127-2130",
            store=Store(str(tmp_path / "data")),
            sfn_client=_FakeSfn(),
            sagemaker_client=_FakeSagemaker(),
            sts_client=_FakeSts(),
            region="us-east-1",
        )


# --- descartar ---------------------------------------------------------------
CAMPANA = "persistencia-20261127-2130"
NOW = datetime(2026, 11, 28, 12, 0, 0)


def _con_campana(tmp_path: Path, campana: str = CAMPANA) -> Store:
    store = Store(str(tmp_path / "data"))
    store.write_json(
        f"training/{campana}/campaign.json",
        _campaign_doc(campana, ["pm25-plc2", "pm10-plc2"]),
    )
    return store


def test_descartar_un_run_escribe_desde_cero(tmp_path):
    script = _load_script()
    store = _con_campana(tmp_path)
    antes = store.get(f"training/{CAMPANA}/campaign.json")

    result = script.descartar(
        CAMPANA, "timeout", run="pm25-plc2", store=store, now=NOW
    )

    assert result["run"] == "pm25-plc2"
    doc = store.read_json(f"training/{CAMPANA}/descartes.json")
    assert doc == {
        "campana": None,
        "runs": {"pm25-plc2": {"motivo": "timeout", "fecha": "2026-11-28T12:00:00"}},
    }
    assert store.get(f"training/{CAMPANA}/campaign.json") == antes


def test_descartar_la_campana(tmp_path):
    script = _load_script()
    store = _con_campana(tmp_path)
    antes = store.get(f"training/{CAMPANA}/campaign.json")

    script.descartar(CAMPANA, "MaxRuntimeExceeded", store=store, now=NOW)

    doc = store.read_json(f"training/{CAMPANA}/descartes.json")
    assert doc == {
        "campana": {
            "motivo": "MaxRuntimeExceeded",
            "fecha": "2026-11-28T12:00:00",
        },
        "runs": {},
    }
    assert store.get(f"training/{CAMPANA}/campaign.json") == antes


def test_descartar_suma_sin_perder_items_previos(tmp_path):
    script = _load_script()
    store = _con_campana(tmp_path)

    script.descartar(CAMPANA, "timeout", run="pm25-plc2", store=store, now=NOW)
    script.descartar(CAMPANA, "sin datos", run="pm10-plc2", store=store, now=NOW)

    doc = store.read_json(f"training/{CAMPANA}/descartes.json")
    assert set(doc["runs"]) == {"pm25-plc2", "pm10-plc2"}
    assert doc["runs"]["pm25-plc2"]["motivo"] == "timeout"


def test_descartar_ya_descartado_no_pisa_el_motivo(tmp_path):
    script = _load_script()
    store = _con_campana(tmp_path)
    script.descartar(CAMPANA, "timeout", run="pm25-plc2", store=store, now=NOW)

    with pytest.raises(script.CampaignError, match="ya esta descartado"):
        script.descartar(
            CAMPANA, "otro motivo", run="pm25-plc2", store=store, now=NOW
        )

    doc = store.read_json(f"training/{CAMPANA}/descartes.json")
    assert doc["runs"]["pm25-plc2"]["motivo"] == "timeout"


def test_descartar_run_inexistente_no_escribe(tmp_path):
    script = _load_script()
    store = _con_campana(tmp_path)

    with pytest.raises(script.CampaignError, match="no esta en la campana"):
        script.descartar(CAMPANA, "timeout", run="pm25-nie", store=store, now=NOW)

    assert store.get(f"training/{CAMPANA}/descartes.json") is None


def test_descartar_sin_campaign_json_falla(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))

    with pytest.raises(script.CampaignError, match="campaign.json"):
        script.descartar("no-existe-20261127-2130", "timeout", store=store, now=NOW)


def _con_multiserie(tmp_path: Path, campana: str = "dmd-20261129-1000") -> Store:
    store = Store(str(tmp_path / "data"))
    store.write_json(
        f"training/{campana}/campaign.json",
        {"campana": campana, "modelo": "dmd", "params": {}, "series": "zona"},
    )
    return store


def test_descartar_un_run_de_multiserie_falla(tmp_path):
    script = _load_script()
    campana = "dmd-20261129-1000"
    store = _con_multiserie(tmp_path, campana)

    with pytest.raises(script.CampaignError, match="multiserie"):
        script.descartar(campana, "timeout", run="pm25-enc", store=store, now=NOW)

    assert store.get(f"training/{campana}/descartes.json") is None


def test_descartar_la_campana_multiserie_entera(tmp_path):
    script = _load_script()
    campana = "dmd-20261129-1000"
    store = _con_multiserie(tmp_path, campana)

    script.descartar(campana, "timeout", store=store, now=NOW)

    doc = store.read_json(f"training/{campana}/descartes.json")
    assert doc["campana"]["motivo"] == "timeout"
    assert doc["runs"] == {}


def test_cli_descartar_exige_motivo():
    script = _load_script()

    with pytest.raises(SystemExit):
        script.main(["descartar", CAMPANA])


def test_cli_descartar_imprime_el_item_y_recuerda_import_run(
    monkeypatch, capsys
):
    script = _load_script()
    llamadas = []

    def fake(campana, motivo, run=None):
        llamadas.append((campana, motivo, run))
        return {
            "campana": campana,
            "run": run,
            "motivo": motivo,
            "fecha": "2026-11-28T12:00:00",
        }

    monkeypatch.setattr(script, "descartar", fake)

    code = script.main(
        ["descartar", CAMPANA, "--run", "pm25-plc2", "--motivo", "timeout"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert llamadas == [(CAMPANA, "timeout", "pm25-plc2")]
    assert f"run pm25-plc2 de {CAMPANA}" in out
    assert "timeout" in out
    assert f"import_run.py {CAMPANA}" in out

