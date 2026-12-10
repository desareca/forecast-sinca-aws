"""Tests de `scripts/campaign.py` (sin docker, git ni AWS reales)."""
from __future__ import annotations

import base64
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
        machine = kwargs["stateMachineArn"].split(":stateMachine:")[-1]
        arn = (
            "arn:aws:states:us-east-1:123456789012"
            f":execution:{machine}:{kwargs['name']}"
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
    def __init__(self, estados=None, faltantes=(), detalles=None):
        self.estados = dict(estados or {})
        self.faltantes = set(faltantes)
        self.detalles = dict(detalles or {})
        self.calls = []

    def describe_training_job(self, TrainingJobName):
        self.calls.append(TrainingJobName)
        if TrainingJobName in self.faltantes:
            raise _AwsError()
        info = {"TrainingJobStatus": self.estados.get(TrainingJobName, "InProgress")}
        info.update(self.detalles.get(TrainingJobName, {}))
        return info


class _FakeEcr:
    def __init__(
        self,
        clave="s3cr3t",
        registro="https://123456789012.dkr.ecr.us-east-1.amazonaws.com",
        error=None,
    ):
        self.clave = clave
        self.registro = registro
        self.error = error
        self.calls = 0

    def get_authorization_token(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        token = base64.b64encode(f"AWS:{self.clave}".encode()).decode()
        return {
            "authorizationData": [
                {"authorizationToken": token, "proxyEndpoint": self.registro}
            ]
        }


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


def test_push_imprime_el_script_y_el_sha(capsys):
    script = _load_script()

    comando = script.push_command("abc123def456")

    assert comando == "pwsh -File scripts/push_image.ps1 abc123def456"


def test_build_imprime_el_push_nuevo(monkeypatch, capsys):
    script = _load_script()
    monkeypatch.setattr(script, "build", lambda: "abc123def456")

    code = script.main(["build"])

    out = capsys.readouterr().out
    assert code == 0
    assert "push_image.ps1 abc123def456" in out
    for prohibido in ("desareca_dev", "terraform", "password"):
        assert prohibido not in out


# --- ecr-login (design 14) ---------------------------------------------------
def test_push_image_no_expone_la_contrasena():
    texto = (ROOT / "scripts" / "push_image.ps1").read_text(encoding="utf-8")
    lineas = texto.splitlines()

    pipe = [linea for linea in lineas if "ecr-login --password" in linea]
    assert len(pipe) == 1
    assert "ecr-login --password |" in pipe[0]
    assert "docker login" in pipe[0] and "--password-stdin" in pipe[0]
    assert not pipe[0].lstrip().startswith("$")
    for prohibido in (
        "Write-Host",
        "Write-Output",
        "Tee-Object",
        "Out-File",
        "Start-Transcript",
        "Set-PSDebug",
    ):
        assert prohibido not in texto
    assert " -p " not in texto
    for linea in lineas:
        if "docker login" in linea:
            hacia_docker = linea.split("docker login", 1)[1]
            assert "--password " not in hacia_docker.replace("--password-stdin", "")


def test_ecr_login_imprime_registro_y_contrasena(monkeypatch, capsys, tmp_path):
    script = _load_script()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(script, "client", lambda *args, **kwargs: _FakeEcr())

    code = script.main(["ecr-login", "--password"])
    out, err = capsys.readouterr()
    assert code == 0 and out == "s3cr3t\n" and err == ""

    code = script.main(["ecr-login", "--registro"])
    out, err = capsys.readouterr()
    assert code == 0
    assert out == "123456789012.dkr.ecr.us-east-1.amazonaws.com\n" and err == ""
    assert list(tmp_path.iterdir()) == []


def test_ecr_login_sin_flag_falla_sin_token(monkeypatch, capsys):
    script = _load_script()
    monkeypatch.setattr(script, "client", lambda *args, **kwargs: _FakeEcr())

    with pytest.raises(SystemExit):
        script.main(["ecr-login"])

    out = capsys.readouterr()
    assert "s3cr3t" not in out.out + out.err


def test_ecr_login_error_no_filtra_el_token(monkeypatch, capsys):
    script = _load_script()
    raro = _FakeEcr(error=RuntimeError("s3cr3t"))
    monkeypatch.setattr(script, "client", lambda *args, **kwargs: raro)

    code = script.main(["ecr-login", "--password"])

    out = capsys.readouterr()
    assert code == 1
    assert "s3cr3t" not in out.out + out.err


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


def test_specs_dmd_ampliado_validan_con_campaign():
    """Las 2 campanas del espacio ampliado (design 9): nombre y runtime del smoke."""
    script = _load_script()
    esperadas = {
        "dmda-meteo-sin-pesos": ["meteo"],
        "dmda-meteo-cal-sin-pesos": ["meteo", "calendario"],
    }
    for nombre, entradas in esperadas.items():
        spec = script.load_spec(ROOT / "campaigns" / f"{nombre}.json")

        assert spec["nombre"] == nombre and len(nombre) <= 26
        assert spec["modelo"] == "dmd_entradas" and spec["series"] == "zona"
        assert spec["params"] == {
            "entradas": entradas,
            "pesos": False,
            "seed": 0,
            "n_boot": 100,
            "boot_seed": 0,
            "espacio": "ampliado",
        }
        assert spec["instancia"] == "ml.m5.2xlarge" and spec["spot"] is False
        assert spec["max_runtime_s"] == 7800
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



# --- lote --------------------------------------------------------------------
def _lote(script, specs, store, now, sfn=None, sts=None, **kwargs):
    return script.lote(
        specs,
        "abc123def456",
        store=store,
        sfn_client=sfn or _FakeSfn(),
        sts_client=sts or _FakeSts(),
        region="us-east-1",
        now=now,
        **kwargs,
    )


class _FakeSfnLote(_FakeSfn):
    def __init__(self, estado="RUNNING", existentes=()):
        super().__init__(estado=estado)
        self.existentes = set(existentes)

    def describe_execution(self, **kwargs):
        self.calls.append(kwargs)
        arn = kwargs["executionArn"]
        if ":execution:sinca-campaign:" in arn:
            campana = arn.rsplit(":execution:sinca-campaign:", 1)[-1]
            if campana not in self.existentes:
                raise _AwsError("ExecutionDoesNotExist")
        return {"status": self.estado}


def test_lote_de_tres_sube_todo_y_lanza_sin_esperar(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", _sinca("Padre Las Casas II", "2024-09-01", days=2))
    specs = [
        _spec(tmp_path, name="lote-a", series=["pm25-plc2"]),
        _spec(tmp_path, name="lote-b", series=["pm10-plc2"]),
        _spec(tmp_path, name="lote-c", series=["pm25-plc2"]),
    ]
    sfn = _FakeSfn()

    result = _lote(script, specs, store, datetime(2026, 11, 27, 21, 30), sfn)

    lote_id = "lote-20261127-2130"
    campanas = [
        "lote-a-20261127-2130",
        "lote-b-20261127-2130",
        "lote-c-20261127-2130",
    ]
    assert result["lote"] == lote_id
    assert result["state_machine"].endswith(":stateMachine:sinca-lote")
    assert result["ejecucion"].endswith(f":execution:sinca-lote:{lote_id}")
    assert result["concurrencia"] == 1
    assert [item["campana"] for item in result["campanas"]] == campanas

    # Sin esperar: una sola llamada, la de la madre.
    assert len(sfn.calls) == 1
    execution = sfn.calls[0]
    assert execution["name"] == lote_id
    payload = json.loads(execution["input"])
    assert payload["lote"] == lote_id
    assert payload["concurrencia"] == 1
    assert [item["campana"] for item in payload["campanas"]] == campanas
    assert payload["campanas"][0]["image_tag"] == "abc123def456"
    assert [item["run"] for item in payload["campanas"][0]["corridas"]] == ["pm25-plc2"]

    for campana in campanas:
        doc = store.read_json(f"training/{campana}/campaign.json")
        assert doc["campana"] == campana
        assert store.get(f"training/{campana}/partition.parquet") is not None
    lote_doc = store.read_json(f"lotes/{lote_id}/lote.json")
    assert lote_doc["lote"] == lote_id
    assert lote_doc["concurrencia"] == 1
    assert lote_doc["image_tag"] == "abc123def456"
    assert [item["campana"] for item in lote_doc["campanas"]] == campanas
    assert len(store.list(f"lotes/{lote_id}/")) == 1


def test_lote_con_nombre_repetido_no_sube_nada(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    primera = _spec(tmp_path, name="repetida", series=["pm25-plc2"])
    segunda = tmp_path / "repetida-2.json"
    segunda.write_text(primera.read_text(encoding="utf-8"), encoding="utf-8")
    sfn = _FakeSfn()

    with pytest.raises(script.CampaignError, match="repetidos"):
        _lote(
            script,
            [primera, segunda],
            store,
            datetime(2026, 11, 27, 21, 30),
            sfn,
        )

    assert store.list("training/") == []
    assert store.list("lotes/") == []
    assert sfn.calls == []


def test_lote_con_spec_invalida_no_sube_nada(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    valida = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])
    invalida = _spec(tmp_path, name="Lote-B", series=["pm10-plc2"])
    sfn = _FakeSfn()

    with pytest.raises(script.CampaignError, match="minusculas"):
        _lote(
            script,
            [valida, invalida],
            store,
            datetime(2026, 11, 27, 21, 30),
            sfn,
        )

    assert store.list("training/") == []
    assert sfn.calls == []


def test_lote_rechaza_concurrencia_invalida(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    spec = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])

    with pytest.raises(script.CampaignError, match="entero"):
        _lote(script, [spec], store, datetime(2026, 11, 27, 21, 30), concurrencia="2")
    with pytest.raises(script.CampaignError, match="1 o mas"):
        _lote(script, [spec], store, datetime(2026, 11, 27, 21, 30), concurrencia=0)


def test_lote_repetido_falla_sin_preparar(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    lote_id = "lote-20261127-2130"
    store.write_json(f"lotes/{lote_id}/lote.json", {"lote": lote_id})
    spec = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])
    sfn = _FakeSfn()

    with pytest.raises(script.CampaignError, match="ya existe"):
        _lote(script, [spec], store, datetime(2026, 11, 27, 21, 30), sfn)

    assert store.list("training/") == []
    assert sfn.calls == []


class _FakeSfnGuardia:
    """`start_execution` y `describe_execution` de `sinca-lote` por id."""

    def __init__(self, estados=None, errores=None):
        self.estados = dict(estados or {})
        self.errores = dict(errores or {})
        self.calls = []

    def start_execution(self, **kwargs):
        self.calls.append(kwargs)
        return {"executionArn": kwargs["stateMachineArn"].replace(
            ":stateMachine:", ":execution:"
        ) + f":{kwargs['name']}"}

    def describe_execution(self, **kwargs):
        self.calls.append(kwargs)
        lote_id = kwargs["executionArn"].rsplit(":execution:sinca-lote:", 1)[-1]
        if lote_id in self.errores:
            raise _AwsError(self.errores[lote_id])
        return {"status": self.estados.get(lote_id, "RUNNING")}

    def inicios(self):
        return [call for call in self.calls if "stateMachineArn" in call]


def _con_lote(store, lote_id: str, resumen: bool = False) -> None:
    store.write_json(f"lotes/{lote_id}/lote.json", {"lote": lote_id})
    if resumen:
        store.write_json(f"lotes/{lote_id}/resumen.json", {"lote": lote_id})


def _en_curso(script, store, sfn):
    return script.lotes_en_curso(
        store=store,
        sfn_client=sfn,
        sts_client=_FakeSts(),
        region="us-east-1",
    )


# --- guardia contra lotes simultaneos (D54) ----------------------------------
def test_lotes_en_curso_sin_lotes_no_consulta(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    sfn = _FakeSfnGuardia()

    assert _en_curso(script, store, sfn) == []
    assert sfn.calls == []


def test_lotes_en_curso_ignora_los_que_tienen_resumen(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _con_lote(store, "lote-anterior-20261204-2351", resumen=True)
    sfn = _FakeSfnGuardia({"lote-anterior-20261204-2351": "RUNNING"})

    assert _en_curso(script, store, sfn) == []
    assert sfn.calls == []


def test_lotes_en_curso_devuelve_los_running(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _con_lote(store, "lote-a-20261210-0900")
    _con_lote(store, "lote-b-20261210-1000")
    sfn = _FakeSfnGuardia(
        {
            "lote-a-20261210-0900": "RUNNING",
            "lote-b-20261210-1000": "SUCCEEDED",
        }
    )

    assert _en_curso(script, store, sfn) == ["lote-a-20261210-0900"]


def test_lotes_en_curso_terminados_no_bloquean(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _con_lote(store, "lote-fallido-20261210-0900")
    _con_lote(store, "lote-abortado-20261210-1000")
    sfn = _FakeSfnGuardia(
        {
            "lote-fallido-20261210-0900": "FAILED",
            "lote-abortado-20261210-1000": "ABORTED",
        }
    )

    assert _en_curso(script, store, sfn) == []


def test_lotes_en_curso_sin_ejecucion_no_bloquea(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _con_lote(store, "lote-sin-iniciar-20261210-0900")
    sfn = _FakeSfnGuardia(
        errores={"lote-sin-iniciar-20261210-0900": "ExecutionDoesNotExist"}
    )

    assert _en_curso(script, store, sfn) == []


def test_lotes_en_curso_error_de_consulta_bloquea(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _con_lote(store, "lote-a-20261210-0900")
    sfn = _FakeSfnGuardia(errores={"lote-a-20261210-0900": "AccessDenied"})

    with pytest.raises(script.CampaignError, match="AccessDenied"):
        _en_curso(script, store, sfn)


def test_lote_con_otro_running_no_sube_nada(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    viejo = "lote-viejo-20261210-0900"
    _con_lote(store, viejo)
    sfn = _FakeSfnGuardia({viejo: "RUNNING"})
    spec = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])

    with pytest.raises(script.CampaignError, match=viejo):
        _lote(script, [spec], store, datetime(2026, 12, 10, 10, 0), sfn)

    assert store.list("training/") == []
    assert sfn.inicios() == []


def test_lote_con_forzar_lanza_encima(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", _sinca("Padre Las Casas II", "2024-09-01", days=1))
    viejo = "lote-viejo-20261210-0900"
    _con_lote(store, viejo)
    sfn = _FakeSfnGuardia({viejo: "RUNNING"})
    spec = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])

    result = _lote(
        script, [spec], store, datetime(2026, 12, 10, 10, 0), sfn, forzar=True
    )

    assert result["lote"] == "lote-20261210-1000"
    assert len(sfn.inicios()) == 1


def test_lote_terminado_no_bloquea(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", _sinca("Padre Las Casas II", "2024-09-01", days=1))
    viejo = "lote-viejo-20261210-0900"
    _con_lote(store, viejo)
    sfn = _FakeSfnGuardia({viejo: "SUCCEEDED"})
    spec = _spec(tmp_path, name="lote-a", series=["pm25-plc2"])

    result = _lote(script, [spec], store, datetime(2026, 12, 10, 10, 0), sfn)

    assert result["lote"] == "lote-20261210-1000"
    assert len(sfn.inicios()) == 1


def test_lote_status_marca_en_espera_la_campana_en_cola(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    lote_id = "lote-20261127-2130"
    primera, segunda = "lote-a-20261127-2130", "lote-b-20261127-2130"
    corridas = [
        {"run": "pm25-plc2", "instancia": "ml.m5.large", "spot": False, "max_runtime_s": 1800},
        {"run": "pm10-plc2", "instancia": "ml.m5.large", "spot": False, "max_runtime_s": 1800},
    ]
    for campana, corrida in ((primera, corridas[0]), (segunda, corridas[1])):
        store.write_json(
            f"training/{campana}/campaign.json",
            _campaign_doc(campana, [corrida["run"]]),
        )
    store.write_json(
        f"lotes/{lote_id}/lote.json",
        {
            "lote": lote_id,
            "concurrencia": 1,
            "campanas": [
                {"campana": primera, "spec": "campaigns/lote-a.json", "corridas": [corridas[0]]},
                {"campana": segunda, "spec": "campaigns/lote-b.json", "corridas": [corridas[1]]},
            ],
        },
    )
    sfn = _FakeSfnLote(estado="RUNNING", existentes={primera})
    sagemaker = _FakeSagemaker({f"sinca-{primera}-pm25-plc2": "InProgress"})

    result = script.lote_status(
        lote_id,
        store=store,
        sfn_client=sfn,
        sagemaker_client=sagemaker,
        sts_client=_FakeSts(),
        region="us-east-1",
    )

    assert result["estado"] == "RUNNING"
    assert [item["campana"] for item in result["campanas"]] == [primera, segunda]
    assert result["campanas"][0]["estado"] == "RUNNING"
    assert result["campanas"][0]["corridas"][0]["estado"] == "InProgress"
    assert result["campanas"][1]["estado"] == "en_espera"
    assert result["campanas"][1]["corridas"][0]["estado"] == "no_iniciado"
    assert result["campanas"][1]["corridas"][0]["tiempo_s"] is None
    assert result["campanas"][1]["corridas"][0]["facturable_s"] is None
    assert result["resumen"] is None


def test_cli_lote_imprime_lote_campanas_y_ejecucion(monkeypatch, capsys):
    script = _load_script()

    def fake(specs, image_tag, concurrencia=1, nombre="lote", forzar=False):
        return {
            "lote": "lote-20261127-2130",
            "concurrencia": concurrencia,
            "ejecucion": "arn:aws:states:us-east-1:123456789012"
            ":execution:sinca-lote:lote-20261127-2130",
            "campanas": [
                {
                    "campana": "lote-a-20261127-2130",
                    "corridas": [{"run": "pm25-plc2"}],
                }
            ],
        }

    monkeypatch.setattr(script, "lote", fake)

    code = script.main(
        ["lote", "campaigns/lote-a.json", "--image-tag", "abc123def456"]
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "lote lote-20261127-2130" in out
    assert "concurrencia 1" in out
    assert "sinca-lote:lote-20261127-2130" in out
    assert "lote-a-20261127-2130: pm25-plc2" in out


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
    assert result["corridas"][1]["tiempo_s"] is None
    assert result["corridas"][1]["facturable_s"] is None


def test_status_incluye_tiempos_del_job_terminado(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    campana = "meteo-20261202-0015"
    store.write_json(
        f"training/{campana}/campaign.json",
        _campaign_doc(campana, ["pm25-plc2", "pm10-plc2"]),
    )
    terminado = f"sinca-{campana}-pm25-plc2"
    en_curso = f"sinca-{campana}-pm10-plc2"
    sagemaker = _FakeSagemaker(
        {terminado: "Completed", en_curso: "InProgress"},
        detalles={
            terminado: {"TrainingTimeInSeconds": 3600, "BillableTimeInSeconds": 3600},
            en_curso: {"TrainingTimeInSeconds": 120, "BillableTimeInSeconds": 120},
        },
    )

    result = script.status(
        campana,
        store=store,
        sfn_client=_FakeSfn(),
        sagemaker_client=sagemaker,
        sts_client=_FakeSts(),
        region="us-east-1",
    )

    assert result["corridas"][0]["tiempo_s"] == 3600
    assert result["corridas"][0]["facturable_s"] == 3600
    assert result["corridas"][1]["tiempo_s"] is None
    assert result["corridas"][1]["facturable_s"] is None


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

