"""Tests del backend S3 del Store (design 3), con un cliente stub (sin moto)."""
from __future__ import annotations

import io

import pandas as pd

import sinca.ingest.store as store_mod
from sinca.ingest.store import Store


class StubS3:
    """Cliente S3 falso: objetos en memoria y llamadas registradas."""

    def __init__(self, objects=None):
        self.objects = dict(objects or {})
        self.calls: list[tuple] = []

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        self.calls.append(("list", Bucket, Prefix, ContinuationToken))
        keys = [key for key in self.objects if key.startswith(Prefix)]
        return {"Contents": [{"Key": key} for key in sorted(keys)], "IsTruncated": False}

    def get_object(self, Bucket, Key):
        self.calls.append(("get", Bucket, Key))
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body):
        self.calls.append(("put", Bucket, Key, Body))
        self.objects[Key] = bytes(Body)


class PagedS3:
    def __init__(self):
        self.tokens: list[str | None] = []

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        self.tokens.append(ContinuationToken)
        if ContinuationToken is None:
            return {
                "Contents": [{"Key": "raw/b.parquet"}],
                "IsTruncated": True,
                "NextContinuationToken": "pagina-2",
            }
        return {"Contents": [{"Key": "raw/a.parquet"}], "IsTruncated": False}


def test_s3_get_clave_inexistente_no_llama_get_object():
    stub = StubS3()
    store = Store("s3://sinca-data", client=stub)

    assert store.get("raw/sinca/estacion=nielol/year=2024/month=11/data.parquet") is None
    assert all(call[0] != "get" for call in stub.calls)
    assert store.read_parquet("raw/sinca/estacion=nielol/year=2024/month=11/data.parquet").empty


def test_s3_get_exige_clave_exacta():
    stub = StubS3({"raw/x.parquet.bak": b"otro"})
    store = Store("s3://sinca-data", client=stub)

    assert store.get("raw/x.parquet") is None


def test_s3_get_clave_existente_devuelve_bytes():
    stub = StubS3({"raw/x.parquet": b"hola"})
    store = Store("s3://sinca-data", client=stub)

    assert store.get("raw/x.parquet") == b"hola"
    assert ("get", "sinca-data", "raw/x.parquet") in stub.calls


def test_s3_put_escribe_el_objeto():
    stub = StubS3()
    store = Store("s3://sinca-data/", client=stub)

    store.put("validated/x.parquet", b"datos")

    assert store.bucket == "sinca-data"
    assert stub.objects["validated/x.parquet"] == b"datos"


def test_s3_list_pagina():
    stub = PagedS3()
    store = Store("s3://sinca-data", client=stub)

    keys = store.list("raw/")

    assert keys == ["raw/a.parquet", "raw/b.parquet"]
    assert stub.tokens == [None, "pagina-2"]


def test_destino_sin_esquema_no_crea_cliente(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("no debe crear cliente S3")

    monkeypatch.setattr(store_mod.boto3, "client", boom)
    store = Store(str(tmp_path))

    store.put("raw/x.txt", b"hola")

    assert store.get("raw/x.txt") == b"hola"
    assert store.bucket is None


def test_s3_parquet_ida_y_vuelta():
    stub = StubS3()
    store = Store("s3://sinca-data", client=stub)
    df = pd.DataFrame({"a": [1.0, 2.0]})

    store.write_parquet("validated/x.parquet", df)

    assert store.read_parquet("validated/x.parquet")["a"].tolist() == [1.0, 2.0]
