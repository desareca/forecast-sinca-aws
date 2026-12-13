"""Koopman con hiperparametros (`koopman_hp`, D58-D60).

`torch` se importa dentro de las funciones, igual que `koopman`, para que
`config.py` registre el modelo sin cargar la dependencia. Estado de entrada: el
de `ae_dmd` (`dmdc.states_in`); el calendario entra solo por `B` y la meteo por
el encoder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import aedmd, dmd, dmdc, koopman, metrics

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

# Cortes de la corrida de 60 epocas (design 5).
CORTES: tuple[int, ...] = (15, 30, 45, 60)
# Factores de `w_lin_base` y parametrizaciones de `r` (design 1).
FACTORES_W_LIN: tuple[int, ...] = (1, 5, 20)
PARAMS_R: tuple[str, ...] = ("sigmoide", "exp")
# Epocas del AE beta 0 del precalentado (design 4).
E0_HP = 30
# Pasos de la perdida de prediccion y de los diagnosticos (design 5).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
# Ventanas de la prueba corta (design 12): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA_HP: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")
# Dimension del latente y de la parte fija V_r (design 2).
D_HP = 128
D_V = 64
# Los 6 combos: `w_lin_factor` x `param_r` (design 7).
COMBOS_HP: list[dict] = [
    {"w_lin_factor": factor, "param_r": param_r}
    for factor in FACTORES_W_LIN
    for param_r in PARAMS_R
]


def pesos_pred(real, umbrales) -> np.ndarray:
    """`w = 1 + max(0, y - umbral)` por fila, paso y serie (design 5)."""
    return metrics.weights(np.asarray(real, dtype=float), np.asarray(umbrales, dtype=float))


def perdida_pred(pred, objetivo, pesos, mascara):
    """`L_pred` ponderada: `sum(w e^2) / sum(w)` en las filas de la mascara.

    `pred` y `objetivo` son `(n, |K|, 6)`; `pesos` `(n, |K|, 6)`; `mascara`
    `(n,)` vale 1 en las filas evaluables.
    """
    import torch

    err = (pred - objetivo) ** 2
    peso = torch.as_tensor(np.asarray(pesos, dtype=float), dtype=err.dtype)
    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=err.dtype)
    w = peso * sel[:, None, None]
    return (w * err).sum() / w.sum().clamp(min=1e-12)


def perdida_lin(zhat, objetivo, mascara):
    """`num_lin`, `den_lin` y `lin = num_lin / den_lin` (design 5).

    `zhat` y `objetivo` son `(n, |K|, d)`. `num_lin` es la media sobre filas y
    K de `||zhat - objetivo||^2` y `den_lin` la de `||objetivo||^2`, solo en las
    filas con `mascara` = 1. El gradiente llega a `zhat` por el numerador y al
    objetivo por el numerador y el denominador.
    """
    import torch

    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=zhat.dtype)
    n = (sel.sum() * zhat.shape[1]).clamp(min=1.0)
    num = ((zhat - objetivo) ** 2).sum(dim=2)
    den = (objetivo**2).sum(dim=2)
    num_lin = (num * sel[:, None]).sum() / n
    den_lin = (den * sel[:, None]).sum() / n
    return num_lin, den_lin, num_lin / den_lin.clamp(min=1e-12)


# --- Red y estado aumentado (design 2) -----------------------------------------
# SVD de `pares.x0ᵀ` por ventana: la matriz `V` no cambia dentro del job.
_CACHE_V: dict = {}
# Cota inferior de `r` con `param_r = "exp"` (design 3).
R_MIN_HP = 1e-3
S_MAX_HP = float(np.log(0.999))


def _llave_v(pares) -> tuple:
    """Huella barata de los pares para el cache de `V` por ventana."""
    x0 = np.ascontiguousarray(np.asarray(pares.x0, dtype=float))
    digest = hashlib.blake2b(x0.tobytes(), digest_size=16).digest()
    return (x0.shape, digest)


def limpiar_cache_v() -> None:
    """Vacia el cache de `v_proyeccion` (tests y cambios de ventana)."""
    _CACHE_V.clear()


def v_proyeccion(pares, clave=None) -> np.ndarray:
    """`V_r` (984 x 64): las 64 primeras columnas `U` de la SVD de `pares.x0ᵀ`.

    Se calcula una vez por ventana y se guarda en un cache por job (design 2);
    `clave` es opcional (`None` usa la huella de los pares). Falla si el rango
    es menor que 64: el job no puede seguir (caso 2).
    """
    llave = _llave_v(pares) if clave is None else clave
    if llave in _CACHE_V:
        return _CACHE_V[llave]
    x0 = np.asarray(pares.x0, dtype=float)
    if x0.ndim != 2 or x0.shape[0] == 0:
        raise ValueError("v_proyeccion: sin pares")
    u, s, _vt = np.linalg.svd(x0.T, full_matrices=False)
    if s.size:
        tol = float(s[0]) * max(x0.shape) * np.finfo(float).eps
        rango = int((s > tol).sum())
    else:
        rango = 0
    if rango < D_V:
        raise ValueError(f"v_proyeccion: rango {rango} < {D_V} (sin pares suficientes)")
    v = np.ascontiguousarray(u[:, :D_V])
    _CACHE_V[llave] = v
    return v


def build_net_hp(
    decoder: str = "mlp",
    h: int = 144,
    m: int = 24,
    d: int = D_HP,
    aumentado: bool = False,
    V=None,
):
    """Red `NetHP` (design 2): encoder MLP, decoder MLP o lineal sin bias.

    `encode` va de `(n, 6h + 5m)` a `(n, d)`; sin aumentado `z = enc(x)` y con
    aumentado `z = [V_rᵀx ; enc(x)]` (`V` es un buffer fijo de 984 x 64, fuera
    de los parametros). `decode` va de `(n, d)` a `(n, 6h)`.
    """
    import torch
    from torch import nn

    h, m, d = int(h), int(m), int(d)
    dim = SERIES_MP * h + SERIES_METEO * m
    d_enc = d - D_V if aumentado else d
    if d_enc <= 0:
        raise ValueError(f"build_net_hp: d={d} no alcanza para el estado aumentado")
    if decoder not in ("mlp", "lineal"):
        raise ValueError(f"decoder desconocido: {decoder}")
    if aumentado and V is None:
        raise ValueError("build_net_hp: el estado aumentado requiere V")

    class NetHP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h, self.m = h, m
            self.d, self.d_enc = d, d_enc
            self.kind = decoder
            self.aumentado = bool(aumentado)
            self.enc = nn.Sequential(
                nn.Linear(dim, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, d_enc),
            )
            if decoder == "mlp":
                self.dec = nn.Sequential(
                    nn.Linear(d, 256),
                    nn.ReLU(),
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Linear(512, SERIES_MP * h),
                )
            else:
                self.dec = nn.Linear(d, SERIES_MP * h, bias=False)
            if aumentado:
                self.register_buffer(
                    "V",
                    torch.tensor(np.asarray(V, dtype=float), dtype=torch.float32),
                )

        def encode(self, x):
            z = self.enc(x)
            if not self.aumentado:
                return z
            return torch.cat([x @ self.V, z], dim=1)

        def decode(self, z):
            return self.dec(z)

    return NetHP()


# --- Dinamica `P M P^-1` (design 3) --------------------------------------------
class DinamicaHP:
    """`A = P M P⁻¹` con `M` modal entrenable y `P` de `iniciar_modal` (design 3).

    `M` son bloques 2x2 `r R(theta)` y 1x1 `r`; `r` sale de `sigma(p)` o de
    `1 - e^s` con `s <= ln 0.999`. `P` es un parametro con estado aumentado y un
    buffer fijo sin el. `matriz()` trabaja en float64 (un solo `inv` por lote);
    `rollout` castea `A` al dtype del latente.
    """

    def __init__(
        self,
        d: int,
        n2: int | None = None,
        n1: int | None = None,
        param_r: str = "sigmoide",
        con_aumentado: bool = False,
        P_init=None,
        B_init=None,
        r_init=None,
        theta_init=None,
    ) -> None:
        import torch
        from torch import nn

        from ..features.build import CALENDARIO_COLS

        if param_r not in PARAMS_R:
            raise ValueError(f"param_r desconocido: {param_r}")
        if n2 is None and n1 is None:
            n2, n1 = d // 2, d % 2
        d, n2, n1 = int(d), int(n2), int(n1)
        if 2 * n2 + n1 != d:
            raise ValueError(f"DinamicaHP: 2*{n2} + {n1} != {d}")
        self.d, self.n2, self.n1 = d, n2, n1
        self.param_r = param_r
        self.con_aumentado = bool(con_aumentado)

        r = np.full(n2 + n1, 0.9) if r_init is None else np.asarray(r_init, dtype=float)
        if param_r == "sigmoide":
            self.p = nn.Parameter(torch.tensor(_logit(r), dtype=torch.float32))
            self.s = None
        else:
            self.p = None
            self.s = nn.Parameter(
                torch.tensor(np.log(np.clip(1.0 - r, R_MIN_HP, 1.0)), dtype=torch.float32)
            )
        theta = (
            np.zeros(n2) if theta_init is None else np.asarray(theta_init, dtype=float)
        )
        self.theta = nn.Parameter(torch.tensor(theta, dtype=torch.float32))

        p_np = np.eye(d) if P_init is None else np.asarray(P_init, dtype=float)
        p_t = torch.tensor(p_np, dtype=torch.float64)
        if con_aumentado:
            self.P = nn.Parameter(p_t)
        else:
            self.P = p_t

        q = len(CALENDARIO_COLS)
        b_np = np.zeros((d, q)) if B_init is None else np.asarray(B_init, dtype=float)
        self.B = nn.Parameter(torch.tensor(b_np, dtype=torch.float32))

    def parametros(self) -> list:
        """Parametros para el optimizador; `P` solo con estado aumentado."""
        base = [self.p if self.p is not None else self.s, self.theta, self.B]
        return base + [self.P] if self.con_aumentado else base

    def r(self):
        """`r` por bloque (float64): `sigma(p)` o `1 - e^s` con `s` acotado."""
        import torch

        if self.param_r == "sigmoide":
            return torch.sigmoid(self.p.double())
        return 1.0 - torch.exp(torch.clamp(self.s.double(), max=S_MAX_HP))

    def matriz(self):
        """`A = P M P⁻¹` densa en float64 (un `inv` por lote)."""
        import torch

        r = self.r()
        bloques = []
        for i in range(self.n2):
            ri, ti = r[i], self.theta[i].double()
            cos, sin = torch.cos(ti), torch.sin(ti)
            bloques.append(
                torch.stack(
                    [
                        torch.stack([ri * cos, -ri * sin]),
                        torch.stack([ri * sin, ri * cos]),
                    ]
                )
            )
        for i in range(self.n1):
            bloques.append(r[self.n2 + i].reshape(1, 1))
        m = torch.block_diag(*bloques)
        p = self.P.double()
        return p @ m @ torch.linalg.inv(p)

    def inversa(self):
        """`P⁻¹` en float64 (para el diagnostico de `cond(P)`)."""
        import torch

        return torch.linalg.inv(self.P.double())

    def lambda_max(self) -> float:
        """Modulo maximo de los autovalores de `M`, que es `r` maximo."""
        return float(self.r().detach().max())

    def cond_P(self) -> float:
        """`cond(P)` con `numpy.linalg.cond` (parada de la prueba si > 1e8)."""
        p = self.P.detach().double().cpu().numpy()
        return float(np.linalg.cond(p))

    def modos(self) -> dict:
        """`r` y `theta` por bloque (diagnostico)."""
        return {
            "r": [float(v) for v in self.r().detach().cpu().numpy()],
            "theta": [float(v) for v in self.theta.detach().double().cpu().numpy()],
        }

    def rollout(self, z, c, pasos: int):
        """Rollout latente; `A` se castea al dtype del latente (float32)."""
        a = self.matriz().to(z.dtype)
        return aedmd.rollout_latente(z, a, self.B, c, pasos)


def _logit(r) -> np.ndarray:
    """Logit estable de `r` (recorta a `[R_MIN_HP, 0.999]`)."""
    r = np.clip(np.asarray(r, dtype=float), R_MIN_HP, 0.999)
    return np.log(r / (1.0 - r))


# --- Precalentado (design 4) ----------------------------------------------------
def calentar_hp(pares, ventana, config: dict, seed: int, epocas: int | None = None):
    """AE beta 0 de `E0_HP` epocas con `L_rec` (design 4).

    Adam 1e-3 y lote 256, como `aedmd.fit_ae` con beta 0. Devuelve `(red, curva)`
    con el `L_rec` medio del train por epoca (informativa).
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    d = int(config.get("d", D_HP))
    aumentado = bool(config.get("aumentado", False))
    if len(pares) == 0:
        raise ValueError("sin pares para calentar")
    v = v_proyeccion(pares) if aumentado else None
    n_epocas = E0_HP if epocas is None else int(epocas)

    torch.manual_seed(int(seed))
    red = build_net_hp(
        config.get("decoder", "mlp"), h, m, d=d, aumentado=aumentado, V=v
    )
    opt = torch.optim.Adam(red.parameters(), lr=aedmd.LR)
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    n = len(x0)

    curva: list[dict] = []
    for epoca in range(1, n_epocas + 1):
        suma = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            xb = x0[idx]
            l_rec = torch.mean((red.decode(red.encode(xb)) - xb[:, : SERIES_MP * h]) ** 2)
            opt.zero_grad()
            l_rec.backward()
            opt.step()
            suma += float(l_rec.detach())
            lotes += 1
        curva.append({"epoca": epoca, "rec": suma / lotes})
    red.eval()
    return red, curva


def iniciar_hp(red, pares, config: dict) -> dict:
    """Ridge sobre el latente y dinámica modal de `iniciar_modal` (design 4).

    Devuelve `red`, `dinamica`, `A_r`, `B_r`, `modal` y `pre` (la variante
    `@pre`: la red calentada con `A_r` y `B_r` sin recortar). No absorbe `P` en
    la red; `B = B_r` en la base del encoder.
    """
    import torch

    con_calendario = pares.c is not None and np.shape(pares.c)[1] > 0
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = red.encode(x0).numpy().astype(float)
        z1 = red.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    a_r, b_r = aedmd.ridge_latente(z0, c_np, z1, koopman.RIDGE_KOOP)
    modal = koopman.iniciar_modal(a_r)
    dinamica = DinamicaHP(
        a_r.shape[0],
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=config.get("param_r", "sigmoide"),
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=b_r,
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    return {
        "red": red,
        "dinamica": dinamica,
        "A_r": a_r,
        "B_r": b_r,
        "modal": modal,
        "pre": {"red": red, "A": a_r, "B": b_r},
    }


def medir_w_lin_hp(red, A_r, B_r, pares, ventana, config: dict) -> float:
    """`w_lin = L_rec^0 / L_lin^0` con la `A` (y `B`) del ridge (design 4).

    Misma medida que `koopman.medir_w_lin`: sin gradiente y sobre los pares del
    train. Solo la usa la prueba corta.
    """
    return koopman.medir_w_lin(red, A_r, B_r, pares, ventana, config)


# --- Entrenamiento con cortes (design 5) ---------------------------------------
def combo_id(combo: dict) -> str:
    """Nombre corto del combo (`x5_exp`), para las tablas de `zona/`."""
    return f"x{int(combo['w_lin_factor'])}_{combo['param_r']}"


def _tensores_fit(pares, ventana, config: dict) -> dict:
    """Mascara y tensores del entrenamiento (design 5), como `fit_koopman`.

    La mascara pide `t + 24` dentro del train, `x_{t+k}` y el MP real a `t+k`
    finitos y el calendario finito. Los pesos de `L_pred` salen del MP real en
    µg/m³ con `metrics.weights` por serie.
    """
    h, m = int(config["h"]), int(config["m"])
    n = len(pares)
    t = np.asarray(pares.pos, dtype=int) - 1
    _, fin_train = ventana.tramos["train"]
    ks = np.asarray(K_PASOS, dtype=int)
    fila_ok = t + aedmd.HORIZONTE <= fin_train
    # Las filas fuera de la mascara igual necesitan un indice valido.
    pos_obj = np.minimum(t[:, None] + ks[None, :], len(ventana.z) - 1)
    lo, hi = int(pos_obj.min()), int(pos_obj.max())
    estados = dmdc.states_in(ventana, h, lo, hi, m)
    xk = estados[pos_obj - lo]
    z = np.asarray(ventana.z, dtype=float)
    mp_obj = z[pos_obj][:, :, :SERIES_MP]
    raw_obj = np.asarray(ventana.raw, dtype=float)[pos_obj][:, :, :SERIES_MP]
    ok_x = np.isfinite(xk).all(axis=2)
    ok_mp = np.isfinite(mp_obj).all(axis=2)
    ok_raw = np.isfinite(raw_obj).all(axis=2)
    con_calendario = ventana.c is not None and np.shape(ventana.c)[1] > 0
    if con_calendario:
        c_np = np.asarray(ventana.c, dtype=float)
        pos_c = np.minimum(
            t[:, None] + np.arange(aedmd.HORIZONTE)[None, :], len(c_np) - 1
        )
        cseq_np = c_np[pos_c]
        ok_c = np.isfinite(cseq_np).all(axis=(1, 2))
    else:
        cseq_np = np.zeros((n, aedmd.HORIZONTE, 0))
        ok_c = np.ones(n, dtype=bool)
    mascara = fila_ok & ok_x.all(axis=1) & ok_mp.all(axis=1) & ok_raw.all(axis=1) & ok_c
    umbrales = np.asarray(ventana.umbrales, dtype=float)[:SERIES_MP]
    pesos = pesos_pred(np.nan_to_num(raw_obj), umbrales)
    pesos = pesos * mascara[:, None, None]
    return {
        "mascara": mascara,
        "pesos": pesos,
        "x0": np.asarray(pares.x0, dtype=float),
        "xk": xk,
        "mp": mp_obj,
        "cseq": cseq_np,
        "con_calendario": con_calendario,
        "ks_t": ks - 1,
    }


def fit_hp(
    net,
    dinamica,
    pares,
    ventana,
    config: dict,
    epocas: int,
    seed: int,
    w_lin: float = 1.0,
    cortes=CORTES,
    en_corte=None,
):
    """Entrena red, dinamica y `B` con `L_rec + L_pred + w_lin*L_lin` (design 5).

    Adam 1e-3 y lote 256, `epocas` fijas, sin scheduler ni parada. El historial
    trae por epoca `rec`, `pred`, `lin`, `num_lin` y `den_lin` (medias de los
    lotes; `lin = num_lin / den_lin`). En cada epoca de `cortes` llama a
    `en_corte(epoca, red, dinamica)` con una copia profunda del estado (la copia
    no sobrevive al corte salvo lo que `en_corte` guarde).
    """
    import copy

    import torch

    h, m = int(config["h"]), int(config["m"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    datos = _tensores_fit(pares, ventana, config)
    n = len(pares)
    ks_t = torch.tensor(datos["ks_t"], dtype=torch.long)
    x0 = torch.tensor(datos["x0"], dtype=torch.float32)
    xk_t = torch.tensor(np.nan_to_num(datos["xk"]), dtype=torch.float32)
    mp_t = torch.tensor(np.nan_to_num(datos["mp"]), dtype=torch.float32)
    con_calendario = bool(datos["con_calendario"])
    cseq = torch.tensor(np.nan_to_num(datos["cseq"]), dtype=torch.float32)
    mascara = datos["mascara"]
    pesos = datos["pesos"]
    b_din = dinamica.B if con_calendario else None

    torch.manual_seed(int(seed))
    opt = torch.optim.Adam(
        list(net.parameters()) + list(dinamica.parametros()), lr=aedmd.LR
    )
    cortes = tuple(sorted(int(c) for c in cortes))
    historial: list[dict] = []
    evaluaciones: dict[int, dict] = {}

    for epoca in range(1, int(epocas) + 1):
        suma = {"rec": 0.0, "pred": 0.0, "num_lin": 0.0, "den_lin": 0.0}
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            idx_np = idx.numpy()
            z0 = net.encode(x0[idx])
            l_rec = koopman.perdida_rec(
                net.decode(z0), x0[idx][:, : SERIES_MP * h]
            )
            a = dinamica.matriz().to(z0.dtype)
            zs = aedmd.rollout_latente(
                z0, a, b_din, cseq[idx] if con_calendario else None, aedmd.HORIZONTE
            )
            zhat = zs[:, ks_t]
            mb = mascara[idx_np]
            pred = net.decode(zhat.reshape(-1, zhat.shape[-1])).reshape(
                len(idx), len(datos["ks_t"]), -1
            )
            l_pred = perdida_pred(pred[:, :, :SERIES_MP], mp_t[idx], pesos[idx_np], mb)
            objetivo = net.encode(xk_t[idx].reshape(-1, xk_t.shape[-1])).reshape(
                len(idx), len(datos["ks_t"]), -1
            )
            num, den, lin = perdida_lin(zhat, objetivo, mb)
            loss = l_rec + l_pred + float(w_lin) * lin
            opt.zero_grad()
            loss.backward()
            opt.step()
            suma["rec"] += float(l_rec.detach())
            suma["pred"] += float(l_pred.detach())
            suma["num_lin"] += float(num.detach())
            suma["den_lin"] += float(den.detach())
            lotes += 1
        medias = {clave: valor / lotes for clave, valor in suma.items()}
        medias["lin"] = medias["num_lin"] / max(medias["den_lin"], 1e-12)
        historial.append({"epoca": epoca, **medias})
        if epoca in cortes:
            copia_red = copy.deepcopy(net).eval()
            copia_din = copy.deepcopy(dinamica)
            if en_corte is not None:
                evaluaciones[epoca] = en_corte(epoca, copia_red, copia_din)
            else:
                evaluaciones[epoca] = {"red": copia_red, "dinamica": copia_din}

    net.eval()
    return {
        "net": net,
        "dinamica": dinamica,
        "historial": historial,
        "cortes": evaluaciones,
        "lambda_max": float(dinamica.lambda_max()),
    }


# --- Evaluacion de un corte (design 6) -----------------------------------------
def _matriz_y_b(dinamica, ventana):
    """`A` y `B` (o `None` sin calendario) de la dinamica, en numpy."""
    import torch

    a = dinamica.matriz()
    a = a.detach().cpu().double().numpy() if torch.is_tensor(a) else np.asarray(a, float)
    b = getattr(dinamica, "B", None)
    if b is None or ventana.c is None:
        return np.asarray(a, dtype=float), None
    b = b.detach().cpu().double().numpy() if torch.is_tensor(b) else np.asarray(b, float)
    return np.asarray(a, dtype=float), np.asarray(b, dtype=float)


def _diagnosticos_hp(
    ventana,
    red,
    A,
    B,
    config: dict,
    tramo: str,
    semilla: int,
    combo,
    corte: int,
    variante: str,
):
    """Tablas de linealidad y de error de un tramo (design 6).

    `linealidad`: por k = 1..24, zona y variante, la suma de
    `||ẑ_{t+k} - z_{t+k}||²` (`num_lin`), la de `||z_{t+k}||²` (`den_lin`), la de
    `||z_t - z_{t+k}||²` (`quieto`) y `n`. `error`: la SSE en µg/m³ por serie del
    error de red (`dec(enc(x_{t+k}))` frente al real) y del de dinámica
    (`dec(ẑ_{t+k})` frente a `dec(enc(x_{t+k}))`). Solo filas con estado completo
    en `t` y `t+k` y con el real de `t+k` finito; la zona sale de la hora local
    de `t`.
    """
    import torch

    from . import gec

    if tramo not in ventana.tramos:
        return [], []
    h, m = int(config["h"]), int(config["m"])
    ini, fin = ventana.tramos[tramo]
    lo = aedmd._lo(ventana, h, m, ini)
    if lo > fin:
        return [], []
    n = fin - lo + 1
    if n <= 1:
        return [], []
    states = dmdc.states_in(ventana, h, lo, fin, m)
    estado_ok = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    B_t = None if B is None else torch.tensor(np.asarray(B, dtype=float), dtype=torch.float32)
    if B_t is not None:
        cseq = aedmd._control_pasos(ventana, lo, fin)
        control_ok = np.isfinite(cseq).all(axis=(1, 2))
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
    else:
        control_ok = np.ones(n, dtype=bool)
        c_t = None
    with torch.no_grad():
        x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
        z = red.encode(x).numpy().astype(float)
        rec = koopman._desnormaliza(
            red.decode(torch.tensor(z, dtype=torch.float32))
            .numpy()
            .astype(float)[:, :SERIES_MP],
            ventana,
        )
        zs = aedmd.rollout_latente(
            torch.tensor(z, dtype=torch.float32), A_t, B_t, c_t, koopman.K_DIAG
        ).numpy().astype(float)
        din = [
            koopman._desnormaliza(
                red.decode(torch.tensor(zs[:, k - 1], dtype=torch.float32))
                .numpy()
                .astype(float)[:, :SERIES_MP],
                ventana,
            )
            for k in range(1, koopman.K_DIAG + 1)
        ]
    raw = np.asarray(ventana.raw, dtype=float)[:, :SERIES_MP]
    real_ok = np.isfinite(raw).all(axis=1)
    zonas = gec.zone_mask(ventana.index[lo : fin + 1])
    nombre_combo = combo_id(combo) if combo is not None else None
    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for k in range(1, koopman.K_DIAG + 1):
        i = np.arange(n - k)
        sel = estado_ok[i] & estado_ok[i + k] & control_ok[i] & real_ok[lo + i + k]
        if not sel.any():
            continue
        for zona, es_gec in ((gec.ZONA_GEC, True), (gec.ZONA_FUERA, False)):
            rows = sel & (zonas[i] == es_gec)
            if not rows.any():
                continue
            ii = i[rows]
            num = ((zs[ii, k - 1] - z[ii + k]) ** 2).sum(axis=1)
            den = (z[ii + k] ** 2).sum(axis=1)
            quieto = ((z[ii] - z[ii + k]) ** 2).sum(axis=1)
            filas_lin.append(
                {
                    "ventana": ventana.nombre,
                    "tramo": tramo,
                    "semilla": int(semilla),
                    "combo": nombre_combo,
                    "corte": int(corte),
                    "zona": zona,
                    "variante": variante,
                    "k": k,
                    "num_lin": float(num.sum()),
                    "den_lin": float(den.sum()),
                    "quieto": float(quieto.sum()),
                    "n": int(rows.sum()),
                }
            )
            real = raw[lo + ii + k]
            red_k = rec[ii + k]
            dinam = din[k - 1][ii]
            for serie in range(SERIES_MP):
                filas_err.append(
                    {
                        "ventana": ventana.nombre,
                        "tramo": tramo,
                        "semilla": int(semilla),
                        "combo": nombre_combo,
                        "corte": int(corte),
                        "zona": zona,
                        "variante": variante,
                        "k": k,
                        "serie": serie,
                        "sse_red": float(((red_k[:, serie] - real[:, serie]) ** 2).sum()),
                        "sse_din": float(((dinam[:, serie] - red_k[:, serie]) ** 2).sum()),
                    }
                )
    return filas_lin, filas_err


def _filas_modos_hp(ventana, semilla: int, combo, corte: int, momento: str, dinamica):
    """Una fila por autovalor de los modos (`r`, `theta`) con `cond_P` (design 6)."""
    modos = dinamica.modos() if hasattr(dinamica, "modos") else {}
    r = np.asarray(modos.get("r", []), dtype=float)
    theta = np.asarray(modos.get("theta", []), dtype=float)
    if len(r) == len(theta):
        pares = list(zip(r, theta))
    else:
        pares = []
        for j in range(len(theta)):
            pares.append((r[j], theta[j]))
            pares.append((r[j], -theta[j]))
        for j in range(len(theta), len(r)):
            pares.append((r[j], 0.0))
    cond = dinamica.cond_P() if hasattr(dinamica, "cond_P") else float("nan")
    nombre_combo = combo_id(combo) if combo is not None else None
    return [
        {
            "ventana": ventana.nombre,
            "semilla": int(semilla),
            "combo": nombre_combo,
            "corte": int(corte),
            "momento": momento,
            "modo": modo,
            "r": float(ri),
            "theta": float(ti),
            "cond_P": float(cond),
        }
        for modo, (ri, ti) in enumerate(pares)
    ]


def evaluar_corte(
    ventana,
    red,
    dinamica,
    pre: dict,
    pares,
    config: dict,
    tramo: str = "valid",
    semilla: int = 0,
    combo=None,
    corte: int = 0,
):
    """Un corte (design 6): predicciones y diagnosticos de la aprendida, ridge y pre.

    Predice el tramo (`train` si la ventana no tiene el tramo pedido) con la
    dinamica entrenada (aprendida), con el ridge 1e-4 del latente del corte
    (`@ridge`) y con el precalentado (`@pre`). Devuelve `predicciones`,
    `linealidad`, `error`, `modos`, `A_ridge`, `B_ridge` y `lambda_max`.
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    a_ap, b_ap = _matriz_y_b(dinamica, ventana)
    con_calendario = pares.c is not None and np.shape(pares.c)[1] > 0
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = red.encode(x0).numpy().astype(float)
        z1 = red.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    a_r, b_r = aedmd.ridge_latente(z0, c_np, z1, koopman.RIDGE_KOOP)
    pre_base = pre.get("pre", pre)
    variantes = {
        "aprendida": (red, a_ap, b_ap),
        "ridge": (red, a_r, b_r),
        "pre": (pre_base["red"], pre_base["A"], pre_base["B"]),
    }
    tramos = [tramo] if tramo in ventana.tramos else ["train"]
    predicciones = {
        nombre: {
            t: aedmd.predict_range_ae(ventana, r, A, B, h, m, *ventana.tramos[t])
            for t in tramos
        }
        for nombre, (r, A, B) in variantes.items()
    }
    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for variante in ("aprendida", "ridge"):
        r, A, B = variantes[variante]
        for t in tramos:
            lin, err = _diagnosticos_hp(
                ventana, r, A, B, config, t, semilla, combo, corte, variante
            )
            filas_lin += lin
            filas_err += err
    return {
        "predicciones": predicciones,
        "linealidad": filas_lin,
        "error": filas_err,
        "modos": _filas_modos_hp(ventana, semilla, combo, corte, str(corte), dinamica),
        "A_ridge": a_r,
        "B_ridge": b_r,
        "lambda_max": float(dinamica.lambda_max()),
    }


# --- Una ventana, un combo y una semilla (design 4 y 5) ------------------------
# Precalentado por (ventana, semilla, aumentado, decoder): lo comparten los combos.
_CACHE_PRE: dict = {}


def limpiar_cache_pre() -> None:
    """Vacia el cache del precalentado (tests y cambios de ventana)."""
    _CACHE_PRE.clear()


def _llave_pre(ventana, config: dict, seed: int) -> tuple:
    return (
        ventana.nombre,
        int(seed),
        bool(config.get("aumentado", False)),
        str(config.get("decoder", "mlp")),
        int(config["h"]),
        int(config["m"]),
        int(config.get("d", D_HP)),
    )


def _precalentado(ventana, config: dict, seed: int) -> dict:
    """AE beta 0 de `E0_HP` epocas y ridge, una vez por (ventana, semilla)."""
    llave = _llave_pre(ventana, config, seed)
    if llave in _CACHE_PRE:
        return _CACHE_PRE[llave]
    h, m = int(config["h"]), int(config["m"])
    pares = dmdc.train_pairs(ventana, h, m=m)
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    red, curva = calentar_hp(pares, ventana, config, seed)
    pre = iniciar_hp(red, pares, config)
    pre["pares"] = pares
    pre["curva_pre"] = curva
    _CACHE_PRE[llave] = pre
    return pre


def ajustar_hp(
    ventana,
    config: dict,
    combo: dict,
    seed: int = 0,
    cortes=CORTES,
    tramo: str = "valid",
    con_redes: bool = False,
) -> dict:
    """Una ventana, un combo y una semilla hasta `max(cortes)` (design 5).

    El precalentado sale del cache por (ventana, semilla) y `@pre` se comparte
    entre combos. Cada corte se evalua con `evaluar_corte`; con `con_redes` el
    corte guarda ademas la red y la dinamica copiadas (para `serializar_red`).
    Devuelve los cortes, el historial, los modos de inicio y la curva del
    precalentado.
    """
    import copy

    config = dict(config)
    pre = _precalentado(ventana, config, seed)
    pares = pre["pares"]
    modal = pre["modal"]
    red = copy.deepcopy(pre["red"])
    dinamica = DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=combo["param_r"],
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=pre["B_r"],
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    w_lin = float(combo["w_lin_factor"]) * float(config.get("w_lin_base", 1.0))
    modos_inicio = _filas_modos_hp(ventana, seed, combo, 0, "inicio", dinamica)
    evaluaciones: dict[int, dict] = {}

    def en_corte(epoca, red_corte, din_corte):
        evaluacion = evaluar_corte(
            ventana,
            red_corte,
            din_corte,
            pre,
            pares,
            config,
            tramo=tramo,
            semilla=seed,
            combo=combo,
            corte=int(epoca),
        )
        if con_redes:
            evaluacion["red"] = red_corte
            evaluacion["dinamica"] = din_corte
        evaluaciones[int(epoca)] = evaluacion

    ajuste = fit_hp(
        red,
        dinamica,
        pares,
        ventana,
        config,
        max(int(c) for c in cortes),
        seed,
        w_lin=w_lin,
        cortes=cortes,
        en_corte=en_corte,
    )
    return {
        "semilla": int(seed),
        "combo": dict(combo),
        "config": config,
        "tramo": tramo,
        "w_lin": w_lin,
        "cortes": evaluaciones,
        "historial": ajuste["historial"],
        "curva_pre": pre["curva_pre"],
        "modos_inicio": modos_inicio,
        "lambda_max": ajuste["lambda_max"],
        "A_ridge": pre["A_r"],
        "B_ridge": pre["B_r"],
    }


# --- Busqueda y eleccion (design 7) --------------------------------------------
def _cortes(cortes) -> tuple[int, ...]:
    """Cortes ordenados y sin repetir (`CORTES` si no se piden otros)."""
    return tuple(sorted(int(c) for c in (CORTES if cortes is None else cortes)))


def _fila_curva(ventana, semilla: int, combo: dict, ajuste: dict) -> dict:
    """Una fila de `hp_curvas`: perdidas por epoca y curva del precalentado."""
    return {
        "ventana": ventana.nombre,
        "semilla": int(semilla),
        "combo": combo_id(combo),
        "historial": ajuste["historial"],
        "curva_pre": ajuste["curva_pre"],
    }


def _media_rmse_pond(ventana, pred, tramo: str, filas=None) -> float | None:
    """`rmse_pond` medio de las 6 series de un tramo (filas comunes si se piden)."""
    ini, fin = ventana.tramos[tramo]
    target = ventana.target[ini : fin + 1]
    valores = pred
    if filas is not None:
        target = target[filas]
        valores = pred[filas]
    metricas = [
        metrics.rmse_pond(target[:, s], valores[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    finitos = [float(valor) for valor in metricas if np.isfinite(valor)]
    return float(np.mean(finitos)) if finitos else None


def search_hp(
    ventanas: list,
    ventana_test,
    config: dict,
    combos=None,
    cortes=None,
    seed: int = 0,
    tolerancia: float = 0.02,
) -> dict:
    """Busqueda (design 7): 6 combos x (12 ventanas + test), 1 semilla y 4 cortes.

    Cada combo corre una vez por ventana hasta el ultimo corte; las filas de
    `configs` son los 24 pares (combo, corte) con el `rmse_pond` medio de las 12
    ventanas en filas comunes y el F1 del `ICAP_zona` acumulado. El test solo
    describe (`test_rmse_pond`, `test_f1`) y no entra en `dmdc.choose_elegida`.
    Devuelve la elegida, las filas, las predicciones de la elegida (12 + test,
    aprendida, ridge y pre), las predicciones de todos los candidatos y las
    tablas de diagnostico.
    """
    combos = [dict(c) for c in (COMBOS_HP if combos is None else combos)]
    cortes = _cortes(cortes)
    n_cortes = len(cortes)
    total = len(combos) * n_cortes
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    candidatos: dict = {}
    pre: dict = {}
    curvas: list[dict] = []
    linealidad: list[dict] = []
    error: list[dict] = []
    modos: list[dict] = []

    def indice(ci: int, corte: int) -> int:
        return ci * n_cortes + cortes.index(int(corte))

    for ventana in ventanas:
        preds: list = [None] * total
        for ci, combo in enumerate(combos):
            ajuste = ajustar_hp(
                ventana, config, combo, seed=seed, cortes=cortes, tramo="valid"
            )
            curvas.append(_fila_curva(ventana, seed, combo, ajuste))
            modos += ajuste["modos_inicio"]
            for corte in cortes:
                evaluacion = ajuste["cortes"][corte]
                linealidad += evaluacion["linealidad"]
                error += evaluacion["error"]
                modos += evaluacion["modos"]
                predicciones = evaluacion["predicciones"]
                aprendida = predicciones["aprendida"].get("valid")
                candidatos[(ventana.nombre, combo_id(combo), corte)] = {
                    "aprendida": aprendida,
                    "ridge": predicciones["ridge"].get("valid"),
                }
                if ventana.nombre not in pre:
                    pre[ventana.nombre] = predicciones["pre"].get("valid")
                preds[indice(ci, corte)] = aprendida
        filas = dmd.common_rows(preds)
        if not filas.size or not filas.any():
            continue
        for i, pred in enumerate(preds):
            if pred is None:
                continue
            valor = _media_rmse_pond(ventana, pred, "valid", filas=filas)
            if valor is not None:
                valores[i].append(valor)
            tp, fp, fn, tn, _dias = dmdc._icap_counts(
                ventana, pred, "valid", filas=filas
            )
            conteos[i][0] += tp
            conteos[i][1] += fp
            conteos[i][2] += fn
            conteos[i][3] += tn

    test_metricas: dict[int, dict] = {}
    for ci, combo in enumerate(combos):
        ajuste = ajustar_hp(
            ventana_test, config, combo, seed=seed, cortes=cortes, tramo="test"
        )
        curvas.append(_fila_curva(ventana_test, seed, combo, ajuste))
        modos += ajuste["modos_inicio"]
        for corte in cortes:
            evaluacion = ajuste["cortes"][corte]
            linealidad += evaluacion["linealidad"]
            error += evaluacion["error"]
            modos += evaluacion["modos"]
            predicciones = evaluacion["predicciones"]
            pred = predicciones["aprendida"].get("test")
            candidatos[(ventana_test.nombre, combo_id(combo), corte)] = {
                "aprendida": pred,
                "ridge": predicciones["ridge"].get("test"),
            }
            if ventana_test.nombre not in pre:
                pre[ventana_test.nombre] = predicciones["pre"].get("test")
            if pred is None:
                test_metricas[indice(ci, corte)] = {"rmse_pond": None, "f1": None}
            else:
                test_metricas[indice(ci, corte)] = dmdc._tramo_metrics(
                    ventana_test, pred, "test"
                )

    rows: list[dict] = []
    for ci, combo in enumerate(combos):
        for corte in cortes:
            i = indice(ci, corte)
            tp, fp, fn, tn = conteos[i]
            vals = valores[i]
            datos_test = test_metricas.get(i, {})
            rows.append(
                {
                    "combo": dict(combo),
                    "w_lin_factor": int(combo["w_lin_factor"]),
                    "param_r": str(combo["param_r"]),
                    "corte": int(corte),
                    "puntaje": float(np.mean(vals)) if vals else None,
                    "celdas": len(vals),
                    "f1": dmdc._f1_from_counts(tp, fp, fn),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "dias": tp + fp + fn + tn,
                    "test_rmse_pond": datos_test.get("rmse_pond"),
                    "test_f1": datos_test.get("f1"),
                    "en_tolerancia": False,
                    "elegida": False,
                }
            )
    elegido_i = dmdc.choose_elegida(rows, tolerancia)
    rows[elegido_i]["elegida"] = True
    elegida = {
        "w_lin_factor": rows[elegido_i]["w_lin_factor"],
        "param_r": rows[elegido_i]["param_r"],
        "corte": rows[elegido_i]["corte"],
    }
    predicciones_elegida: dict[str, dict] = {"aprendida": {}, "ridge": {}, "pre": {}}
    for ventana in list(ventanas) + [ventana_test]:
        dato = candidatos.get((ventana.nombre, combo_id(elegida), elegida["corte"]))
        if dato is not None:
            for variante in ("aprendida", "ridge"):
                if dato.get(variante) is not None:
                    predicciones_elegida[variante][ventana.nombre] = dato[variante]
        if pre.get(ventana.nombre) is not None:
            predicciones_elegida["pre"][ventana.nombre] = pre[ventana.nombre]
    return {
        "elegida": elegida,
        "rows": rows,
        "predicciones": predicciones_elegida,
        "candidatos": candidatos,
        "pre": pre,
        "curvas": curvas,
        "linealidad": linealidad,
        "error": error,
        "modos": modos,
    }


# --- Reajuste con la elegida (design 8) ----------------------------------------
def repass_hp(
    ventanas: list,
    ventana_test,
    config: dict,
    elegida: dict,
    seed: int = 0,
    semillas: int = 3,
    cortes=None,
) -> dict:
    """Reajuste (design 8): la elegida en las 36 valid y el test con 3 semillas.

    Las valid entrenan hasta `elegida["corte"]` (`E`) y el test hasta 60 con los
    4 cortes; el ensamble es la media de las semillas en `E`. Sin reutilizar la
    busqueda. Guarda una red por (ventana, semilla, corte): valid solo en `E` y
    test en los 4 cortes (120 archivos), con `<ventana>_s<semilla>_c<corte>.pt`.
    Devuelve `arrays[variante][(ventana, tramo)]`, `redes` por nombre de archivo,
    las predicciones del test por corte y por semilla, y las tablas de
    diagnostico.
    """
    combo = {
        "w_lin_factor": int(elegida["w_lin_factor"]),
        "param_r": str(elegida["param_r"]),
    }
    E = int(elegida["corte"])
    cortes = _cortes(cortes)
    if E not in cortes:
        cortes = tuple(sorted(set(cortes) | {E}))
    arrays: dict[str, dict[tuple[str, str], np.ndarray]] = {
        variante: {} for variante in ("aprendida", "ridge", "pre")
    }
    redes: dict[str, bytes] = {}
    test_cortes: dict[int, dict] = {}
    test_por_semilla: dict[tuple[int, int], np.ndarray] = {}
    curvas: list[dict] = []
    linealidad: list[dict] = []
    error: list[dict] = []
    modos: list[dict] = []

    for ventana in list(ventanas) + [ventana_test]:
        tramo = "test" if "test" in ventana.tramos else "valid"
        pedidos = tuple(cortes) if tramo == "test" else (E,)
        resultados: list[dict] = []
        for k in range(int(semillas)):
            semilla = int(seed) + k
            ajuste = ajustar_hp(
                ventana,
                config,
                combo,
                seed=semilla,
                cortes=pedidos,
                tramo=tramo,
                con_redes=True,
            )
            curvas.append(_fila_curva(ventana, semilla, combo, ajuste))
            modos += ajuste["modos_inicio"]
            for corte in pedidos:
                evaluacion = ajuste["cortes"][corte]
                linealidad += evaluacion["linealidad"]
                error += evaluacion["error"]
                modos += evaluacion["modos"]
                red = evaluacion.get("red")
                dinamica = evaluacion.get("dinamica")
                if red is None or dinamica is None:
                    continue
                meta = {
                    "ventana": ventana.nombre,
                    "semilla": semilla,
                    "corte": int(corte),
                    "combo": combo_id(combo),
                    "aumentado": bool(config.get("aumentado", False)),
                    "decoder": str(config.get("decoder", "mlp")),
                    "d": int(config.get("d", D_HP)),
                    "h": int(config["h"]),
                    "m": int(config["m"]),
                }
                redes[nombre_red(ventana.nombre, semilla, corte)] = serializar_red(
                    red, dinamica, None, meta
                )
            resultados.append(ajuste)
        for variante in ("aprendida", "ridge", "pre"):
            for nombre_tramo in ("train", tramo):
                valores = [
                    r["cortes"][E]["predicciones"][variante].get(nombre_tramo)
                    for r in resultados
                ]
                valores = [
                    np.asarray(valor, dtype=float)
                    for valor in valores
                    if valor is not None and len(valor)
                ]
                if valores:
                    arrays[variante][(ventana.nombre, nombre_tramo)] = np.mean(
                        valores, axis=0
                    )
        if tramo != "test":
            continue
        for corte in cortes:
            por_variante: dict[str, np.ndarray] = {}
            for variante in ("aprendida", "ridge"):
                valores = [
                    r["cortes"][corte]["predicciones"][variante].get("test")
                    for r in resultados
                ]
                valores = [
                    np.asarray(valor, dtype=float)
                    for valor in valores
                    if valor is not None and len(valor)
                ]
                if valores:
                    por_variante[variante] = np.mean(valores, axis=0)
            test_cortes[int(corte)] = por_variante
        for r in resultados:
            pred = r["cortes"][E]["predicciones"]["aprendida"].get("test")
            if pred is not None:
                test_por_semilla[(int(r["semilla"]), E)] = pred

    return {
        "arrays": arrays,
        "redes": redes,
        "test_cortes": test_cortes,
        "test_por_semilla": test_por_semilla,
        "curvas": curvas,
        "linealidad": linealidad,
        "error": error,
        "modos": modos,
    }


# --- Redes guardadas (design 9) -------------------------------------------------
def nombre_red(ventana: str, semilla: int, corte: int) -> str:
    """Nombre del archivo de red: `<ventana>_s<semilla>_c<corte>.pt`."""
    return f"{ventana}_s{int(semilla)}_c{int(corte)}.pt"


def serializar_red(red, dinamica, V=None, meta: dict | None = None) -> bytes:
    """Bytes de `torch.save` con la red, la dinamica, `V` y `meta` (design 9)."""
    import io

    import torch

    if V is None:
        V = getattr(red, "V", None)
    if V is not None:
        V = torch.as_tensor(np.asarray(V, dtype=float), dtype=torch.float32)
    doc = {
        "net": {nombre: valor.detach().cpu() for nombre, valor in red.state_dict().items()},
        "dinamica": {
            "d": int(dinamica.d),
            "n2": int(dinamica.n2),
            "n1": int(dinamica.n1),
            "param_r": str(dinamica.param_r),
            "con_aumentado": bool(dinamica.con_aumentado),
            "p": None if dinamica.p is None else dinamica.p.detach().cpu(),
            "s": None if dinamica.s is None else dinamica.s.detach().cpu(),
            "theta": dinamica.theta.detach().cpu(),
            "B": dinamica.B.detach().cpu(),
            "P": dinamica.P.detach().cpu().double(),
        },
        "V": V,
        "meta": dict(meta or {}),
    }
    buffer = io.BytesIO()
    torch.save(doc, buffer)
    return buffer.getvalue()


def _dinamica_desde_doc(doc: dict):
    """Arma `DinamicaHP` con `p`/`s`, `theta`, `B` y `P` del archivo."""
    import torch

    dinamica = DinamicaHP(
        int(doc["d"]),
        n2=int(doc["n2"]),
        n1=int(doc["n1"]),
        param_r=doc["param_r"],
        con_aumentado=bool(doc["con_aumentado"]),
        P_init=doc["P"],
        B_init=doc["B"],
    )
    with torch.no_grad():
        if dinamica.p is not None:
            dinamica.p.copy_(doc["p"])
        if dinamica.s is not None:
            dinamica.s.copy_(doc["s"])
        dinamica.theta.copy_(doc["theta"])
        dinamica.B.copy_(doc["B"])
        if dinamica.con_aumentado:
            dinamica.P.copy_(doc["P"].double())
        else:
            dinamica.P = doc["P"].double()
    return dinamica


def cargar_red(datos) -> dict:
    """Red y dinamica armadas desde los bytes de `serializar_red` (design 9).

    Devuelve `red`, `dinamica`, `V` (o `None`) y `meta`; `datos` puede ser los
    bytes o un archivo abierto.
    """
    import io

    import torch

    fuente = io.BytesIO(datos) if isinstance(datos, (bytes, bytearray)) else datos
    doc = torch.load(fuente, map_location="cpu", weights_only=False)
    meta = dict(doc.get("meta") or {})
    v = doc.get("V")
    v_np = None if v is None else v.cpu().numpy().astype(float)
    red = build_net_hp(
        meta.get("decoder", "mlp"),
        int(meta["h"]),
        int(meta["m"]),
        d=int(meta["d"]),
        aumentado=bool(meta.get("aumentado", False)),
        V=v_np,
    )
    red.load_state_dict(doc["net"])
    red.eval()
    return {
        "red": red,
        "dinamica": _dinamica_desde_doc(doc["dinamica"]),
        "V": v_np,
        "meta": meta,
    }


# --- Salidas obligatorias (design 11) ------------------------------------------
# Archivos de `zona/` de una campana `koopman_hp`, relativos a la campana.
SALIDAS_ZONA: tuple[str, ...] = (
    "zona/hp_curvas.json",
    "zona/hp_linealidad.parquet",
    "zona/hp_error.parquet",
    "zona/hp_modos.parquet",
    "zona/hp_predicciones.parquet",
    "zona/configs.json",
    "zona/params.json",
)
# Predicciones obligatorias de cada carpeta de serie.
SALIDAS_SERIE: tuple[str, ...] = (
    "predictions.parquet",
    "predictions_ridge.parquet",
    "predictions_pre.parquet",
)
# Redes del reajuste: 37 ventanas x 3 semillas en el corte elegido y el test en
# los otros 3 cortes (design 9).
REDES_ESPERADAS = 120
FASES_SALIDAS: tuple[str, ...] = ("busqueda", "reajuste")


def _claves(fuente, prefijo: str = "") -> list[str]:
    """Rutas relativas a la campana de `fuente` (Store, carpeta o dict)."""
    if isinstance(fuente, dict):
        return sorted(str(clave) for clave in fuente)
    if hasattr(fuente, "list"):
        claves = fuente.list(prefijo)
        return [clave[len(prefijo):] if str(clave).startswith(prefijo) else clave for clave in claves]
    raiz = Path(fuente)
    if not raiz.is_dir():
        return []
    return sorted(
        path.relative_to(raiz).as_posix() for path in raiz.rglob("*") if path.is_file()
    )


def _bytes(fuente, ruta: str, prefijo: str = "") -> bytes | None:
    """Contenido de `ruta` (o su tamano si `fuente` es un dict de tamanos)."""
    if isinstance(fuente, dict):
        return fuente.get(ruta)
    if hasattr(fuente, "get"):
        return fuente.get(f"{prefijo}{ruta}")
    path = Path(fuente) / ruta
    return path.read_bytes() if path.is_file() else None


def _json_vacio(ruta: str, datos: bytes) -> bool:
    """`{}` o, en `hp_curvas.json`, sin curvas (design 11)."""
    try:
        doc = json.loads(datos.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not doc:
        return True
    if ruta.endswith("hp_curvas.json"):
        curvas = doc.get("curvas") if isinstance(doc, dict) else None
        return not curvas
    return False


def _parquet_vacio(datos: bytes) -> bool:
    """Un parquet de 0 filas cuenta como vacio (design 11)."""
    import io

    import pandas as pd

    try:
        return len(pd.read_parquet(io.BytesIO(datos))) == 0
    except Exception:  # noqa: BLE001 - ilegible no es "vacio"
        return False


def _requeridos(fase: str) -> list[str]:
    """Salidas obligatorias de una fase, relativas a la campana (design 11)."""
    from .config import ALL_SERIES

    requeridos = list(SALIDAS_ZONA)
    for slug in ALL_SERIES:
        requeridos += [f"{slug}/{nombre}" for nombre in SALIDAS_SERIE]
    return requeridos


def verificar_salidas(fuente, fase: str, prefijo: str = "") -> dict:
    """Salidas obligatorias de `fase` que faltan o estan vacias (design 11).

    `fuente` es un `Store`, una carpeta o un dict `{ruta: bytes}` con rutas
    relativas a la campana; en un `Store`, `prefijo` antepone
    `training/<campana>/`. Un parquet vacio es el de 0 filas; un JSON vacio es
    `{}` o, en `hp_curvas.json`, sin curvas. En el reajuste, `redes/` debe traer
    `REDES_ESPERADAS` archivos `.pt`. Devuelve `{faltan: [...], vacios: [...]}`.
    """
    if fase not in FASES_SALIDAS:
        raise ValueError(f"fase desconocida: {fase!r}")
    claves = set(_claves(fuente, prefijo))
    requeridos = _requeridos(fase)
    faltan = [ruta for ruta in requeridos if ruta not in claves]
    vacios: list[str] = []
    for ruta in requeridos:
        if ruta in faltan:
            continue
        datos = _bytes(fuente, ruta, prefijo)
        if datos is None:
            continue
        if not datos:
            vacios.append(ruta)
        elif ruta.endswith(".json") and _json_vacio(ruta, datos):
            vacios.append(ruta)
        elif ruta.endswith(".parquet") and _parquet_vacio(datos):
            vacios.append(ruta)
    if fase == "reajuste":
        redes = [
            clave
            for clave in claves
            if str(clave).startswith("zona/redes/") and str(clave).endswith(".pt")
        ]
        if len(redes) != REDES_ESPERADAS:
            faltan.append(
                f"zona/redes/ ({REDES_ESPERADAS} archivos .pt; hay {len(redes)})"
            )
    return {"faltan": faltan, "vacios": vacios}


# --- Modelo `zona` (design 10) --------------------------------------------------
def _config_hp(params: dict, d: int | None = None) -> dict:
    """Config interna del modelo desde `params` validados (design 10)."""
    return {
        "h": int(params["h"]),
        "m": int(params["m"]),
        "d": int(params.get("d", D_HP) if d is None else d),
        "decoder": str(params.get("decoder", "mlp")),
        "aumentado": bool(params.get("aumentado", False)),
        "w_lin_base": float(params.get("w_lin_base", 1.0)),
    }


def _arreglos_ventanas(predicciones: dict, ventanas) -> dict:
    """`{(ventana, tramo): arreglo}` desde las predicciones de una variante."""
    arrays: dict[tuple[str, str], np.ndarray] = {}
    for ventana in ventanas:
        valores = predicciones.get(ventana.nombre)
        if valores is None:
            continue
        tramo = "test" if "test" in ventana.tramos else "valid"
        if tramo in ventana.tramos:
            arrays[(ventana.nombre, tramo)] = np.asarray(valores, dtype=float)
    return arrays


def _por_serie(arrays: dict, ventanas, slugs) -> dict[str, dict]:
    """Predicciones por serie y `(ventana, tramo)` desde los arreglos del modelo."""
    import pandas as pd

    out: dict[str, dict[tuple[str, str], pd.Series]] = {slug: {} for slug in slugs}
    for ventana in ventanas:
        for tramo, (ini, fin) in ventana.tramos.items():
            if tramo == "ref":
                continue
            valores = arrays.get((ventana.nombre, tramo))
            if valores is None:
                continue
            index = ventana.index[ini : fin + 1]
            for i, slug in enumerate(slugs):
                out[slug][(ventana.nombre, tramo)] = pd.Series(
                    np.asarray(valores, dtype=float)[:, i], index=index, name="y_pred"
                )
    return out


def _filas_hp_predicciones(
    ventana,
    tramo: str,
    semilla,
    combo,
    corte,
    variante: str,
    valores,
    slugs,
):
    """Filas por hora de `hp_predicciones` con una columna por serie (design 10)."""
    import pandas as pd

    ini, fin = ventana.tramos[tramo]
    doc = pd.DataFrame({"timestamp": ventana.index[ini : fin + 1]})
    valores = np.asarray(valores, dtype=float)
    for i, slug in enumerate(slugs):
        doc[slug] = valores[:, i]
    for nombre, valor in (
        ("ventana", ventana.nombre),
        ("tramo", tramo),
        ("semilla", semilla),
        ("combo", combo),
        ("corte", corte),
        ("variante", variante),
    ):
        doc.insert(0, nombre, valor)
    return doc


def _concatenar(filas: list):
    """Concatena filas de `hp_predicciones`; vacio si no hay ninguna."""
    import pandas as pd

    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def _archivos_hp(predicciones, diagnostico: dict) -> dict:
    """Archivos de `zona/` de la busqueda o del reajuste (design 10)."""
    import pandas as pd

    archivos = {
        "hp_curvas": {"curvas": diagnostico["curvas"]},
        "hp_linealidad": pd.DataFrame(diagnostico["linealidad"]),
        "hp_error": pd.DataFrame(diagnostico["error"]),
        "hp_modos": pd.DataFrame(diagnostico["modos"]),
        "hp_predicciones": predicciones,
    }
    if diagnostico.get("redes") is not None:
        archivos.update(
            {f"redes/{nombre}": datos for nombre, datos in diagnostico["redes"].items()}
        )
    return archivos


def _model_prueba_hp(frame, params: dict, escritor=None):
    """Prueba corta del modelo (design 12); se implementa en el Tramo 6."""
    raise NotImplementedError("koopman_hp: la prueba corta llega en el Tramo 6")


def model(frame, params: dict, escritor=None):
    """Run multiserie `zona` de `koopman_hp` (design 10).

    `fase = "busqueda"`: `search_hp` con los 6 combos en las 12 ventanas y el
    test, y la elegida (aprendida, `@ridge` y `@pre`) en sus predicciones. Con
    `fase = "reajuste"`: `repass_hp` con la elegida en las 36 valid y el test,
    con las redes de los cortes en `zona/redes/`. Devuelve `(predicciones,
    diagnostic)` con `variantes`, `archivos`, `configs`, `elegida` y `extra`;
    `verificar` dice la fase con que `zona.run` chequea las salidas.
    """
    import time

    from . import partition
    from .zona_frame import ventana_data

    if params.get("prueba"):
        return _model_prueba_hp(frame, params, escritor=escritor)

    h, m = int(params["h"]), int(params["m"])
    config = _config_hp(params)
    nombres = [*partition.windows(), partition.TEST_WINDOW]
    todas = [ventana_data(frame, nombre) for nombre in nombres]
    test_ventana = todas[-1]
    fase = str(params["fase"])
    inicio = time.perf_counter()

    if fase == "busqueda":
        buscadas = set(aedmd.ventanas_busqueda(int(params["paso_ventanas"])))
        ventanas = [v for v in todas[:-1] if v.nombre in buscadas]
        resultado = search_hp(
            ventanas,
            test_ventana,
            config,
            tolerancia=float(params.get("tolerancia", 0.02)),
        )
        elegida = resultado["elegida"]
        ventanas_pred = ventanas + [test_ventana]
        arrays = {
            variante: _arreglos_ventanas(resultado["predicciones"][variante], ventanas_pred)
            for variante in ("aprendida", "ridge", "pre")
        }
        configs = resultado["rows"]
        semilla = int(params.get("seed", 0))
        filas = []
        for ventana in ventanas_pred:
            tramo = "test" if "test" in ventana.tramos else "valid"
            for (nombre, combo, corte), dato in resultado["candidatos"].items():
                if nombre != ventana.nombre:
                    continue
                for variante in ("aprendida", "ridge"):
                    valores = dato.get(variante)
                    if valores is not None:
                        filas.append(
                            _filas_hp_predicciones(
                                ventana, tramo, semilla, combo, int(corte),
                                variante, valores, frame.slugs,
                            )
                        )
            valores_pre = resultado["pre"].get(ventana.nombre)
            if valores_pre is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana, tramo, semilla, None, None, "pre",
                        valores_pre, frame.slugs,
                    )
                )
        diagnostico = {**resultado, "redes": None}
        hp_predicciones = _concatenar(filas)
    elif fase == "reajuste":
        ventanas_pred = todas
        resultado = repass_hp(
            todas[:-1],
            test_ventana,
            config,
            params["elegida"],
            seed=int(params.get("seed", 0)),
            semillas=int(params.get("semillas", 3)),
        )
        elegida = dict(params["elegida"])
        arrays = {
            variante: resultado["arrays"][variante]
            for variante in ("aprendida", "ridge", "pre")
        }
        combo = combo_id(
            {
                "w_lin_factor": int(elegida["w_lin_factor"]),
                "param_r": str(elegida["param_r"]),
            }
        )
        configs = [
            {
                "combo": {
                    "w_lin_factor": int(elegida["w_lin_factor"]),
                    "param_r": str(elegida["param_r"]),
                },
                "w_lin_factor": int(elegida["w_lin_factor"]),
                "param_r": str(elegida["param_r"]),
                "corte": int(elegida["corte"]),
                "elegida": True,
            }
        ]
        filas = []
        for corte in sorted(resultado["test_cortes"]):
            for variante in ("aprendida", "ridge"):
                valores = resultado["test_cortes"][corte].get(variante)
                if valores is not None:
                    filas.append(
                        _filas_hp_predicciones(
                            test_ventana, "test", None, combo, int(corte),
                            variante, valores, frame.slugs,
                        )
                    )
        diagnostico = dict(resultado)
        hp_predicciones = _concatenar(filas)
    else:
        raise ValueError(f"fase desconocida: {fase!r}")

    archivos = _archivos_hp(hp_predicciones, diagnostico)
    tiempos = {f"{fase}_s": float(time.perf_counter() - inicio)}
    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(todas[0], h, m),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "koopman_hp": {
            "fase": fase,
            "aumentado": bool(params.get("aumentado", False)),
            "decoder": str(params.get("decoder", "mlp")),
            "w_lin_base": float(params.get("w_lin_base", 1.0)),
            "factores": list(FACTORES_W_LIN),
            "E0": E0_HP,
            "cortes": list(CORTES),
            "K": list(K_PASOS),
            "d": int(config["d"]),
            "tiempos": tiempos,
        },
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }
    return _por_serie(arrays["aprendida"], ventanas_pred, frame.slugs), {
        "configs": configs,
        "elegida": elegida,
        "variantes": {
            "ridge": _por_serie(arrays["ridge"], ventanas_pred, frame.slugs),
            "pre": _por_serie(arrays["pre"], ventanas_pred, frame.slugs),
        },
        "archivos": archivos,
        "extra": extra,
        "verificar": fase,
    }
