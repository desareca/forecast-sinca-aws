"""Koopman con dinamica modal entrenable (`koopman`, D55).

`torch` se importa dentro de las funciones, igual que `aedmd`, para que
`config.py` registre el modelo sin cargar la dependencia.

Estado de entrada: el de `ae_dmd` (`dmdc.states_in`); la dinamica es
`z_{t+1} = A z_t + B c_t`, con `A` modal, `B` solo para el calendario y la
meteo por el encoder.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import aedmd, dmd, dmdc, metrics, partition

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

# Pasos del entrenamiento y del diagnostico (D55: K = {1, 4, 8, 12, 16, 20, 24}).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
# Ridge del precalentado y del reajuste final (`@ridge`), design 4 y 6.
RIDGE_KOOP = 1e-4
# Pasos de los diagnosticos de linealidad y error (design 6): k = 1..24.
K_DIAG = 24
D_KOOP: tuple[int, ...] = (64, 128)
CONFIGS_KOOP: list[dict] = [{"d": d} for d in D_KOOP]
# Ventanas de la prueba corta (design 11): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")
# Prueba corta (design 11): d de los casos, epocas fijas y minimo de la regla.
PRUEBA_EPOCAS = 60
PRUEBA_D = 128
PRUEBA_SEMILLA = 0
PRUEBA_MINIMO = 10
PRUEBA_DIMS_LIN: tuple[int, ...] = (64, 128)
# Cotas de D57: 150 entrenamientos y 111 posteriores por campana.
PRUEBA_N_PRE = 150
PRUEBA_N_POST = 111
# Encoder GRU (correccion 2026-12-10, D55/D57): las 144 h de MP en 24 bloques de
# 6 h, del mas antiguo al mas reciente. El estado sigue en `h`.
PASOS_GRU = 24
HORAS_BLOQUE_GRU = 6


def regla_epocas(curva, minimo: int = 10, umbral: float = 0.01):
    """Epoca `E` de la prueba corta (D57) a partir de la curva de valid.

    `curva` es la sucesion de `(epoca, valor)` (o un dict `epoca -> valor`) con
    la epoca 0 (antes de entrenar). Devuelve el primer multiplo de 5 que sea
    `>= minimo` y cuya mejora frente a 10 epocas antes sea menor que `umbral`;
    `None` si ninguna se aplana. Sin punto 10 epocas antes, se sigue.
    """
    if hasattr(curva, "items"):
        puntos = {int(epoca): float(valor) for epoca, valor in curva.items()}
    else:
        puntos = {int(epoca): float(valor) for epoca, valor in curva}
    for epoca in sorted(puntos):
        if epoca < minimo or epoca % 5 != 0:
            continue
        antes = puntos.get(epoca - 10)
        if antes is None or antes == 0:
            continue
        if (antes - puntos[epoca]) / antes < umbral:
            return epoca
    return None


# --- Redes (design 2) --------------------------------------------------------
def build_net_koopman(encoder: str, h: int, m: int, d: int):
    """Red con encoder `mlp` o `gru` y el decoder comun de `ae_dmd`.

    `encode` va de `(n, 6h + 5m)` a `(n, d)`; `decode` de `(n, d)` a `(n, 6h)`.
    La meteo entra solo al encoder; el calendario no entra a la red (va por `B`).
    La GRU lee las 144 h de MP en `PASOS_GRU` bloques de 6 h, del mas antiguo al
    mas reciente (correccion 2026-12-10, D55/D57); la MLP lee el estado completo.
    La red expone `net.enc[-1]` (ultima lineal del encoder) y `net.dec[0]`
    (primera del decoder) para absorber `P`.
    """
    if encoder == "mlp":
        return aedmd.build_net("mlp", h, m, d)
    if encoder != "gru":
        raise ValueError(f"encoder desconocido: {encoder}")

    import torch
    from torch import nn

    class NetGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h, self.m = h, m
            if h % HORAS_BLOQUE_GRU != 0:
                raise ValueError(f"h={h} no es multiplo de {HORAS_BLOQUE_GRU}")
            # Bloques de 6 h: 144 h -> 24 pasos de la GRU.
            self.pasos = h // HORAS_BLOQUE_GRU
            # Un MLP compartido por bloque (36 -> 32) y una GRU de 1 capa de 64.
            self.mp_bloque = nn.Sequential(
                nn.Linear(SERIES_MP * HORAS_BLOQUE_GRU, 32), nn.ReLU()
            )
            self.gru = nn.GRU(32, 64, num_layers=1, batch_first=True)
            # Meteo plana (5*m) a 64.
            self.met = nn.Sequential(nn.Linear(SERIES_METEO * m, 64), nn.ReLU())
            self.enc = nn.Sequential(nn.Linear(128, d))
            self.dec = nn.Sequential(
                nn.Linear(d, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, SERIES_MP * h),
            )

        def encode(self, x):
            mp, met = aedmd._canales(x, self.h, self.m)
            # El estado trae `t` en el indice 0: se invierte para leer del mas
            # antiguo al mas reciente y se agrupa en bloques de 6 h.
            mp = torch.flip(mp, dims=(-1,))
            n = len(x)
            bloques = mp.reshape(
                n, SERIES_MP, self.pasos, HORAS_BLOQUE_GRU
            ).permute(0, 2, 1, 3)
            bloques = bloques.reshape(
                n, self.pasos, SERIES_MP * HORAS_BLOQUE_GRU
            )
            horas = self.mp_bloque(bloques)
            salida, _ = self.gru(horas)
            ultimo = salida[:, -1]
            plano = met.reshape(n, -1)
            return self.enc(torch.cat([ultimo, self.met(plano)], dim=1))

        def decode(self, z):
            return self.dec(z)

    return NetGRU()


# --- Dinamica latente (design 3) ---------------------------------------------
def _lambda_max(A) -> float:
    """Modulo maximo de los autovalores de `A` (tensor de torch)."""
    import torch

    with torch.no_grad():
        valores = torch.linalg.eigvals(A.double())
    return float(valores.abs().max())


class DinamicaModal:
    """`A` diagonal por bloques 2x2 `r_i·R(theta_i)` y 1x1 `r_i`, con `r = sigmoid(p)`.

    Latente ordenado `[2x2 | 1x1]`, `d = 2*n2 + n1`. `B` (`d x q`) existe solo con
    calendario. `matriz()` arma la `A` densa en float64 (para inspeccion); el
    rollout la castea al dtype del latente.
    """

    def __init__(
        self,
        d: int,
        n2: int | None = None,
        n1: int | None = None,
        con_calendario: bool = False,
        B_init=None,
    ) -> None:
        import torch
        from torch import nn

        if n2 is None and n1 is None:
            n2, n1 = d // 2, d % 2
        d, n2, n1 = int(d), int(n2), int(n1)
        if 2 * n2 + n1 != d:
            raise ValueError(f"DinamicaModal: 2*{n2} + {n1} != {d}")
        self.d, self.n2, self.n1 = d, n2, n1
        self.p = nn.Parameter(torch.zeros(n2 + n1))
        self.theta = nn.Parameter(torch.zeros(n2))
        if con_calendario:
            from ..features.build import CALENDARIO_COLS

            inicial = (
                torch.zeros(d, len(CALENDARIO_COLS))
                if B_init is None
                else torch.as_tensor(B_init, dtype=torch.float32)
            )
            self.B = nn.Parameter(inicial)
        else:
            self.B = None

    def parametros(self):
        return [self.p, self.theta] if self.B is None else [self.p, self.theta, self.B]

    def matriz(self):
        import torch

        r = torch.sigmoid(self.p.double())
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
        return torch.block_diag(*bloques)

    def lambda_max(self) -> float:
        return _lambda_max(self.matriz())

    def rollout(self, z, c, pasos: int):
        A = self.matriz().to(z.dtype)
        return aedmd.rollout_latente(z, A, self.B, c, pasos)


class DinamicaLibre:
    """`A` (`d x d`) entrenable y `B` (`d x q`) solo con calendario."""

    def __init__(
        self,
        d: int,
        con_calendario: bool = False,
        A_init=None,
        B_init=None,
    ) -> None:
        import torch
        from torch import nn

        self.d = int(d)
        inicial = (
            torch.zeros(self.d, self.d)
            if A_init is None
            else torch.as_tensor(A_init, dtype=torch.float32)
        )
        self.A = nn.Parameter(inicial)
        if con_calendario:
            from ..features.build import CALENDARIO_COLS

            q = len(CALENDARIO_COLS)
            b = (
                torch.zeros(self.d, q)
                if B_init is None
                else torch.as_tensor(B_init, dtype=torch.float32)
            )
            self.B = nn.Parameter(b)
        else:
            self.B = None

    def parametros(self):
        return [self.A] if self.B is None else [self.A, self.B]

    def matriz(self):
        return self.A

    def lambda_max(self) -> float:
        return _lambda_max(self.A)

    def rollout(self, z, c, pasos: int):
        return aedmd.rollout_latente(z, self.A, self.B, c, pasos)


# --- Precalentado (design 4) ---------------------------------------------------
def _l_rec_valid(net, ventana, h: int, m: int) -> float:
    """`L_rec` del tramo `valid` (z-score) de la red actual; NaN sin filas."""
    import torch

    if "valid" not in ventana.tramos:
        return float("nan")
    ini, fin = ventana.tramos["valid"]
    lo = max(ini, h - 1, (m - 1) if ventana.meteo is not None else 0)
    if lo > fin:
        return float("nan")
    states = dmdc.states_in(ventana, h, lo, fin, m)
    mask = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    objetivo = np.asarray(ventana.z, dtype=float)[lo : fin + 1, :SERIES_MP]
    sel = mask & np.isfinite(objetivo).all(axis=1)
    if not sel.any():
        return float("nan")
    x = torch.tensor(np.nan_to_num(states[sel]), dtype=torch.float32)
    with torch.no_grad():
        rec = net.decode(net.encode(x)).numpy()
    rec = rec.reshape(len(rec), h, SERIES_MP)[:, 0, :]
    err = (rec - np.nan_to_num(objetivo[sel])) ** 2
    return float(err.mean())


def calentar_ae(pares, ventana, config: dict, epocas: int, seed: int, curva: bool = False):
    """AE beta 0 de `epocas` epocas con `L_rec` (design 4).

    Adam 1e-3 y lote 256, igual que `aedmd.fit_ae` con beta 0. Devuelve
    `(net, historial, curvas)`: `historial` trae el `L_rec` medio del train por
    epoca; `curvas` es `[]` salvo `curva = True`, y entonces trae `{epoca, rec}` de
    `valid` en la epoca 0 (antes de entrenar) y cada 5 epocas.
    """
    import torch

    h, m, d = int(config["h"]), int(config["m"]), int(config["d"])
    if len(pares) == 0:
        raise ValueError("sin pares para calentar")

    torch.manual_seed(int(seed))
    net = build_net_koopman(config["encoder"], h, m, d)
    opt = torch.optim.Adam(net.parameters(), lr=aedmd.LR)
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    n = len(x0)

    curvas: list[dict] = []
    if curva:
        curvas.append({"epoca": 0, "rec": _l_rec_valid(net, ventana, h, m)})
    historial: list[float] = []
    for epoca in range(1, int(epocas) + 1):
        suma = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            xb = x0[idx]
            rec = net.decode(net.encode(xb))
            l_rec = torch.mean((rec - xb[:, : SERIES_MP * h]) ** 2)
            opt.zero_grad()
            l_rec.backward()
            opt.step()
            suma += float(l_rec.detach())
            lotes += 1
        historial.append(suma / lotes)
        if curva and epoca % 5 == 0:
            curvas.append({"epoca": epoca, "rec": _l_rec_valid(net, ventana, h, m)})
    net.eval()
    return net, historial, curvas


# --- Inicio de la dinamica (design 4) ------------------------------------------
def iniciar_modal(A_r):
    """Descompone `A_r = P M P^-1` en bloques 2x2 y 1x1 (design 4).

    Cada par complejo `lam = r e^{i theta}` da un bloque `r R(theta)` con columnas
    `[Re v, -Im v]`, de modo que `A_r P = P M`; cada real da un bloque 1x1 con
    `sigma(p) = lam`. Recortes: `|lam| >= 1` -> `r` 0,999; real `<= 0` -> 1e-3
    (se cuentan y se informa el mayor `|lam|`); `r < 1e-3` -> 1e-3. Los bloques
    quedan ordenados por `|lam|` descendente. Devuelve `P`, `M`, `p`, `theta`,
    `r`, `n2`, `n1`, los recortes de reales y `cond(P)`.
    """
    A = np.asarray(A_r, dtype=float)
    d = A.shape[0]
    valores, vectores = np.linalg.eig(A)
    bloques: list[dict] = []
    negativos = 0
    max_negativo = 0.0

    for j in range(d):
        lam = valores[j]
        modulo = float(abs(lam))
        if lam.imag > 0:
            r = modulo if modulo < 1 else 0.999
            if r < 1e-3:
                r = 1e-3
            bloques.append(
                {
                    "tipo": 2,
                    "r": float(r),
                    "theta": float(np.angle(lam)),
                    "modulo": modulo,
                    "columnas": [vectores[:, j].real, -vectores[:, j].imag],
                }
            )
        elif lam.imag < 0:
            continue  # el conjugado ya entro
        else:
            real = float(lam.real)
            if real <= 0:
                negativos += 1
                max_negativo = max(max_negativo, modulo)
                r = 1e-3
            else:
                r = real if real < 1 else 0.999
                if r < 1e-3:
                    r = 1e-3
            bloques.append(
                {
                    "tipo": 1,
                    "r": float(r),
                    "modulo": modulo,
                    "columnas": [vectores[:, j].real],
                }
            )

    bloques.sort(key=lambda bloque: bloque["modulo"], reverse=True)
    P = np.column_stack([columna for b in bloques for columna in b["columnas"]])
    M = np.zeros((d, d))
    p: list[float] = []
    theta: list[float] = []
    indice = 0
    for bloque in bloques:
        r = bloque["r"]
        p.append(float(np.log(r / (1.0 - r))))
        if bloque["tipo"] == 2:
            ang = bloque["theta"]
            cos, sin = np.cos(ang), np.sin(ang)
            M[indice : indice + 2, indice : indice + 2] = [
                [r * cos, -r * sin],
                [r * sin, r * cos],
            ]
            theta.append(ang)
            indice += 2
        else:
            M[indice, indice] = r
            indice += 1

    n2 = sum(1 for bloque in bloques if bloque["tipo"] == 2)
    return {
        "P": P,
        "M": M,
        "p": np.asarray(p, dtype=float),
        "theta": np.asarray(theta, dtype=float),
        "r": np.asarray([bloque["r"] for bloque in bloques], dtype=float),
        "n2": n2,
        "n1": len(bloques) - n2,
        "negativos": negativos,
        "max_negativo": float(max_negativo),
        "cond": float(np.linalg.cond(P)),
    }


def absorber(net, P):
    """Absorbe `P^-1` en `net.enc[-1]` y `P` en `net.dec[0]` (design 4).

    En float64 y luego float32. No cambia la funcion de la red: `encode` devuelve
    el latente en la base nueva y `decode` lo deshace. Devuelve `net`.
    """
    import torch

    P64 = torch.as_tensor(np.asarray(P, dtype=float), dtype=torch.float64)
    inversa = torch.linalg.inv(P64)
    with torch.no_grad():
        enc = net.enc[-1]
        enc.weight.copy_((inversa @ enc.weight.double()).float())
        enc.bias.copy_((inversa @ enc.bias.double()).float())
        dec = net.dec[0]
        dec.weight.copy_((dec.weight.double() @ P64).float())
    return net


def iniciar_neutro(d: int):
    """Inicio neutro (design 4): todos los bloques 2x2, `theta` parejo y `r` 0,9."""
    d = int(d)
    if d % 2 != 0:
        raise ValueError(f"iniciar_neutro: d debe ser par (vino {d})")
    n2 = d // 2
    theta = np.pi * (np.arange(n2) + 0.5) / n2
    r = np.full(n2, 0.9)
    return {
        "p": np.log(r / (1.0 - r)),
        "theta": theta,
        "r": r,
        "n2": n2,
        "n1": 0,
    }


def iniciar_libre(A_r, B_r=None):
    """Inicio libre (design 4): `A` (y `B`) del ridge, sin `P`."""
    return {
        "A": np.array(A_r, dtype=float),
        "B": None if B_r is None else np.array(B_r, dtype=float),
    }


def medir_w_lin(net, A_r, B_r, pares, ventana, config: dict) -> float:
    """`w_lin = L_rec^0 / L_lin^0` sobre los pares del train (design 4).

    Sin gradiente, con la `A` (y `B`) del ridge sin recortar. `L_rec^0` es el MSE
    de la reconstruccion del instante `t`; `L_lin^0` la media sobre `K_PASOS` de
    `||zhat_{t+k} - enc(x_{t+k})||^2 / ||enc(x_{t+k})||^2`. Solo entran celdas con
    `t+k` dentro del train, estado finito y control finito.
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    if len(pares) == 0:
        return float("nan")
    _, fin_train = ventana.tramos["train"]
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    t = np.asarray(pares.pos, dtype=int) - 1
    A_t = torch.tensor(np.asarray(A_r, dtype=float), dtype=torch.float32)
    B_t = (
        None
        if B_r is None
        else torch.tensor(np.asarray(B_r, dtype=float), dtype=torch.float32)
    )

    if B_t is not None:
        c_np = np.asarray(ventana.c, dtype=float)
        pos_c = t[:, None] + np.arange(aedmd.HORIZONTE)[None, :]
        ok_c = pos_c < len(c_np)
        cseq = np.full((len(t), aedmd.HORIZONTE, c_np.shape[1]), np.nan)
        cseq[ok_c] = c_np[pos_c[ok_c]]
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
    else:
        cseq = np.zeros((len(t), aedmd.HORIZONTE, 0))
        c_t = None

    with torch.no_grad():
        z = net.encode(x0)
        rec = net.decode(z).reshape(len(x0), h, SERIES_MP)[:, 0, :]
        l_rec = float(torch.mean((rec - x0[:, :SERIES_MP]) ** 2))
        zs = aedmd.rollout_latente(z, A_t, B_t, c_t, aedmd.HORIZONTE)

        num = 0.0
        den = 0.0
        for k in K_PASOS:
            destino = t + k
            fila_ok = destino <= fin_train
            if not fila_ok.any():
                continue
            primero = int(destino.min())
            estados = dmdc.states_in(ventana, h, primero, int(destino.max()), m)
            xk = estados[destino - primero]
            finito = np.isfinite(xk).all(axis=1) & fila_ok
            if B_t is not None:
                finito &= np.isfinite(cseq[:, :k]).all(axis=(1, 2))
            if not finito.any():
                continue
            objetivo = net.encode(
                torch.tensor(np.nan_to_num(xk[finito]), dtype=torch.float32)
            )
            zhat = zs[finito, k - 1]
            num += float(((zhat - objetivo) ** 2).sum())
            den += float((objetivo**2).sum())

    if den <= 0:
        return float("nan")
    l_lin = num / den
    return l_rec / l_lin if l_lin > 0 else float("nan")


# --- Perdida (design 5) -------------------------------------------------------
def perdida_rec(rec, objetivo):
    """MSE de la reconstruccion del bloque MP en `t` (design 5)."""
    import torch

    return torch.mean((rec - objetivo) ** 2)


def perdida_pred(pred, objetivo, mascara):
    """`L_pred` por paso: media sobre K del MSE del MP decodificado (design 5).

    `pred` y `objetivo` son `(n, |K|, 6)`; `mascara` `(n,)` vale 1 en las filas
    evaluables. Es la media de los errores por paso, no el error del promedio.
    """
    err = ((pred - objetivo) ** 2).mean(dim=2)
    denominador = (mascara.sum() * pred.shape[1]).clamp(min=1.0)
    return (err * mascara[:, None]).sum() / denominador


def perdida_lin(zhat, objetivo, mascara):
    """`L_lin` con gradiente en numerador, objetivo y denominador (design 5).

    `zhat` y `objetivo` son `(n, |K|, d)`. Devuelve la media de
    `||zhat - objetivo||^2` dividida por la media de `||objetivo||^2`, solo en
    las filas con `mascara` = 1.
    """
    num = (((zhat - objetivo) ** 2).sum(dim=2) * mascara[:, None]).sum()
    den = ((objetivo**2).sum(dim=2) * mascara[:, None]).sum()
    return num / den.clamp(min=1e-12)


def fit_koopman(
    net,
    dinamica,
    pares,
    ventana,
    config: dict,
    epocas: int,
    seed: int,
    w_lin: float = 1.0,
):
    """Entrena red, dinamica y `B` con `L_rec + L_pred + w_lin*L_lin` (design 5).

    Adam 1e-3 y lote 256, `epocas` fijas, sin scheduler ni parada. Cada 5 epocas
    apunta el `rmse_pond` de `valid` con la `A` y `B` actuales (solo diagnostico;
    sin filas evaluables no hay punto). Los modos (`r`, `theta`) se toman al
    inicio y al final; `lambda_max` es el final. `dinamica` ya viene inicializada
    (`DinamicaModal` o `DinamicaLibre`, con su `B` si hay calendario).
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")

    con_calendario = dinamica.B is not None
    n = len(pares)
    t = np.asarray(pares.pos, dtype=int) - 1
    _, fin_train = ventana.tramos["train"]
    ks = np.asarray(K_PASOS, dtype=int)
    fila_ok = t + aedmd.HORIZONTE <= fin_train
    # Las filas fuera de la mascara igual necesitan un indice valido para armar
    # los tensores; quedan en 0 en la perdida.
    pos_obj = np.minimum(t[:, None] + ks[None, :], len(ventana.z) - 1)
    lo = int(pos_obj.min())
    hi = int(pos_obj.max())
    estados = dmdc.states_in(ventana, h, lo, hi, m)
    xk = estados[pos_obj - lo]
    z = np.asarray(ventana.z, dtype=float)
    mp_obj = z[pos_obj][:, :, :SERIES_MP]
    ok_x = np.isfinite(xk).all(axis=2)
    ok_mp = np.isfinite(mp_obj).all(axis=2)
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
    mascara = fila_ok & ok_x.all(axis=1) & ok_mp.all(axis=1) & ok_c

    torch.manual_seed(int(seed))
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    xk_t = torch.tensor(np.nan_to_num(xk), dtype=torch.float32)
    mp_t = torch.tensor(np.nan_to_num(mp_obj), dtype=torch.float32)
    cseq = torch.tensor(np.nan_to_num(cseq_np), dtype=torch.float32)
    mask = torch.tensor(mascara, dtype=torch.float32)
    ks_t = torch.tensor(ks - 1, dtype=torch.long)

    opt = torch.optim.Adam(
        list(net.parameters()) + list(dinamica.parametros()), lr=aedmd.LR
    )
    modos_inicio = _modos(dinamica)
    historial: list[dict] = []
    curva: list[dict] = []
    valid = ventana.tramos.get("valid")
    ini, fin = valid if valid is not None else (0, -1)

    for epoca in range(1, int(epocas) + 1):
        suma = {"rec": 0.0, "pred": 0.0, "lin": 0.0}
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            z0 = net.encode(x0[idx])
            l_rec = perdida_rec(
                net.decode(z0), x0[idx][:, : SERIES_MP * h]
            )
            zs = dinamica.rollout(
                z0, cseq[idx] if con_calendario else None, aedmd.HORIZONTE
            )
            zhat = zs[:, ks_t]
            mb = mask[idx]
            pred = net.decode(zhat.reshape(-1, zhat.shape[-1])).reshape(
                len(idx), len(ks), -1
            )
            l_pred = perdida_pred(pred[:, :, :SERIES_MP], mp_t[idx], mb)
            objetivo = net.encode(
                xk_t[idx].reshape(-1, xk_t.shape[-1])
            ).reshape(len(idx), len(ks), -1)
            l_lin = perdida_lin(zhat, objetivo, mb)
            loss = l_rec + l_pred + float(w_lin) * l_lin
            opt.zero_grad()
            loss.backward()
            opt.step()
            suma["rec"] += float(l_rec.detach())
            suma["pred"] += float(l_pred.detach())
            suma["lin"] += float(l_lin.detach())
            lotes += 1
        historial.append(
            {"epoca": epoca, **{clave: valor / lotes for clave, valor in suma.items()}}
        )
        if epoca % 5 == 0:
            A = dinamica.matriz().detach().cpu().numpy().astype(float)
            B = (
                None
                if dinamica.B is None
                else dinamica.B.detach().cpu().numpy().astype(float)
            )
            valor = aedmd._rmse_valid(
                ventana, net, {0.0: A}, {0.0: B}, h, m, (0.0,), ini, fin
            )[0.0]
            if np.isfinite(valor):
                curva.append({"epoca": epoca, "rmse_pond": float(valor)})

    net.eval()
    modos_final = _modos(dinamica)
    return {
        "net": net,
        "dinamica": dinamica,
        "historial": historial,
        "curva": curva,
        "modos_inicio": modos_inicio,
        "modos_final": modos_final,
        "lambda_max": float(dinamica.lambda_max()),
    }


def _modos(dinamica) -> dict:
    """`r` y `theta` de la dinamica: parametros en modal, autovalores en libre."""
    import torch

    if isinstance(dinamica, DinamicaModal):
        r = torch.sigmoid(dinamica.p.detach().double()).cpu().numpy()
        theta = dinamica.theta.detach().double().cpu().numpy()
        return {"r": r.tolist(), "theta": theta.tolist()}
    valores = torch.linalg.eigvals(dinamica.matriz().detach().double()).cpu().numpy()
    return {"r": np.abs(valores).tolist(), "theta": np.angle(valores).tolist()}


def _filas_modos(nombre: str, d: int, semilla: int, momento: str, modos: dict) -> list[dict]:
    """Una fila por autovalor de los modos (`r`, `theta`) del momento pedido."""
    r = np.asarray(modos.get("r", []), dtype=float)
    theta = np.asarray(modos.get("theta", []), dtype=float)
    if len(r) == len(theta):
        pares = list(zip(r, theta))
    else:
        # Modal: `theta` trae solo los bloques 2x2; los 1x1 van despues.
        pares = []
        for j in range(len(theta)):
            pares.append((r[j], theta[j]))
            pares.append((r[j], -theta[j]))
        for j in range(len(theta), len(r)):
            pares.append((r[j], 0.0))
    return [
        {
            "ventana": nombre,
            "semilla": int(semilla),
            "d": int(d),
            "momento": momento,
            "modo": modo,
            "r": float(ri),
            "theta": float(ti),
        }
        for modo, (ri, ti) in enumerate(pares)
    ]


def _desnormaliza(valores, ventana) -> np.ndarray:
    """Pasa el bloque MP de z-score a µg/m³ con la media y la desviación."""
    return np.asarray(valores, dtype=float) * np.asarray(
        ventana.desv, dtype=float
    )[:SERIES_MP] + np.asarray(ventana.media, dtype=float)[:SERIES_MP]


def diagnosticos(
    ventana,
    net,
    A,
    B,
    config: dict,
    tramo: str = "valid",
    semilla: int = 0,
    variante: str = "aprendida",
):
    """Tablas de linealidad y de error de un tramo (design 6).

    `linealidad`: por k = 1..24, zona y variante, la suma de
    `||ẑ_{t+k} - enc(x_{t+k})||²`, la de `||z_t - enc(x_{t+k})||²` y `n`.
    `error`: la SSE en µg/m³ por serie del error de red
    (`dec(enc(x_{t+k}))` frente al real) y del de dinámica (`dec(ẑ_{t+k})` frente
    a `dec(enc(x_{t+k}))`). Solo filas con estado completo en `t` y `t+k` y con
    el real de `t+k` finito; la zona sale de la hora local de `t`.
    """
    import torch

    from . import gec

    if tramo not in ventana.tramos:
        return [], []
    h, m = int(config["h"]), int(config["m"])
    ini, fin = ventana.tramos[tramo]
    n = fin - ini + 1
    if n <= 1:
        return [], []
    states = dmdc.states_in(ventana, h, ini, fin, m)
    estado_ok = dmd.state_mask(states, ventana.observado[ini : fin + 1])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    B_t = None if B is None else torch.tensor(np.asarray(B, dtype=float), dtype=torch.float32)
    if B_t is not None:
        cseq = aedmd._control_pasos(ventana, ini, fin)
        control_ok = np.isfinite(cseq).all(axis=(1, 2))
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
    else:
        control_ok = np.ones(n, dtype=bool)
        c_t = None
    with torch.no_grad():
        x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
        z = net.encode(x).numpy().astype(float)
        rec = _desnormaliza(
            net.decode(torch.tensor(z, dtype=torch.float32))
            .numpy()
            .astype(float)[:, :SERIES_MP],
            ventana,
        )
        zs = aedmd.rollout_latente(
            torch.tensor(z, dtype=torch.float32), A_t, B_t, c_t, K_DIAG
        ).numpy().astype(float)
        din = [
            _desnormaliza(
                net.decode(torch.tensor(zs[:, k - 1], dtype=torch.float32))
                .numpy()
                .astype(float)[:, :SERIES_MP],
                ventana,
            )
            for k in range(1, K_DIAG + 1)
        ]
    raw = np.asarray(ventana.raw, dtype=float)[:, :SERIES_MP]
    real_ok = np.isfinite(raw).all(axis=1)
    zonas = gec.zone_mask(ventana.index[ini : fin + 1])
    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for k in range(1, K_DIAG + 1):
        i = np.arange(n - k)
        sel = estado_ok[i] & estado_ok[i + k] & control_ok[i] & real_ok[ini + i + k]
        if not sel.any():
            continue
        for zona, es_gec in ((gec.ZONA_GEC, True), (gec.ZONA_FUERA, False)):
            rows = sel & (zonas[i] == es_gec)
            if not rows.any():
                continue
            ii = i[rows]
            num = ((zs[ii, k - 1] - z[ii + k]) ** 2).sum(axis=1)
            den = ((z[ii] - z[ii + k]) ** 2).sum(axis=1)
            filas_lin.append(
                {
                    "ventana": ventana.nombre,
                    "semilla": int(semilla),
                    "tramo": tramo,
                    "zona": zona,
                    "variante": variante,
                    "k": k,
                    "num": float(num.sum()),
                    "den": float(den.sum()),
                    "n": int(rows.sum()),
                }
            )
            real = raw[ini + ii + k]
            red = rec[ii + k]
            dinam = din[k - 1][ii]
            for serie in range(SERIES_MP):
                filas_err.append(
                    {
                        "ventana": ventana.nombre,
                        "semilla": int(semilla),
                        "tramo": tramo,
                        "zona": zona,
                        "variante": variante,
                        "k": k,
                        "serie": serie,
                        "sse_red": float(((red[:, serie] - real[:, serie]) ** 2).sum()),
                        "sse_din": float(((dinam[:, serie] - red[:, serie]) ** 2).sum()),
                    }
                )
    return filas_lin, filas_err


def _matriz_y_b(dinamica):
    """`A` y `B` (o `None`) de la dinámica en numpy."""
    A = dinamica.matriz().detach().cpu().numpy().astype(float)
    B = (
        None
        if dinamica.B is None
        else dinamica.B.detach().cpu().numpy().astype(float)
    )
    return A, B


def _latentes_pares(net, pares):
    """`enc(x_t)` y `enc(x_{t+1})` de los pares, sin gradiente."""
    import torch

    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
    with torch.no_grad():
        return net.encode(x0).numpy().astype(float), net.encode(x1).numpy().astype(float)


def _dinamica_inicial(net, pares, config: dict, params: dict, con_calendario: bool):
    """Precalentado de la dinámica (design 4): modal o libre, neutro o no.

    Devuelve `(dinamica, info)`; `info` trae la `A` y `B` del ridge sin recortar
    (para `@pre`), el `cond(P)`, los reales negativos recortados y su módulo
    máximo. La red queda absorbida con `P` salvo en neutro y en libre.
    """
    import torch

    d = int(config["d"])
    dinamica = params.get("dinamica", "modal")
    inicio = params.get("inicio", "precalentado")
    c = np.asarray(pares.c, dtype=float) if con_calendario else None
    z0, z1 = _latentes_pares(net, pares)
    A_r, B_r = aedmd.ridge_latente(z0, c, z1, RIDGE_KOOP)
    info = {
        "A_ridge": A_r,
        "B_ridge": B_r,
        "cond": None,
        "negativos": 0,
        "max_negativo": 0.0,
    }
    if dinamica == "libre":
        din = DinamicaLibre(
            d, con_calendario=con_calendario, A_init=A_r, B_init=B_r
        )
        return din, info
    if inicio == "neutro":
        ini = iniciar_neutro(d)
        din = DinamicaModal(
            d, n2=ini["n2"], n1=ini["n1"], con_calendario=con_calendario
        )
        with torch.no_grad():
            din.p.copy_(torch.tensor(ini["p"], dtype=torch.float32))
            din.theta.copy_(torch.tensor(ini["theta"], dtype=torch.float32))
        return din, info

    ini = iniciar_modal(A_r)
    absorber(net, ini["P"])
    B_init = None if B_r is None else np.linalg.inv(ini["P"]) @ B_r
    din = DinamicaModal(
        d,
        n2=ini["n2"],
        n1=ini["n1"],
        con_calendario=con_calendario,
        B_init=B_init,
    )
    with torch.no_grad():
        din.p.copy_(torch.tensor(ini["p"], dtype=torch.float32))
        din.theta.copy_(torch.tensor(ini["theta"], dtype=torch.float32))
    info.update(
        {
            "cond": float(ini["cond"]),
            "negativos": int(ini["negativos"]),
            "max_negativo": float(ini["max_negativo"]),
        }
    )
    return din, info


def _pred_tramo(ventana, net, A, B, config: dict, tramo: str) -> np.ndarray:
    """Predicción `(horas, 6)` de un tramo; NaN vacío si el tramo no existe."""
    if tramo not in ventana.tramos:
        return np.full((0, SERIES_MP), np.nan)
    h, m = int(config["h"]), int(config["m"])
    ini, fin = ventana.tramos[tramo]
    return aedmd.predict_range_ae(
        ventana,
        net,
        np.asarray(A, dtype=float),
        None if B is None else np.asarray(B, dtype=float),
        h,
        m,
        ini,
        fin,
    )


def _ajustar_semilla(ventana, config: dict, params: dict, tramo: str, seed: int) -> dict:
    """Una ventana y una semilla: precalentado, entrenamiento y 3 variantes."""
    import copy

    h, m = int(config["h"]), int(config["m"])
    pares = dmdc.train_pairs(ventana, h, m=m)
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    con_calendario = ventana.c is not None
    w_lin = float(dict(params.get("w_lin") or {}).get(str(int(config["d"])), 1.0))

    net, _hist, _curvas = calentar_ae(
        pares, ventana, config, int(params["epocas_pre"]), seed
    )
    pre_net = copy.deepcopy(net)
    din, info = _dinamica_inicial(net, pares, config, params, con_calendario)
    ajuste = fit_koopman(
        net, din, pares, ventana, config, int(params["epocas"]), seed, w_lin=w_lin
    )
    net = ajuste["net"]
    z0, z1 = _latentes_pares(net, pares)
    c = np.asarray(pares.c, dtype=float) if con_calendario else None
    A_fin, B_fin = aedmd.ridge_latente(z0, c, z1, RIDGE_KOOP)
    A_apr, B_apr = _matriz_y_b(din)

    variantes = {
        "aprendida": (net, A_apr, B_apr),
        "ridge": (net, A_fin, B_fin),
        "pre": (pre_net, info["A_ridge"], info["B_ridge"]),
    }
    tramos = ["train"] if tramo == "train" else ["train", tramo]
    predicciones = {
        nombre: {
            t: _pred_tramo(ventana, red, A, B, config, t)
            for t in tramos
        }
        for nombre, (red, A, B) in variantes.items()
    }

    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for variante, (red, A, B) in (("aprendida", variantes["aprendida"]), ("ridge", variantes["ridge"])):
        lin, err = diagnosticos(
            ventana, red, A, B, config, tramo=tramo, semilla=seed, variante=variante
        )
        filas_lin += lin
        filas_err += err

    filas_modos = _filas_modos(
        ventana.nombre, int(config["d"]), seed, "inicio", ajuste["modos_inicio"]
    ) + _filas_modos(
        ventana.nombre, int(config["d"]), seed, "final", ajuste["modos_final"]
    )

    rmse_rec = float("nan")
    if tramo in ventana.tramos:
        ini, fin = ventana.tramos[tramo]
        _rec, rmse_rec = aedmd._reconstruccion(ventana, net, h, m, ini, fin)

    return {
        "semilla": int(seed),
        "net": net,
        "pre_net": pre_net,
        "dinamica": din,
        "A_ridge": info["A_ridge"],
        "B_ridge": info["B_ridge"],
        "A_final": A_fin,
        "B_final": B_fin,
        "predicciones": predicciones,
        "linealidad": filas_lin,
        "error": filas_err,
        "modos": filas_modos,
        "curva": ajuste["curva"],
        "historial": ajuste["historial"],
        "lambda_max": float(ajuste["lambda_max"]),
        "rmse_rec": rmse_rec,
        "precalentado": {
            "semilla": int(seed),
            "cond": info["cond"],
            "negativos": int(info["negativos"]),
            "max_negativo": float(info["max_negativo"]),
        },
    }


def _media_finita(valores) -> float:
    """Media de los valores finitos; NaN si no hay ninguno."""
    finitos = [float(v) for v in valores if np.isfinite(v)]
    return float(np.mean(finitos)) if finitos else float("nan")


def _ensamblar(
    ventana, config: dict, params: dict, tramo: str, seed: int, resultados: list[dict]
) -> dict:
    """Resumen de una ventana a partir de los resultados por semilla."""
    tramos = ["train"] if tramo == "train" else ["train", tramo]
    predicciones = {
        nombre: {
            t: np.mean([r["predicciones"][nombre][t] for r in resultados], axis=0)
            for t in tramos
        }
        for nombre in ("aprendida", "ridge", "pre")
    }
    return {
        "config": dict(config),
        "dinamica": params.get("dinamica", "modal"),
        "inicio": params.get("inicio", "precalentado"),
        "tramo": tramo,
        "seed": seed,
        "semillas": [int(r["semilla"]) for r in resultados],
        "predicciones": predicciones,
        "linealidad": [fila for r in resultados for fila in r["linealidad"]],
        "error": [fila for r in resultados for fila in r["error"]],
        "modos": [fila for r in resultados for fila in r["modos"]],
        "curvas": [
            {
                "ventana": ventana.nombre,
                "d": int(config["d"]),
                "semilla": int(r["semilla"]),
                "curva": r["curva"],
            }
            for r in resultados
        ],
        "lambda_max": _media_finita([r["lambda_max"] for r in resultados]),
        "rmse_rec": _media_finita([r["rmse_rec"] for r in resultados]),
        "precalentado": [r["precalentado"] for r in resultados],
    }


def ajustar_ventana(ventana, config: dict, params: dict, tramo: str = "valid") -> dict:
    """Una ventana y sus semillas: predicciones de las 3 variantes y diagnósticos.

    Orden de `design 6`: calentar → ridge → copia de la red β0 (`@pre`) →
    modal/absorción (o libre/neutro) → `fit_koopman` → ridge final (`@ridge`).
    Las predicciones son el ensamble (media) de las semillas; los diagnósticos
    de la aprendida y la ridge quedan por `(ventana, d, semilla)`. No devuelve
    redes.
    """
    semillas = int(params.get("semillas", 3))
    seed = int(params.get("seed", 0))
    resultados = [
        _ajustar_semilla(ventana, config, params, tramo, seed + k)
        for k in range(semillas)
    ]
    return _ensamblar(ventana, config, params, tramo, seed, resultados)


# --- Busqueda, reajuste y control (design 7) ----------------------------------
def _config_koop(params: dict, c: dict) -> dict:
    """Config de la red y la dimension de `_ajustar_semilla`."""
    return {
        "encoder": params["encoder"],
        "h": int(params["h"]),
        "m": int(params["m"]),
        "d": int(c["d"]),
    }


def _sin_redes(resultado: dict) -> dict:
    """Resultado por semilla sin las redes (solo predicciones y tablas)."""
    return {
        clave: valor
        for clave, valor in resultado.items()
        if clave not in ("net", "pre_net", "dinamica")
    }


def _media_o_none(valores) -> float | None:
    """Media de los valores finitos; `None` si no hay ninguno."""
    finitos = [float(v) for v in valores if np.isfinite(v)]
    return float(np.mean(finitos)) if finitos else None


def search_koopman(
    ventanas: list,
    configs: list[dict],
    params: dict,
    tolerancia: float = 0.02,
) -> tuple[dict, list[dict], dict, dict]:
    """Busqueda por ventana `valid` con `D_KOOP` y 3 semillas (design 7).

    Cada config se ajusta con las semillas de `params` y se predice `valid`
    (media de semillas). Con las filas comunes de las configs de la ventana se
    acumula el `rmse_pond` por serie y el tp/fp/fn del `ICAP_zona`. `rmse_rec` y
    `lambda_max` son medias de ventanas y semillas. La elegida es la de
    `dmdc.choose_elegida`. Devuelve `(elegida, rows, seleccion, artefactos)`;
    `artefactos[(ventana, d, semilla)]` guarda las predicciones y tablas para
    reutilizarlas en el reajuste (sin redes).
    """
    configs = list(configs)
    semillas = int(params.get("semillas", 3))
    seed = int(params.get("seed", 0))
    total = len(configs)
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    rmses: list[list[float]] = [[] for _ in range(total)]
    lambdas: list[list[float]] = [[] for _ in range(total)]
    artefactos: dict[tuple[str, int, int], dict] = {}

    for ventana in ventanas:
        datos: list[dict] = []
        for c in configs:
            config = _config_koop(params, c)
            resultados = [
                _ajustar_semilla(ventana, config, params, "valid", seed + k)
                for k in range(semillas)
            ]
            for r in resultados:
                artefactos[(ventana.nombre, int(c["d"]), int(r["semilla"]))] = (
                    _sin_redes(r)
                )
            datos.append(_ensamblar(ventana, config, params, "valid", seed, resultados))
        for i, dato in enumerate(datos):
            rmses[i].append(dato["rmse_rec"])
            lambdas[i].append(dato["lambda_max"])
        preds = [dato["predicciones"]["aprendida"]["valid"] for dato in datos]
        filas = dmd.common_rows(preds)
        if not filas.size or not filas.any():
            continue
        ini, fin = ventana.tramos["valid"]
        target = ventana.target[ini : fin + 1][filas]
        for i, pred in enumerate(preds):
            for s in range(target.shape[1]):
                valor = metrics.rmse_pond(
                    target[:, s], pred[filas][:, s], ventana.umbrales[s]
                )
                if not np.isnan(valor):
                    valores[i].append(float(valor))
            tp, fp, fn, tn, _dias = dmdc._icap_counts(
                ventana, pred, "valid", filas=filas
            )
            conteos[i][0] += tp
            conteos[i][1] += fp
            conteos[i][2] += fn
            conteos[i][3] += tn

    rows: list[dict] = []
    for i, c in enumerate(configs):
        tp, fp, fn, tn = conteos[i]
        vals = valores[i]
        rows.append(
            {
                "config": dict(c),
                "puntaje": float(np.mean(vals)) if vals else None,
                "celdas": len(vals),
                "f1": dmdc._f1_from_counts(tp, fp, fn),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dias": tp + fp + fn + tn,
                "rmse_rec": _media_o_none(rmses[i]),
                "lambda_max": _media_o_none(lambdas[i]),
                "en_tolerancia": False,
                "elegida": False,
            }
        )
    indice = dmdc.choose_elegida(rows, tolerancia)
    rows[indice]["elegida"] = True
    elegida = dict(rows[indice]["config"])
    seleccion = dmdc.selection_summary(rows, tolerancia)
    seleccion["ventanas"] = [ventana.nombre for ventana in ventanas]
    return elegida, rows, seleccion, artefactos


def repass_koopman(
    ventanas: list, config: dict, params: dict, artefactos: dict
) -> dict:
    """Reajuste con la d elegida: reutiliza la busqueda y completa valid y test.

    Las 12 ventanas de la busqueda reutilizan sus resultados `(ventana, d,
    semilla)`. El resto de las valid y el test corren `_ajustar_semilla` (test:
    todo su train, `E` epocas). Devuelve `arrays[variante][(ventana, tramo)]`
    (µg/m³) y las tablas de diagnostico concatenadas.
    """
    semillas = int(params.get("semillas", 3))
    seed = int(params.get("seed", 0))
    d = int(config["d"])
    arrays: dict[str, dict[tuple[str, str], np.ndarray]] = {
        variante: {} for variante in ("aprendida", "ridge", "pre")
    }
    linealidad: list[dict] = []
    error: list[dict] = []
    modos: list[dict] = []
    curvas: list[dict] = []

    for ventana in ventanas:
        tramo = "test" if "test" in ventana.tramos else "valid"
        resultados: list[dict] = []
        for k in range(semillas):
            semilla = seed + k
            clave = (ventana.nombre, d, semilla)
            if clave in artefactos:
                resultados.append(artefactos[clave])
            else:
                resultados.append(
                    _sin_redes(
                        _ajustar_semilla(ventana, config, params, tramo, semilla)
                    )
                )
        dato = _ensamblar(ventana, config, params, tramo, seed, resultados)
        for variante, tramos in dato["predicciones"].items():
            for nombre_tramo, valores in tramos.items():
                arrays[variante][(ventana.nombre, nombre_tramo)] = valores
        linealidad += dato["linealidad"]
        error += dato["error"]
        modos += dato["modos"]
        curvas += dato["curvas"]
    return {
        "arrays": arrays,
        "linealidad": linealidad,
        "error": error,
        "modos": modos,
        "curvas": curvas,
    }


def control_test_koopman(
    ventana_test, elegida: dict, mejor: dict, test_pred, params: dict
) -> dict:
    """Metricas de test de la elegida y de la mejor por `puntaje` (design 7).

    La elegida usa la prediccion de `test` ya hecha; la mejor se reajusta una vez
    mas solo si es otra config. `rmse_pond` y F1 con `dmdc._tramo_metrics`.
    """
    elegida_metrics = dmdc._tramo_metrics(ventana_test, test_pred, "test")
    if dict(mejor) == dict(elegida):
        mejor_metrics = dict(elegida_metrics)
    else:
        pred = ajustar_ventana(
            ventana_test, _config_koop(params, mejor), params, tramo="test"
        )["predicciones"]["aprendida"]["test"]
        mejor_metrics = dmdc._tramo_metrics(ventana_test, pred, "test")
    return {
        "mejor_rmse": {"config": dict(mejor), **mejor_metrics},
        "elegida": {"config": dict(elegida), **elegida_metrics},
    }


# --- Prueba corta (design 11, D57) -------------------------------------------
def _valor_epoca(curva, epoca, clave: str = "rmse_pond") -> float | None:
    """Valor de `clave` en la epoca pedida; `None` si no esta."""
    for punto in curva:
        if int(punto["epoca"]) == int(epoca):
            valor = punto.get(clave)
            if valor is None or not np.isfinite(valor):
                return None
            return float(valor)
    return None


def _curva_media(curvas, clave: str = "rmse_pond") -> dict[int, float]:
    """Media por epoca de varias curvas; omite las epocas sin valor finito."""
    acumulado: dict[int, list[float]] = {}
    for curva in curvas:
        for punto in curva:
            valor = punto.get(clave)
            if valor is None or not np.isfinite(valor):
                continue
            acumulado.setdefault(int(punto["epoca"]), []).append(float(valor))
    return {epoca: float(np.mean(valores)) for epoca, valores in sorted(acumulado.items())}


def _config_prueba(params: dict, d: int) -> dict:
    """Config de red de la prueba con el encoder de la campana."""
    return {
        "encoder": params["encoder"],
        "h": int(params["h"]),
        "m": int(params["m"]),
        "d": int(d),
    }


def _calentar_prueba(ventanas, config: dict, epocas: int, seed: int):
    """AE beta 0 de `epocas` en cada ventana; devuelve redes y segundos por epoca."""
    import time

    redes: dict[str, object] = {}
    inicio = time.perf_counter()
    for ventana in ventanas:
        pares = dmdc.train_pairs(ventana, int(config["h"]), m=int(config["m"]))
        net, _hist, _curvas = calentar_ae(pares, ventana, config, epocas, seed)
        redes[ventana.nombre] = net
    total = time.perf_counter() - inicio
    por_epoca = total / max(len(ventanas) * int(epocas), 1)
    return redes, float(por_epoca)


def _prueba_caso(
    ventanas,
    redes,
    config: dict,
    dinamica: str,
    inicio: str,
    con_calendario: bool,
    epocas: int,
    seed: int,
    con_epoca_0: bool = False,
):
    """Corre un caso de la prueba y devuelve sus filas, s/epoca y s/posterior.

    Cada ventana parte de su AE beta 0 (`redes`) y se entrena sola. `con_epoca_0`
    agrega el `rmse_pond` de valid antes de entrenar (la regla de `E` lo pide).
    """
    import copy
    import time

    h, m = int(config["h"]), int(config["m"])
    casos: dict[str, dict] = {}
    ent_total = 0.0
    post_total = 0.0
    for ventana in ventanas:
        pares = dmdc.train_pairs(ventana, h, m=m)
        net = copy.deepcopy(redes[ventana.nombre])
        din, info = _dinamica_inicial(
            net,
            pares,
            config,
            {"dinamica": dinamica, "inicio": inicio},
            con_calendario,
        )
        curva: list[dict] = []
        if con_epoca_0 and "valid" in ventana.tramos:
            A, B = _matriz_y_b(din)
            ini, fin = ventana.tramos["valid"]
            valor = aedmd._rmse_valid(
                ventana, net, {0.0: A}, {0.0: B}, h, m, (0.0,), ini, fin
            )[0.0]
            if np.isfinite(valor):
                curva.append({"epoca": 0, "rmse_pond": float(valor)})

        inicio_ent = time.perf_counter()
        ajuste = fit_koopman(net, din, pares, ventana, config, epocas, seed)
        ent_total += time.perf_counter() - inicio_ent

        inicio_post = time.perf_counter()
        z0, z1 = _latentes_pares(net, pares)
        c = np.asarray(pares.c, dtype=float) if con_calendario else None
        A_fin, B_fin = aedmd.ridge_latente(z0, c, z1, RIDGE_KOOP)
        _pred_tramo(
            ventana,
            net,
            A_fin,
            B_fin,
            config,
            "valid" if "valid" in ventana.tramos else "train",
        )
        post_total += time.perf_counter() - inicio_post

        casos[ventana.nombre] = {
            "curva": curva + ajuste["curva"],
            "lambda_max": float(ajuste["lambda_max"]),
            "cond": info["cond"],
            "negativos": int(info["negativos"]),
            "max_negativo": float(info["max_negativo"]),
            "modos_inicio": ajuste["modos_inicio"],
            "modos_final": ajuste["modos_final"],
        }
    por_epoca = ent_total / max(len(ventanas) * int(epocas), 1)
    por_post = post_total / max(len(ventanas), 1)
    return casos, float(por_epoca), float(por_post)


def _mediana_w_lin(ventanas, redes, config: dict) -> float | None:
    """Mediana de `w_lin` de las ventanas con el AE de `redes` y su ridge."""
    h, m = int(config["h"]), int(config["m"])
    valores: list[float] = []
    for ventana in ventanas:
        pares = dmdc.train_pairs(ventana, h, m=m)
        net = redes[ventana.nombre]
        z0, z1 = _latentes_pares(net, pares)
        A_r, B_r = aedmd.ridge_latente(z0, None, z1, RIDGE_KOOP)
        valor = medir_w_lin(net, A_r, B_r, pares, ventana, config)
        if np.isfinite(valor):
            valores.append(float(valor))
    return float(np.median(valores)) if valores else None


def cota_horas(tiempos, E0, E) -> float:
    """Cota en horas de una campana (D57): `150 (E0 t_pre + E t_ent) + 111 t_post`.

    `tiempos` trae segundos por epoca (`pre`, `ent`) y segundos por corrida
    (`post`); el resultado se pasa a horas.
    """
    pre = float(tiempos.get("pre", 0.0)) * float(E0 or 0)
    ent = float(tiempos.get("ent", 0.0)) * float(E or 0)
    post = float(tiempos.get("post", 0.0))
    return (PRUEBA_N_PRE * (pre + ent) + PRUEBA_N_POST * post) / 3600.0


def _r_max(modos) -> float | None:
    """`r` maximo de unos modos (`r` puede venir como lista)."""
    valores = [float(v) for v in (modos or {}).get("r", []) if np.isfinite(v)]
    return max(valores) if valores else None


def chequear_prueba(doc: dict) -> list[dict]:
    """Chequeos de parada e informativos de la prueba corta (D57).

    Paradas: libre con `|lambda|` > 1,05 o no finito, curva sin aplanar (`E`
    nula), modal peor que libre > 5 % (en la epoca `E`, media de las ventanas
    validas) y reales negativos recortados con `|lambda|` > 0,3. Informativos:
    `r` final, `cond(P)` y negativos recortados. `usar_neutro` es por encoder y
    no es parada (neutro <= 1,01x el precalentado en las mismas 2 ventanas).
    """
    casos = doc.get("casos") or {}
    epocas = doc.get("epocas")
    E = doc.get("E")
    E_uso = int(E) if E is not None else int(epocas or 0)
    chequeos: list[dict] = []

    libre = casos.get("libre") or {}
    lambdas = [c.get("lambda_max") for c in libre.values()]
    valor = None
    parada = False
    if lambdas:
        finitos = [float(v) for v in lambdas if v is not None and np.isfinite(v)]
        if len(finitos) != len(lambdas):
            valor, parada = float("nan"), True
        else:
            valor = max(finitos)
            parada = bool(valor > 1.05)
    chequeos.append(
        {"nombre": "libre", "valor": valor, "umbral": 1.05, "parada": parada}
    )

    modal = casos.get("modal") or {}
    if modal:
        chequeos.append(
            {
                "nombre": "curva",
                "valor": None if E is None else int(E),
                "umbral": epocas,
                "parada": E is None,
            }
        )
    else:
        chequeos.append(
            {"nombre": "curva", "valor": None, "umbral": epocas, "parada": False}
        )

    validos = [
        nombre
        for nombre, caso in libre.items()
        if np.isfinite(caso.get("lambda_max", np.nan))
        and float(caso["lambda_max"]) <= 1.05
    ]
    razon = None
    if validos:
        libres: list[float] = []
        modales: list[float] = []
        for nombre in validos:
            l_val = _valor_epoca(libre[nombre].get("curva", []), E_uso)
            m_val = _valor_epoca(
                (modal.get(nombre) or {}).get("curva", []), E_uso
            )
            if l_val is None or m_val is None or l_val == 0:
                continue
            libres.append(l_val)
            modales.append(m_val)
        if libres:
            razon = (float(np.mean(modales)) - float(np.mean(libres))) / float(
                np.mean(libres)
            )
    chequeos.append(
        {
            "nombre": "modal_vs_libre",
            "valor": razon,
            "umbral": 0.05,
            "parada": bool(razon is not None and razon > 0.05),
        }
    )

    max_negativo = None
    if modal:
        valores = [float(c.get("max_negativo", 0.0)) for c in modal.values()]
        max_negativo = max(valores) if valores else None
    chequeos.append(
        {
            "nombre": "real_negativo",
            "valor": max_negativo,
            "umbral": 0.3,
            "parada": bool(max_negativo is not None and max_negativo > 0.3),
        }
    )

    rs = [_r_max(c.get("modos_final")) for c in modal.values()]
    rs = [v for v in rs if v is not None]
    chequeos.append(
        {
            "nombre": "r",
            "valor": max(rs) if rs else None,
            "umbral": 0.995,
            "parada": False,
        }
    )
    conds = [
        float(c["cond"])
        for c in modal.values()
        if c.get("cond") is not None and np.isfinite(c.get("cond"))
    ]
    chequeos.append(
        {
            "nombre": "cond_P",
            "valor": max(conds) if conds else None,
            "umbral": None,
            "parada": False,
        }
    )
    negativos = [int(c.get("negativos", 0)) for c in modal.values()]
    chequeos.append(
        {
            "nombre": "negativos",
            "valor": {
                "cantidad": int(sum(negativos)),
                "max": max_negativo,
            },
            "umbral": None,
            "parada": False,
        }
    )

    neutro = casos.get("neutro") or {}
    comunes = [nombre for nombre in neutro if nombre in modal]
    razon_neutro = None
    if comunes:
        n_vals = [
            _valor_epoca(neutro[n].get("curva", []), E_uso) for n in comunes
        ]
        p_vals = [
            _valor_epoca(modal[n].get("curva", []), E_uso) for n in comunes
        ]
        if all(v is not None for v in n_vals + p_vals) and np.mean(p_vals) > 0:
            razon_neutro = float(np.mean(n_vals)) / float(np.mean(p_vals))
    chequeos.append(
        {
            "nombre": "usar_neutro",
            "valor": bool(razon_neutro is not None and razon_neutro <= 1.01),
            "umbral": 1.01,
            "parada": False,
            "razon": razon_neutro,
        }
    )
    return chequeos


def _model_prueba(
    ventanas,
    params: dict,
    escritor=None,
    epocas: int = PRUEBA_EPOCAS,
    d: int = PRUEBA_D,
    dims_lin=PRUEBA_DIMS_LIN,
    minimo: int = PRUEBA_MINIMO,
) -> dict:
    """Prueba corta de un encoder (design 11, D57): mide `E0`, `E` y `w_lin`.

    Etapa 1: AE beta 0 de `epocas` en cada ventana con la curva de `L_rec` de
    valid -> `E0`. Etapa 2: AE beta 0 de `E0` (base de todos los casos) y los 4
    casos (modal, libre, neutro sin calendario y modal con calendario). La curva
    de `rmse_pond` del modal (media de las ventanas, con la epoca 0) da `E`;
    `w_lin` es la mediana de las ventanas en `dims_lin`. `escritor(doc)` se llama
    tras cada caso (en AWS reescribe `zona/prueba.json`).
    """
    h, m = int(params["h"]), int(params["m"])
    seed = int(params.get("seed", PRUEBA_SEMILLA))
    encoder = params["encoder"]
    doc: dict = {
        "encoder": encoder,
        "epocas": int(epocas),
        "d": int(d),
        "ventanas": [ventana.nombre for ventana in ventanas],
        "E0": None,
        "E": None,
        "w_lin": {},
        "tiempos": {},
        "casos": {},
        "chequeos": [],
    }

    def publicar() -> None:
        doc["chequeos"] = chequear_prueba(doc)
        if escritor is not None:
            escritor(doc)

    publicar()

    config = _config_prueba(params, d)
    curvas_rec: list[list[dict]] = []
    import time

    inicio = time.perf_counter()
    for ventana in ventanas:
        pares = dmdc.train_pairs(ventana, h, m=m)
        _net, _hist, curva = calentar_ae(
            pares, ventana, config, epocas, seed, curva=True
        )
        curvas_rec.append(curva)
    doc["tiempos"]["etapa1_s"] = float(time.perf_counter() - inicio)
    curva_pre = _curva_media(curvas_rec, "rec")
    doc["curva_pre"] = curva_pre
    E0 = regla_epocas(curva_pre, minimo=minimo)
    doc["E0"] = None if E0 is None else int(E0)
    publicar()

    E0_uso = int(E0) if E0 is not None else int(epocas)
    redes, t_pre = _calentar_prueba(ventanas, config, E0_uso, seed)
    doc["tiempos"]["pre"] = t_pre
    publicar()

    caso, t_ent, t_post = _prueba_caso(
        ventanas,
        redes,
        config,
        "modal",
        "precalentado",
        False,
        epocas,
        seed,
        con_epoca_0=True,
    )
    doc["casos"]["modal"] = caso
    doc["tiempos"]["ent"] = t_ent
    doc["tiempos"]["post"] = t_post
    curva_modal = _curva_media(
        [c.get("curva", []) for c in caso.values()], "rmse_pond"
    )
    doc["curva"] = curva_modal
    E = regla_epocas(curva_modal, minimo=minimo)
    doc["E"] = None if E is None else int(E)
    publicar()

    doc["casos"]["libre"], _t, _p = _prueba_caso(
        ventanas[:2],
        redes,
        config,
        "libre",
        "precalentado",
        False,
        epocas,
        seed,
    )
    publicar()

    doc["casos"]["neutro"], _t, _p = _prueba_caso(
        ventanas[:2],
        redes,
        config,
        "modal",
        "neutro",
        False,
        epocas,
        seed,
    )
    publicar()

    caso_cal, t_ent_cal, _p = _prueba_caso(
        ventanas[:1],
        redes,
        config,
        "modal",
        "precalentado",
        True,
        epocas,
        seed,
    )
    doc["casos"]["calendario"] = caso_cal
    doc["tiempos"]["calendario_s"] = t_ent_cal
    publicar()

    for dim in dims_lin:
        redes_dim = (
            redes
            if int(dim) == int(d)
            else _calentar_prueba(
                ventanas, _config_prueba(params, int(dim)), E0_uso, seed
            )[0]
        )
        valor = _mediana_w_lin(ventanas, redes_dim, _config_prueba(params, int(dim)))
        doc["w_lin"][str(int(dim))] = valor
    E_uso = int(E) if E is not None else int(epocas)
    doc["cota_horas"] = float(cota_horas(doc["tiempos"], E0_uso, E_uso))
    publicar()
    return doc


def _config_extra(params: dict, elegida: dict) -> dict:
    """Seccion `koopman` de `zona/params.json` (design 8)."""
    return {
        "encoder": params["encoder"],
        "entradas": list(params["entradas"]),
        "d": int(elegida["d"]),
        "epocas": int(params["epocas"]),
        "epocas_pre": int(params["epocas_pre"]),
        "w_lin": {str(clave): float(valor) for clave, valor in params["w_lin"].items()},
        "K": list(K_PASOS),
        "dinamica": params["dinamica"],
        "inicio": params["inicio"],
    }


def model(frame, params: dict, escritor=None):
    """Run multiserie `zona` de `koopman` (D55, design 8).

    Busqueda en las 12 ventanas `valid` de `ventanas_busqueda`, reajuste con la
    `d` elegida (valid y test) y control de test. Devuelve `(predicciones,
    diagnostic)`: `diagnostic` trae las variantes `@ridge` y `@pre` como
    `predicciones` y los `archivos` que `zona` escribe en `zona/`. Con
    `params.prueba` corre la prueba corta (design 11) y devuelve predicciones
    vacias; `escritor(doc)` reescribe `zona/prueba.json` tras cada caso.
    """
    from .zona_frame import ventana_data

    if params.get("prueba"):
        ventanas = [ventana_data(frame, nombre) for nombre in VENTANAS_PRUEBA]
        doc = _model_prueba(ventanas, params, escritor=escritor)
        extra = {
            "entradas": list(params["entradas"]),
            "dim_estado": dmdc.state_dim(
                ventanas[0], int(params["h"]), int(params["m"])
            ),
            "meteo": list(frame.meteo_series),
            "control": []
            if frame.calendario is None
            else list(frame.calendario.columns),
            "koopman": {
                "encoder": params["encoder"],
                "entradas": list(params["entradas"]),
                "d": int(PRUEBA_D),
                "prueba": True,
                "epocas": int(PRUEBA_EPOCAS),
                "epocas_pre": doc.get("E0"),
                "w_lin": doc.get("w_lin", {}),
                "K": list(K_PASOS),
            },
        }
        diagnostic = {
            "elegida": {"d": int(PRUEBA_D)},
            "configs": [],
            "control_test": None,
            "variantes": {},
            "archivos": {},
            "extra": extra,
        }
        return {slug: {} for slug in frame.slugs}, diagnostic

    nombres = [*partition.windows(), partition.TEST_WINDOW]
    ventanas = [ventana_data(frame, nombre) for nombre in nombres]
    busqueda_nombres = set(aedmd.ventanas_busqueda(params["paso_ventanas"]))
    busqueda = [v for v in ventanas[:-1] if v.nombre in busqueda_nombres]

    elegida, rows, _seleccion, artefactos = search_koopman(
        busqueda,
        CONFIGS_KOOP,
        params,
        tolerancia=float(params.get("tolerancia", 0.02)),
    )
    mejor = min(
        (row for row in rows if row.get("puntaje") is not None),
        key=lambda row: row["puntaje"],
    )["config"]

    cfg_elegida = _config_koop(params, elegida)
    repaso = repass_koopman(ventanas, cfg_elegida, params, artefactos)
    arrays = repaso["arrays"]

    test_ventana = ventanas[-1]
    control = control_test_koopman(
        test_ventana,
        elegida,
        mejor,
        arrays["aprendida"][(test_ventana.nombre, "test")],
        params,
    )

    predicciones = dmdc._series_predict(arrays["aprendida"], ventanas, frame.slugs)
    variantes = {
        "ridge": dmdc._series_predict(arrays["ridge"], ventanas, frame.slugs),
        "pre": dmdc._series_predict(arrays["pre"], ventanas, frame.slugs),
    }
    archivos = {
        "koopman_linealidad": pd.DataFrame(repaso["linealidad"]),
        "koopman_error": pd.DataFrame(repaso["error"]),
        "koopman_modos": pd.DataFrame(repaso["modos"]),
        "koopman_curvas": {"curvas": repaso["curvas"]},
    }
    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(ventanas[0], cfg_elegida["h"], cfg_elegida["m"]),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "koopman": _config_extra(params, elegida),
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }
    diagnostic = {
        "configs": rows,
        "elegida": elegida,
        "control_test": control,
        "variantes": variantes,
        "archivos": archivos,
        "extra": extra,
    }
    return predicciones, diagnostic
