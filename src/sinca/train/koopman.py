"""Koopman con dinamica modal entrenable (`koopman`, D55).

`torch` se importa dentro de las funciones, igual que `aedmd`, para que
`config.py` registre el modelo sin cargar la dependencia.

Estado de entrada: el de `ae_dmd` (`dmdc.states_in`); la dinamica es
`z_{t+1} = A z_t + B c_t`, con `A` modal, `B` solo para el calendario y la
meteo por el encoder.
"""
from __future__ import annotations

import numpy as np

from . import aedmd, dmd, dmdc

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

# Pasos del entrenamiento y del diagnostico (D55: K = {1, 4, 8, 12, 16, 20, 24}).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
D_KOOP: tuple[int, ...] = (64, 128)
CONFIGS_KOOP: list[dict] = [{"d": d} for d in D_KOOP]
# Ventanas de la prueba corta (design 11): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")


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
            # MLP por hora sobre el MP (6 -> 32) y una GRU de 1 capa de 64.
            self.mp_hora = nn.Sequential(nn.Linear(SERIES_MP, 32), nn.ReLU())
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
            # El estado trae la hora `t` primero; la GRU la lee al final.
            secuencia = torch.flip(mp, dims=(-1,)).transpose(1, 2)  # (n, h, 6)
            horas = self.mp_hora(secuencia)
            salida, _ = self.gru(horas)
            ultimo = salida[:, -1]
            plano = met.reshape(len(x), -1)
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
    ini, fin = ventana.tramos["valid"]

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


def model(frame, params: dict):
    """Run multiserie `zona` de `koopman`."""
    raise NotImplementedError("koopman: pendiente de implementar")
