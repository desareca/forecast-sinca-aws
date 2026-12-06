"""Autoencoder con dinamica lineal latente por ridge (`ae_dmd`, D47).

`torch` se importa dentro de las funciones: `config.py` registra el modelo sin
cargar la dependencia (el job de ingesta y el dashboard no la necesitan).

Estado de entrada: el aumentado de `dmdc.states_in` (instante `t` primero, series
internas): MP `6*h` y meteo `5*m`, en ese orden. Los pares son los de
`dmdc.pairs_in`. La dinamica latente es `z_{t+1} = A z_t + B c_t` (ridge, D47).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dmd, dmdc

SERIES_MP = dmdc.SERIES_MP  # 6
SERIES_METEO = dmdc.SERIES_METEO  # 5
HORIZONTE = 24  # pasos del rollout latente (D47)
LR = 1e-3
BATCH = 256
ENCODERS = ("mlp", "conv1d")


def _conv_out(largo: int, kernel: int, stride: int, pad: int) -> int:
    return (largo + 2 * pad - kernel) // stride + 1


def _canales(x, h: int, m: int):
    """Separa el estado `(n, 6h + 5m)` en MP `(n, 6, h)` y meteo `(n, 5, m)`.

    El orden del estado es `lag * series + serie` (instante `t` primero), igual que
    `dmd.delay_states`; por eso un reshape a `(n, lag, serie)` y un `swapaxes`
    dejan `(serie, lag)`. Sirve para arrays de numpy y de torch.
    """
    n = x.shape[0]
    mp = x[:, : SERIES_MP * h].reshape(n, h, SERIES_MP).swapaxes(1, 2)
    met = x[:, SERIES_MP * h :].reshape(n, m, SERIES_METEO).swapaxes(1, 2)
    return mp, met


def build_net(encoder: str, h: int, m: int, d: int):
    """Red con encoder (`mlp` o `conv1d`) y decoder comun. Devuelve un `nn.Module`.

    `net.encode(x)` va de `(n, 6h + 5m)` a `(n, d)`; `net.decode(z)` de `(n, d)` a
    `(n, 6h)` (bloque MP, instante `t` primero, sin activacion final).
    """
    import torch
    from torch import nn

    if encoder not in ENCODERS:
        raise ValueError(f"encoder desconocido: {encoder}")
    dim = SERIES_MP * h + SERIES_METEO * m

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h, self.m, self.kind = h, m, encoder
            if encoder == "mlp":
                self.enc = nn.Sequential(
                    nn.Linear(dim, 512),
                    nn.ReLU(),
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    nn.Linear(256, d),
                )
            else:
                self.mp = nn.Sequential(
                    nn.Conv1d(SERIES_MP, 32, 5, stride=2, padding=2),
                    nn.ReLU(),
                    nn.Conv1d(32, 64, 5, stride=2, padding=2),
                    nn.ReLU(),
                    nn.Flatten(),
                )
                self.met = nn.Sequential(
                    nn.Conv1d(SERIES_METEO, 16, 3, padding=1),
                    nn.ReLU(),
                    nn.Flatten(),
                )
                largo = _conv_out(_conv_out(h, 5, 2, 2), 5, 2, 2)
                flat = 64 * largo + 16 * m
                self.enc = nn.Sequential(
                    nn.Linear(flat, 256), nn.ReLU(), nn.Linear(256, d)
                )
            self.dec = nn.Sequential(
                nn.Linear(d, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, SERIES_MP * h),
            )

        def encode(self, x):
            if self.kind == "mlp":
                return self.enc(x)
            mp, met = _canales(x, self.h, self.m)
            return self.enc(torch.cat([self.mp(mp), self.met(met)], dim=1))

        def decode(self, z):
            return self.dec(z)

    return Net()


# --- Dinamica latente (design 4) -----------------------------------------------
def ridge_latente(z0, c, z1, epsilon: float):
    """Ridge cerrado de `z1 ~ z0 A' + c B'` con `lambda = epsilon * sigma_1(z0)^2`.

    Devuelve `(A, B)`; `B` es None sin control (`c` None o sin columnas).
    """
    z0 = np.asarray(z0, dtype=float)
    z1 = np.asarray(z1, dtype=float)
    d = z0.shape[1]
    con_control = c is not None and np.shape(c)[1] > 0
    x = np.hstack([z0, np.asarray(c, dtype=float)]) if con_control else z0
    s = np.linalg.svd(z0, compute_uv=False)
    lam = float(epsilon) * float(s[0]) ** 2 if s.size else 0.0
    k = x.shape[1]
    # Minimos cuadrados aumentados: ||z1 - x W||^2 + lam ||W||^2.
    aug_x = np.vstack([x, np.sqrt(lam) * np.eye(k)])
    aug_y = np.vstack([z1, np.zeros((k, d))])
    w = np.linalg.lstsq(aug_x, aug_y, rcond=None)[0]
    A = w[:d].T
    B = w[d:].T if con_control else None
    return A, B


def rollout_latente(z, A, B, c, pasos: int):
    """`z_{k} = A z_{k-1} + B c_{k-1}` para `k` = 1..`pasos`.

    `z` es `(n, d)`; `c` es `(n, pasos, q)` con `c[:, k]` = control de `t+k` (None
    sin control). Devuelve `(n, pasos, d)` con `z_1..z_pasos`. Sirve para numpy y
    torch (la misma ecuacion).
    """
    salidas = []
    for k in range(pasos):
        z = z @ A.T
        if B is not None:
            z = z + c[:, k] @ B.T
        salidas.append(z)
    if isinstance(z, np.ndarray):
        return np.stack(salidas, axis=1)
    import torch

    return torch.stack(salidas, dim=1)


# --- Entrenamiento (design 5) ----------------------------------------------------
def _pasos_entrenamiento(pasos: int) -> np.ndarray:
    """Pasos del horizonte de la perdida de prediccion, repartidos hasta 24."""
    return np.round(np.arange(1, pasos + 1) * HORIZONTE / pasos).astype(int)


def _ridge_con(net, x0, x1, c, epsilon: float):
    """A y B del encoder actual, sin gradiente (numpy)."""
    import torch

    with torch.no_grad():
        z0 = net.encode(x0).numpy().astype(float)
        z1 = net.encode(x1).numpy().astype(float)
    return ridge_latente(z0, c, z1, epsilon)


def fit_ae(pares, ventana, config: dict, beta: float, epocas: int, seed: int, pasos: int):
    """Entrena el AE de una ventana. Devuelve `(net, A, B, historial)`.

    `config` trae `encoder`, `h`, `m`, `d` y `ridge`. `L = L_rec + beta * L_pred`:
    `L_rec` reconstruye el bloque MP de `x_t`; `L_pred` (solo beta > 0) hace el
    rollout latente de 24 pasos con `A`, `B` de la epoca y compara los `pasos`
    instantes de MP. El historial tiene por epoca `{rec, pred}` (`pred` None si
    beta = 0). `A` y `B` finales salen del encoder final.
    """
    import torch

    h, m, d = int(config["h"]), int(config["m"]), int(config["d"])
    epsilon = float(config["ridge"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")

    torch.manual_seed(int(seed))
    net = build_net(config["encoder"], h, m, d)
    opt = torch.optim.Adam(net.parameters(), lr=LR)

    x0_np = np.asarray(pares.x0, dtype=float)
    x1_np = np.asarray(pares.x1, dtype=float)
    c_np = np.asarray(pares.c, dtype=float)
    x0 = torch.tensor(x0_np, dtype=torch.float32)
    x1 = torch.tensor(x1_np, dtype=torch.float32)
    n = len(x0)
    con_control = c_np.shape[1] > 0

    # Filas de la prediccion: t + 24 dentro del train y target finito.
    _, fin_train = ventana.tramos["train"]
    t = np.asarray(pares.pos, dtype=int) - 1
    ks = _pasos_entrenamiento(pasos)
    usa_pred = beta > 0
    if usa_pred:
        fila_ok = t + HORIZONTE <= fin_train
        tt = np.where(fila_ok, t, 0)
        pos_obj = tt[:, None] + ks[None, :]
        target_np = np.asarray(ventana.z, dtype=float)[pos_obj][:, :, :SERIES_MP]
        ok_t = np.isfinite(target_np).all(axis=(1, 2))
        if con_control:
            pos_c = tt[:, None] + np.arange(HORIZONTE)[None, :]
            cseq_np = np.asarray(ventana.c, dtype=float)[pos_c]
            ok_c = np.isfinite(cseq_np).all(axis=(1, 2))
        else:
            cseq_np = np.zeros((n, HORIZONTE, 0))
            ok_c = np.ones(n, dtype=bool)
        mascara = fila_ok & ok_t & ok_c
        target = torch.tensor(np.nan_to_num(target_np), dtype=torch.float32)
        cseq = torch.tensor(np.nan_to_num(cseq_np), dtype=torch.float32)
        mask = torch.tensor(mascara, dtype=torch.float32)
        ks_t = torch.tensor(ks - 1, dtype=torch.long)

    historial: list[dict] = []
    A = B = None
    for _ in range(int(epocas)):
        if usa_pred:
            # A, B constantes de la epoca (beta = 1): encoder actual, sin gradiente.
            A_np, B_np = _ridge_con(net, x0, x1, c_np, epsilon)
            A_t = torch.tensor(A_np, dtype=torch.float32)
            B_t = None if B_np is None else torch.tensor(B_np, dtype=torch.float32)
        suma_rec = 0.0
        suma_pred = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            idx = perm[i : i + BATCH]
            xb = x0[idx]
            z = net.encode(xb)
            rec = net.decode(z)
            l_rec = torch.mean((rec - xb[:, : SERIES_MP * h]) ** 2)
            loss = l_rec
            suma_rec += float(l_rec.detach())
            if usa_pred:
                mb = mask[idx]
                zs = rollout_latente(
                    z, A_t, B_t, cseq[idx] if con_control else None, HORIZONTE
                )
                sel = zs[:, ks_t].reshape(-1, d)
                pred = net.decode(sel).reshape(len(idx), len(ks), SERIES_MP * h)
                pred = pred[:, :, :SERIES_MP]
                err = ((pred - target[idx]) ** 2).mean(dim=2)
                l_pred = (err * mb[:, None]).sum() / (mb.sum() * len(ks)).clamp(min=1.0)
                loss = loss + beta * l_pred
                suma_pred += float(l_pred.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            lotes += 1
        historial.append(
            {
                "rec": suma_rec / lotes,
                "pred": (suma_pred / lotes) if usa_pred else None,
            }
        )

    # Ridge final con el encoder final.
    A, B = _ridge_con(net, x0, x1, c_np, epsilon)
    net.eval()
    return net, A, B, historial


# --- Prediccion, reconstruccion y ensamble (design 6 y 7) -------------------------
def _lo(ventana, h: int, m: int, ini: int) -> int:
    """Primera posicion con estado completo: `max(ini, h-1, m-1 si hay meteo)`."""
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    return max(ini, h - 1, meteo_lo)


def _control_pasos(ventana, lo: int, fin: int) -> np.ndarray:
    """`(n, HORIZONTE, q)` con `c[t+k]` para cada `t` en `[lo, fin]`; NaN fuera de rango."""
    c = np.asarray(ventana.c, dtype=float)
    cseq = np.full((fin - lo + 1, HORIZONTE, c.shape[1]), np.nan)
    for k in range(HORIZONTE):
        idx = np.arange(lo, fin + 1) + k
        ok = idx < len(c)
        cseq[ok, k] = c[idx[ok]]
    return cseq


def predict_range_ae(ventana, modelo, A, B, h: int, m: int, ini: int, fin: int) -> np.ndarray:
    """Prediccion `(horas, 6)` en µg/m³ de `[ini, fin]` con el AE y la dinamica latente.

    Por fila `t`: `z_t = enc(x_t)`, 24 pasos latentes con `c_t .. c_{t+23}`, se decodifica
    el instante `t+k` de cada paso y se promedia. NaN donde `dmdc.predict` daria NaN
    (estado no finito o fila `t` de MP interpolada). Solo usa datos hasta `t`.
    """
    import torch

    n = fin - ini + 1
    out = np.full((max(n, 0), SERIES_MP), np.nan)
    if n <= 0:
        return out
    lo = _lo(ventana, h, m, ini)
    if lo > fin:
        return out
    states = dmdc.states_in(ventana, h, lo, fin, m)
    mask = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
    d = int(A.shape[0])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    c_t = None
    if B is not None:
        cseq = _control_pasos(ventana, lo, fin)
        mask &= np.isfinite(cseq).all(axis=(1, 2))
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
        B_t = torch.tensor(np.asarray(B, dtype=float), dtype=torch.float32)
    else:
        B_t = None
    with torch.no_grad():
        z = modelo.encode(x)
        zs = rollout_latente(z, A_t, B_t, c_t, HORIZONTE)
        dec = modelo.decode(zs.reshape(-1, d)).reshape(len(x), HORIZONTE, -1)
        pred_z = dec[:, :, :SERIES_MP].mean(dim=1).numpy().astype(float)
    filas = pred_z * np.asarray(ventana.desv, dtype=float)[:SERIES_MP] + np.asarray(
        ventana.media, dtype=float
    )[:SERIES_MP]
    out[lo - ini :] = np.where(mask[:, None], filas, np.nan)
    return out


def _reconstruccion(ventana, modelo, h: int, m: int, ini: int, fin: int):
    """Reconstruccion del instante `t` `(horas, 6)` en µg/m³ y `rmse_rec` (z-score).

    `rmse_rec` usa las filas de `[ini, fin]` con la misma mascara de la prediccion y
    `z` finito en las 6 series; NaN si no hay filas.
    """
    import torch

    n = fin - ini + 1
    rec = np.full((max(n, 0), SERIES_MP), np.nan)
    if n <= 0:
        return rec, float("nan")
    lo = _lo(ventana, h, m, ini)
    if lo > fin:
        return rec, float("nan")
    states = dmdc.states_in(ventana, h, lo, fin, m)
    mask = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
    with torch.no_grad():
        r_z = modelo.decode(modelo.encode(x))[:, :SERIES_MP].numpy().astype(float)
    filas = r_z * np.asarray(ventana.desv, dtype=float)[:SERIES_MP] + np.asarray(
        ventana.media, dtype=float
    )[:SERIES_MP]
    rec[lo - ini :] = np.where(mask[:, None], filas, np.nan)
    objetivo = np.asarray(ventana.z, dtype=float)[lo : fin + 1, :SERIES_MP]
    sel = mask[:, None] & np.isfinite(objetivo)
    if not sel.any():
        return rec, float("nan")
    err = (r_z - objetivo)[sel]
    return rec, float(np.sqrt(np.mean(err**2)))


def ajustar_semillas(ventana, config: dict, params: dict, tramo: str = "valid") -> dict:
    """Entrena las semillas de una ventana y promedia prediccion y reconstruccion.

    `config` trae `encoder`, `h`, `m`, `d`, `ridge`; `params` trae `beta`, `epocas`,
    `semillas`, `seed` y `pasos_entrenamiento`. Predice y reconstruye el `tramo`
    (`valid` en la busqueda; `test` para `zona/`). Devuelve `pred` y `rec` medias
    (µg/m³), `historiales` (una lista por semilla), `rmse_rec` y `lambda_max` medios.
    """
    h, m = int(config["h"]), int(config["m"])
    pares = dmdc.train_pairs(ventana, h, m=m)
    ini, fin = ventana.tramos[tramo]
    preds: list[np.ndarray] = []
    recs: list[np.ndarray] = []
    historiales: list[list[dict]] = []
    rmses: list[float] = []
    lambdas: list[float] = []
    for k in range(int(params["semillas"])):
        net, A, B, historial = fit_ae(
            pares,
            ventana,
            config,
            float(params["beta"]),
            int(params["epocas"]),
            int(params["seed"]) + k,
            int(params["pasos_entrenamiento"]),
        )
        preds.append(predict_range_ae(ventana, net, A, B, h, m, ini, fin))
        rec, rmse = _reconstruccion(ventana, net, h, m, ini, fin)
        recs.append(rec)
        rmses.append(rmse)
        lambdas.append(float(np.max(np.abs(np.linalg.eigvals(A)))))
        historiales.append(historial)
    return {
        "pred": np.mean(preds, axis=0),
        "rec": np.mean(recs, axis=0),
        "historiales": historiales,
        "rmse_rec": float(np.mean(rmses)),
        "lambda_max": float(np.mean(lambdas)),
    }


def model(
    frame: pd.DataFrame, params: dict
) -> tuple[dict[tuple[str, str], pd.Series], dict | None]:
    """Provisorio hasta el Tramo 6."""
    raise NotImplementedError("ae_dmd en construccion")
