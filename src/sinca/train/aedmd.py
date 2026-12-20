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

from . import dmd, dmdc, logt, metrics, partition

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


def fit_ae(
    pares,
    ventana,
    config: dict,
    beta: float,
    epocas: int,
    seed: int,
    pasos: int,
    lr_baja_en: int | None = None,
    lr: float = LR,
    cal: dict | None = None,
    cortes=None,
    en_corte=None,
):
    """Entrena el AE de una ventana. Devuelve `(net, A, B, historial)`.

    `config` trae `encoder`, `h`, `m`, `d` y `ridge`. `L = L_rec + beta * L_pred`:
    `L_rec` reconstruye el bloque MP de `x_t`; `L_pred` (solo beta > 0) hace el
    rollout latente de 24 pasos con `A`, `B` de la epoca y compara los `pasos`
    instantes de MP. El historial tiene por epoca `{rec, pred}` (`pred` None si
    beta = 0). `A` y `B` finales salen del encoder final.

    `lr` es el lr inicial (D49, modo fijo del test); `lr_baja_en` (defecto
    `None`) divide ese lr por 2 una sola vez desde la epoca `lr_baja_en + 1`.
    `cortes` y `en_corte(epoca, red)`: tras cada epoca de `cortes` se llama al
    gancho con una copia de la red en modo `eval` (relanzamiento, design 2);
    sin `cortes` el entrenamiento queda igual.
    """
    import torch

    h, m, d = int(config["h"]), int(config["m"]), int(config["d"])
    epsilon = float(config["ridge"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")

    from . import calibracion, gec as gec_mod

    epoca_cal = cal is not None and str(cal.get("modo", "epoca")) == "epoca"
    control = bool(cal.get("control", False)) if epoca_cal else False
    alpha = float(cal.get("alpha", calibracion.ALPHA)) if epoca_cal else calibracion.ALPHA
    if epoca_cal:
        bloques = calibracion.bloques(ventana, h)
        xt_all = calibracion.media_movil_24h(ventana.raw)
        gec_all = gec_mod.zone_mask(ventana.index)
        a_vig = np.zeros(SERIES_MP)
        b_vig = np.ones(SERIES_MP)
        c_vig = np.zeros(SERIES_MP)

    torch.manual_seed(int(seed))
    net = build_net(config["encoder"], h, m, d)
    lr_actual = float(lr)
    opt = torch.optim.Adam(net.parameters(), lr=lr_actual)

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
    necesita_rollout = usa_pred or epoca_cal
    if necesita_rollout:
        fila_ok = t + HORIZONTE <= fin_train
        tt = np.where(fila_ok, t, 0)
        if con_control:
            pos_c = tt[:, None] + np.arange(HORIZONTE)[None, :]
            cseq_np = np.asarray(ventana.c, dtype=float)[pos_c]
            ok_c = np.isfinite(cseq_np).all(axis=(1, 2))
        else:
            cseq_np = np.zeros((n, HORIZONTE, 0))
            ok_c = np.ones(n, dtype=bool)
        cseq = torch.tensor(np.nan_to_num(cseq_np), dtype=torch.float32)
        ks_t = torch.tensor(ks - 1, dtype=torch.long)
    if usa_pred:
        pos_obj = tt[:, None] + ks[None, :]
        target_np = np.asarray(ventana.z, dtype=float)[pos_obj][:, :, :SERIES_MP]
        ok_t = np.isfinite(target_np).all(axis=(1, 2))
        mascara = fila_ok & ok_t & ok_c
        target = torch.tensor(np.nan_to_num(target_np), dtype=torch.float32)
        mask = torch.tensor(mascara, dtype=torch.float32)
    if epoca_cal:
        target_cal_np = np.asarray(ventana.target, dtype=float)[tt][:, :SERIES_MP]
        ok_y = fila_ok & np.isfinite(target_cal_np).all(axis=1) & ok_c
        target_cal = torch.tensor(np.nan_to_num(target_cal_np), dtype=torch.float32)
        mask_cal = torch.tensor(ok_y, dtype=torch.float32)
        umbral_np = np.asarray(ventana.umbrales, dtype=float)[:SERIES_MP]
        umbral_t = torch.tensor(umbral_np, dtype=torch.float32)
        desv_np = np.asarray(ventana.desv, dtype=float)[:SERIES_MP]
        sigma_t = torch.tensor(
            np.where(desv_np > 0, desv_np, 1.0), dtype=torch.float32
        )
        media_t = torch.tensor(
            np.asarray(ventana.media, dtype=float)[:SERIES_MP], dtype=torch.float32
        )
        pesos_cal = 1.0 + alpha * torch.clamp(target_cal - umbral_t, min=0.0)
        xt_np = np.asarray(xt_all, dtype=float)[t]
        z_cal_np = calibracion.exceso_v241(xt_np, umbral_np)
        z_cal = torch.tensor(z_cal_np, dtype=torch.float32)
        g_t = torch.tensor(gec_all[t].astype(float)[:, None], dtype=torch.float32)

    historial: list[dict] = []
    A = B = None
    cortes_set = set(int(c) for c in cortes) if cortes is not None else set()
    for idx_epoca in range(int(epocas)):
        epoca = idx_epoca + 1
        if lr_baja_en is not None and idx_epoca == int(lr_baja_en):
            # Una sola bajada (D49): desde la epoca `lr_baja_en + 1`.
            lr_actual = lr_actual / 2.0
            for grupo in opt.param_groups:
                grupo["lr"] = lr_actual
        if necesita_rollout:
            # A, B constantes de la epoca (beta = 1): encoder actual, sin gradiente.
            A_np, B_np = _ridge_con(net, x0, x1, c_np, epsilon)
            A_t = torch.tensor(A_np, dtype=torch.float32)
            B_t = None if B_np is None else torch.tensor(B_np, dtype=torch.float32)
        suma_rec = 0.0
        suma_pred = 0.0
        suma_cal = 0.0
        if epoca_cal:
            a_t = torch.tensor(a_vig, dtype=torch.float32)
            b_t = torch.tensor(b_vig, dtype=torch.float32)
            c_t = torch.tensor(c_vig, dtype=torch.float32)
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
            if necesita_rollout:
                zs = rollout_latente(
                    z, A_t, B_t, cseq[idx] if con_control else None, HORIZONTE
                )
                sel = zs[:, ks_t].reshape(-1, d)
                pred = net.decode(sel).reshape(len(idx), len(ks), SERIES_MP * h)
                pred = pred[:, :, :SERIES_MP]
                if usa_pred and not epoca_cal:
                    mb = mask[idx]
                    err = ((pred - target[idx]) ** 2).mean(dim=2)
                    l_pred = (err * mb[:, None]).sum() / (
                        mb.sum() * len(ks)
                    ).clamp(min=1.0)
                    loss = loss + beta * l_pred
                    suma_pred += float(l_pred.detach())
                if epoca_cal:
                    yhat = pred.mean(dim=1) * sigma_t + media_t
                    ycal = yhat + g_t[idx] * (
                        a_t + (b_t - 1.0) * yhat + c_t * z_cal[idx]
                    )
                    err = pesos_cal[idx] * (
                        (target_cal[idx] - ycal) / sigma_t
                    ) ** 2
                    mb = mask_cal[idx]
                    den = (mb[:, None] * pesos_cal[idx]).sum(dim=0).clamp(min=1.0)
                    l_cal = ((err * mb[:, None]).sum(dim=0) / den).mean()
                    loss = loss + l_cal
                    suma_cal += float(l_cal.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            lotes += 1
        datos_cal = None
        if epoca_cal:
            A_cal, B_cal = _ridge_con(net, x0, x1, c_np, epsilon)
            net.eval()
            datos_aj = _calibrar_epoca(
                ventana,
                net,
                A_cal,
                B_cal,
                h,
                m,
                bloques,
                alpha,
                xt_all,
                gec_all,
                control=control,
            )
            net.train()
            if not control:
                a_vig, b_vig, c_vig = calibracion.actualizar_v241(
                    (a_vig, b_vig, c_vig),
                    (
                        np.asarray(datos_aj["a"], dtype=float),
                        np.asarray(datos_aj["b"], dtype=float),
                        np.asarray(datos_aj["c"], dtype=float),
                    ),
                    epoca,
                )
            else:
                a_vig = np.zeros(SERIES_MP)
                b_vig = np.ones(SERIES_MP)
                c_vig = np.zeros(SERIES_MP)
            datos_cal = {
                "a": [float(v) for v in a_vig],
                "b": [float(v) for v in b_vig],
                "c": [float(v) for v in c_vig],
                "n": list(datos_aj["n"]),
                "epoca": int(epoca),
            }
        fila_hist = {
            "rec": suma_rec / lotes,
            "pred": (suma_pred / lotes) if usa_pred else None,
        }
        if epoca_cal:
            fila_hist["cal"] = suma_cal / lotes
            fila_hist.update(datos_cal)
        historial.append(fila_hist)
        if en_corte is not None and epoca in cortes_set:
            import copy

            red_corte = copy.deepcopy(net)
            for parametro in red_corte.parameters():
                parametro.grad = None
            red_corte.eval()
            with torch.no_grad():
                en_corte(int(epoca), red_corte)

    # Ridge final con el encoder final.
    A, B = _ridge_con(net, x0, x1, c_np, epsilon)
    net.eval()
    return net, A, B, historial


# --- Parada temprana sobre el mes de valid (design 3, D49) ---------------------
RIDGE_PERDIDA = 1e-4  # ridge de A en la perdida con beta > 0 (D49)
PARADA_DEFAULTS: dict = {
    "epocas_min": 15,
    "epocas_max": 60,
    "mejora_min": 0.005,
    "paciencia_lr": 3,
    "paciencia_parada": 5,
    "lr": 1e-3,
}


def _codifica(net, x: np.ndarray) -> np.ndarray:
    """`net.encode(x)` sin gradiente, de vuelta a numpy."""
    import torch

    with torch.no_grad():
        z = net.encode(torch.tensor(np.asarray(x, dtype=float), dtype=torch.float32))
    return z.numpy().astype(float)


def _operadores_ridge(z0, c, z1, ridges):
    """`{ridge: (A, B)}` con una sola SVD de `z0` (D49).

    `lambda = ridge * sigma_1(z0)^2`; las matrices normales se arman una vez y
    solo cambia la diagonal. `B` es `None` sin control.
    """
    z0 = np.asarray(z0, dtype=float)
    z1 = np.asarray(z1, dtype=float)
    d = z0.shape[1]
    s = np.linalg.svd(z0, compute_uv=False)
    sigma = float(s[0]) ** 2 if s.size else 0.0
    con_control = c is not None and np.shape(c)[1] > 0
    x = np.hstack([z0, np.asarray(c, dtype=float)]) if con_control else z0
    gram = x.T @ x
    rhs = x.T @ z1
    k = x.shape[1]
    out: dict[float, tuple[np.ndarray, np.ndarray | None]] = {}
    for ridge in ridges:
        lam = float(ridge) * sigma
        w = np.linalg.solve(gram + lam * np.eye(k), rhs)
        out[float(ridge)] = (w[:d].T, w[d:].T if con_control else None)
    return out


def _rmse_valid(
    ventana,
    net,
    A,
    B,
    h: int,
    m: int,
    ridges,
    ini: int,
    fin: int,
    datos_cal: dict | None = None,
    xt=None,
    gec_mask=None,
) -> dict:
    """`rmse_pond` de `valid` por ridge: media de las 6 series con valor finito.

    Con `datos_cal` aplica la calibracion V2+V4+V1 (`a`, `b`, `c`) a la
    prediccion antes de medir.
    """
    target = np.asarray(ventana.target, dtype=float)[ini : fin + 1]
    out: dict[float, float] = {}
    for ridge in ridges:
        pred = predict_range_ae(ventana, net, A[ridge], B[ridge], h, m, ini, fin)
        if datos_cal is not None:
            pred = _aplicar_cal_v241(
                ventana,
                pred,
                datos_cal,
                None if xt is None else xt[ini : fin + 1],
                None if gec_mask is None else gec_mask[ini : fin + 1],
            )
        valores = [
            metrics.rmse_pond(target[:, s], pred[:, s], ventana.umbrales[s])
            for s in range(target.shape[1])
        ]
        finitos = [float(v) for v in valores if np.isfinite(v)]
        out[float(ridge)] = float(np.mean(finitos)) if finitos else float("nan")
    return out


def _aplicar_cal_v241(
    ventana,
    pred: np.ndarray,
    datos: dict,
    xt: np.ndarray | None = None,
    gec_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Aplica V2+V4+V1 por serie a `pred` `(horas, 6)`."""
    from . import calibracion, gec as gec_mod

    if xt is None:
        xt = calibracion.media_movil_24h(ventana.raw)
    if gec_mask is None:
        gec_mask = gec_mod.zone_mask(ventana.index)
    out = np.empty_like(pred, dtype=float)
    for s in range(pred.shape[1]):
        out[:, s] = calibracion.aplicar_v241(
            pred[:, s],
            xt[:, s],
            ventana.umbrales[s],
            gec_mask,
            datos["a"][s],
            datos["b"][s],
            datos["c"][s],
        )
    return out


def _calibrar_epoca(
    ventana,
    net,
    A,
    B,
    h: int,
    m: int,
    bloques,
    alpha: float,
    xt_all,
    gec_all,
    control: bool = False,
) -> dict:
    """`a`, `b`, `c` y `n` por serie con la red de la epoca sobre los bloques."""
    from . import calibracion

    target = np.asarray(ventana.target, dtype=float)
    n_series = target.shape[1]
    ys, yhats, xts, gs = [], [], [], []
    for ini, fin in bloques.rangos:
        pred = predict_range_ae(ventana, net, A, B, h, m, ini, fin)
        sel = bloques.calibracion[ini : fin + 1]
        if not sel.any():
            continue
        ys.append(target[ini : fin + 1][sel])
        yhats.append(pred[sel])
        xts.append(np.asarray(xt_all)[ini : fin + 1][sel])
        gs.append(np.asarray(gec_all)[ini : fin + 1][sel])
    if ys:
        y = np.concatenate(ys, axis=0)
        yhat = np.concatenate(yhats, axis=0)
        xt = np.concatenate(xts, axis=0)
        g = np.concatenate(gs, axis=0)
    else:
        y = np.zeros((0, n_series), dtype=float)
        yhat = np.zeros((0, n_series), dtype=float)
        xt = np.zeros((0, n_series), dtype=float)
        g = np.zeros((0,), dtype=bool)
    a, b, c, n = [], [], [], []
    for s in range(n_series):
        if control:
            av, bv, cv = 0.0, 1.0, 0.0
        else:
            av, bv, cv = calibracion.ajustar_v241(
                y[:, s], yhat[:, s], xt[:, s], ventana.umbrales[s], g, alpha
            )
        a.append(float(av))
        b.append(float(bv))
        c.append(float(cv))
        n.append(int(np.sum(np.isfinite(y[:, s]) & np.isfinite(yhat[:, s]))))
    return {"a": a, "b": b, "c": c, "n": n}


def fit_ae_es(
    pares,
    ventana,
    config: dict,
    ridges,
    beta: float,
    seed: int,
    pasos: int,
    parada: dict | None = None,
    cal: dict | None = None,
    ridge_cal: float | None = None,
):
    """Entrena el AE de una ventana con parada temprana sobre el mes de `valid`.

    Una red por (d, ventana, semilla); los ridges comparten pesos. Al final de
    cada epoca se calcula `A` por ridge (una sola SVD de `z0`) y se mide el
    `rmse_pond` de `valid` con cada una; el valor vigilado es el menor de los
    ridges. Reglas de `parada` (D49, defectos en `PARADA_DEFAULTS`): la epoca 1
    siempre mejora; hay mejora si `val <= mejor * (1 - mejora_min)`; a las
    `paciencia_lr` sin mejora el lr se divide por 2 (una vez por racha y el
    contador no se reinicia); a las `paciencia_parada` se para, nunca antes de
    `epocas_min` ni despues de `epocas_max`. Con `beta > 0` la perdida usa
    `A` con `RIDGE_PERDIDA`. Restaura los pesos de la mejor epoca (en CPU).

    Devuelve `{"net", "mejor_epoca", "epocas", "baja_lr", "curvas", "A", "B"}`;
    `curvas` trae por epoca `epoca`, `rec`, `pred`, `lr` y `rmse_pond` por ridge;
    `A` y `B` son los del ridge de la mejor epoca. Sin filas evaluables en
    `valid` (2023-01) levanta `ValueError`: el llamador usa el modo fijo.
    """
    import torch

    h, m, d = int(config["h"]), int(config["m"]), int(config["d"])
    ridges = tuple(float(r) for r in ridges)
    reglas = {**PARADA_DEFAULTS, **(parada or {})}
    epocas_min = int(reglas["epocas_min"])
    epocas_max = int(reglas["epocas_max"])
    mejora_min = float(reglas["mejora_min"])
    paciencia_lr = int(reglas["paciencia_lr"])
    paciencia_parada = int(reglas["paciencia_parada"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")

    from . import calibracion, gec as gec_mod

    epoca_cal = cal is not None and str(cal.get("modo", "epoca")) == "epoca"
    control = bool(cal.get("control", False)) if epoca_cal else False
    alpha = float(cal.get("alpha", calibracion.ALPHA)) if epoca_cal else calibracion.ALPHA
    r_cal = float(config["ridge"]) if ridge_cal is None else float(ridge_cal)
    if epoca_cal:
        bloques = calibracion.bloques(ventana, h)
        xt_all = calibracion.media_movil_24h(ventana.raw)
        gec_all = gec_mod.zone_mask(ventana.index)
        a_vig = np.zeros(SERIES_MP)
        b_vig = np.ones(SERIES_MP)
        c_vig = np.zeros(SERIES_MP)

    ini, fin = ventana.tramos["valid"]
    torch.manual_seed(int(seed))
    net = build_net(config["encoder"], h, m, d)
    lr_actual = float(reglas["lr"])
    opt = torch.optim.Adam(net.parameters(), lr=lr_actual)

    x0_np = np.asarray(pares.x0, dtype=float)
    x1_np = np.asarray(pares.x1, dtype=float)
    c_np = np.asarray(pares.c, dtype=float)
    x0 = torch.tensor(x0_np, dtype=torch.float32)
    x1 = torch.tensor(x1_np, dtype=torch.float32)
    n = len(x0)
    con_control = c_np.shape[1] > 0

    _, fin_train = ventana.tramos["train"]
    t = np.asarray(pares.pos, dtype=int) - 1
    ks = _pasos_entrenamiento(pasos)
    usa_pred = beta > 0
    necesita_rollout = usa_pred or epoca_cal
    if necesita_rollout:
        fila_ok = t + HORIZONTE <= fin_train
        tt = np.where(fila_ok, t, 0)
        if con_control:
            pos_c = tt[:, None] + np.arange(HORIZONTE)[None, :]
            cseq_np = np.asarray(ventana.c, dtype=float)[pos_c]
            ok_c = np.isfinite(cseq_np).all(axis=(1, 2))
        else:
            cseq_np = np.zeros((n, HORIZONTE, 0))
            ok_c = np.ones(n, dtype=bool)
        cseq = torch.tensor(np.nan_to_num(cseq_np), dtype=torch.float32)
        ks_t = torch.tensor(ks - 1, dtype=torch.long)
    if usa_pred:
        pos_obj = tt[:, None] + ks[None, :]
        target_np = np.asarray(ventana.z, dtype=float)[pos_obj][:, :, :SERIES_MP]
        ok_t = np.isfinite(target_np).all(axis=(1, 2))
        mascara = fila_ok & ok_t & ok_c
        target = torch.tensor(np.nan_to_num(target_np), dtype=torch.float32)
        mask = torch.tensor(mascara, dtype=torch.float32)
    if epoca_cal:
        target_cal_np = np.asarray(ventana.target, dtype=float)[tt][:, :SERIES_MP]
        ok_y = fila_ok & np.isfinite(target_cal_np).all(axis=1) & ok_c
        target_cal = torch.tensor(np.nan_to_num(target_cal_np), dtype=torch.float32)
        mask_cal = torch.tensor(ok_y, dtype=torch.float32)
        umbral_np = np.asarray(ventana.umbrales, dtype=float)[:SERIES_MP]
        umbral_t = torch.tensor(umbral_np, dtype=torch.float32)
        desv_np = np.asarray(ventana.desv, dtype=float)[:SERIES_MP]
        sigma_t = torch.tensor(
            np.where(desv_np > 0, desv_np, 1.0), dtype=torch.float32
        )
        media_t = torch.tensor(
            np.asarray(ventana.media, dtype=float)[:SERIES_MP], dtype=torch.float32
        )
        pesos_cal = 1.0 + alpha * torch.clamp(target_cal - umbral_t, min=0.0)
        xt_np = np.asarray(xt_all, dtype=float)[t]
        z_cal_np = calibracion.exceso_v241(xt_np, umbral_np)
        z_cal = torch.tensor(z_cal_np, dtype=torch.float32)
        g_t = torch.tensor(gec_all[t].astype(float)[:, None], dtype=torch.float32)

    curvas: list[dict] = []
    baja_lr: list[int] = []
    mejor: float | None = None
    mejor_epoca = 0
    mejor_pesos: dict | None = None
    mejor_cal: dict | None = None
    contador = 0
    epocas = 0
    for epoca in range(1, epocas_max + 1):
        if necesita_rollout:
            # A, B de la perdida: encoder actual y ridge medio (design 3).
            ridge_loss = r_cal if epoca_cal else RIDGE_PERDIDA
            A_np, B_np = _ridge_con(net, x0, x1, c_np, ridge_loss)
            A_t = torch.tensor(A_np, dtype=torch.float32)
            B_t = None if B_np is None else torch.tensor(B_np, dtype=torch.float32)
        suma_rec = 0.0
        suma_pred = 0.0
        suma_cal = 0.0
        if epoca_cal:
            a_t = torch.tensor(a_vig, dtype=torch.float32)
            b_t = torch.tensor(b_vig, dtype=torch.float32)
            c_t = torch.tensor(c_vig, dtype=torch.float32)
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
            if necesita_rollout:
                zs = rollout_latente(
                    z, A_t, B_t, cseq[idx] if con_control else None, HORIZONTE
                )
                sel = zs[:, ks_t].reshape(-1, d)
                pred = net.decode(sel).reshape(len(idx), len(ks), SERIES_MP * h)
                pred = pred[:, :, :SERIES_MP]
                if usa_pred and not epoca_cal:
                    mb = mask[idx]
                    err = ((pred - target[idx]) ** 2).mean(dim=2)
                    l_pred = (err * mb[:, None]).sum() / (
                        mb.sum() * len(ks)
                    ).clamp(min=1.0)
                    loss = loss + beta * l_pred
                    suma_pred += float(l_pred.detach())
                if epoca_cal:
                    yhat = pred.mean(dim=1) * sigma_t + media_t
                    ycal = yhat + g_t[idx] * (
                        a_t + (b_t - 1.0) * yhat + c_t * z_cal[idx]
                    )
                    err = pesos_cal[idx] * (
                        (target_cal[idx] - ycal) / sigma_t
                    ) ** 2
                    mb = mask_cal[idx]
                    den = (mb[:, None] * pesos_cal[idx]).sum(dim=0).clamp(min=1.0)
                    l_cal = ((err * mb[:, None]).sum(dim=0) / den).mean()
                    loss = loss + l_cal
                    suma_cal += float(l_cal.detach())
            opt.zero_grad()
            loss.backward()
            opt.step()
            lotes += 1
        epocas = epoca

        datos_cal = None
        if epoca_cal:
            ridges_ops = tuple(dict.fromkeys([*ridges, r_cal]))
            ops = _operadores_ridge(
                _codifica(net, x0_np),
                c_np if con_control else None,
                _codifica(net, x1_np),
                ridges_ops,
            )
            net.eval()
            datos_aj = _calibrar_epoca(
                ventana,
                net,
                ops[r_cal][0],
                ops[r_cal][1],
                h,
                m,
                bloques,
                alpha,
                xt_all,
                gec_all,
                control=control,
            )
            net.train()
            if not control:
                a_vig, b_vig, c_vig = calibracion.actualizar_v241(
                    (a_vig, b_vig, c_vig),
                    (
                        np.asarray(datos_aj["a"], dtype=float),
                        np.asarray(datos_aj["b"], dtype=float),
                        np.asarray(datos_aj["c"], dtype=float),
                    ),
                    epoca,
                )
            else:
                a_vig = np.zeros(SERIES_MP)
                b_vig = np.ones(SERIES_MP)
                c_vig = np.zeros(SERIES_MP)
            datos_cal = {
                "a": [float(v) for v in a_vig],
                "b": [float(v) for v in b_vig],
                "c": [float(v) for v in c_vig],
                "n": list(datos_aj["n"]),
                "epoca": int(epoca),
            }
        else:
            ops = _operadores_ridge(
                _codifica(net, x0_np),
                c_np if con_control else None,
                _codifica(net, x1_np),
                ridges,
            )
        if epoca_cal:
            rmse = _rmse_valid(
                ventana,
                net,
                {r: ops[r][0] for r in ridges},
                {r: ops[r][1] for r in ridges},
                h,
                m,
                ridges,
                ini,
                fin,
                datos_cal=(None if control else datos_cal),
                xt=xt_all,
                gec_mask=gec_all,
            )
        else:
            rmse = _rmse_valid(
                ventana,
                net,
                {r: ops[r][0] for r in ridges},
                {r: ops[r][1] for r in ridges},
                h,
                m,
                ridges,
                ini,
                fin,
            )
        finitos = [v for v in rmse.values() if np.isfinite(v)]
        if not finitos:
            raise ValueError("sin filas evaluables en valid")
        val = min(finitos)
        fila_curva = {
            "epoca": epoca,
            "rec": suma_rec / lotes,
            "pred": (suma_pred / lotes) if usa_pred else None,
            "lr": lr_actual,
            "rmse_pond": rmse,
        }
        if epoca_cal:
            fila_curva.update(
                {
                    "cal": suma_cal / lotes,
                    "a": [float(v) for v in a_vig],
                    "b": [float(v) for v in b_vig],
                    "c": [float(v) for v in c_vig],
                }
            )
        curvas.append(fila_curva)
        if mejor is None or val <= mejor * (1.0 - mejora_min):
            mejor = val
            mejor_epoca = epoca
            contador = 0
            mejor_pesos = {
                clave: valor.detach().cpu().clone()
                for clave, valor in net.state_dict().items()
            }
            if epoca_cal:
                mejor_cal = dict(datos_cal)
        else:
            contador += 1
            if contador == paciencia_lr:
                lr_actual = lr_actual / 2.0
                for grupo in opt.param_groups:
                    grupo["lr"] = lr_actual
                baja_lr.append(epoca)
        if epoca >= epocas_min and contador >= paciencia_parada:
            break

    if mejor_pesos is None:  # sin ninguna epoca con evaluacion (no deberia pasar)
        raise ValueError("sin filas evaluables en valid")
    net.load_state_dict(mejor_pesos)
    net.eval()
    ops = _operadores_ridge(
        _codifica(net, x0_np),
        c_np if con_control else None,
        _codifica(net, x1_np),
        ridges,
    )
    resultado = {
        "net": net,
        "mejor_epoca": mejor_epoca,
        "epocas": epocas,
        "baja_lr": baja_lr,
        "curvas": curvas,
        "A": {r: ops[r][0] for r in ridges},
        "B": {r: ops[r][1] for r in ridges},
    }
    if epoca_cal:
        resultado["calibracion"] = mejor_cal
    return resultado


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


def predict_pasos_ae(
    ventana, modelo, A, B, h: int, m: int, ini: int, fin: int
) -> np.ndarray:
    """Pasos `(horas, HORIZONTE, 6)` desnormalizados, sin correccion.

    `x[i, k-1, s]` es la decodificacion del instante `t+k` de la fila `t`, en la
    escala de la ventana (log1p en modo log). La fila sin estado completo o con
    la fila `t` de MP interpolada queda en NaN, igual que `predict_range_ae`.
    """
    import torch

    n = fin - ini + 1
    out = np.full((max(n, 0), HORIZONTE, SERIES_MP), np.nan)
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
        pasos = dec[:, :, :SERIES_MP].numpy().astype(float)
    pasos = pasos * np.asarray(ventana.desv, dtype=float)[:SERIES_MP] + np.asarray(
        ventana.media, dtype=float
    )[:SERIES_MP]
    out[lo - ini :] = np.where(mask[:, None, None], pasos, np.nan)
    return out


def predict_range_ae(ventana, modelo, A, B, h: int, m: int, ini: int, fin: int) -> np.ndarray:
    """Prediccion `(horas, 6)` en µg/m³ de `[ini, fin]` con el AE y la dinamica latente.

    Por fila `t`: `z_t = enc(x_t)`, 24 pasos latentes con `c_t .. c_{t+23}`, se decodifica
    el instante `t+k` de cada paso y se promedia. NaN donde `dmdc.predict` daria NaN
    (estado no finito o fila `t` de MP interpolada). Solo usa datos hasta `t`. Con
    `transformacion = "log1p"` devuelve la salida **sin correccion** (design 6):
    pasos en log y `logt.finalizar`.
    """
    if ventana.transformacion == "log1p":
        return logt.finalizar(
            predict_pasos_ae(ventana, modelo, A, B, h, m, ini, fin), ventana.tope
        )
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

    Con `log1p` la reconstruccion es `expm1` del valor desnormalizado en log, sin
    tope ni correccion, y `rmse_rec` queda en z-log (design 6). `rmse_rec` usa las
    filas de `[ini, fin]` con la misma mascara de la prediccion y `z` finito en las
    6 series; NaN si no hay filas.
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
    if ventana.transformacion == "log1p":
        filas = np.expm1(filas)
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
    (`valid` en la busqueda; `test` para `zona/`). Con `log1p` el ensamble es la
    media por paso en log y la prediccion sale de `finalizar` (design 6). Devuelve
    `pred` y `rec` medias (µg/m³), `historiales` (una lista por semilla), `rmse_rec`
    y `lambda_max` medios.
    """
    h, m = int(config["h"]), int(config["m"])
    pares = dmdc.train_pairs(ventana, h, m=m)
    ini, fin = ventana.tramos[tramo]
    log = ventana.transformacion == "log1p"
    preds: list[np.ndarray] = []
    pasos: list[np.ndarray] = []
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
        if log:
            pasos.append(predict_pasos_ae(ventana, net, A, B, h, m, ini, fin))
        else:
            preds.append(predict_range_ae(ventana, net, A, B, h, m, ini, fin))
        rec, rmse = _reconstruccion(ventana, net, h, m, ini, fin)
        recs.append(rec)
        rmses.append(rmse)
        lambdas.append(float(np.max(np.abs(np.linalg.eigvals(A)))))
        historiales.append(historial)
    pred = (
        logt.finalizar(np.mean(pasos, axis=0), ventana.tope)
        if log
        else np.mean(preds, axis=0)
    )
    return {
        "pred": pred,
        "rec": np.mean(recs, axis=0),
        "historiales": historiales,
        "rmse_rec": float(np.mean(rmses)),
        "lambda_max": float(np.mean(lambdas)),
    }


# --- Busqueda, seleccion y control de test (design 7 y 8) -----------------------
D_LATENTE = (16, 32, 64, 128)
RIDGES = (1e-2, 1e-3, 1e-4)
CONFIGS: list[dict] = [{"d": d, "ridge": r} for d in D_LATENTE for r in RIDGES]

# --- Busqueda GEC (design 2 y 4, D49) ------------------------------------------
D_GEC = (64, 128, 256)
RIDGES_GEC = (1e-3, 1e-4, 1e-5)
CONFIGS_GEC: list[dict] = [{"d": d, "ridge": r} for d in D_GEC for r in RIDGES_GEC]
MESES_GEC = (4, 5, 6, 7, 8, 9)


def ventanas_gec() -> list[str]:
    """Nombres de las 18 ventanas GEC: las de mes 04-09 de `partition.windows()`."""
    return [
        nombre
        for nombre in partition.windows()
        if int(nombre.split("-")[1]) in MESES_GEC
    ]


# Decision del operador (ae-dmd tramo 7): 2023-01 no tiene horas con las 6 series
# observadas en valid (0 estados); se usa la ventana con datos mas cercana.
REEMPLAZO_BUSQUEDA: dict[str, str] = {"2023-01": "2023-02"}


def ventanas_busqueda(paso: int) -> list[str]:
    """Ventanas `valid` del puntaje: cada `paso`-esima de `partition.windows()`,
    con las ventanas sin datos reemplazadas por `REEMPLAZO_BUSQUEDA`."""
    return [REEMPLAZO_BUSQUEDA.get(n, n) for n in partition.windows()[:: int(paso)]]


def _config(params: dict, c: dict) -> dict:
    """Config completa de `fit_ae`: arquitectura de `params` y `d`, `ridge` de `c`."""
    return {
        "encoder": params["encoder"],
        "h": int(params["h"]),
        "m": int(params["m"]),
        "d": int(c["d"]),
        "ridge": float(c["ridge"]),
    }


def _media(valores: list[float]) -> float | None:
    """Media de los valores finitos; `None` si no hay ninguno."""
    finitos = [v for v in valores if v is not None and np.isfinite(v)]
    return float(np.mean(finitos)) if finitos else None


def search_ae(
    ventanas: list,
    configs: list[dict],
    params: dict,
    tolerancia: float = 0.02,
) -> tuple[dict, list[dict], dict]:
    """Busqueda por ventana `valid`: `puntaje`, F1 y reconstruccion de cada config.

    Cada config se ajusta con las semillas de `params` en cada ventana y se predice
    `valid` (media de semillas). Con las filas comunes de las configs de la ventana
    se acumula el `rmse_pond` por serie y el tp/fp/fn del `ICAP_zona`. `rmse_rec` y
    `lambda_max` son medias de ventanas y semillas. La elegida es la de D46
    (`dmdc.choose_elegida`). Devuelve `(elegida, rows, seleccion)`.
    """
    configs = list(configs)
    total = len(configs)
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    rmses: list[list[float]] = [[] for _ in range(total)]
    lambdas: list[list[float]] = [[] for _ in range(total)]

    for ventana in ventanas:
        resultados = [
            ajustar_semillas(ventana, _config(params, c), params, tramo="valid")
            for c in configs
        ]
        preds = [r["pred"] for r in resultados]
        for i, r in enumerate(resultados):
            rmses[i].append(r["rmse_rec"])
            lambdas[i].append(r["lambda_max"])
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
                "rmse_rec": _media(rmses[i]),
                "lambda_max": _media(lambdas[i]),
                "en_tolerancia": False,
                "elegida": False,
            }
        )
    indice = dmdc.choose_elegida(rows, tolerancia)
    rows[indice]["elegida"] = True
    elegida = dict(rows[indice]["config"])
    seleccion = dmdc.selection_summary(rows, tolerancia)
    seleccion["ventanas"] = [ventana.nombre for ventana in ventanas]
    return elegida, rows, seleccion


def _parada_de(params: dict) -> dict:
    """Reglas de parada presentes en `params` (las valida `config.py`)."""
    return {clave: params[clave] for clave in PARADA_DEFAULTS if clave in params}


def _mediana_epocas(valores) -> int:
    """Mediana entera de las mejores epocas, con .5 hacia arriba (design 5)."""
    return int(np.floor(float(np.median(list(valores))) + 0.5))


def search_ae_gec(
    ventanas: list,
    configs: list[dict],
    params: dict,
) -> tuple[dict, list[dict], dict, dict]:
    """Busqueda GEC (design 4): una red por (ventana, d, semilla) con parada.

    Los 3 ridges de un `d` comparten pesos y mejor epoca; la prediccion de
    `valid` de cada config es la media de las semillas, cada una con su mejor
    epoca y su `A` del ridge. Con las filas comunes de las 9 configs acumula
    `rmse_pond` por serie y tp/fp/fn del `ICAP_zona`. La elegida es la de
    `choose_elegida` con la `tolerancia` de `params` (0,05 por defecto).
    Devuelve `(elegida, rows, seleccion, artefactos)`; `artefactos` trae los
    pesos (`redes`) y las curvas (`curvas`) por (ventana, d, semilla).
    """
    configs = list(configs)
    ridges = tuple(float(r) for r in RIDGES_GEC)
    h, m = int(params["h"]), int(params["m"])
    beta = float(params["beta"])
    semillas = int(params["semillas"])
    seed = int(params["seed"])
    pasos = int(params["pasos_entrenamiento"])
    parada = _parada_de(params)
    tolerancia = float(params.get("tolerancia", 0.05))
    cal = params.get("calibracion")
    epoca_cal = cal is not None and str(cal.get("modo", "final")) == "epoca"
    dims = sorted({int(c["d"]) for c in configs})
    indices = {(int(c["d"]), float(c["ridge"])): i for i, c in enumerate(configs)}
    total = len(configs)
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    rmses: list[list[float]] = [[] for _ in range(total)]
    lambdas: list[list[float]] = [[] for _ in range(total)]
    epocas_por_d: dict[int, list[int]] = {d: [] for d in dims}
    redes: dict = {}
    curvas: dict = {}

    for ventana in ventanas:
        ini, fin = ventana.tramos["valid"]
        pares = _pares_sin_bloques(ventana, h, m, params.get("calibracion"))
        preds: dict[tuple[int, float, int], np.ndarray] = {}
        for d in dims:
            if epoca_cal:
                ridges_d = tuple(
                    sorted(
                        {
                            float(c["ridge"])
                            for c in configs
                            if int(c["d"]) == d
                        }
                    )
                )
                ridge_cfg = ridges_d[0]
            else:
                ridges_d = ridges
                ridge_cfg = RIDGE_PERDIDA
            cfg = _config(params, {"d": d, "ridge": ridge_cfg})
            for k in range(semillas):
                semilla = seed + k
                if epoca_cal:
                    ajuste = fit_ae_es(
                        pares,
                        ventana,
                        cfg,
                        ridges_d,
                        beta,
                        semilla,
                        pasos,
                        parada,
                        cal=cal,
                        ridge_cal=ridge_cfg,
                    )
                else:
                    ajuste = fit_ae_es(
                        pares, ventana, cfg, ridges, beta, semilla, pasos, parada
                    )
                clave = (ventana.nombre, d, semilla)
                redes[clave] = {
                    "net": ajuste["net"],
                    "A": dict(ajuste["A"]),
                    "B": dict(ajuste["B"]),
                    "mejor_epoca": int(ajuste["mejor_epoca"]),
                    "epocas": int(ajuste["epocas"]),
                    "baja_lr": list(ajuste["baja_lr"]),
                }
                if epoca_cal and ajuste.get("calibracion") is not None:
                    redes[clave]["calibracion"] = ajuste["calibracion"]
                curvas[clave] = ajuste["curvas"]
                epocas_por_d[d].append(int(ajuste["mejor_epoca"]))
                _rec, rmse_rec = _reconstruccion(
                    ventana, ajuste["net"], h, m, ini, fin
                )
                for ridge in ridges_d:
                    idx = indices.get((d, ridge))
                    if idx is None:
                        continue
                    preds[(d, ridge, semilla)] = predict_range_ae(
                        ventana,
                        ajuste["net"],
                        ajuste["A"][ridge],
                        ajuste["B"][ridge],
                        h,
                        m,
                        ini,
                        fin,
                    )
                    rmses[idx].append(float(rmse_rec))
                    lambdas[idx].append(
                        float(np.max(np.abs(np.linalg.eigvals(ajuste["A"][ridge]))))
                    )
        medias = [
            np.mean(
                [preds[(int(c["d"]), float(c["ridge"]), seed + k)] for k in range(semillas)],
                axis=0,
            )
            for c in configs
        ]
        filas = dmd.common_rows(medias)
        if not filas.size or not filas.any():
            continue
        target = ventana.target[ini : fin + 1][filas]
        for i, pred in enumerate(medias):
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

    def _cal_config(d_val: int) -> dict | None:
        """Resumen de calibracion (`a`, `b`, `c`, `epoca`, `n`) de un `d`."""
        cals = [
            red["calibracion"]
            for (_, dd, _), red in redes.items()
            if int(dd) == int(d_val) and red.get("calibracion")
        ]
        if not cals:
            return None
        n_series = len(cals[0]["a"])
        med = lambda clave: [  # noqa: E731
            float(np.median([x[clave][s] for x in cals]))
            for s in range(n_series)
        ]
        return {
            "a": med("a"),
            "b": med("b"),
            "c": med("c"),
            "n": [
                int(round(float(np.median([x["n"][s] for x in cals]))))
                for s in range(n_series)
            ],
            "epoca": int(
                round(float(np.median([x.get("epoca", 0) for x in cals])))
            ),
        }

    rows: list[dict] = []
    for i, c in enumerate(configs):
        tp, fp, fn, tn = conteos[i]
        vals = valores[i]
        fila = {
            "config": dict(c),
            "puntaje": float(np.mean(vals)) if vals else None,
            "celdas": len(vals),
            "f1": dmdc._f1_from_counts(tp, fp, fn),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "dias": tp + fp + fn + tn,
            "rmse_rec": _media(rmses[i]),
            "lambda_max": _media(lambdas[i]),
            "mejor_epoca_mediana": _mediana_epocas(epocas_por_d[int(c["d"])]),
            "en_tolerancia": False,
            "elegida": False,
        }
        if epoca_cal:
            resumen = _cal_config(int(c["d"]))
            if resumen is not None:
                fila.update(resumen)
        rows.append(fila)
    indice = dmdc.choose_elegida(rows, tolerancia)
    rows[indice]["elegida"] = True
    elegida = dict(rows[indice]["config"])
    seleccion = dmdc.selection_summary(rows, tolerancia)
    seleccion["ventanas"] = [ventana.nombre for ventana in ventanas]
    return elegida, rows, seleccion, {"redes": redes, "curvas": curvas}


# --- Reajuste y test con la epoca mediana (design 5 y 6, D49) ------------------
def _primera_baja(baja_lr) -> int | None:
    """Primera epoca en que bajo el lr de una corrida (`None` si no bajo)."""
    return int(baja_lr[0]) if baja_lr else None


def _pares_sin_bloques(ventana, h: int, m: int, cal: dict | None):
    """Pares del train sin los que tocan los bloques apartados (design 2 y 5)."""
    pares = dmdc.train_pairs(ventana, h, m=m)
    if cal is None:
        return pares
    from . import calibracion

    mask = calibracion.bloques(ventana, h).mascara_pares(pares.pos)
    return dmdc.Pares(
        x0=pares.x0[mask],
        c=pares.c[mask],
        x1=pares.x1[mask],
        w=pares.w[mask],
        pos=pares.pos[mask],
    )


def _calibrar_ajuste(
    ventana,
    ajuste,
    ridge: float,
    h: int,
    m: int,
    bloques,
    alpha,
    semilla: int | None = None,
    salida: list | None = None,
):
    """`a`, `b` y `n` por serie con la red del ajuste sobre los bloques."""
    from . import calibracion

    net = ajuste["net"]
    A, B = ajuste["A"][ridge], ajuste["B"][ridge]
    target = np.asarray(ventana.target, dtype=float)
    n_series = target.shape[1]
    ys, yhats, stamps = [], [], []
    for ini, fin in bloques.rangos:
        pred = predict_range_ae(ventana, net, A, B, h, m, ini, fin)
        sel = bloques.calibracion[ini : fin + 1]
        if not sel.any():
            continue
        ys.append(target[ini : fin + 1][sel])
        yhats.append(pred[sel])
        if salida is not None:
            stamps.append(ventana.index[ini : fin + 1][sel])
    if ys:
        y = np.concatenate(ys, axis=0)
        yhat = np.concatenate(yhats, axis=0)
    else:
        y = np.zeros((0, n_series), dtype=float)
        yhat = np.zeros((0, n_series), dtype=float)
    if salida is not None and stamps:
        from .config import ALL_SERIES

        ts = stamps[0]
        for extra in stamps[1:]:
            ts = ts.append(extra)
        salida.append(
            calibracion.filas_bloques_predicciones(
                ventana.nombre,
                0 if semilla is None else semilla,
                ts,
                y,
                yhat,
                ALL_SERIES,
            )
        )
    a, b, n = [], [], []
    for s in range(n_series):
        av, bv = calibracion.ajustar(y[:, s], yhat[:, s], ventana.umbrales[s], alpha)
        a.append(float(av))
        b.append(float(bv))
        n.append(int(np.sum(np.isfinite(y[:, s]) & np.isfinite(yhat[:, s]))))
    return {"a": a, "b": b, "n": n}


def _aplicar_calibracion(pred: np.ndarray, datos: dict, calibracion) -> np.ndarray:
    """Aplica `max(0, a + b*yhat)` por serie a la prediccion `pred`."""
    out = np.empty_like(pred, dtype=float)
    for s in range(pred.shape[1]):
        out[:, s] = calibracion.aplicar(pred[:, s], datos["a"][s], datos["b"][s])
    return out


def _predice_ajustes(
    ventana,
    ajustes,
    ridge: float,
    h: int,
    m: int,
    cal: dict | None = None,
    crudo: dict | None = None,
    bloques=None,
    bloques_pred: list | None = None,
    semilla_base: int | None = None,
) -> dict:
    """Prediccion media de `ajustes` (redes con su mejor epoca) por tramo.

    Con `cal` (design 5) calibra cada ajuste con los bloques apartados: `a`,
    `b` por serie quedan en `ajuste["calibracion"]`, se promedia la salida
    calibrada y, si se pasa `crudo`, se anota ahi la salida sin calibrar.
    """
    epoca_cal = cal is not None and str(cal.get("modo", "final")) == "epoca"
    xt_all = gec_all = None
    if cal is not None and not epoca_cal:
        from . import calibracion

        if bloques is None:
            bloques = calibracion.bloques(ventana, h)
        alpha = float(cal.get("alpha", calibracion.ALPHA))
        for k, ajuste in enumerate(ajustes):
            semilla = None if semilla_base is None else int(semilla_base) + k
            ajuste["calibracion"] = _calibrar_ajuste(
                ventana,
                ajuste,
                ridge,
                h,
                m,
                bloques,
                alpha,
                semilla=semilla,
                salida=bloques_pred,
            )
    elif epoca_cal:
        from . import calibracion, gec as gec_mod

        xt_all = calibracion.media_movil_24h(ventana.raw)
        gec_all = gec_mod.zone_mask(ventana.index)
    out: dict[str, np.ndarray] = {}
    for tramo in [t for t in ventana.tramos if t != "ref"]:
        ini, fin = ventana.tramos[tramo]
        preds = []
        crudas = []
        for ajuste in ajustes:
            pred = predict_range_ae(
                ventana,
                ajuste["net"],
                ajuste["A"][ridge],
                ajuste["B"][ridge],
                h,
                m,
                ini,
                fin,
            )
            if cal is not None:
                crudas.append(pred)
                datos = ajuste.get("calibracion")
                if datos is None:
                    raise ValueError("ajuste sin calibracion por epoca")
                if epoca_cal:
                    pred = _aplicar_cal_v241(
                        ventana,
                        pred,
                        datos,
                        xt_all[ini : fin + 1],
                        gec_all[ini : fin + 1],
                    )
                else:
                    pred = _aplicar_calibracion(pred, datos, calibracion)
            preds.append(pred)
        out[tramo] = np.mean(preds, axis=0)
        if crudo is not None and cal is not None:
            crudo[(ventana.nombre, tramo)] = np.mean(crudas, axis=0)
    return out


def _curvas_de_busqueda(busqueda: dict) -> list[dict]:
    """Curvas por (d, ventana, semilla) de la busqueda, listas para `curvas.json`."""
    curvas = busqueda.get("curvas", {})
    salida: list[dict] = []
    for (ventana, d, semilla), red in busqueda.get("redes", {}).items():
        salida.append(
            {
                "d": int(d),
                "ventana": str(ventana),
                "semilla": int(semilla),
                "mejor_epoca": int(red["mejor_epoca"]),
                "epocas": int(red["epocas"]),
                "baja_lr": [int(e) for e in red["baja_lr"]],
                "curvas": [
                    {
                        "epoca": int(c["epoca"]),
                        "rec": float(c["rec"]),
                        "pred": None if c["pred"] is None else float(c["pred"]),
                        "rmse_pond": {
                            f"{float(r):g}": float(v)
                            for r, v in (c.get("rmse_pond") or {}).items()
                        },
                        **(
                            {
                                "cal": float(c["cal"]),
                                "a": list(c["a"]),
                                "b": list(c["b"]),
                                "c": list(c["c"]),
                            }
                            if "cal" in c
                            else {}
                        ),
                    }
                    for c in curvas.get((ventana, d, semilla), [])
                ],
            }
        )
    return salida


def _resumen_mejores(valores: list[int], mediana: int) -> dict:
    """`n`, `min`, `mediana` y `max` de las mejores epocas (design 8)."""
    numeros = [int(v) for v in valores]
    return {
        "n": len(numeros),
        "min": min(numeros) if numeros else 0,
        "mediana": int(mediana),
        "max": max(numeros) if numeros else 0,
    }


def _anotar_calibracion(doc, ventana, ajustes, seed: int) -> None:
    """Agrega a `doc["filas"]` los `a`, `b` y `n` de cada ajuste (design 5)."""
    if doc is None:
        return
    from .config import ALL_SERIES

    for k, ajuste in enumerate(ajustes):
        datos = ajuste.get("calibracion")
        if not datos:
            continue
        for s, slug in enumerate(ALL_SERIES):
            if s >= len(datos["a"]):
                break
            fila = {
                "ventana": ventana.nombre,
                "semilla": int(seed) + k,
                "serie": slug,
                "a": float(datos["a"][s]),
                "b": float(datos["b"][s]),
                "n": int(datos["n"][s]),
            }
            if "c" in datos:
                fila["c"] = float(datos["c"][s])
            if "epoca" in datos:
                fila["epoca"] = int(datos["epoca"])
            doc["filas"].append(fila)


def repass_ae_gec(
    ventanas: list,
    config: dict,
    params: dict,
    busqueda: dict,
) -> dict:
    """Reajusta la elegida y entrena el test en modo fijo (design 5 y 6).

    Las ventanas GEC reutilizan los pesos de la busqueda (sin reentrenar); las
    otras `valid` con filas corren `fit_ae_es` (3 semillas y el menor de los 3
    ridges); una sin filas evaluables cae al modo fijo. `E` es la mediana de las
    mejores epocas de las ventanas con `valid` (105 en el job) y `E_lr` la de la
    primera bajada del lr entre las corridas donde hubo. La ventana `test` (y la
    que cayo al modo fijo) se entrena con `fit_ae`, `E` epocas y
    `lr_baja_en = E_lr` si `E_lr < E`; el resto de `test` sale de esas semillas.

    Devuelve `arrays[(ventana, tramo)]`, `reconstruccion` del test, `curvas`
    (`busqueda`, `reajuste`, `test`), `epocas_test`, `epoca_baja_lr`,
    `mejores_epocas` y las redes del test (`test_fits`) para el control.
    """
    h, m = int(config["h"]), int(config["m"])
    beta = float(params["beta"])
    semillas = int(params["semillas"])
    seed = int(params["seed"])
    pasos = int(params["pasos_entrenamiento"])
    parada = _parada_de(params)
    lr = float(params.get("lr", LR))
    d_elegida = int(config["d"])
    ridge = float(config["ridge"])
    gec = set(ventanas_gec())
    redes = busqueda.get("redes", {})

    cal = params.get("calibracion")
    epoca_cal = cal is not None and str(cal.get("modo", "final")) == "epoca"
    from . import calibracion

    arrays: dict[tuple[str, str], np.ndarray] = {}
    alternativa: dict[tuple[str, str], np.ndarray] | None = (
        {} if cal is not None else None
    )
    bloques_pred: list | None = (
        None if (cal is not None and epoca_cal) else ([] if cal is not None else None)
    )
    cal_doc: dict | None = None
    if cal is not None:
        cal_doc = {
            "modo": str(cal.get("modo", "final")),
            "alpha": float(cal.get("alpha", calibracion.ALPHA)),
            "control": bool(cal.get("control", False)),
            "filas": [],
            "bloques": {},
        }
    curvas_reajuste: list[dict] = []
    mejores: list[int] = []
    bajas: list[int] = []
    fijos: list = []
    test_ventana = None

    for ventana in ventanas:
        if ventana.nombre == partition.TEST_WINDOW:
            test_ventana = ventana
            continue
        tramos = [t for t in ventana.tramos if t != "ref"]
        bloques = calibracion.bloques(ventana, h) if cal is not None else None
        if cal_doc is not None:
            cal_doc["bloques"][ventana.nombre] = bloques.registro
        if ventana.nombre in gec:
            ajustes = [
                redes[(ventana.nombre, d_elegida, seed + k)]
                for k in range(semillas)
            ]
            for k, ajuste in enumerate(ajustes):
                mejor_epoca = int(ajuste["mejor_epoca"])
                mejores.append(mejor_epoca)
                baja = _primera_baja(ajuste["baja_lr"])
                if baja is not None:
                    bajas.append(baja)
                curvas_reajuste.append(
                    {
                        "ventana": ventana.nombre,
                        "semilla": seed + k,
                        "mejor_epoca": mejor_epoca,
                        "epocas": int(ajuste["epocas"]),
                        "baja_lr": [int(e) for e in ajuste["baja_lr"]],
                        "origen": "busqueda",
                    }
                )
            arrays.update(
                {
                    (ventana.nombre, tramo): pred
                    for tramo, pred in _predice_ajustes(
                        ventana,
                        ajustes,
                        ridge,
                        h,
                        m,
                        cal=cal,
                        crudo=alternativa,
                        bloques=bloques,
                        bloques_pred=bloques_pred,
                        semilla_base=seed,
                    ).items()
                }
            )
            _anotar_calibracion(cal_doc, ventana, ajustes, seed)
            continue

        pares = _pares_sin_bloques(ventana, h, m, cal)
        if not len(pares):
            for tramo in tramos:
                ini, fin = ventana.tramos[tramo]
                arrays[(ventana.nombre, tramo)] = np.full(
                    (fin - ini + 1, SERIES_MP), np.nan
                )
            continue
        cfg = {**config, "d": d_elegida, "ridge": ridge}
        try:
            if epoca_cal:
                ajustes = [
                    fit_ae_es(
                        pares,
                        ventana,
                        cfg,
                        (ridge,),
                        beta,
                        seed + k,
                        pasos,
                        parada,
                        cal=cal,
                        ridge_cal=ridge,
                    )
                    for k in range(semillas)
                ]
            else:
                ajustes = [
                    fit_ae_es(
                        pares,
                        ventana,
                        cfg,
                        RIDGES_GEC,
                        beta,
                        seed + k,
                        pasos,
                        parada,
                    )
                    for k in range(semillas)
                ]
        except ValueError:
            # Sin filas evaluables en valid (2023-01): el resto va en modo fijo.
            fijos.append(ventana)
            continue
        for k, ajuste in enumerate(ajustes):
            mejor_epoca = int(ajuste["mejor_epoca"])
            mejores.append(mejor_epoca)
            baja = _primera_baja(ajuste["baja_lr"])
            if baja is not None:
                bajas.append(baja)
            curvas_reajuste.append(
                {
                    "ventana": ventana.nombre,
                    "semilla": seed + k,
                    "mejor_epoca": mejor_epoca,
                    "epocas": int(ajuste["epocas"]),
                    "baja_lr": [int(e) for e in ajuste["baja_lr"]],
                    "origen": "reajuste",
                }
            )
        arrays.update(
            {
                (ventana.nombre, tramo): pred
                for tramo, pred in _predice_ajustes(
                    ventana,
                    ajustes,
                    ridge,
                    h,
                    m,
                    cal=cal,
                    crudo=alternativa,
                    bloques=bloques,
                    bloques_pred=bloques_pred,
                    semilla_base=seed,
                ).items()
            }
        )
        _anotar_calibracion(cal_doc, ventana, ajustes, seed)

    epocas_test = _mediana_epocas(mejores) if mejores else int(parada["epocas_min"])
    epoca_baja_lr = _mediana_epocas(bajas) if bajas else None
    lr_baja_en = (
        epoca_baja_lr
        if epoca_baja_lr is not None and epoca_baja_lr < epocas_test
        else None
    )

    fijos = fijos + ([test_ventana] if test_ventana is not None else [])
    test_fits: list[dict] = []
    reconstruccion: dict[str, dict] = {}
    cfg_fija = {**config, "ridge": ridge}
    for ventana in fijos:
        bloques = calibracion.bloques(ventana, h) if cal is not None else None
        if cal_doc is not None:
            cal_doc["bloques"][ventana.nombre] = bloques.registro
        pares = _pares_sin_bloques(ventana, h, m, cal)
        tramos = [t for t in ventana.tramos if t != "ref"]
        if not len(pares):
            for tramo in tramos:
                ini, fin = ventana.tramos[tramo]
                arrays[(ventana.nombre, tramo)] = np.full(
                    (fin - ini + 1, SERIES_MP), np.nan
                )
            continue
        ajustes = []
        for k in range(semillas):
            if epoca_cal:
                net, A, B, historial = fit_ae(
                    pares,
                    ventana,
                    cfg_fija,
                    beta,
                    epocas_test,
                    seed + k,
                    pasos,
                    lr_baja_en=lr_baja_en,
                    lr=lr,
                    cal=cal,
                )
            else:
                net, A, B, historial = fit_ae(
                    pares,
                    ventana,
                    cfg_fija,
                    beta,
                    epocas_test,
                    seed + k,
                    pasos,
                    lr_baja_en=lr_baja_en,
                    lr=lr,
                )
            ajuste = {
                "net": net,
                "A": {ridge: A},
                "B": {ridge: B},
                "historial": historial,
            }
            if epoca_cal and historial:
                ultima = historial[-1]
                ajuste["calibracion"] = {
                    "a": list(ultima["a"]),
                    "b": list(ultima["b"]),
                    "c": list(ultima["c"]),
                    "n": list(ultima["n"]),
                    "epoca": int(epocas_test),
                }
            ajustes.append(ajuste)
        arrays.update(
            {
                (ventana.nombre, tramo): pred
                for tramo, pred in _predice_ajustes(
                    ventana,
                    ajustes,
                    ridge,
                    h,
                    m,
                    cal=cal,
                    crudo=alternativa,
                    bloques=bloques,
                    bloques_pred=bloques_pred,
                    semilla_base=seed,
                ).items()
            }
        )
        _anotar_calibracion(cal_doc, ventana, ajustes, seed)
        for k in range(semillas):
            curvas_reajuste.append(
                {
                    "ventana": ventana.nombre,
                    "semilla": seed + k,
                    "mejor_epoca": epocas_test,
                    "epocas": epocas_test,
                    "baja_lr": [] if lr_baja_en is None else [int(lr_baja_en)],
                    "origen": "fijo",
                }
            )
        if ventana.nombre == partition.TEST_WINDOW:
            test_fits = ajustes
            ini, fin = ventana.tramos["test"]
            recs = [
                _reconstruccion(ventana, ajuste["net"], h, m, ini, fin)[0]
                for ajuste in ajustes
            ]
            reconstruccion[ventana.nombre] = {
                "rec": np.mean(recs, axis=0),
                "historiales": [ajuste["historial"] for ajuste in ajustes],
            }

    return {
        "arrays": arrays,
        "alternativa": alternativa,
        "calibracion": cal_doc,
        "bloques_predicciones": (
            None
            if bloques_pred is None
            else (
                pd.concat(bloques_pred, ignore_index=True)
                if bloques_pred
                else pd.DataFrame(columns=list(calibracion.COLUMNAS_BLOQUES))
            )
        ),
        "reconstruccion": reconstruccion,
        "curvas": {
            "busqueda": _curvas_de_busqueda(busqueda),
            "reajuste": curvas_reajuste,
            "test": {"epocas": int(epocas_test), "baja_lr_en": lr_baja_en},
        },
        "epocas_test": int(epocas_test),
        "epoca_baja_lr": None if epoca_baja_lr is None else int(epoca_baja_lr),
        "mejores_epocas": _resumen_mejores(mejores, epocas_test),
        "test_fits": test_fits,
    }


def _pasos_ensamble(ventana, ajustes, h: int, m: int, ini: int, fin: int):
    """Pasos medios del ensamble sobre `[ini, fin]` desde `lo`, y `lo`."""
    lo = _lo(ventana, h, m, ini)
    if lo > fin:
        return np.zeros((0, HORIZONTE, SERIES_MP)), lo
    pasos = np.mean(
        [
            predict_pasos_ae(ventana, net, A, B, h, m, ini, fin)
            for net, A, B, _ in ajustes
        ],
        axis=0,
    )
    return pasos[lo - ini :], lo


def _log_ventana(
    log_doc: dict,
    ventana,
    slugs: tuple[str, ...],
    sigma2: np.ndarray,
    n: np.ndarray,
    sin: list[tuple[int, int]],
    recortes: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    """Anota en `log_doc` una ventana del modo log (design 7)."""
    n_series = len(slugs)
    log_doc["sigma2"][ventana.nombre] = {
        slugs[s]: sigma2[:, s].tolist() for s in range(n_series)
    }
    log_doc["n"][ventana.nombre] = {slugs[s]: n[:, s].tolist() for s in range(n_series)}
    log_doc["sin_corregir"] += [[ventana.nombre, slugs[s], k] for k, s in sin]
    log_doc["tope"][ventana.nombre] = {
        slugs[s]: float(ventana.tope[s]) for s in range(n_series)
    }
    log_doc["recortes"][ventana.nombre] = {
        tramo: {
            slugs[s]: {"pasos": int(pasos[s]), "recortados": int(recortados[s])}
            for s in range(n_series)
        }
        for tramo, (pasos, recortados) in recortes.items()
    }


def repass_ae(ventanas: list, config: dict, params: dict, slugs=None):
    """Reajusta la config elegida en cada ventana y predice cada tramo (sin `ref`).

    Entrena las semillas una vez por ventana y predice `train`, `valid` y `test`
    (lo que tenga la ventana). Devuelve `(arrays, reconstruccion, alternativa, log)`:
    `arrays[(ventana, tramo)]` es la prediccion media de semillas (µg/m³) y
    `reconstruccion[ventana]` trae la reconstruccion media del `test` y los
    historiales por semilla, solo para las ventanas con tramo `test`. En modo log,
    `arrays` es la salida sin correccion, `alternativa` la que suma `sigma2 / 2` y
    `log` el documento de `zona/log.json` (design 4, 6 y 7); sin transformacion, los
    dos ultimos son `None`.
    """
    h, m = int(config["h"]), int(config["m"])
    log = bool(ventanas) and ventanas[0].transformacion == "log1p"
    if log and slugs is None:
        from .config import ALL_SERIES

        slugs = ALL_SERIES
    arrays: dict[tuple[str, str], np.ndarray] = {}
    alternativa: dict[tuple[str, str], np.ndarray] | None = {} if log else None
    log_doc: dict | None = None
    if log:
        log_doc = {
            "transformacion": "log1p",
            "sigma2": {},
            "n": {},
            "sin_corregir": [],
            "tope": {},
            "recortes": {},
        }
    reconstruccion: dict[str, dict] = {}
    for ventana in ventanas:
        tramos = [t for t in ventana.tramos if t != "ref"]
        pares = dmdc.train_pairs(ventana, h, m=m)
        if not len(pares):
            for tramo in tramos:
                ini, fin = ventana.tramos[tramo]
                arrays[(ventana.nombre, tramo)] = np.full(
                    (fin - ini + 1, SERIES_MP), np.nan
                )
                if log:
                    alternativa[(ventana.nombre, tramo)] = np.full(
                        (fin - ini + 1, SERIES_MP), np.nan
                    )
            if log:
                _log_ventana(
                    log_doc,
                    ventana,
                    slugs,
                    np.zeros((HORIZONTE, SERIES_MP)),
                    np.zeros((HORIZONTE, SERIES_MP), dtype=int),
                    [(k, s) for k in range(1, HORIZONTE + 1) for s in range(SERIES_MP)],
                    {
                        tramo: (
                            np.zeros(SERIES_MP, dtype=int),
                            np.zeros(SERIES_MP, dtype=int),
                        )
                        for tramo in tramos
                    },
                )
            continue
        ajustes = [
            fit_ae(
                pares,
                ventana,
                config,
                float(params["beta"]),
                int(params["epocas"]),
                int(params["seed"]) + k,
                int(params["pasos_entrenamiento"]),
            )
            for k in range(int(params["semillas"]))
        ]
        if not log:
            for tramo in tramos:
                ini, fin = ventana.tramos[tramo]
                preds = [
                    predict_range_ae(ventana, net, A, B, h, m, ini, fin)
                    for net, A, B, _ in ajustes
                ]
                arrays[(ventana.nombre, tramo)] = np.mean(preds, axis=0)
                if "test" in ventana.tramos and tramo == "test":
                    recs = [
                        _reconstruccion(ventana, net, h, m, ini, fin)[0]
                        for net, _, _, _ in ajustes
                    ]
                    reconstruccion[ventana.nombre] = {
                        "rec": np.mean(recs, axis=0),
                        "historiales": [hist for _, _, _, hist in ajustes],
                    }
            continue

        ini_train, fin_train = ventana.tramos["train"]
        x_train, lo_train = _pasos_ensamble(
            ventana, ajustes, h, m, ini_train, fin_train
        )
        if not x_train.shape[0]:
            sigma2 = np.zeros((HORIZONTE, SERIES_MP))
            n = np.zeros((HORIZONTE, SERIES_MP), dtype=int)
            sin = [(k, s) for k in range(1, HORIZONTE + 1) for s in range(SERIES_MP)]
        else:
            sigma2, n, sin = logt.sigma2_residuos(
                x_train,
                ventana.raw,
                ventana.observado,
                ini_train,
                fin_train,
                lo_train,
            )
        cuenta: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for tramo in tramos:
            ini, fin = ventana.tramos[tramo]
            if tramo == "train":
                x, lo = x_train, lo_train
            else:
                x, lo = _pasos_ensamble(ventana, ajustes, h, m, ini, fin)
            principal = np.full((fin - ini + 1, SERIES_MP), np.nan)
            corregida = np.full((fin - ini + 1, SERIES_MP), np.nan)
            if x.shape[0]:
                principal[lo - ini :] = logt.finalizar(x, ventana.tope)
                corregida[lo - ini :] = logt.finalizar(x, ventana.tope, sigma2)
                cuenta[tramo] = logt.recortes(x, ventana.tope, sigma2)
            else:
                cuenta[tramo] = (
                    np.zeros(SERIES_MP, dtype=int),
                    np.zeros(SERIES_MP, dtype=int),
                )
            arrays[(ventana.nombre, tramo)] = principal
            alternativa[(ventana.nombre, tramo)] = corregida
        _log_ventana(log_doc, ventana, slugs, sigma2, n, sin, cuenta)
        if "test" in ventana.tramos:
            ini, fin = ventana.tramos["test"]
            recs = [
                _reconstruccion(ventana, net, h, m, ini, fin)[0]
                for net, _, _, _ in ajustes
            ]
            reconstruccion[ventana.nombre] = {
                "rec": np.mean(recs, axis=0),
                "historiales": [hist for _, _, _, hist in ajustes],
            }
    return arrays, reconstruccion, alternativa, log_doc


def control_test_ae(ventana_test, elegida: dict, mejor: dict, test_pred, params: dict):
    """Metricas de test de la elegida y de la mejor por `puntaje` (design 8).

    La elegida usa la prediccion de `test` ya hecha; la mejor se reajusta una vez
    mas solo si es otra config. `rmse_pond` y F1 con `dmdc._tramo_metrics`.
    """
    elegida_metrics = dmdc._tramo_metrics(ventana_test, test_pred, "test")
    if dict(mejor) == dict(elegida):
        mejor_metrics = dict(elegida_metrics)
    else:
        pred = ajustar_semillas(
            ventana_test, _config(params, mejor), params, tramo="test"
        )["pred"]
        mejor_metrics = dmdc._tramo_metrics(ventana_test, pred, "test")
    return {
        "mejor_rmse": {"config": dict(mejor), **mejor_metrics},
        "elegida": {"config": dict(elegida), **elegida_metrics},
    }


def _epocas_de_d(busqueda: dict, d: int) -> tuple[int, int | None]:
    """Mediana de las mejores epocas GEC de `d` y de su primera bajada de lr."""
    redes = busqueda.get("redes", {})
    propias = [
        red for (_, dd, _), red in redes.items() if int(dd) == int(d)
    ]
    mejores = [int(red["mejor_epoca"]) for red in propias]
    if not mejores:
        raise ValueError(f"sin corridas GEC para d = {d}")
    bajas = [
        baja
        for red in propias
        if (baja := _primera_baja(red["baja_lr"])) is not None
    ]
    epocas = _mediana_epocas(mejores)
    lr_en = _mediana_epocas(bajas) if bajas else None
    if lr_en is not None and lr_en >= epocas:
        lr_en = None
    return epocas, lr_en


def _pred_otro_ridge(ventana_test, fits: list[dict], ridge: float, params: dict):
    """Prediccion de `test` con las redes de `fits` y la `A` de otro ridge."""
    h, m = int(params["h"]), int(params["m"])
    pares = _pares_sin_bloques(
        ventana_test, h, m, params.get("calibracion")
    )
    x0 = np.asarray(pares.x0, dtype=float)
    x1 = np.asarray(pares.x1, dtype=float)
    c = np.asarray(pares.c, dtype=float)
    ini, fin = ventana_test.tramos["test"]
    preds = []
    for ajuste in fits:
        ops = _operadores_ridge(
            _codifica(ajuste["net"], x0), c, _codifica(ajuste["net"], x1), (ridge,)
        )
        A, B = ops[float(ridge)]
        preds.append(predict_range_ae(ventana_test, ajuste["net"], A, B, h, m, ini, fin))
    return np.mean(preds, axis=0)


def control_test_gec(
    ventana_test,
    elegida: dict,
    mejor: dict,
    test_pred,
    params: dict,
    busqueda: dict,
    test_fits: list[dict],
):
    """Control de test de GEC (design 7): la mejor por `puntaje` frente a la elegida.

    Misma `d`: no se entrena de nuevo (misma red del test, solo cambia la `A`
    del otro ridge). Otra `d`: se entrena 3 semillas con la mediana de sus
    mejores epocas GEC y su `E_lr`. `rmse_pond` y F1 con `dmdc._tramo_metrics`.
    """
    elegida_metrics = dmdc._tramo_metrics(ventana_test, test_pred, "test")
    if dict(mejor) == dict(elegida):
        mejor_metrics = dict(elegida_metrics)
    elif int(mejor["d"]) == int(elegida["d"]):
        pred = _pred_otro_ridge(
            ventana_test, test_fits, float(mejor["ridge"]), params
        )
        mejor_metrics = dmdc._tramo_metrics(ventana_test, pred, "test")
    else:
        h, m = int(params["h"]), int(params["m"])
        pares = _pares_sin_bloques(
            ventana_test, h, m, params.get("calibracion")
        )
        ini, fin = ventana_test.tramos["test"]
        cfg = _config(params, mejor)
        epocas, lr_en = _epocas_de_d(busqueda, int(mejor["d"]))
        preds = []
        for k in range(int(params["semillas"])):
            net, A, B, _ = fit_ae(
                pares,
                ventana_test,
                cfg,
                float(params["beta"]),
                epocas,
                int(params["seed"]) + k,
                int(params["pasos_entrenamiento"]),
                lr_baja_en=lr_en,
                lr=float(params.get("lr", LR)),
            )
            preds.append(predict_range_ae(ventana_test, net, A, B, h, m, ini, fin))
        mejor_metrics = dmdc._tramo_metrics(
            ventana_test, np.mean(preds, axis=0), "test"
        )
    return {
        "mejor_rmse": {"config": dict(mejor), **mejor_metrics},
        "elegida": {"config": dict(elegida), **elegida_metrics},
    }


def predict_filas_ae(ventana, modelo, A, B, h: int, m: int, pos) -> np.ndarray:
    """Prediccion `(len(pos), 6)` en µg/m³ en posiciones absolutas.

    Igual que `predict_range_ae` pero restringida a las filas pedidas (design 2,
    `bloques`). NaN donde falta estado completo. Solo transformacion `ninguna`.
    """
    import torch

    if ventana.transformacion == "log1p":
        raise ValueError("predict_filas_ae: solo transformacion 'ninguna'")
    pos = np.asarray(pos, dtype=int).reshape(-1)
    out = np.full((len(pos), SERIES_MP), np.nan)
    if not pos.size:
        return out
    n = len(ventana.index)
    idx = np.flatnonzero((pos >= 0) & (pos < n))
    if not idx.size:
        return out
    p = pos[idx]
    lo = max(h - 1, (m - 1) if ventana.meteo is not None else 0)
    ok_lo = p >= lo
    idx = idx[ok_lo]
    p = p[ok_lo]
    if not p.size:
        return out
    z_vent = np.asarray(ventana.z, dtype=float)
    states = np.hstack([z_vent[p - k] for k in range(h)])
    if ventana.meteo is not None:
        meteo = np.asarray(ventana.meteo, dtype=float)
        states = np.hstack([states, *[meteo[p - k] for k in range(m)]])
    mask = dmd.state_mask(states, ventana.observado[p])
    x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
    d = int(np.asarray(A).shape[0])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    c_t = None
    if B is not None:
        c_np = np.asarray(ventana.c, dtype=float)
        cseq = np.full((len(p), HORIZONTE, c_np.shape[1]), np.nan)
        for k in range(HORIZONTE):
            t_idx = p + k
            ok = t_idx < len(c_np)
            cseq[ok, k] = c_np[t_idx[ok]]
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
    filas = pred_z * np.asarray(ventana.desv, dtype=float)[:SERIES_MP] + (
        np.asarray(ventana.media, dtype=float)[:SERIES_MP]
    )
    out[idx] = np.where(mask[:, None], filas, np.nan)
    return out


def _operadores_de_red(net, pares, ridge: float):
    """`A` y `B` por ridge de `ridge` con el encoder de `net` (design 2)."""
    c = np.asarray(pares.c, dtype=float)
    con_control = c.shape[1] > 0
    ops = _operadores_ridge(
        _codifica(net, pares.x0),
        c if con_control else None,
        _codifica(net, pares.x1),
        (float(ridge),),
    )
    return ops[float(ridge)]


PASO_RMSE_TRAIN = 6


def nombre_red_ae(ventana: str, semilla: int, corte: int) -> str:
    """Nombre del archivo de red del AE: `<ventana>_s<semilla>_c<corte>.pt`."""
    return f"{ventana}_s{int(semilla)}_c{int(corte)}.pt"


def serializar_red_ae(red, meta: dict) -> bytes:
    """Bytes de `torch.save` con el `state_dict` de la red y su `meta` (design 6)."""
    import io

    import torch

    doc = {
        "net": {
            nombre: valor.detach().cpu() for nombre, valor in red.state_dict().items()
        },
        "meta": dict(meta),
    }
    buffer = io.BytesIO()
    torch.save(doc, buffer)
    return buffer.getvalue()


def cargar_red_ae(datos) -> dict:
    """Red del AE armada desde los bytes de `serializar_red_ae` (design 6).

    Devuelve `red` y `meta`; `datos` puede ser los bytes o un archivo abierto.
    """
    import io

    import torch

    fuente = io.BytesIO(datos) if isinstance(datos, (bytes, bytearray)) else datos
    doc = torch.load(fuente, map_location="cpu", weights_only=False)
    meta = dict(doc.get("meta") or {})
    red = build_net(meta["encoder"], int(meta["h"]), int(meta["m"]), int(meta["d"]))
    red.load_state_dict(doc["net"])
    red.eval()
    return {"red": red, "meta": meta}


def _operadores_ventana_ae(ventana, semilla: int, A, B) -> dict[str, np.ndarray]:
    """Operadores del corte final por ventana y semilla (design 6)."""
    prefijo = f"{ventana.nombre}_s{int(semilla)}"
    doc = {
        f"{prefijo}_A": np.asarray(A, dtype=float),
        f"{prefijo}_media": np.asarray(ventana.media, dtype=float),
        f"{prefijo}_desv": np.asarray(ventana.desv, dtype=float),
    }
    if B is not None:
        doc[f"{prefijo}_B"] = np.asarray(B, dtype=float)
        doc[f"{prefijo}_cmedia"] = np.asarray(ventana.c_media, dtype=float)
        doc[f"{prefijo}_cdesv"] = np.asarray(ventana.c_desv, dtype=float)
    return doc


def _fila_corte_ae(
    ventana, tramo: str, semilla: int, corte: int, red, A, B, pred, cal, h: int, m: int
) -> dict:
    """Una fila de `hp_corte` del AE `fija` (design 6).

    `rmse_train` usa una de cada 6 horas del train y solo filas fuera de los
    bloques apartados; `recortes` = 0 y `rho_ridge` nulo (sin dinamica propia).
    """
    from . import calibracion, koopman_hp

    ini_e, fin_e = ventana.tramos[tramo]
    rmse_eval = koopman_hp._media_rmse(ventana, pred, tramo)
    ini_t, fin_t = ventana.tramos["train"]
    rel = np.arange(0, fin_t - ini_t + 1, PASO_RMSE_TRAIN)
    if cal is not None and str(cal.get("modo", "final")) == "apartar":
        bloques = calibracion.bloques(ventana, h)
        en_bloque = np.zeros(len(ventana.index), dtype=bool)
        for b_ini, b_fin in bloques.rangos:
            en_bloque[b_ini : b_fin + 1] = True
        rel = rel[~en_bloque[ini_t + rel]]
    pred_train = predict_filas_ae(ventana, red, A, B, h, m, ini_t + rel)
    target_train = np.asarray(ventana.target, dtype=float)[ini_t : fin_t + 1]
    rmse_train = koopman_hp._rmse_medio(target_train[rel], pred_train)
    return {
        "ventana": ventana.nombre,
        "tramo": tramo,
        "semilla": int(semilla),
        "combo": None,
        "corte": int(corte),
        "rmse_train": rmse_train,
        "rmse_eval": rmse_eval,
        "n_train": int(len(rel)),
        "n_eval": int(fin_e - ini_e + 1),
        "recortes": 0,
        "rho_ridge": None,
    }


def _cortes_fija(params: dict) -> list[int]:
    """Cortes guardados del flujo `fija`: `cortes` y la epoca final."""
    return sorted(set(int(c) for c in params.get("cortes", [])) | {int(params["epocas"])})


def _repass_ae_fija(ventanas: list, config: dict, params: dict) -> dict:
    """Flujo `fija` del AE (design 2): 37 ventanas x semillas, sin busqueda.

    Con `calibracion = {modo: 'apartar'}` los pares que tocan bloques salen del
    ajuste. En cada corte y en la epoca final, `A` y `B` se calculan por ridge
    `config['ridge']` con el encoder de ese corte sobre los pares de train sin
    bloques; las predicciones de `hp_predicciones` salen de cada corte y el
    modelo (`arrays`) del corte final (ensamble). Por corte guarda ademas
    linealidad, `hp_corte` y reconstruccion; del corte final, los operadores y
    las redes (design 6).
    """
    from . import calibracion, koopman_hp

    h, m = int(config["h"]), int(config["m"])
    beta = float(params["beta"])
    epocas = int(params["epocas"])
    cortes_cfg = [int(c) for c in params.get("cortes", [])]
    cortes = _cortes_fija(params)
    final = cortes[-1]
    semillas = int(params["semillas"])
    seed = int(params["seed"])
    pasos = int(params["pasos_entrenamiento"])
    ridge = float(config["ridge"])
    cal = params.get("calibracion")
    arrays: dict[tuple[str, str], np.ndarray] = {}
    predicciones: dict[tuple[str, int], dict] = {}
    bloques_pred: dict[tuple[str, int], dict] = {}
    reconstruccion: dict[tuple[str, int], dict] = {}
    curvas: list[dict] = []
    linealidad: list[dict] = []
    hp_corte: list[dict] = []
    operadores: dict[str, np.ndarray] = {}
    redes: dict[str, bytes] = {}

    for ventana in ventanas:
        tramo = "test" if "test" in ventana.tramos else "valid"
        ini, fin = ventana.tramos[tramo]
        n_eval = max(fin - ini + 1, 0)
        pos_b = np.flatnonzero(calibracion.bloques(ventana, h).calibracion)
        pares = _pares_sin_bloques(ventana, h, m, cal)
        por_corte: dict[int, dict] = {
            c: {"pred": {}, "bloq": {}, "rec": {}} for c in cortes
        }
        if len(pares):
            for k in range(semillas):
                semilla = seed + k
                redes_corte: dict[int, object] = {}

                def guardar(epoca, red, _redes=redes_corte):
                    _redes[int(epoca)] = red

                net, A_final, B_final, historial = fit_ae(
                    pares,
                    ventana,
                    config,
                    beta,
                    epocas,
                    semilla,
                    pasos,
                    cortes=cortes_cfg,
                    en_corte=guardar,
                )
                curvas.append(
                    {
                        "ventana": ventana.nombre,
                        "semilla": semilla,
                        "combo": None,
                        "historial": historial,
                    }
                )
                redes_corte[epocas] = net
                for corte in cortes:
                    red = redes_corte[corte]
                    if corte == epocas:
                        A, B = A_final, B_final
                    else:
                        A, B = _operadores_de_red(red, pares, ridge)
                    pred = predict_range_ae(ventana, red, A, B, h, m, ini, fin)
                    por_corte[corte]["pred"][semilla] = pred
                    if pos_b.size:
                        por_corte[corte]["bloq"][semilla] = predict_filas_ae(
                            ventana, red, A, B, h, m, pos_b
                        )
                    else:
                        por_corte[corte]["bloq"][semilla] = np.zeros(
                            (0, SERIES_MP), dtype=float
                        )
                    rec, _rmse_rec = _reconstruccion(
                        ventana, red, h, m, ini, fin
                    )
                    por_corte[corte]["rec"][semilla] = rec
                    filas_lin, _filas_err = koopman_hp._diagnosticos_hp(
                        ventana,
                        red,
                        A,
                        B,
                        config,
                        tramo,
                        semilla,
                        None,
                        int(corte),
                        "aprendida",
                    )
                    linealidad += filas_lin
                    hp_corte.append(
                        _fila_corte_ae(
                            ventana,
                            tramo,
                            semilla,
                            corte,
                            red,
                            A,
                            B,
                            pred,
                            cal,
                            h,
                            m,
                        )
                    )
                    if corte == final:
                        operadores.update(
                            _operadores_ventana_ae(ventana, semilla, A, B)
                        )
                        meta = {
                            "ventana": ventana.nombre,
                            "semilla": int(semilla),
                            "corte": int(final),
                            "encoder": str(config["encoder"]),
                            "h": h,
                            "m": m,
                            "d": int(config["d"]),
                            "ridge": ridge,
                            "entradas": list(params["entradas"]),
                            "A": np.asarray(A, dtype=float).tolist(),
                            "B": (
                                None
                                if B is None
                                else np.asarray(B, dtype=float).tolist()
                            ),
                            "media": np.asarray(ventana.media, dtype=float).tolist(),
                            "desv": np.asarray(ventana.desv, dtype=float).tolist(),
                        }
                        nombre = nombre_red_ae(ventana.nombre, semilla, final)
                        redes[nombre] = serializar_red_ae(red, meta)
        else:
            for k in range(semillas):
                semilla = seed + k
                curvas.append(
                    {
                        "ventana": ventana.nombre,
                        "semilla": semilla,
                        "combo": None,
                        "historial": [],
                    }
                )
                for corte in cortes:
                    por_corte[corte]["pred"][semilla] = np.full(
                        (n_eval, SERIES_MP), np.nan
                    )
                    por_corte[corte]["bloq"][semilla] = np.full(
                        (len(pos_b), SERIES_MP), np.nan
                    )
                    por_corte[corte]["rec"][semilla] = np.full(
                        (n_eval, SERIES_MP), np.nan
                    )
        for corte in cortes:
            dato = por_corte[corte]
            preds = [dato["pred"][seed + k] for k in range(semillas)]
            ensamble = np.mean(preds, axis=0) if preds else None
            bloqs = [dato["bloq"][seed + k] for k in range(semillas)]
            ensamble_b = (
                np.mean(bloqs, axis=0)
                if bloqs
                else np.zeros((len(pos_b), SERIES_MP), dtype=float)
            )
            recs = [dato["rec"][seed + k] for k in range(semillas)]
            ensamble_r = np.mean(recs, axis=0) if recs else None
            predicciones[(ventana.nombre, corte)] = {
                "por_semilla": dato["pred"],
                "ensamble": ensamble,
            }
            bloques_pred[(ventana.nombre, corte)] = {
                "pos": pos_b,
                "por_semilla": dato["bloq"],
                "ensamble": ensamble_b,
            }
            reconstruccion[(ventana.nombre, corte)] = {
                "por_semilla": dato["rec"],
                "ensamble": ensamble_r,
            }
            if corte == final:
                arrays[(ventana.nombre, tramo)] = ensamble
    return {
        "arrays": arrays,
        "predicciones": predicciones,
        "bloques_pred": bloques_pred,
        "reconstruccion": reconstruccion,
        "curvas": curvas,
        "linealidad": linealidad,
        "hp_corte": hp_corte,
        "operadores": operadores,
        "redes": redes,
        "cortes": cortes,
    }


def _por_serie_ae(arrays: dict, ventanas: list, slugs) -> dict[str, dict]:
    """Predicciones por serie y `(ventana, tramo)` desde los arreglos del modelo."""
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


def _filas_ae_predicciones(
    ventana,
    tramo: str,
    semilla,
    combo,
    corte,
    variante: str,
    valores,
    slugs,
    stamps=None,
) -> pd.DataFrame:
    """Filas por hora de `hp_predicciones` del AE (mismo formato que Koopman)."""
    if stamps is None:
        ini, fin = ventana.tramos[tramo]
        stamps = ventana.index[ini : fin + 1]
    doc = pd.DataFrame({"timestamp": stamps})
    valores = np.asarray(valores, dtype=float).reshape(-1, SERIES_MP)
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


def _filas_ae_fija(resultado: dict, ventanas: list, slugs) -> pd.DataFrame:
    """Filas de `hp_predicciones` del AE `fija` (design 5).

    Variante `aprendida`, `combo` nulo: tramos `valid`/`test` y `bloques`, por
    corte, con una fila por semilla y otra del ensamble (`semilla` = -1).
    """
    filas = []
    cortes = resultado["cortes"]
    for ventana in ventanas:
        tramo = "test" if "test" in ventana.tramos else "valid"
        for corte in cortes:
            dato = resultado["predicciones"][(ventana.nombre, corte)]
            por_semilla = dato["por_semilla"]
            for s in sorted(por_semilla):
                filas.append(
                    _filas_ae_predicciones(
                        ventana, tramo, s, None, int(corte), "aprendida",
                        por_semilla[s], slugs,
                    )
                )
            if dato["ensamble"] is not None:
                filas.append(
                    _filas_ae_predicciones(
                        ventana, tramo, -1, None, int(corte), "aprendida",
                        dato["ensamble"], slugs,
                    )
                )
            bloq = resultado["bloques_pred"][(ventana.nombre, corte)]
            stamps = ventana.index[np.asarray(bloq["pos"], dtype=int)]
            for s in sorted(bloq["por_semilla"]):
                filas.append(
                    _filas_ae_predicciones(
                        ventana, "bloques", s, None, int(corte), "aprendida",
                        bloq["por_semilla"][s], slugs, stamps=stamps,
                    )
                )
            if bloq["ensamble"] is not None:
                filas.append(
                    _filas_ae_predicciones(
                        ventana, "bloques", -1, None, int(corte), "aprendida",
                        bloq["ensamble"], slugs, stamps=stamps,
                    )
                )
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def _filas_reconstruccion_ae(resultado: dict, ventanas: list, slugs) -> pd.DataFrame:
    """Filas de `hp_reconstruccion.parquet` del AE `fija` (design 6).

    Reconstruccion del instante `t` en µg/m³ en `valid`/`test`, `combo` nulo,
    variante `aprendida`, por corte, semilla y ensamble (`semilla` = -1).
    """
    filas = []
    recons = resultado["reconstruccion"]
    for ventana in ventanas:
        tramo = "test" if "test" in ventana.tramos else "valid"
        for corte in resultado["cortes"]:
            dato = recons[(ventana.nombre, corte)]
            por_semilla = dato["por_semilla"]
            for s in sorted(por_semilla):
                filas.append(
                    _filas_ae_predicciones(
                        ventana, tramo, s, None, int(corte), "aprendida",
                        por_semilla[s], slugs,
                    )
                )
            if dato["ensamble"] is not None:
                filas.append(
                    _filas_ae_predicciones(
                        ventana, tramo, -1, None, int(corte), "aprendida",
                        dato["ensamble"], slugs,
                    )
                )
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def _doc_curvas_ae(resultado: dict) -> dict:
    """Documento de `zona/hp_curvas.json` del AE `fija` (design 6)."""
    return {"curvas": resultado["curvas"]}


def _model_fija_ae(frame, params: dict) -> tuple[dict, dict]:
    """Run `ae_dmd` con `busqueda = "fija"` (relanzamiento, design 2)."""
    from . import calibracion
    from .zona_frame import ventana_data

    h, m = int(params["h"]), int(params["m"])
    config = _config(params, params["config_fija"])
    nombres = [*partition.windows(), partition.TEST_WINDOW]
    ventanas = [ventana_data(frame, nombre) for nombre in nombres]
    resultado = _repass_ae_fija(ventanas, config, params)
    arrays = resultado["arrays"]
    d = int(config["d"])
    ridge = float(config["ridge"])
    epocas = int(params["epocas"])
    elegida = {"d": d, "ridge": ridge, "corte": epocas}
    configs = [
        {
            "config": {"d": d, "ridge": ridge},
            "d": d,
            "ridge": ridge,
            "corte": epocas,
            "elegida": False,
        }
    ]
    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(ventanas[0], h, m),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "retardos_meteo": dmdc._meteo_delays(m),
        "ae": {
            "encoder": params["encoder"],
            "beta": params["beta"],
            "busqueda": "fija",
            "epocas": epocas,
            "cortes": list(params.get("cortes", [])),
            "semillas": params["semillas"],
            "pasos_entrenamiento": params["pasos_entrenamiento"],
            "d": d,
            "ridge": ridge,
        },
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }
    archivos = {
        "hp_predicciones": _filas_ae_fija(resultado, ventanas, frame.slugs),
        "hp_curvas": _doc_curvas_ae(resultado),
        "bloques": calibracion.doc_bloques(ventanas, h),
        "hp_linealidad": pd.DataFrame(resultado["linealidad"]),
        "hp_corte": pd.DataFrame(resultado["hp_corte"]),
        "hp_reconstruccion": _filas_reconstruccion_ae(
            resultado, ventanas, frame.slugs
        ),
    }
    for nombre, datos in resultado["redes"].items():
        archivos[f"redes/{nombre}"] = datos
    diagnostic = {
        "configs": configs,
        "elegida": elegida,
        "extra": extra,
        "archivos": archivos,
        "operadores": resultado["operadores"],
        "sin_eleccion": True,
        "verificar": "fija",
        "redes_esperadas": len(resultado["redes"]),
    }
    return _por_serie_ae(arrays, ventanas, frame.slugs), diagnostic


def _entrenamiento(nombre: str, params: dict, historiales: list[list[dict]]) -> dict:
    """Curvas `rec` y `pred` por epoca de cada semilla del ajuste de test."""
    semillas = []
    for k, historial in enumerate(historiales):
        semillas.append(
            {
                "semilla": int(params["seed"]) + k,
                "rec": [float(e["rec"]) for e in historial],
                "pred": [
                    None if e["pred"] is None else float(e["pred"]) for e in historial
                ],
            }
        )
    return {"ventana": nombre, "semillas": semillas}


def _model_fijo(frame, params: dict) -> tuple[dict, dict]:
    """Run `ae_dmd` sin `busqueda` (D47): busqueda, reajuste fijo y salidas.

    Devuelve `(predicciones, diagnostic)` como `dmdc.model`. Importa `zona_frame`
    dentro de la funcion (mismo motivo que `dmdc.model`).
    """
    from .zona_frame import ventana_data

    nombres = [*partition.windows(), partition.TEST_WINDOW]
    transformacion = str(params.get("transformacion", "ninguna"))
    ventanas = [
        ventana_data(frame, nombre, transformacion=transformacion)
        for nombre in nombres
    ]
    busqueda_nombres = set(ventanas_busqueda(params["paso_ventanas"]))
    busqueda = [v for v in ventanas[:-1] if v.nombre in busqueda_nombres]

    elegida, rows, seleccion = search_ae(busqueda, CONFIGS, params)
    mejor = min(
        (row for row in rows if row.get("puntaje") is not None),
        key=lambda row: row["puntaje"],
    )["config"]

    cfg_elegida = _config(params, elegida)
    arrays, reconstruccion, alternativa, log_doc = repass_ae(
        ventanas, cfg_elegida, params, slugs=frame.slugs
    )

    test_ventana = ventanas[-1]
    control = control_test_ae(
        test_ventana,
        elegida,
        mejor,
        arrays[(test_ventana.nombre, "test")],
        params,
    )
    meteo_test = None
    if test_ventana.meteo is not None:
        meteo_test = pd.DataFrame(
            test_ventana.meteo,
            index=test_ventana.index,
            columns=list(frame.meteo_series),
        )

    predicciones: dict[str, dict[tuple[str, str], pd.Series]] = {
        slug: {} for slug in frame.slugs
    }
    for ventana in ventanas:
        for tramo in [t for t in ventana.tramos if t != "ref"]:
            ini, fin = ventana.tramos[tramo]
            index = ventana.index[ini : fin + 1]
            valores = arrays[(ventana.nombre, tramo)]
            for i, slug in enumerate(frame.slugs):
                predicciones[slug][(ventana.nombre, tramo)] = pd.Series(
                    valores[:, i], index=index, name="y_pred"
                )

    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(ventanas[0], cfg_elegida["h"], cfg_elegida["m"]),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "retardos_meteo": dmdc._meteo_delays(cfg_elegida["m"]),
        "ae": {
            "encoder": params["encoder"],
            "beta": params["beta"],
            "epocas": params["epocas"],
            "semillas": params["semillas"],
            "paso_ventanas": params["paso_ventanas"],
            "pasos_entrenamiento": params["pasos_entrenamiento"],
            "d": elegida["d"],
            "ridge": elegida["ridge"],
        },
        "seleccion": seleccion,
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }

    rec_test = reconstruccion[test_ventana.nombre]
    ini, fin = test_ventana.tramos["test"]
    reconstruccion_df = pd.DataFrame(
        rec_test["rec"],
        index=test_ventana.index[ini : fin + 1],
        columns=list(frame.slugs),
    )
    diagnostic = {
        "configs": rows,
        "elegida": elegida,
        "control_test": control,
        "extra": extra,
        "reconstruccion": reconstruccion_df,
        "entrenamiento": _entrenamiento(
            test_ventana.nombre, params, rec_test["historiales"]
        ),
    }
    if meteo_test is not None:
        diagnostic["meteo_test"] = meteo_test
    if alternativa is not None:
        diagnostic["alternativa"] = dmdc._series_predict(
            alternativa, ventanas, frame.slugs
        )
        diagnostic["log"] = log_doc
    return predicciones, diagnostic


def _model_gec(frame, params: dict) -> tuple[dict, dict]:
    """Run `ae_dmd` con `busqueda = "gec"` (design 4, 5, 6, 7 y 8, D49).

    Busqueda con parada en las 18 ventanas GEC, reajuste con la elegida, test en
    modo fijo con la mediana de las mejores epocas, control de test y curvas por
    ventana y semilla. Escribe `params.json` `ae` de GEC (sin `epocas` ni
    `paso_ventanas`).
    """
    from .zona_frame import ventana_data

    nombres = [*partition.windows(), partition.TEST_WINDOW]
    ventanas = [ventana_data(frame, nombre) for nombre in nombres]
    gec = set(ventanas_gec())
    busqueda_ventanas = [v for v in ventanas if v.nombre in gec]

    fija = params.get("config_fija")
    configs = [dict(fija)] if fija is not None else CONFIGS_GEC
    elegida, rows, seleccion, artefactos = search_ae_gec(
        busqueda_ventanas, configs, params
    )
    if fija is not None:
        # Design 3: con `config_fija` no hay busqueda; el control usa la misma.
        elegida = dict(fija)
        mejor = dict(fija)
    else:
        mejor = min(
            (row for row in rows if row.get("puntaje") is not None),
            key=lambda row: row["puntaje"],
        )["config"]

    cfg_elegida = _config(params, elegida)
    repaso = repass_ae_gec(ventanas, cfg_elegida, params, artefactos)
    arrays = repaso["arrays"]

    test_ventana = ventanas[-1]
    control = control_test_gec(
        test_ventana,
        elegida,
        mejor,
        arrays[(test_ventana.nombre, "test")],
        params,
        artefactos,
        repaso["test_fits"],
    )
    meteo_test = None
    if test_ventana.meteo is not None:
        meteo_test = pd.DataFrame(
            test_ventana.meteo,
            index=test_ventana.index,
            columns=list(frame.meteo_series),
        )

    predicciones: dict[str, dict[tuple[str, str], pd.Series]] = {
        slug: {} for slug in frame.slugs
    }
    for ventana in ventanas:
        for tramo in [t for t in ventana.tramos if t != "ref"]:
            ini, fin = ventana.tramos[tramo]
            index = ventana.index[ini : fin + 1]
            valores = arrays[(ventana.nombre, tramo)]
            for i, slug in enumerate(frame.slugs):
                predicciones[slug][(ventana.nombre, tramo)] = pd.Series(
                    valores[:, i], index=index, name="y_pred"
                )

    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(ventanas[0], cfg_elegida["h"], cfg_elegida["m"]),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "retardos_meteo": dmdc._meteo_delays(cfg_elegida["m"]),
        "ae": {
            "encoder": params["encoder"],
            "beta": params["beta"],
            "busqueda": params["busqueda"],
            "tolerancia": params["tolerancia"],
            "semillas": params["semillas"],
            "pasos_entrenamiento": params["pasos_entrenamiento"],
            "d": elegida["d"],
            "ridge": elegida["ridge"],
            "epocas_test": repaso["epocas_test"],
            "epoca_baja_lr": repaso["epoca_baja_lr"],
            "mejores_epocas": repaso["mejores_epocas"],
        },
        "seleccion": seleccion,
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }

    rec_test = repaso["reconstruccion"][test_ventana.nombre]
    ini, fin = test_ventana.tramos["test"]
    reconstruccion_df = pd.DataFrame(
        rec_test["rec"],
        index=test_ventana.index[ini : fin + 1],
        columns=list(frame.slugs),
    )
    diagnostic = {
        "configs": rows,
        "elegida": elegida,
        "control_test": control,
        "extra": extra,
        "reconstruccion": reconstruccion_df,
        "entrenamiento": _entrenamiento(
            test_ventana.nombre, params, rec_test["historiales"]
        ),
        "curvas": repaso["curvas"],
    }
    if meteo_test is not None:
        diagnostic["meteo_test"] = meteo_test
    if repaso.get("alternativa") is not None:
        diagnostic["alternativa"] = dmdc._series_predict(
            repaso["alternativa"], ventanas, frame.slugs
        )
    if repaso.get("calibracion") is not None:
        diagnostic["archivos"] = {"calibracion": repaso["calibracion"]}
        if repaso.get("bloques_predicciones") is not None:
            diagnostic["archivos"]["bloques_predicciones"] = repaso[
                "bloques_predicciones"
            ]
    artefactos.get("redes", {}).clear()
    return predicciones, diagnostic


def model(frame, params: dict) -> tuple[dict, dict]:
    """Run multiserie `zona` de `ae_dmd`; con `busqueda` GEC usa su circuito."""
    if params.get("busqueda") == "fija":
        return _model_fija_ae(frame, params)
    if params.get("busqueda") == "gec":
        return _model_gec(frame, params)
    return _model_fijo(frame, params)
