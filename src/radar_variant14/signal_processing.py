"""Модель сигнала, детекторы и статистические испытания."""

import numpy as np

from .config import (
    CALIB_REAL,
    CFAR_EDGE,
    CFAR_GUARD,
    CFAR_HALF,
    CFAR_HALF_SMALL,
    D_R,
    FD,
    K_CELLS,
    K_TARGET,
    LAM,
    N_REAL,
    PRF,
    P_FA,
    R0,
    R_START,
    T_PRI,
    VR,
    dv_res,
)

def cnoise(rng, shape):
    """Комплексный гауссов шум единичной мощности."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)

def make_window(name, n):
    if name == "rect":
        return np.ones(n)
    if name == "hamming":
        return np.hamming(n)
    raise ValueError(name)

def axes_for(n, zp):
    nfft = n * zp
    f_axis = np.fft.fftshift(np.fft.fftfreq(nfft, 1.0 / PRF))
    return f_axis, f_axis * LAM / 2.0

def gen_maps(rng, b, n, targets, win="rect", zp=1):
    """b независимых реализаций. Матрица x: импульсы × дальностные отсчеты (комплексная).
    Цель: A·exp(j(2π f_D m T + φ)) в своей дальностной ячейке, φ случайна.
    Шум: CN(0,1). Мощность на выходе БПФ нормирована так, что среднее шума = 1."""
    x = cnoise(rng, (b, n, K_CELLS))
    t = np.arange(n) * T_PRI
    for tg in targets:
        ph = rng.uniform(0, 2 * np.pi, (b, 1))
        x[:, :, tg["k"]] += np.sqrt(tg["snr1"]) * np.exp(1j * (2 * np.pi * tg["fD"] * t[None, :] + ph))
    w = make_window(win, n)
    X = np.fft.fftshift(np.fft.fft(x * w[None, :, None], n=n * zp, axis=1), axes=1)
    return (X.real ** 2 + X.imag ** 2) / np.sum(w ** 2)

def cfar(P, half, guard, pfa):
    """CA-CFAR по дальности. Граничные ячейки не оцениваются.
    alpha = M (Pfa^(-1/M) - 1), M = 2*half."""
    m = 2 * half
    alpha = m * (pfa ** (-1.0 / m) - 1.0)
    k = P.shape[-1]
    c = np.zeros(P.shape[:-1] + (k + 1,))
    np.cumsum(P, axis=-1, out=c[..., 1:])
    ks = np.arange(half + guard, k - half - guard)
    right = c[..., ks + guard + half + 1] - c[..., ks + guard + 1]
    left = c[..., ks - guard] - c[..., ks - guard - half]
    thr = np.full(P.shape, np.nan)
    thr[..., ks] = alpha * (right + left) / m
    det = np.zeros(P.shape, dtype=bool)
    det[..., ks] = P[..., ks] > thr[..., ks]
    return det, thr, alpha

ALL_DET = ("fixed", "cfar24", "cfar12")

DET_LABEL = {"fixed": "Фиксированный порог", "cfar24": "CA-CFAR, M=24", "cfar12": "CA-CFAR, M=12"}

def apply_detectors(P, thr_fixed, names=ALL_DET):
    marks, thrs = {}, {}
    if "fixed" in names:
        marks["fixed"] = P > thr_fixed
    if "cfar24" in names:
        marks["cfar24"], thrs["cfar24"], _ = cfar(P, CFAR_HALF, CFAR_GUARD, P_FA)
    if "cfar12" in names:
        marks["cfar12"], thrs["cfar12"], _ = cfar(P, CFAR_HALF_SMALL, CFAR_GUARD, P_FA)
    return marks, thrs

_FIXED_CACHE = {}

def get_fixed_thr(rng, n, win, zp):
    """Калибровка фиксированного порога на чистом шуме под P_fa (эмпирический квантиль)."""
    key = (n, win, zp)
    if key not in _FIXED_CACHE:
        vals = []
        done = 0
        while done < CALIB_REAL:
            b = min(25, CALIB_REAL - done)
            vals.append(gen_maps(rng, b, n, [], win, zp).ravel())
            done += b
        _FIXED_CACHE[key] = float(np.quantile(np.concatenate(vals), 1.0 - P_FA))
    return _FIXED_CACHE[key]

def run_trials(rng, n_real, n, targets, win="rect", zp=1, thr_fixed=None,
               detectors=ALL_DET, chunk=50):
    """Метод статистических испытаний.
    Pd: отметка в окрестности истинной ячейки ±1 по дальности и ±1 доплеровский
        канал базовой сетки (±zp бинов при дополнении нулями).
    Pfa: доля ложных отметок по проверенным ячейкам без цели (колонки цели ±1 и
        граничные ячейки CFAR исключены, набор ячеек общий для всех детекторов)."""
    nfft = n * zp
    f_axis, v_axis = axes_for(n, zp)
    td = zp
    tinfo = [(int(np.argmin(np.abs(f_axis - tg["fD"]))), tg["k"]) for tg in targets]
    col_ok = np.zeros(K_CELLS, dtype=bool)
    col_ok[CFAR_EDGE:K_CELLS - CFAR_EDGE] = True
    for (_, k) in tinfo:
        col_ok[max(k - 1, 0):k + 2] = False
    res = {d: {"hits": np.zeros((len(targets), n_real), dtype=bool), "fa": 0} for d in detectors}
    est_v = np.full(n_real, np.nan)
    est_r = np.full(n_real, np.nan)
    est_det = "cfar24" if "cfar24" in detectors else detectors[0]
    done = 0
    while done < n_real:
        b = min(chunk, n_real - done)
        P = gen_maps(rng, b, n, targets, win, zp)
        marks, _ = apply_detectors(P, thr_fixed, detectors)
        for d in detectors:
            for j, (d0, k0) in enumerate(tinfo):
                sub = marks[d][:, d0 - td:d0 + td + 1, k0 - 1:k0 + 2]
                res[d]["hits"][j, done:done + b] = sub.any(axis=(1, 2))
            res[d]["fa"] += int(marks[d][:, :, col_ok].sum())
        if tinfo:
            d0, k0 = tinfo[0]
            sub = P[:, d0 - td:d0 + td + 1, k0 - 1:k0 + 2]
            msub = marks[est_det][:, d0 - td:d0 + td + 1, k0 - 1:k0 + 2]
            pm = np.where(msub, sub, -np.inf).reshape(b, -1)
            idx = pm.argmax(axis=1)
            has = np.isfinite(pm[np.arange(b), idx])
            di, ki = idx // 3, idx % 3
            est_v[done:done + b] = np.where(has, v_axis[d0 - td + di], np.nan)
            est_r[done:done + b] = np.where(has, R_START + (k0 - 1 + ki) * D_R, np.nan)
        done += b
    ncells = n_real * nfft * int(col_ok.sum())
    return {"res": res, "ncells": ncells, "est_v": est_v, "est_r": est_r, "n_real": n_real}

def main_target(snr1):
    return [dict(k=K_TARGET, fD=FD, snr1=snr1)]

def rmse(a, truth):
    a = a[~np.isnan(a)]
    return float(np.sqrt(np.mean((a - truth) ** 2))) if a.size else np.nan

def sweep(rng, n, grid, mode, win="rect", zp=1, detectors=ALL_DET):
    thr = get_fixed_thr(rng, n, win, zp)
    rows = []
    for s in grid:
        lin = 10 ** (s / 10)
        snr1 = lin / n if mode == "out" else lin
        r = run_trials(rng, N_REAL, n, main_target(snr1), win, zp, thr, detectors)
        row = {"snr_db": s, "snr1_db": 10 * np.log10(snr1), "ncells": r["ncells"],
               "v_rmse": rmse(r["est_v"], VR), "r_rmse": rmse(r["est_r"], R0),
               "n_det": int(np.sum(~np.isnan(r["est_v"])))}
        for d in detectors:
            row["pd_" + d] = float(r["res"][d]["hits"][0].mean())
            row["pfa_" + d] = r["res"][d]["fa"] / r["ncells"]
        rows.append(row)
    return rows, thr

def snr_at_pd(grid, pd, level=0.9):
    pd = np.maximum.accumulate(np.asarray(pd, dtype=float))
    if pd[-1] < level or pd[0] > level:
        return np.nan
    return float(np.interp(level, pd, grid))

def window_metrics(win, n, zp):
    w = make_window(win, n)
    spec = np.abs(np.fft.fft(w, 64 * n)) ** 2
    spec /= spec[0]
    half = spec[:32 * n]
    i = 1
    while half[i] < half[i - 1]:
        i += 1
    sll = 10 * np.log10(half[i - 1:].max())
    j = int(np.argmax(half < 0.5))
    jj = j - 1 + (half[j - 1] - 0.5) / (half[j - 1] - half[j])
    width_bins = 2 * jj / 64.0
    scal_worst = 10 * np.log10(spec[int(32 / zp)])
    proc = 10 * np.log10(np.sum(w) ** 2 / (n * np.sum(w ** 2)))
    f_axis, _ = axes_for(n, zp)
    d0 = int(np.argmin(np.abs(f_axis - FD)))
    delta = (FD - f_axis[d0]) / (PRF / n)  # смещение в базовых бинах
    m = np.arange(n)
    loss_fd = 10 * np.log10(abs(np.sum(w * np.exp(1j * 2 * np.pi * delta * m / n))) ** 2
                            / (n * np.sum(w ** 2)))
    return dict(sll=sll, width_ms=width_bins * dv_res(n), scal_worst=scal_worst,
                proc=proc, loss_fd=loss_fd, delta=delta)
