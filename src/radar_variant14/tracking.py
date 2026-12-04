"""Модель сопровождения цели."""

import numpy as np
import matplotlib.pyplot as plt

from .config import (
    ALPHA,
    BETA,
    DT_SCAN,
    D_R,
    FD,
    N_BASE,
    N_SCANS,
    R0,
    R_START,
    SIGMA,
    SIGMA_R_TRACK,
    TRACK_RCS_FACTORS,
    TRACK_RUNS,
    VR,
    snr_pulse,
)

from .runtime import (
    log,
    savefig,
)

from .signal_processing import (
    get_fixed_thr,
    run_trials,
)

def ab_filter_batch(z, dt, alpha, beta):
    """α–β фильтр для набора прогонов. z[s, run] = измерение дальности или NaN (пропуск).
    При пропуске фильтр использует только прогноз. Инициализация выполняется по двум подряд обнаруженным отметкам."""
    s_n, n = z.shape
    x = np.full((s_n, n), np.nan)
    v = np.full((s_n, n), np.nan)
    xe = np.full(n, np.nan)
    ve = np.full(n, np.nan)
    init = np.zeros(n, dtype=bool)
    prev = np.full(n, np.nan)
    with np.errstate(invalid="ignore"):
        for s in range(s_n):
            zs = z[s]
            have = ~np.isnan(zs)
            xp = xe + ve * dt
            r = zs - xp
            xe_n = np.where(init, np.where(have, xp + alpha * r, xp), xe)
            ve_n = np.where(init, np.where(have, ve + beta * r / dt, ve), ve)
            can = (~init) & have & ~np.isnan(prev)
            xe_n = np.where(can, zs, xe_n)
            ve_n = np.where(can, (zs - prev) / dt, ve_n)
            init = init | can
            xe, ve = xe_n, ve_n
            x[s] = np.where(init, xe, np.nan)
            v[s] = np.where(init, ve, np.nan)
            prev = zs
    return x, v

def tracking(rng):
    log(f"8. СОПРОВОЖДЕНИЕ: {N_SCANS} обзоров, шаг {DT_SCAN:.0f} с, α = {ALPHA}, β = {BETA}, "
        f"σ_R = {SIGMA_R_TRACK:.0f} м, {TRACK_RUNS} прогонов")
    log("Движение: постоянная радиальная скорость, цель приближается (R убывает). Если детектор "
        "CA-CFAR (M=24) не обнаруживает цель, возникает пропуск; измерение при обнаружении: "
        "R_ист + N(0, σ_R²).")
    t = np.arange(N_SCANS) * DT_SCAN
    rt = R0 - VR * t
    results = {}
    for fac in TRACK_RCS_FACTORS:
        det = np.zeros((N_SCANS, TRACK_RUNS), dtype=bool)
        for s in range(N_SCANS):
            k = int(round((rt[s] - R_START) / D_R))
            snr1 = snr_pulse(rt[s], SIGMA * fac)
            thr = get_fixed_thr(rng, N_BASE, "rect", 1)
            r = run_trials(rng, TRACK_RUNS, N_BASE, [dict(k=k, fD=FD, snr1=snr1)], "rect", 1, thr,
                           ("cfar24",), chunk=TRACK_RUNS)
            det[s] = r["res"]["cfar24"]["hits"][0]
        z = np.where(det, rt[:, None] + SIGMA_R_TRACK * rng.standard_normal(det.shape), np.nan)
        xf, vf = ab_filter_batch(z, DT_SCAN, ALPHA, BETA)
        e_meas = z - rt[:, None]
        e_filt = xf - rt[:, None]
        ve_filt = vf - (-VR)
        both = ~np.isnan(e_meas) & ~np.isnan(e_filt)
        results[fac] = dict(det=det, z=z, xf=xf, vf=vf, e_meas=e_meas, e_filt=e_filt)
        rm_meas = np.sqrt(np.nanmean(e_meas ** 2))
        rm_filt = np.sqrt(np.nanmean(e_filt ** 2))
        rm_filt_same = np.sqrt(np.mean(e_filt[both] ** 2))
        rm_meas_same = np.sqrt(np.mean(e_meas[both] ** 2))
        # Ошибка после начальных пяти обзоров.
        e_f2 = e_filt[5:]
        rm_filt_ss = np.sqrt(np.nanmean(e_f2 ** 2))
        rm_v = np.sqrt(np.nanmean(ve_filt ** 2))
        rm_v_ss = np.sqrt(np.nanmean(ve_filt[5:] ** 2))
        log(f"\n  Сценарий ЭПР = {fac:g}σ (σ = {SIGMA*fac:.4f} м²): средняя вероятность отметки в обзоре = "
            f"{det.mean():.3f} (пропусков {100*(1-det.mean()):.1f}%)")
        log(f"    СКО измерений дальности (где есть отметка)           : {rm_meas:6.2f} м")
        log(f"    СКО α–β фильтра по всем обзорам после инициализации : {rm_filt:6.2f} м")
        log(f"    СКО измерений / фильтра на одних и тех же обзорах    : {rm_meas_same:6.2f} / {rm_filt_same:6.2f} м "
            f"(выигрыш {rm_meas_same/rm_filt_same:.2f}×)")
        log(f"    СКО фильтра по обзорам 6–30 (установившийся режим)   : {rm_filt_ss:6.2f} м")
        log(f"    СКО оценки скорости фильтром: все обзоры / обзоры 6–30 : {rm_v:6.2f} / {rm_v_ss:5.2f} м/с")

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    for j, fac in enumerate(TRACK_RCS_FACTORS):
        rr = results[fac]
        ax = axs[0, j]
        ax.plot(t, rr["e_meas"][:, 0], "o", color="C0", label="ошибка измерения")
        miss = np.isnan(rr["e_meas"][:, 0])
        ax.plot(t[miss], np.zeros(miss.sum()), "kx", ms=9, mew=2, label="пропуск отметки")
        ax.plot(t, rr["e_filt"][:, 0], "-", color="C3", lw=2, label="ошибка α–β фильтра")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"Рис. 9{'аб'[j]}. Один прогон, ЭПР = {fac:g}σ")
        ax.set_xlabel("Обзор, с")
        ax.set_ylabel("Ошибка дальности, м")
        ax.legend(fontsize=8)
        ax = axs[1, j]
        ax.plot(t, np.sqrt(np.nanmean(rr["e_meas"] ** 2, axis=1)), "o-", color="C0", label="СКО измерений")
        ax.plot(t, np.sqrt(np.nanmean(rr["e_filt"] ** 2, axis=1)), "s-", color="C3", label="СКО фильтра")
        ax.axhline(SIGMA_R_TRACK, color="k", ls=":", label="σ_R")
        ax.set_title(f"Рис. 9{'вг'[j]}. СКО по {TRACK_RUNS} прогонам, ЭПР = {fac:g}σ")
        ax.set_xlabel("Обзор, с")
        ax.set_ylabel("СКО дальности, м")
        ax.legend(fontsize=8)
    savefig(fig, "fig9_tracking.png")
    return results
