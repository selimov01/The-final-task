"""Calculation tables and parameter checks."""

import numpy as np

from .config import (
    B,
    C0,
    DUTY,
    D_R,
    FD,
    GAMMA,
    LAM,
    NF_DB,
    N_BASE,
    N_LIST,
    N_REAL,
    PRF,
    P_AVG,
    QUICK,
    R0,
    R2,
    R_UNAMB,
    SCENARIO,
    SEED,
    SIGMA,
    SNR1_REAL_DB,
    TAU,
    T_ILLUM,
    T_PRI,
    VARIANT,
    VR,
    VR2,
    V_UNAMB,
    dv_res,
    p_noise,
    p_rx,
    t_coh,
)

from .runtime import (
    log,
)

def calc_report():
    log("=" * 74)
    log(f"ВАРИАНТ {VARIANT}. {SCENARIO}")
    log("=" * 74)
    log(f"seed = {SEED};  реализаций на точку = {N_REAL};  режим QUICK = {QUICK}")
    log("\n--- 2.1 Расчетная таблица ---")
    rows = [
        ("Длина волны λ", f"{LAM*100:.3f} см"),
        ("Период повторения T", f"{T_PRI*1e6:.2f} мкс"),
        ("Однозначная дальность R_одн = cT/2", f"{R_UNAMB/1e3:.2f} км"),
        ("Разрешение по дальности δR = c/(2B)", f"{D_R:.1f} м"),
        ("Разрешение без сжатия cτ/2 (для справки)", f"{C0*TAU/2:.0f} м"),
        ("Радиальная скорость v_r = v·cosγ", f"{VR:.3f} м/с"),
        ("Доплеровская частота f_D = 2v_r/λ", f"{FD:.1f} Гц"),
        ("Полоса однозначности f_D: ±PRF/2", f"±{PRF/2:.0f} Гц"),
        ("Однозначная скорость v_одн = ±λ·PRF/4", f"±{V_UNAMB:.2f} м/с"),
        ("Предельная истинная скорость при γ (v_одн/cosγ)", f"{V_UNAMB/np.cos(GAMMA):.2f} м/с"),
        ("Коэфф. заполнения D = τ·PRF", f"{DUTY:.4f}"),
        ("Скважность Q = 1/D", f"{1/DUTY:.1f}"),
        ("Средняя мощность P_ср = P_и·τ·PRF", f"{P_AVG:.1f} Вт"),
        ("Принятая мощность P_r (R = 28 км)", f"{p_rx(R0, SIGMA):.3e} Вт"),
        (f"Мощность шума kT0·B·F (F = {NF_DB:.0f} дБ)", f"{p_noise():.3e} Вт"),
        ("ОСШ на входе (полоса B, до сжатия)", f"{10*np.log10(p_rx(R0,SIGMA)/p_noise()):.2f} дБ"),
        ("Выигрыш сжатия τ·B", f"{10*np.log10(TAU*B):.2f} дБ"),
        ("ОСШ за один импульс после сжатия", f"{SNR1_REAL_DB:.2f} дБ"),
    ]
    for a, b in rows:
        log(f"  {a:<52s} {b}")
    log("\n  Зависимость от числа импульсов N:")
    log("  N    T_кн, мс   δv, м/с   10lgN, дБ   ОСШ_вых, дБ   влезает в 45 мс")
    for n in N_LIST:
        ok = t_coh(n) <= T_ILLUM
        log(f"  {n:<4d} {t_coh(n)*1e3:8.2f}   {dv_res(n):7.3f}   {10*np.log10(n):8.2f}   "
            f"{SNR1_REAL_DB+10*np.log10(n):10.2f}   {'ДА' if ok else 'НЕТ'}")
    log(f"  Макс. число импульсов за 45 мс: {int(np.floor(T_ILLUM*PRF))}")

def checks_report():
    log("\n--- 2.2 Автоматические проверки ---")

    def line(name, ok, info):
        log(f"  [{'OK' if ok else 'НАРУШЕНО'}] {name}: {info}")

    line("Дальность однозначна (R < R_одн)", R0 < R_UNAMB,
         f"R = {R0/1e3:.1f} км, R_одн = {R_UNAMB/1e3:.1f} км, запас {R_UNAMB/R0:.2f}×")
    line("Скорость однозначна (|v_r| < v_одн)", abs(VR) < V_UNAMB,
         f"v_r = {VR:.2f} м/с, v_одн = {V_UNAMB:.2f} м/с, использовано {abs(VR)/V_UNAMB*100:.0f}% диапазона")
    line("Доплер в пределах ±PRF/2", abs(FD) < PRF / 2, f"f_D = {FD:.0f} Гц, PRF/2 = {PRF/2:.0f} Гц")
    for n in N_LIST:
        line(f"Время когерентного накопления N={n} ≤ {T_ILLUM*1e3:.0f} мс", t_coh(n) <= T_ILLUM,
             f"T_кн = {t_coh(n)*1e3:.1f} мс")
        mig = VR * t_coh(n)
        line(f"Миграция по дальности за T_кн (N={n}) < δR", mig < D_R,
             f"{mig:.2f} м против δR = {D_R:.1f} м")
    line("Вторая цель однозначна по дальности и скорости",
         (R2 < R_UNAMB) and abs(VR2) < V_UNAMB, f"R2 = {R2/1e3:.2f} км, v_r2 = {VR2:.1f} м/с")
    line("Цель 1 и цель 2 разрешимы по дальности (ΔR > δR)", abs(R2 - R0) > D_R,
         f"ΔR = {abs(R2-R0):.0f} м, δR = {D_R:.0f} м")
    line("Цель 1 и цель 2 разрешимы по скорости (Δv > δv при N=96)", abs(VR2 - VR) > dv_res(N_BASE),
         f"Δv = {abs(VR2-VR):.2f} м/с, δv = {dv_res(N_BASE):.2f} м/с")
