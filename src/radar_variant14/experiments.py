"""Эксперименты с радиолокационной моделью и построение графиков."""

import os

import numpy as np
import matplotlib.pyplot as plt

from .config import (
    CALIB_REAL,
    CFAR_HALF,
    CFAR_HALF_SMALL,
    DR2,
    D_R,
    FD,
    FD2,
    K2,
    K_TARGET,
    N_BASE,
    N_LIST,
    N_REAL,
    OUT_DIR,
    PRF,
    P_FA,
    R0,
    R2,
    R_CELLS,
    R_UNAMB,
    SEED,
    SIGMA,
    SIGMA2,
    SNR1_GRID,
    SNR1_REAL,
    SNR1_REAL_DB,
    SNR_OUT_GRID,
    SNR_REQUIRED,
    T_ILLUM,
    VR,
    VR2,
    dv_res,
    snr_pulse,
    t_coh,
)

from .runtime import (
    log,
    savefig,
)

from .signal_processing import (
    ALL_DET,
    DET_LABEL,
    apply_detectors,
    axes_for,
    gen_maps,
    get_fixed_thr,
    main_target,
    make_window,
    rmse,
    run_trials,
    snr_at_pd,
    sweep,
    window_metrics,
)

def base_model(rng):
    log("3. БАЗОВАЯ МОДЕЛЬ (N = 96, окно прямоугольное, две цели)")
    thr_fix = get_fixed_thr(rng, N_BASE, "rect", 1)
    log(f"Фиксированный порог (калибровка на чистом шуме, {CALIB_REAL} реализаций): "
        f"{thr_fix:.3f}  (теория −ln(Pfa) = {-np.log(P_FA):.3f})")
    for nm, hf in (("M=24", CFAR_HALF), ("M=12", CFAR_HALF_SMALL)):
        m = 2 * hf
        log(f"CA-CFAR {nm}: α = M(Pfa^(-1/M) − 1) = {m*(P_FA**(-1.0/m)-1):.3f}")
    # Сравнение порогов CFAR с фиксированным порогом.
    a24 = 24 * (P_FA ** (-1 / 24) - 1)
    log(f"Пороговый множитель CFAR M=24 / фиксированный = {10*np.log10(a24/(-np.log(P_FA))):.2f} дБ (потери адаптации)")

    # Проверка ложных тревог на чистом шуме.
    r = run_trials(rng, N_REAL, N_BASE, [], "rect", 1, thr_fix, ALL_DET)
    log(f"\nПроверка на чистом шуме: проверено ячеек = {r['ncells']:,}, "
        f"целевая Pfa = {P_FA:g}")
    for d in ALL_DET:
        pf = r["res"][d]["fa"] / r["ncells"]
        sd = np.sqrt(P_FA * (1 - P_FA) / r["ncells"])
        log(f"   {DET_LABEL[d]:<22s} Pfa = {pf:.5f}  (±{2*sd:.5f}, 95%)")

    # Сравнение целей при расчетном отношении сигнал/шум.
    snr1_2 = snr_pulse(R2, SIGMA2)
    targets = [dict(k=K_TARGET, fD=FD, snr1=SNR1_REAL), dict(k=K2, fD=FD2, snr1=snr1_2)]
    log(f"\nЦель 1: R = {R0/1e3:.3f} км, v_r = {VR:.2f} м/с, ОСШ_имп = {SNR1_REAL_DB:.2f} дБ, "
        f"ОСШ_вых(N=96) = {SNR1_REAL_DB+10*np.log10(N_BASE):.2f} дБ")
    log(f"Цель 2: R = {R2/1e3:.3f} км, v_r = {VR2:.2f} м/с, ЭПР = {SIGMA2:.3f} м², "
        f"ОСШ_имп = {10*np.log10(snr1_2):.2f} дБ, ОСШ_вых(N=96) = {10*np.log10(snr1_2*N_BASE):.2f} дБ")
    P = gen_maps(rng, 1, N_BASE, targets, "rect", 1)
    marks, _ = apply_detectors(P, thr_fix)
    P = P[0]
    f_axis, v_axis = axes_for(N_BASE, 1)
    d0 = int(np.argmin(np.abs(f_axis - FD)))
    d02 = int(np.argmin(np.abs(f_axis - FD2)))

    # Профиль дальности.
    prof = P[d0]
    prof_max = P.max(axis=0)
    k_est = int(np.argmax(prof))
    r_est = R_CELLS[k_est]
    d_peak, k_peak = np.unravel_index(np.argmax(P[:, :K2 - 20]), P[:, :K2 - 20].shape)
    log(f"\nЛокализация цели 1 по профилю (доплеровский канал цели): R_оц = {r_est:.1f} м, "
        f"R_ист = {R0:.1f} м, ошибка = {r_est-R0:+.1f} м (δR = {D_R:.0f} м)")
    log(f"Локализация по карте (максимум): R_оц = {R_CELLS[k_peak]:.1f} м, v_оц = {v_axis[d_peak]:.2f} м/с; "
        f"ошибки: ΔR = {R_CELLS[k_peak]-R0:+.1f} м, Δv = {v_axis[d_peak]-VR:+.2f} м/с "
        f"(шаг по скорости {v_axis[1]-v_axis[0]:.2f} м/с)")
    ok_r = abs(R_CELLS[k_peak] - R0) <= D_R / 2
    ok_v = abs(v_axis[d_peak] - VR) <= (v_axis[1] - v_axis[0])
    log(f"   [{'OK' if ok_r else 'НАРУШЕНО'}] |ΔR| ≤ δR/2;  "
        f"[{'OK' if ok_v else 'НАРУШЕНО'}] |Δv| ≤ шага доплеровского канала")

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.plot(R_CELLS / 1e3, 10 * np.log10(prof_max + 1e-12), color="0.65", lw=1,
            label="максимум по всем доплеровским каналам")
    ax.plot(R_CELLS / 1e3, 10 * np.log10(prof + 1e-12), color="C0", lw=1.3,
            label=f"доплеровский канал цели 1 ({v_axis[d0]:.1f} м/с)")
    ax.axvline(R0 / 1e3, color="g", ls="--", label=f"истинная дальность цели 1: {R0/1e3:.3f} км")
    ax.axvline(R2 / 1e3, color="m", ls=":", label=f"истинная дальность цели 2: {R2/1e3:.3f} км")
    ax.plot(r_est / 1e3, 10 * np.log10(prof[k_est]), "rv", ms=9,
            label=f"максимум профиля: {r_est/1e3:.3f} км")
    ax.set_xlabel("Дальность, км")
    ax.set_ylabel("Мощность относительно шума, дБ")
    ax.set_title("Рис. 1. Профиль дальности (N = 96, ОСШ_имп = %.1f дБ)" % SNR1_REAL_DB)
    ax.legend(fontsize=8, loc="upper right")
    savefig(fig, "fig1_range_profile.png")

    # Карта дальности и скорости.
    fig, ax = plt.subplots(figsize=(9, 4.8))
    pm = ax.pcolormesh(R_CELLS / 1e3, v_axis, 10 * np.log10(P + 1e-12), shading="auto",
                       cmap="viridis", vmin=-3, vmax=16)
    fig.colorbar(pm, ax=ax, label="Мощность относительно шума, дБ")
    dd, kk = np.where(marks["cfar24"][0])
    near = (((np.abs(dd - d0) <= 1) & (np.abs(kk - K_TARGET) <= 1)) |
            ((np.abs(dd - d02) <= 1) & (np.abs(kk - K2) <= 1)))
    ax.plot(R_CELLS[kk[~near]] / 1e3, v_axis[dd[~near]], ".", color="0.8", ms=3, alpha=0.7,
            label=f"ложные отметки CFAR ({int((~near).sum())} шт.)")
    ax.plot(R_CELLS[kk[near]] / 1e3, v_axis[dd[near]], "x", color="red", ms=9, mew=2,
            label="обнаруженные ячейки у целей (CA-CFAR, M=24)")
    ax.plot(R0 / 1e3, VR, "o", mfc="none", mec="white", ms=18, mew=1.5, label="истинная ячейка цели 1")
    ax.plot(R2 / 1e3, VR2, "s", mfc="none", mec="white", ms=18, mew=1.5, label="истинная ячейка цели 2")
    ax.set_xlabel("Дальность, км")
    ax.set_ylabel("Радиальная скорость, м/с")
    ax.set_title("Рис. 2. Карта «дальность – радиальная скорость» (N = 96)")
    ax.legend(fontsize=8, loc="lower left", framealpha=0.85)
    ax.grid(False)
    savefig(fig, "fig2_range_velocity_map.png")
    nm = int(marks["cfar24"][0].sum())
    log(f"На карте CFAR(M=24) отметок всего: {nm}, из них у целей: {int(near.sum())}, ложных: {int((~near).sum())}")

    # Пороги обнаружения.
    snr_out_demo = 10.0
    P3 = gen_maps(rng, 1, N_BASE, main_target(10 ** (snr_out_demo / 10) / N_BASE), "rect", 1)
    m3, t3 = apply_detectors(P3, thr_fix)
    P3 = P3[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(R_CELLS / 1e3, 10 * np.log10(P3[d0] + 1e-12), color="C0", lw=1.2,
            label="профиль дальности (канал цели)")
    ax.axhline(10 * np.log10(thr_fix), color="C3", lw=1.8, label=f"фиксированный порог ({10*np.log10(thr_fix):.1f} дБ)")
    ax.plot(R_CELLS / 1e3, 10 * np.log10(t3["cfar24"][0, d0] + 1e-12), color="C2", lw=1.6,
            label="адаптивный порог, M=24")
    ax.plot(R_CELLS / 1e3, 10 * np.log10(t3["cfar12"][0, d0] + 1e-12), color="C1", lw=1.2, ls="--",
            label="адаптивный порог, M=12")
    ax.axvline(R0 / 1e3, color="g", ls="--", lw=1, label="истинная дальность")
    kd = np.where(m3["cfar24"][0, d0])[0]
    ax.plot(R_CELLS[kd] / 1e3, 10 * np.log10(P3[d0, kd] + 1e-12), "kv", ms=7, label="отметки CFAR (M=24)")
    ax.set_xlabel("Дальность, км")
    ax.set_ylabel("Мощность относительно шума, дБ")
    ax.set_title(f"Рис. 3. Пороги обнаружения (ОСШ_вых = {snr_out_demo:.0f} дБ, P_fa = {P_FA:g})")
    ax.legend(fontsize=8, loc="upper right")
    savefig(fig, "fig3_thresholds.png")
    return thr_fix

def pd_experiment(rng):
    log(f"4. ВЕРОЯТНОСТЬ ОБНАРУЖЕНИЯ Pd(ОСШ), N = 96, {N_REAL} реализаций на точку")
    log(f"seed = {SEED}; ОСШ = отношение сигнал/шум на выходе когерентного накопления (идеальное, "
        f"N·ОСШ_имп)")
    rows, thr = sweep(rng, N_BASE, SNR_OUT_GRID, "out")
    log("\nОбязательные точки (Pd – отметка в окрестности ±1 ячейки дальности и ±1 доплеровского канала):")
    log("ОСШ,дБ | Pd фикс | Pd CFAR24 | Pd CFAR12 | Pfa фикс  | Pfa CFAR24 | Pfa CFAR12 | проверено ячеек")
    for r in rows:
        if r["snr_db"] in SNR_REQUIRED:
            sd = np.sqrt(r["pd_cfar24"] * (1 - r["pd_cfar24"]) / N_REAL)
            log(f"{r['snr_db']:+6.0f} | {r['pd_fixed']:7.3f} | {r['pd_cfar24']:9.3f} | {r['pd_cfar12']:9.3f} | "
                f"{r['pfa_fixed']:.5f}  | {r['pfa_cfar24']:.5f}   | {r['pfa_cfar12']:.5f}   | {r['ncells']:,}"
                f"   (σ_Pd≈{sd:.3f})")
    log(f"Нижняя «полка» Pd из-за окрестности из 9 ячеек (±1 по дальности × ±1 канал): 1−(1−Pfa)^9 ≈ {1-(1-P_FA)**9:.3f}")
    log(f"Целевая Pfa = {P_FA:g}. Статистическая погрешность Pfa (95%) ≈ ±{2*np.sqrt(P_FA*(1-P_FA)/rows[0]['ncells']):.5f}")
    for d in ALL_DET:
        s9 = snr_at_pd(SNR_OUT_GRID, [r["pd_" + d] for r in rows], 0.9)
        log(f"ОСШ_вых, необходимое для Pd = 0,9 ({DET_LABEL[d]}): {s9:.1f} дБ")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for d, mk in zip(ALL_DET, ("o-", "s-", "^--")):
        axs[0].plot(SNR_OUT_GRID, [r["pd_" + d] for r in rows], mk, label=DET_LABEL[d], ms=4)
        axs[1].plot(SNR_OUT_GRID, [r["pfa_" + d] for r in rows], mk, label=DET_LABEL[d], ms=4)
    axs[0].axvline(SNR1_REAL_DB + 10 * np.log10(N_BASE), color="k", ls=":", lw=1,
                   label="рабочая точка (расчет)")
    for s in SNR_REQUIRED:
        axs[0].axvline(s, color="0.8", lw=0.6)
    axs[0].set_xlabel("ОСШ на выходе накопления, дБ")
    axs[0].set_ylabel("Вероятность обнаружения")
    axs[0].set_title("Рис. 4а. Pd(ОСШ), N = 96")
    axs[0].legend(fontsize=8, loc="lower right")
    axs[1].axhline(P_FA, color="k", ls=":", label="целевая P_fa")
    axs[1].set_xlabel("ОСШ на выходе накопления, дБ")
    axs[1].set_ylabel("Фактическая P_fa")
    axs[1].set_ylim(0, 0.02)
    axs[1].set_title("Рис. 4б. Фактическая вероятность ложной тревоги")
    axs[1].legend(fontsize=8)
    savefig(fig, "fig4_pd_snr.png")
    return rows, thr

def n_experiment(rng):
    log("5. ИНДИВИДУАЛЬНЫЙ ЭКСПЕРИМЕНТ: N = 32, 64, 96 (все зависимые величины пересчитаны)")
    log(f"Рабочая точка: ОСШ_имп = {SNR1_REAL_DB:.2f} дБ (R = {R0/1e3:.0f} км, σ = {SIGMA} м²)")
    data = {}
    for n in N_LIST:
        rows, _ = sweep(rng, n, SNR1_GRID, "pulse")
        data[n] = rows
    # Вероятность обнаружения в расчетной рабочей точке.
    real = {}
    for n in N_LIST:
        thr = get_fixed_thr(rng, n, "rect", 1)
        r = run_trials(rng, N_REAL, n, main_target(SNR1_REAL), "rect", 1, thr, ALL_DET)
        real[n] = r
    log("\n  N | T_кн,мс | ≤45мс | δv,м/с | ОСШ_вых,дБ | потери при f_D,дБ | Pd фикс | Pd CFAR24 | Pd CFAR12 | "
        "σ_v,м/с")
    mets = {}
    for n in N_LIST:
        mt = window_metrics("rect", n, 1)
        mets[n] = mt
        r = real[n]
        log(f" {n:3d} | {t_coh(n)*1e3:7.2f} | {'да' if t_coh(n)<=T_ILLUM else 'НЕТ':^5s} | {dv_res(n):6.3f} | "
            f"{SNR1_REAL_DB+10*np.log10(n):10.2f} | {mt['loss_fd']:+17.2f} | "
            f"{r['res']['fixed']['hits'][0].mean():7.3f} | {r['res']['cfar24']['hits'][0].mean():9.3f} | "
            f"{r['res']['cfar12']['hits'][0].mean():9.3f} | {rmse(r['est_v'], VR):7.3f} | "
            f"{rmse(r['est_r'], R0):5.1f}")
    log("  (ошибка по дальности в модели равна 0: цель лежит точно в центре ячейки; в общем случае "
        "квантование до δR/2 = %.1f м)" % (D_R / 2))
    log("  (потери при f_D = потери на разнесение истинной f_D и центра доплеровского фильтра; "
        "зависят от N, т.к. сетка каналов PRF/N)")
    log("\n  Дальность обнаружения при Pd = 0,9 (CFAR M=24):")
    rmax = {}
    for n in N_LIST:
        s_req = snr_at_pd(SNR1_GRID, [r["pd_cfar24"] for r in data[n]], 0.9)
        rm = R0 * 10 ** ((SNR1_REAL_DB - s_req) / 40.0) if not np.isnan(s_req) else np.nan
        rmax[n] = (s_req, rm)
        log(f"   N = {n:3d}: требуемое ОСШ_имп = {s_req:.1f} дБ  →  R(Pd=0,9) ≈ {rm/1e3:.1f} км "
            f"(при Pfa={P_FA:g}, σ = {SIGMA} м²)")
    # Изменение ОСШ при варьировании параметров.
    log("\n  Чувствительность ОСШ_вых(N=96) к параметрам (изменение, дБ):")
    base_db = 10 * np.log10(snr_pulse(R0, SIGMA) * N_BASE)
    sens = [("σ×2", 10 * np.log10(2)), ("σ×4", 10 * np.log10(4)), ("R×1,2", -40 * np.log10(1.2)),
            ("R×0,8", -40 * np.log10(0.8)), ("P_и×2", 10 * np.log10(2)),
            ("F: +1 дБ", -1.0), ("L: ×1,25", -10 * np.log10(1.25)), ("G: ×1,2 (по λ², G²)", 20 * np.log10(1.2)),
            ("N: 96→32", -10 * np.log10(3)), ("N: 96→64", -10 * np.log10(1.5))]
    for nme, dbv in sens:
        log(f"   {nme:<22s} {dbv:+6.2f} дБ  → ОСШ_вых = {base_db+dbv:6.2f} дБ")
    log("   B при фиксированных τ и ЛЧМ-сжатии на ОСШ_вых не влияет (шум ∝ B, выигрыш сжатия ∝ B).")

    # Вероятность обнаружения и доплеровские сечения.
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    for n, mk in zip(N_LIST, ("o-", "s-", "^-")):
        axs[0].plot(SNR1_GRID, [r["pd_cfar24"] for r in data[n]], mk, ms=4, label=f"N = {n}")
    axs[0].axvline(SNR1_REAL_DB, color="k", ls=":", label="рабочая точка (ОСШ_имп)")
    axs[0].set_xlabel("ОСШ за один импульс, дБ")
    axs[0].set_ylabel("Вероятность обнаружения (CFAR, M=24)")
    axs[0].set_title("Рис. 5а. Pd при разных N")
    axs[0].legend(fontsize=8, loc="lower right")
    for n, col in zip(N_LIST, ("C0", "C1", "C2")):
        P = gen_maps(rng, 1, n, main_target(SNR1_REAL), "rect", 1)[0]
        _, va = axes_for(n, 1)
        axs[1].plot(va, 10 * np.log10(P[:, K_TARGET] + 1e-12), "o-", color=col, ms=4, lw=1,
                    label=f"N = {n}, δv = {dv_res(n):.2f} м/с")
    axs[1].axvline(VR, color="k", ls="--", lw=1, label=f"истинная v_r = {VR:.2f} м/с")
    axs[1].set_xlim(VR - 4, VR + 4)
    axs[1].set_xlabel("Радиальная скорость, м/с")
    axs[1].set_ylabel("Мощность относительно шума, дБ")
    axs[1].set_title("Рис. 5б. Доплеровское сечение в ячейке цели")
    axs[1].legend(fontsize=8)
    savefig(fig, "fig5_N_experiment.png")

    # Карты дальности и скорости для каждого N.
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    mesh = None
    for ax, n in zip(axs, N_LIST):
        thr = get_fixed_thr(rng, n, "rect", 1)
        P = gen_maps(rng, 1, n, main_target(SNR1_REAL), "rect", 1)
        mk, _ = apply_detectors(P, thr, ("cfar24",))
        P = P[0]
        _, va = axes_for(n, 1)
        sl = slice(K_TARGET - 20, K_TARGET + 21)
        current_mesh = ax.pcolormesh(
            R_CELLS[sl] / 1e3,
            va,
            10 * np.log10(P[:, sl] + 1e-12),
            shading="auto",
            cmap="viridis",
            vmin=-3,
            vmax=25,
        )
        if mesh is None:
            mesh = current_mesh
        dd, kk = np.where(mk["cfar24"][0][:, sl])
        ax.plot(R_CELLS[sl][kk] / 1e3, va[dd], "x", color="red", ms=8, mew=2,
                label="обнаруженные" if n == N_LIST[0] else None)
        ax.plot(R0 / 1e3, VR, "o", mfc="none", mec="white", ms=15, mew=2,
                label="истинная" if n == N_LIST[0] else None)
        ax.set_title(f"N = {n}")
        ax.set_xlabel("Дальность, км")
        ax.grid(False)
    axs[0].set_ylabel("Радиальная скорость, м/с")
    axs[0].legend(fontsize=8, loc="lower left", framealpha=0.85)
    if mesh is None:
        raise ValueError("N_LIST must contain at least one value")
    fig.colorbar(mesh, ax=axs, label="дБ отн. шума", shrink=0.9)
    fig.suptitle("Рис. 6. Карты «дальность – скорость» (фрагмент ±300 м) при разных N")
    path = os.path.join(OUT_DIR, "fig6_N_maps.png")
    fig.savefig(path)
    plt.close(fig)
    log("   [рисунок сохранен: fig6_N_maps.png]")

    # ОСШ в зависимости от дальности.
    rr = np.linspace(5e3, 90e3, 300)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for n, col in zip(N_LIST, ("C0", "C1", "C2")):
        ax.plot(rr / 1e3, 10 * np.log10(snr_pulse(rr, SIGMA) * n), color=col, label=f"N = {n}")
        s_req, rm = rmax[n]
        if not np.isnan(rm):
            ax.plot(rm / 1e3, s_req + 10 * np.log10(n), "o", color=col)
    ax.axvline(R0 / 1e3, color="k", ls=":", label="R = 28 км")
    ax.axvline(R_UNAMB / 1e3, color="r", ls="--", label=f"R_одн = {R_UNAMB/1e3:.1f} км")
    ax.set_xlabel("Дальность, км")
    ax.set_ylabel("ОСШ на выходе накопления, дБ")
    ax.set_title("Рис. 7. ОСШ от дальности (точки: R при Pd = 0,9)")
    ax.legend(fontsize=8)
    savefig(fig, "fig7_snr_vs_range.png")
    return data, real, rmax

def two_targets_experiment(rng):
    log("6. ДВЕ ЦЕЛИ (вторая: 0,5σ, ΔR = %d м, v_r2 = %.1f м/с), N = 96" % (DR2, VR2))
    snr1_2 = snr_pulse(R2, SIGMA2)
    tg = [dict(k=K_TARGET, fD=FD, snr1=SNR1_REAL), dict(k=K2, fD=FD2, snr1=snr1_2)]
    thr = get_fixed_thr(rng, N_BASE, "rect", 1)
    r = run_trials(rng, N_REAL, N_BASE, tg, "rect", 1, thr, ALL_DET)
    log(f"Реализаций: {N_REAL}; проверено шумовых ячеек: {r['ncells']:,}")
    log("Детектор            | Pd цель 1 | Pd цель 2 | Pd обеих | Pfa")
    for d in ALL_DET:
        h = r["res"][d]["hits"]
        log(f"{DET_LABEL[d]:<19s} | {h[0].mean():9.3f} | {h[1].mean():9.3f} | "
            f"{(h[0]&h[1]).mean():8.3f} | {r['res'][d]['fa']/r['ncells']:.5f}")
    return r

def modernization(rng):
    log("7. МОДЕРНИЗАЦИИ (N = 96, CFAR M=24; ОСШ – идеальное на выходе накопления)")
    cfgs = [("Базовый (прямоуг. окно, БПФ N)", "rect", 1),
            ("М1: окно Хэмминга", "hamming", 1),
            ("М2: БПФ 2N (дополнение нулями)", "rect", 2),
            ("М1+М2", "hamming", 2)]
    out = {}
    for name, win, zp in cfgs:
        rows, _ = sweep(rng, N_BASE, SNR_OUT_GRID, "out", win, zp, ("fixed", "cfar24"))
        out[name] = (rows, window_metrics(win, N_BASE, zp), win, zp)
    base_rows = out[cfgs[0][0]][0]
    s9_base = snr_at_pd(SNR_OUT_GRID, [r["pd_cfar24"] for r in base_rows], 0.9)

    def at(rows, s, key):
        return [r for r in rows if r["snr_db"] == s][0][key]

    log("\nКонфигурация                       | потери при f_D,дБ | худш. scalloping,дБ | УБЛ,дБ | "
        "ширина −3дБ,м/с | Pd(0дБ) | Pd(+4дБ) | ОСШ для Pd=0,9,дБ | выигрыш,дБ | σ_v(+8дБ),м/с | "
        "Pfa(CFAR)")
    for name, win, zp in cfgs:
        rows, mt, _, _ = out[name]
        s9 = snr_at_pd(SNR_OUT_GRID, [r["pd_cfar24"] for r in rows], 0.9)
        pfa = np.mean([r["pfa_cfar24"] for r in rows])
        log(f"{name:<34s} | {mt['loss_fd']:+17.2f} | {mt['scal_worst']:+19.2f} | {mt['sll']:6.1f} | "
            f"{mt['width_ms']:15.3f} | {at(rows,0.0,'pd_cfar24'):7.3f} | {at(rows,4.0,'pd_cfar24'):8.3f} | "
            f"{s9:17.1f} | {s9_base - s9:+11.1f} | {at(rows,8.0,'v_rmse'):13.3f} | {pfa:.5f}")
    log("\nЦена изменений:")
    mh = out[cfgs[1][0]][1]
    log(f"   М1 (Хэмминг): потеря когерентного усиления окна {mh['proc']:.2f} дБ, "
        f"расширение главного лепестка ×{mh['width_ms']/out[cfgs[0][0]][1]['width_ms']:.2f}, "
        f"разрешение по скорости ухудшается; взамен УБЛ {out[cfgs[0][0]][1]['sll']:.1f} → {mh['sll']:.1f} дБ.")
    log(f"   М2 (БПФ 2N): объем вычислений БПФ и число проверяемых ячеек ×2 (ложные отметки на кадр ×2 "
        f"при той же P_fa на ячейку); энергетика не тратится.")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for (name, win, zp), mk in zip(cfgs, ("o-", "s-", "^-", "d-")):
        axs[0].plot(SNR_OUT_GRID, [r["pd_cfar24"] for r in out[name][0]], mk, ms=4, label=name)
    axs[0].set_xlabel("ОСШ на выходе накопления, дБ")
    axs[0].set_ylabel("Pd (CFAR, M=24)")
    axs[0].set_title("Рис. 8а. Эффект модернизаций")
    axs[0].legend(fontsize=7, loc="lower right")
    for win, col, lab in (("rect", "C0", "прямоугольное"), ("hamming", "C1", "Хэмминга")):
        w = make_window(win, N_BASE)
        nf = 64 * N_BASE
        sp = np.abs(np.fft.fftshift(np.fft.fft(w, nf))) ** 2
        sp /= sp.max()
        fb = np.fft.fftshift(np.fft.fftfreq(nf, 1.0 / PRF)) / (PRF / N_BASE)
        axs[1].plot(fb * dv_res(N_BASE), 10 * np.log10(sp + 1e-12), color=col, label=f"окно {lab}")
    axs[1].set_xlim(-6, 6)
    axs[1].set_ylim(-80, 3)
    axs[1].set_xlabel("Смещение по скорости от центра канала, м/с")
    axs[1].set_ylabel("Отклик, дБ")
    axs[1].set_title("Рис. 8б. Доплеровский отклик фильтра (без шума)")
    axs[1].legend(fontsize=8)
    savefig(fig, "fig8_modernization.png")
    return out
