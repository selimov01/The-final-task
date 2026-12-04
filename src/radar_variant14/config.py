"""Параметры радиолокационной модели и производные величины."""

import os

import numpy as np

# Исходные параметры варианта
VARIANT = 14
SCENARIO = "Слабая цель и накопление"
C0 = 3.0e8  # скорость света, м/с
F0 = 9.3e9  # несущая частота, Гц
PRF = 2400.0  # частота повторения импульсов, Гц
TAU = 2e-6  # длительность импульса, с
PT = 120e3  # импульсная мощность, Вт
R0 = 28e3  # дальность цели, м
V0 = 18.0  # модуль скорости цели, м/с
GAMMA_DEG = 35.0  # угол скорости к линии визирования, град
B = 10e6  # полоса сигнала, Гц
SIGMA = 0.06  # ЭПР, м²
G = 900.0  # коэффициент усиления антенны
L_LOSS = 4.0  # линейные потери
N_BASE = 96  # базовое число импульсов
N_LIST = (32, 64, 96)
P_FA = 1e-2
T_ILLUM = 45e-3  # время облучения, с

# Приемник и сжатие импульса
NF_DB = 3.0  # коэффициент шума, дБ
T0 = 290.0  # шумовая температура, К
K_BOLTZ = 1.380649e-23  # постоянная Больцмана, Дж/К
PULSE_COMPRESSION = True

# Параметры детектора и дальностной сетки
CFAR_HALF = 12
CFAR_GUARD = 2
CFAR_HALF_SMALL = 6
K_CELLS = 256
K_TARGET = 128

# Вторая цель
SIGMA2_FACTOR = 0.5
DR2 = 600.0  # смещение по дальности, м
VR2 = -8.0  # радиальная скорость, м/с

# Статистические испытания
SEED = 14
QUICK = os.environ.get("QUICK", "0") == "1"
N_REAL = 60 if QUICK else 500
SNR_REQUIRED = [-8.0, -4.0, 0.0, 4.0, 8.0]
SNR_OUT_GRID = np.arange(-8.0, 17.0, 2.0)
SNR1_GRID = np.arange(-28.0, 1.0, 2.0)
CALIB_REAL = 100 if not QUICK else 30

# Сопровождение
N_SCANS = 30
DT_SCAN = 1.0
ALPHA, BETA = 0.65, 0.15
SIGMA_R_TRACK = 15.0  # СКО измерения дальности, м
TRACK_RUNS = 200 if not QUICK else 40
TRACK_RCS_FACTORS = (1.0, 0.25)

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
OUT_DIR = os.path.join(PROJECT_ROOT, "results_variant14")
os.makedirs(OUT_DIR, exist_ok=True)

# Величины, рассчитанные из исходных параметров
LAM = C0 / F0
T_PRI = 1.0 / PRF
R_UNAMB = C0 * T_PRI / 2.0
D_R = C0 / (2.0 * B)
GAMMA = np.deg2rad(GAMMA_DEG)
VR = V0 * np.cos(GAMMA)
FD = 2.0 * VR / LAM
V_UNAMB = LAM * PRF / 4.0
DUTY = TAU * PRF
P_AVG = PT * DUTY
NF_LIN = 10 ** (NF_DB / 10)
R_START = R0 - K_TARGET * D_R
R_CELLS = R_START + np.arange(K_CELLS) * D_R
CFAR_EDGE = CFAR_HALF + CFAR_GUARD
K2 = K_TARGET + int(round(DR2 / D_R))
R2 = R_START + K2 * D_R
SIGMA2 = SIGMA2_FACTOR * SIGMA
FD2 = 2.0 * VR2 / LAM


def t_coh(n):
    return n * T_PRI


def dv_res(n):
    return LAM / (2.0 * t_coh(n))


def p_rx(r, sigma):
    """Мощность принятого сигнала, Вт."""
    return PT * G ** 2 * LAM ** 2 * sigma / ((4 * np.pi) ** 3 * r ** 4 * L_LOSS)


def p_noise():
    """Мощность шума в полосе B, Вт."""
    return K_BOLTZ * T0 * B * NF_LIN


def snr_pulse(r, sigma):
    """Линейное ОСШ за импульс после обработки и сжатия."""
    compression_gain = TAU * B if PULSE_COMPRESSION else 1.0
    return p_rx(r, sigma) / p_noise() * compression_gain


SNR1_REAL = snr_pulse(R0, SIGMA)
SNR1_REAL_DB = 10 * np.log10(SNR1_REAL)
