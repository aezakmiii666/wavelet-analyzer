"""
core/wavelet_engine.py
======================
Математическое ядро приложения.

Содержит обёртки над PyWavelets для вычисления:
    - CWT (непрерывное вейвлет-преобразование) + скалограмма
    - DWT (дискретное вейвлет-преобразование) + дерево подполос

Все публичные функции документированы и возвращают простые NumPy-структуры,
не привязанные к конкретной библиотеке визуализации.
"""

from __future__ import annotations

import numpy as np
import pywt
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Вспомогательные структуры данных
# ---------------------------------------------------------------------------

@dataclass
class CWTResult:
    """Результат непрерывного вейвлет-преобразования."""
    coefficients: np.ndarray     # Матрица комплексных коэффициентов [scales × time]
    scales: np.ndarray           # Массив масштабов
    frequencies: np.ndarray      # Псевдочастоты (Гц), соответствующие масштабам
    power: np.ndarray            # Мощность = |coeff|²


@dataclass
class DWTResult:
    """Результат дискретного вейвлет-преобразования (многоуровневого)."""
    approximation: np.ndarray            # Коэффициенты аппроксимации (cA)
    details: list[np.ndarray]           # Коэффициенты деталей по уровням [cD1, cD2, ...]
    level: int                          # Число уровней разложения
    wavelet_name: str


# ---------------------------------------------------------------------------
# Публичные вычислительные функции
# ---------------------------------------------------------------------------

def compute_cwt(
    signal: np.ndarray,
    fs: float,
    wavelet: str = "cmor1.5-1.0",
    num_scales: int = 64,
    min_freq: float = 1.0,
    max_freq: float | None = None,
) -> CWTResult:
    """
    Вычисляет непрерывное вейвлет-преобразование (CWT) сигнала.

    CWT раскладывает сигнал по вейвлет-базису с разными масштабами,
    давая двумерное представление «время–частота» (скалограмму).

    Параметры
    ----------
    signal : np.ndarray
        Одномерный массив — входной временной ряд.
    fs : float
        Частота дискретизации сигнала (Гц).
    wavelet : str
        Имя материнского вейвлета в формате PyWavelets.
        Примеры: 'cmor1.5-1.0', 'mexh', 'morl', 'cgau4'.
    num_scales : int
        Количество масштабов (разрешение по частотной оси).
    min_freq : float
        Минимальная анализируемая частота (Гц).
    max_freq : float | None
        Максимальная анализируемая частота (Гц).
        По умолчанию — половина частоты Найквиста.

    Возвращает
    ----------
    CWTResult
        Структура с коэффициентами, масштабами, частотами и мощностью.
    """
    nyquist = fs / 2.0
    if max_freq is None or max_freq > nyquist:
        max_freq = nyquist * 0.9  # чуть ниже Найквиста для устойчивости

    # Вычисляем центральную частоту вейвлета для перевода freq → scale
    # scale = central_freq / (freq * dt)
    w_obj = pywt.ContinuousWavelet(wavelet)
    central_freq = pywt.central_frequency(w_obj)
    dt = 1.0 / fs

    # Логарифмическая шкала масштабов (равномерно в пространстве частот)
    freqs = np.logspace(
        np.log10(min_freq), np.log10(max_freq), num=num_scales
    )
    scales = central_freq / (freqs * dt)

    # Собственно преобразование
    coefficients, _ = pywt.cwt(signal, scales, w_obj, sampling_period=dt)

    power = np.abs(coefficients) ** 2

    return CWTResult(
        coefficients=coefficients,
        scales=scales,
        frequencies=freqs,
        power=power,
    )


def compute_dwt(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int | None = None,
) -> DWTResult:
    """
    Вычисляет дискретное вейвлет-преобразование (DWT) сигнала.

    DWT разбивает сигнал на иерархические подполосы:
        - Аппроксимация (cA) — низкочастотная «огибающая»
        - Детали (cD) — высокочастотные компоненты каждого уровня

    Параметры
    ----------
    signal : np.ndarray
        Одномерный массив.
    wavelet : str
        Имя дискретного вейвлета (например, 'db4', 'haar', 'sym5').
    level : int | None
        Глубина разложения. None — автоматически (максимально возможная).

    Возвращает
    ----------
    DWTResult
        Структура с коэффициентами всех уровней.
    """
    w_obj = pywt.Wavelet(wavelet)

    if level is None:
        level = pywt.dwt_max_level(len(signal), w_obj)
        # Ограничиваем разумным числом для читаемости интерфейса
        level = min(level, 8)

    # wavedec возвращает [cA_n, cD_n, cD_(n-1), ..., cD_1]
    coeffs = pywt.wavedec(signal, w_obj, level=level)
    approximation = coeffs[0]
    details = coeffs[1:]  # от высокого уровня (грубый) к низкому (детальный)

    return DWTResult(
        approximation=approximation,
        details=details,
        level=level,
        wavelet_name=wavelet,
    )


def list_cwt_wavelets() -> dict[str, str]:
    """
    Возвращает словарь {отображаемое_имя: технический_ключ} для CWT.

    Включает только вейвлеты с хорошей временно-частотной локализацией,
    пригодные для анализа осциллирующих сигналов.
    """
    return {
        "Morlet комплексный (cmor1.5-1.0) — универсальный выбор": "cmor1.5-1.0",
        "Morlet комплексный (cmor2.0-1.0) — уже полоса": "cmor2.0-1.0",
        "Morlet (morl) — вещественный": "morl",
        "Мексиканская шляпа (mexh)": "mexh",
        "Гауссов (cgau4) — комплексный": "cgau4",
        "Гауссов (gaus4) — вещественный": "gaus4",
    }


def list_dwt_wavelets() -> dict[str, str]:
    """
    Возвращает словарь {отображаемое_имя: технический_ключ} для DWT.

    Показывает наиболее распространённые ортогональные и
    биортогональные вейвлеты.
    """
    return {
        "Daubechies 4 (db4) — хорош для плавных сигналов": "db4",
        "Daubechies 8 (db8) — более длинный фильтр": "db8",
        "Haar (haar) — простейший, кусочно-постоянный": "haar",
        "Symlet 5 (sym5) — близко к симметричному": "sym5",
        "Coiflet 3 (coif3)": "coif3",
        "Биортогональный (bior3.5)": "bior3.5",
    }