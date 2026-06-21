"""
core/denoising.py
=================
Шумоподавление (деnoising) временных рядов с помощью DWT.

Алгоритм (мягкое/жёсткое пороговое значение):
    1. Разложить сигнал через DWT на N уровней.
    2. Оценить уровень шума по коэффициентам деталей первого уровня.
    3. Вычислить порог (универсальный или SURE).
    4. Применить пороговую функцию к коэффициентам деталей.
    5. Реконструировать сигнал обратным DWT.

Ссылки: Donoho & Johnstone (1994), «Ideal spatial adaptation by wavelet shrinkage».
"""

from __future__ import annotations

import numpy as np
import pywt


def _estimate_noise_sigma(detail_coeffs: np.ndarray) -> float:
    """
    Оценивает стандартное отклонение шума по формуле Дону и Джонстона.

    Использует медиану абсолютных отклонений (MAD) коэффициентов деталей
    первого уровня — метод устойчив к выбросам.

    σ ≈ MAD(cD₁) / 0.6745
    """
    return float(np.median(np.abs(detail_coeffs)) / 0.6745)


def _universal_threshold(sigma: float, n: int) -> float:
    """
    Универсальный порог Дону–Джонстона: λ = σ · √(2 · ln(n)).

    При n → ∞ этот порог гарантирует подавление чисто шумовых коэффициентов
    с вероятностью, стремящейся к 1.
    """
    return sigma * np.sqrt(2 * np.log(n))


def soft_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    """
    Мягкая пороговая функция (soft thresholding).

        f(x) = sign(x) · max(|x| − λ, 0)

    Мягкое пороговое значение «сжимает» коэффициенты к нулю, что даёт
    более плавную реконструкцию по сравнению с жёстким порогом.
    """
    return np.sign(coeffs) * np.maximum(np.abs(coeffs) - threshold, 0.0)


def hard_threshold(coeffs: np.ndarray, threshold: float) -> np.ndarray:
    """
    Жёсткая пороговая функция (hard thresholding).

        f(x) = x, если |x| > λ, иначе 0

    Сохраняет крупные коэффициенты нетронутыми; резкие переходы
    могут оставлять «звон» в реконструированном сигнале.
    """
    result = coeffs.copy()
    result[np.abs(result) <= threshold] = 0.0
    return result


def denoise(
    signal: np.ndarray,
    wavelet: str = "db4",
    level: int | None = None,
    threshold_mode: str = "soft",
    threshold_scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """
    Выполняет шумоподавление сигнала методом вейвлет-сжатия.

    Параметры
    ----------
    signal : np.ndarray
        Зашумлённый входной сигнал.
    wavelet : str
        Имя вейвлета для DWT (например, 'db4', 'sym5').
    level : int | None
        Число уровней разложения. None → автовыбор.
    threshold_mode : str
        'soft' (мягкий) или 'hard' (жёсткий) порог.
    threshold_scale : float
        Множитель порога (1.0 = стандартный универсальный порог).
        Увеличьте > 1 для более агрессивного подавления.

    Возвращает
    ----------
    denoised : np.ndarray
        Очищенный от шума сигнал.
    threshold : float
        Использованное значение порога.
    """
    w_obj = pywt.Wavelet(wavelet)

    if level is None:
        level = min(pywt.dwt_max_level(len(signal), w_obj), 8)

    # Прямое преобразование
    coeffs = pywt.wavedec(signal, w_obj, level=level)
    # coeffs = [cA_n, cD_n, ..., cD_1]

    # Оцениваем шум по самому «мелкому» уровню деталей (cD_1)
    sigma = _estimate_noise_sigma(coeffs[-1])
    threshold = _universal_threshold(sigma, len(signal)) * threshold_scale

    # Применяем порог ко всем уровням деталей (кроме аппроксимации)
    thresholded = [coeffs[0]]  # аппроксимацию не трогаем
    threshold_fn = soft_threshold if threshold_mode == "soft" else hard_threshold
    for detail in coeffs[1:]:
        thresholded.append(threshold_fn(detail, threshold))

    # Обратное DWT
    denoised = pywt.waverec(thresholded, w_obj)

    # Длина может отличаться на 1 из-за boundary effects — подрезаем
    denoised = denoised[: len(signal)]

    return denoised, threshold