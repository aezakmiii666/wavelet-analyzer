"""
core/signal_generator.py
========================
Модуль для генерации синтетических тестовых сигналов.

Каждая функция возвращает кортеж (t, signal), где:
    t      — массив временных меток (секунды)
    signal — массив значений сигнала той же длины
"""

import numpy as np


def generate_chirp(
    duration: float = 4.0,
    fs: float = 512.0,
    f_start: float = 2.0,
    f_end: float = 64.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Чирп-сигнал: синусоида с плавно возрастающей частотой.

    Идеально демонстрирует возможности вейвлета: скалограмма
    должна показать диагональную «полосу» роста частоты во времени.

    Параметры
    ----------
    duration : float
        Длительность сигнала в секундах.
    fs : float
        Частота дискретизации (Гц).
    f_start : float
        Начальная частота (Гц).
    f_end : float
        Конечная частота (Гц).
    """
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)
    # Мгновенная фаза: интеграл от линейно изменяющейся частоты
    k = (f_end - f_start) / duration
    signal = np.sin(2 * np.pi * (f_start * t + 0.5 * k * t**2))
    return t, signal


def generate_multifreq(
    duration: float = 4.0,
    fs: float = 512.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Сигнал с тремя частотами, каждая активна в своём временном сегменте.

    Структура:
        - 0…1/3 времени: 5 Гц
        - 1/3…2/3 времени: 20 Гц
        - 2/3…конец: 50 Гц

    Хорошо показывает временну́ю локализацию вейвлета.
    """
    n = int(duration * fs)
    t = np.linspace(0, duration, n, endpoint=False)
    signal = np.zeros(n)

    seg = n // 3
    signal[:seg] = np.sin(2 * np.pi * 5 * t[:seg])
    signal[seg : 2 * seg] = np.sin(2 * np.pi * 20 * t[seg : 2 * seg])
    signal[2 * seg :] = np.sin(2 * np.pi * 50 * t[2 * seg :])
    return t, signal


def generate_noisy_sine(
    duration: float = 4.0,
    fs: float = 512.0,
    freq: float = 10.0,
    noise_level: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Синусоида с гауссовым шумом — классический пример для задачи
    шумоподавления через DWT.

    Параметры
    ----------
    freq : float
        Частота чистой синусоиды (Гц).
    noise_level : float
        Стандартное отклонение гауссова шума.
    seed : int
        Зерно генератора случайных чисел (воспроизводимость).
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)
    clean = np.sin(2 * np.pi * freq * t)
    noise = rng.normal(0, noise_level, size=len(t))
    return t, clean + noise


def generate_trend_plus_seasonal(
    duration: float = 4.0,
    fs: float = 512.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Сигнал с трендом, сезонной компонентой и шумом.

    Моделирует типичный экономический или климатический временной ряд:
        trend     = линейный рост
        seasonal  = синусоида 3 Гц
        high_freq = синусоида 30 Гц (высокочастотные колебания)
        noise     = небольшой гауссов шум
    """
    rng = np.random.default_rng(0)
    t = np.linspace(0, duration, int(duration * fs), endpoint=False)
    trend = 0.3 * t
    seasonal = np.sin(2 * np.pi * 3 * t)
    high_freq = 0.3 * np.sin(2 * np.pi * 30 * t)
    noise = rng.normal(0, 0.1, size=len(t))
    return t, trend + seasonal + high_freq + noise


# Реестр: имя → функция-генератор (для использования в UI)
SIGNAL_REGISTRY: dict[str, callable] = {
    "Чирп (растущая частота)": generate_chirp,
    "Три частоты (по сегментам)": generate_multifreq,
    "Синусоида + шум": generate_noisy_sine,
    "Тренд + сезонность + шум": generate_trend_plus_seasonal,
}