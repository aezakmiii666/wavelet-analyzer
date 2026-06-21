"""
ui/sidebar.py
=============
Боковая панель управления Streamlit.

Содержит все виджеты для выбора источника данных, типа
преобразования и его параметров. Возвращает структурированный
словарь настроек, который использует главный файл app.py.
"""

from __future__ import annotations

import streamlit as st
import numpy as np
import pandas as pd
import io

from core.signal_generator import SIGNAL_REGISTRY
from core.wavelet_engine import list_cwt_wavelets, list_dwt_wavelets


def _section(title: str, icon: str = ""):
    """Вспомогательный рендер заголовка раздела в сайдбаре."""
    st.sidebar.markdown(f"### {icon} {title}")


def render_sidebar() -> dict:
    """
    Отрисовывает боковую панель и собирает все пользовательские настройки.

    Возвращает
    ----------
    dict со следующими ключами:
        source       : 'synthetic' | 'upload'
        signal       : np.ndarray  — значения временного ряда
        t            : np.ndarray  — временная ось (секунды)
        fs           : float       — частота дискретизации (Гц)
        transform    : 'CWT' | 'DWT'
        cwt_wavelet  : str         — ключ вейвлета для CWT
        cwt_scales   : int         — количество масштабов
        cwt_min_freq : float
        cwt_max_freq : float
        dwt_wavelet  : str         — ключ вейвлета для DWT
        dwt_level    : int | None
        denoise      : bool        — применять шумоподавление
        threshold_mode : str       — 'soft' | 'hard'
        threshold_scale : float
    """
    st.sidebar.title("⚙️ Панель управления")
    st.sidebar.markdown("---")

    # ── 1. Источник данных ─────────────────────────────────────────
    _section("Источник данных", "📂")
    data_source = st.sidebar.radio(
        "Выберите источник",
        ["Синтетический сигнал", "Загрузить CSV"],
        index=0,
    )

    t: np.ndarray
    signal: np.ndarray
    fs: float

    if data_source == "Синтетический сигнал":
        signal_name = st.sidebar.selectbox(
            "Тип сигнала",
            list(SIGNAL_REGISTRY.keys()),
            help=(
                "**Чирп** — частота растёт со временем, лучший тест для CWT.\n\n"
                "**Три частоты** — три разных частоты сменяют друг друга.\n\n"
                "**Синусоида + шум** — идеален для демонстрации шумоподавления DWT.\n\n"
                "**Тренд + сезонность** — модель типичного экономического/климатического ряда."
            ),
        )
        duration = st.sidebar.slider("Длительность (с)", 1.0, 10.0, 4.0, 0.5)
        fs = st.sidebar.select_slider(
            "Частота дискретизации (Гц)",
            options=[128, 256, 512, 1024],
            value=512,
        )
        generator_fn = SIGNAL_REGISTRY[signal_name]
        try:
            t, signal = generator_fn(duration=duration, fs=float(fs))
        except TypeError:
            # Некоторые генераторы могут не принимать все параметры
            t, signal = generator_fn()

    else:  # Загрузить CSV
        uploaded = st.sidebar.file_uploader(
            "CSV-файл (один столбец — значения)",
            type=["csv"],
            help=(
                "Файл должен содержать один числовой столбец со значениями "
                "временного ряда. Заголовок — необязателен."
            ),
        )
        fs = float(st.sidebar.number_input(
            "Частота дискретизации (Гц)",
            min_value=1.0, max_value=100_000.0,
            value=100.0, step=1.0,
            help="Укажите, с какой частотой были сняты показания (измерений в секунду).",
        ))

        if uploaded is None:
            st.sidebar.info("Загрузите CSV или выберите синтетический сигнал.")
            # Возвращаем «пустой» результат; app.py обработает None
            return {"ready": False}

        raw = pd.read_csv(io.StringIO(uploaded.read().decode("utf-8")), header=None)
        signal = raw.iloc[:, 0].dropna().to_numpy(dtype=float)
        t = np.arange(len(signal)) / fs

    st.sidebar.markdown("---")

    # ── 2. Тип преобразования ──────────────────────────────────────
    _section("Преобразование", "🌊")
    transform = st.sidebar.radio(
        "Вид вейвлет-преобразования",
        ["CWT (непрерывное)", "DWT (дискретное)"],
        help=(
            "**CWT** — даёт плавную скалограмму время–частота. "
            "Хорошо для анализа нестационарных сигналов.\n\n"
            "**DWT** — быстрое дискретное разложение. "
            "Используется для сжатия и шумоподавления."
        ),
    )
    use_cwt = transform.startswith("CWT")

    # ── 3. Параметры CWT ───────────────────────────────────────────
    cwt_wavelet = cwt_scales = cwt_min_freq = cwt_max_freq = None
    if use_cwt:
        _section("Параметры CWT", "🔬")
        cwt_wavelets = list_cwt_wavelets()
        cwt_wavelet_label = st.sidebar.selectbox(
            "Материнский вейвлет",
            list(cwt_wavelets.keys()),
            help=(
                "**Morlet** — лучший выбор для анализа осцилляций и ритмов. "
                "Хорошо различает частоты.\n\n"
                "**Мексиканская шляпа** — хороша для поиска пиков и скачков.\n\n"
                "**Гауссовы** — подходят для анализа форм импульсов."
            ),
        )
        cwt_wavelet = cwt_wavelets[cwt_wavelet_label]

        nyquist = fs / 2
        cwt_min_freq = st.sidebar.slider(
            "Мин. частота анализа (Гц)",
            min_value=0.5, max_value=float(nyquist * 0.3),
            value=min(1.0, nyquist * 0.05),
            step=0.5,
        )
        cwt_max_freq = st.sidebar.slider(
            "Макс. частота анализа (Гц)",
            min_value=cwt_min_freq + 1.0,
            max_value=float(nyquist * 0.95),
            value=float(nyquist * 0.8),
            step=1.0,
        )
        cwt_scales = st.sidebar.slider(
            "Разрешение по частоте (масштабов)",
            min_value=16, max_value=256, value=64, step=16,
            help=(
                "Чем больше масштабов, тем детальнее скалограмма, "
                "но медленнее вычисление."
            ),
        )

    # ── 4. Параметры DWT ───────────────────────────────────────────
    dwt_wavelet = dwt_level = None
    denoise = threshold_mode = threshold_scale = None
    if not use_cwt:
        _section("Параметры DWT", "🔬")
        dwt_wavelets = list_dwt_wavelets()
        dwt_wavelet_label = st.sidebar.selectbox(
            "Материнский вейвлет",
            list(dwt_wavelets.keys()),
            help=(
                "**Daubechies (db4, db8)** — популярный выбор для шумоподавления "
                "и сжатия реальных сигналов.\n\n"
                "**Haar** — простейший вейвлет, подходит для кусочно-постоянных сигналов.\n\n"
                "**Symlet / Coiflet** — почти симметричные, хорошо сохраняют фазу."
            ),
        )
        dwt_wavelet = dwt_wavelets[dwt_wavelet_label]

        auto_level = st.sidebar.checkbox("Автоматический уровень разложения", value=True)
        dwt_level = None
        if not auto_level:
            dwt_level = st.sidebar.slider(
                "Уровень разложения",
                min_value=1, max_value=10, value=4,
            )

        st.sidebar.markdown("---")
        _section("Шумоподавление", "🔇")
        denoise = st.sidebar.checkbox(
            "Применить шумоподавление",
            value=False,
            help=(
                "Алгоритм Дону–Джонстона: вычисляет порог по уровню шума "
                "и обнуляет мелкие вейвлет-коэффициенты."
            ),
        )
        threshold_mode = "soft"
        threshold_scale = 1.0
        if denoise:
            threshold_mode = st.sidebar.radio(
                "Тип порога",
                ["soft", "hard"],
                format_func=lambda x: "Мягкий (soft)" if x == "soft" else "Жёсткий (hard)",
                help=(
                    "**Мягкий** — плавное уменьшение коэффициентов к нулю; "
                    "реконструкция без резких артефактов.\n\n"
                    "**Жёсткий** — обнуляет малые коэффициенты без изменения крупных; "
                    "может давать «звон»."
                ),
            )
            threshold_scale = st.sidebar.slider(
                "Множитель порога",
                min_value=0.1, max_value=3.0, value=1.0, step=0.1,
                help=(
                    "1.0 = стандартный универсальный порог. "
                    "> 1 — агрессивнее подавляет шум (но может искажать сигнал). "
                    "< 1 — мягче."
                ),
            )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "💡 Приложение создано в учебных целях. "
        "Математика: PyWavelets + NumPy."
    )

    return {
        "ready": True,
        "source": "synthetic" if data_source == "Синтетический сигнал" else "upload",
        "signal": signal,
        "t": t,
        "fs": float(fs),
        "transform": "CWT" if use_cwt else "DWT",
        # CWT
        "cwt_wavelet": cwt_wavelet,
        "cwt_scales": cwt_scales,
        "cwt_min_freq": cwt_min_freq,
        "cwt_max_freq": cwt_max_freq,
        # DWT
        "dwt_wavelet": dwt_wavelet,
        "dwt_level": dwt_level,
        # Шумоподавление
        "denoise": denoise,
        "threshold_mode": threshold_mode,
        "threshold_scale": threshold_scale,
    }