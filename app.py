import streamlit as st
import numpy as np

# Импорт модулей приложения
from ui.sidebar import render_sidebar
from ui.plots import (
    plot_signal,
    plot_scalogram,
    plot_dwt_tree,
    plot_energy_spectrum,
)
from core.wavelet_engine import compute_cwt, compute_dwt
from core.denoising import denoise


# ── Конфигурация страницы ────────────────────────────────────────────────────

st.set_page_config(
    page_title="Вейвлет-анализатор",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Небольшой кастомный CSS для улучшения внешнего вида
st.markdown("""
<style>
/* Заголовки разделов */
h2 { border-bottom: 1px solid #2A2D3A; padding-bottom: 6px; }
/* Уменьшаем отступы у блоков info/success */
.stAlert { padding: 8px 12px; }
/* Plotly-графики — полная ширина */
.js-plotly-plot { width: 100% !important; }
</style>
""", unsafe_allow_html=True)


# ── Шапка ────────────────────────────────────────────────────────────────────

st.title("🌊 Вейвлет-анализатор временных рядов")
st.markdown(
    "Интерактивное учебное приложение для исследования "
    "**непрерывного (CWT)** и **дискретного (DWT)** вейвлет-преобразований. "
    "Настройте параметры в боковой панели слева и нажмите **«Анализировать»**."
)
st.markdown("---")


# ── Боковая панель (настройки) ────────────────────────────────────────────────

params = render_sidebar()

if not params.get("ready"):
    st.info(
        "👈 Загрузите CSV-файл через боковую панель "
        "или выберите синтетический сигнал для начала работы."
    )
    st.stop()

# Извлекаем параметры из словаря настроек
signal: np.ndarray = params["signal"]
t: np.ndarray = params["t"]
fs: float = params["fs"]
transform: str = params["transform"]


# ── Кнопка запуска ───────────────────────────────────────────────────────────

run = st.sidebar.button("▶️ Анализировать", type="primary", use_container_width=True)

# Показываем основную статистику сигнала всегда (без нажатия кнопки)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Длина сигнала", f"{len(signal):,} отсчётов")
col2.metric("Длительность", f"{t[-1]:.2f} с")
col3.metric("Частота дискр.", f"{fs:.0f} Гц")
col4.metric("Частота Найквиста", f"{fs/2:.0f} Гц")

st.markdown("---")


# ── График исходного сигнала ─────────────────────────────────────────────────

st.subheader("📈 Исходный временной ряд")

if not run:
    # До нажатия кнопки показываем только сигнал
    fig_signal = plot_signal(t, signal)
    st.plotly_chart(fig_signal, use_container_width=True)
    st.info("Настройте параметры в боковой панели и нажмите **«Анализировать»**.")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
#  Основная логика: запускается только после нажатия «Анализировать»
# ═══════════════════════════════════════════════════════════════════════════════

if transform == "CWT":
    # ── Непрерывное вейвлет-преобразование ───────────────────────────────────

    with st.spinner("⏳ Вычисляем CWT..."):
        try:
            cwt_result = compute_cwt(
                signal=signal,
                fs=fs,
                wavelet=params["cwt_wavelet"],
                num_scales=params["cwt_scales"],
                min_freq=params["cwt_min_freq"],
                max_freq=params["cwt_max_freq"],
            )
        except Exception as exc:
            st.error(f"Ошибка вычисления CWT: {exc}")
            st.stop()

    # График сигнала (без шумоподавления при CWT)
    fig_signal = plot_signal(t, signal)
    st.plotly_chart(fig_signal, use_container_width=True)

    # Скалограмма
    st.subheader("🎨 Скалограмма (CWT)")
    st.markdown(
        "Цвет отражает **мощность** вейвлет-коэффициентов в каждой точке "
        "плоскости «время–частота». Яркие области — там, где сигнал содержит "
        "значительную энергию на данной частоте в данный момент времени."
    )
    fig_scalogram = plot_scalogram(cwt_result, fs)
    st.plotly_chart(fig_scalogram, use_container_width=True)

    # Энергетический спектр
    st.subheader("📊 Усреднённый энергетический спектр")
    st.markdown(
        "Мощность CWT-коэффициентов, усреднённая по времени — "
        "аналог спектра Фурье, но вычисленный через вейвлеты."
    )
    fig_spectrum = plot_energy_spectrum(cwt_result)
    st.plotly_chart(fig_spectrum, use_container_width=True)

    # Сводка
    peak_idx = np.argmax(cwt_result.power.mean(axis=1))
    peak_freq = cwt_result.frequencies[peak_idx]
    st.success(
        f"✅ CWT завершён. Доминирующая частота (по среднему спектру): "
        f"**{peak_freq:.2f} Гц** "
        f"(вейвлет: `{params['cwt_wavelet']}`, масштабов: {params['cwt_scales']})."
    )

else:
    # ── Дискретное вейвлет-преобразование ────────────────────────────────────

    with st.spinner("⏳ Вычисляем DWT..."):
        try:
            dwt_result = compute_dwt(
                signal=signal,
                wavelet=params["dwt_wavelet"],
                level=params["dwt_level"],
            )
        except Exception as exc:
            st.error(f"Ошибка вычисления DWT: {exc}")
            st.stop()

    # Шумоподавление (опционально)
    denoised_signal: np.ndarray | None = None
    threshold_used: float | None = None

    if params.get("denoise"):
        with st.spinner("🔇 Применяем шумоподавление..."):
            try:
                denoised_signal, threshold_used = denoise(
                    signal=signal,
                    wavelet=params["dwt_wavelet"],
                    level=params["dwt_level"],
                    threshold_mode=params["threshold_mode"],
                    threshold_scale=params["threshold_scale"],
                )
            except Exception as exc:
                st.error(f"Ошибка шумоподавления: {exc}")

    # График исходного (и, если есть, очищенного) сигнала
    fig_signal = plot_signal(
        t, signal,
        title="Временной ряд" + (" + результат шумоподавления" if denoised_signal is not None else ""),
        denoised=denoised_signal,
    )
    st.plotly_chart(fig_signal, use_container_width=True)

    # Информация о шумоподавлении
    if denoised_signal is not None and threshold_used is not None:
        residual = signal - denoised_signal
        noise_power = float(np.std(residual))
        st.info(
            f"🔇 Шумоподавление: порог **λ = {threshold_used:.4f}**, "
            f"тип — **{params['threshold_mode']}**, "
            f"СКО остатка (удалённого шума) — **{noise_power:.4f}**."
        )

    # Дерево DWT
    st.subheader("🌲 Дерево разложения DWT")
    st.markdown(
        f"Сигнал разложен на **{dwt_result.level} уровней**. "
        "Верхняя панель — аппроксимация (низкие частоты), "
        "ниже — детали каждого уровня (от грубых к тонким)."
    )
    fig_dwt = plot_dwt_tree(t, dwt_result, fs)
    st.plotly_chart(fig_dwt, use_container_width=True)

    # Энергия по уровням
    st.subheader("⚡ Распределение энергии по уровням DWT")
    import plotly.graph_objects as go

    energies = [float(np.sum(dwt_result.approximation**2))]
    labels = [f"cA{dwt_result.level} (аппрокс.)"]
    for i, d in enumerate(dwt_result.details):
        energies.append(float(np.sum(d**2)))
        labels.append(f"cD{dwt_result.level - i}")

    total_energy = sum(energies)
    pct = [100 * e / total_energy if total_energy > 0 else 0 for e in energies]

    bar_fig = go.Figure(go.Bar(
        x=labels,
        y=pct,
        marker_color=["#F5A623"] + ["#4C9BE8"] * len(dwt_result.details),
        text=[f"{p:.1f}%" for p in pct],
        textposition="outside",
    ))
    bar_fig.update_layout(
        paper_bgcolor="#0F1117",
        plot_bgcolor="#0F1117",
        font=dict(color="#B0B8CC", family="monospace"),
        yaxis=dict(title="Доля энергии (%)", gridcolor="#2A2D3A"),
        xaxis=dict(title="Компонента", gridcolor="#2A2D3A"),
        title=dict(text="Доля энергии в каждой компоненте DWT", font=dict(color="#E8EAF0")),
        margin=dict(l=50, r=20, t=50, b=50),
    )
    st.plotly_chart(bar_fig, use_container_width=True)

    st.success(
        f"✅ DWT завершён. Вейвлет: `{dwt_result.wavelet_name}`, "
        f"уровней разложения: **{dwt_result.level}**."
    )


# ── Подвал ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "🌊 Вейвлет-анализатор | Учебный проект | "
    "Стек: Python · Streamlit · PyWavelets · Plotly"
)