"""
ui/plots.py
===========
Функции построения интерактивных графиков через Plotly.

Каждая функция принимает данные и возвращает объект plotly.graph_objects.Figure,
который затем передаётся в st.plotly_chart().
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.wavelet_engine import CWTResult, DWTResult


# ---------------------------------------------------------------------------
# Цветовая палитра (единый стиль для всего приложения)
# ---------------------------------------------------------------------------

_SIGNAL_COLOR = "#4C9BE8"       # синий — исходный сигнал
_DENOISED_COLOR = "#E85D4C"     # красный — очищенный сигнал
_APPROX_COLOR = "#F5A623"       # оранжевый — аппроксимация
_DETAIL_COLORS = [              # палитра для уровней деталей
    "#7ED321", "#9B59B6", "#1ABC9C", "#E67E22",
    "#E74C3C", "#3498DB", "#95A5A6", "#2ECC71",
]
_BG_COLOR = "#0F1117"           # фон — тёмный
_GRID_COLOR = "#2A2D3A"         # цвет сетки


def _base_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict:
    """Базовый макет для всех графиков в тёмной теме."""
    return dict(
        title=dict(text=title, font=dict(size=15, color="#E8EAF0")),
        paper_bgcolor=_BG_COLOR,
        plot_bgcolor=_BG_COLOR,
        font=dict(color="#B0B8CC", family="monospace"),
        xaxis=dict(
            title=xaxis_title,
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
        ),
        margin=dict(l=60, r=20, t=50, b=50),
        hovermode="x unified",
    )


def plot_signal(
    t: np.ndarray,
    signal: np.ndarray,
    title: str = "Временной ряд",
    denoised: np.ndarray | None = None,
) -> go.Figure:
    """
    Строит график исходного временного ряда.

    Если передан параметр denoised, добавляет поверх него
    очищенный от шума сигнал.

    Параметры
    ----------
    t : np.ndarray
        Временная ось (секунды).
    signal : np.ndarray
        Значения исходного сигнала.
    title : str
        Заголовок графика.
    denoised : np.ndarray | None
        Опциональный очищенный сигнал для наложения.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t, y=signal,
        mode="lines",
        name="Исходный сигнал",
        line=dict(color=_SIGNAL_COLOR, width=1.5),
    ))

    if denoised is not None:
        fig.add_trace(go.Scatter(
            x=t, y=denoised,
            mode="lines",
            name="После шумоподавления",
            line=dict(color=_DENOISED_COLOR, width=2.0),
        ))

    fig.update_layout(
        **_base_layout(title, "Время (с)", "Амплитуда"),
        legend=dict(
            bgcolor="rgba(0,0,0,0.4)",
            bordercolor=_GRID_COLOR,
            font=dict(color="#B0B8CC"),
        ),
    )
    return fig


def plot_scalogram(result: CWTResult, fs: float) -> go.Figure:
    """
    Строит скалограмму — двумерную карту мощности CWT.

    Оси:
        X — время (секунды)
        Y — частота (Гц, логарифмическая шкала)
        Z — мощность (|коэффициент|²), цветовая карта

    Параметры
    ----------
    result : CWTResult
        Результат CWT из wavelet_engine.compute_cwt().
    fs : float
        Частота дискретизации для построения временной оси.
    """
    n_time = result.power.shape[1]
    t_axis = np.arange(n_time) / fs

    fig = go.Figure(data=go.Heatmap(
        x=t_axis,
        y=result.frequencies,
        z=result.power,
        colorscale="Inferno",
        colorbar=dict(
            title=dict(
                text="Мощность",
                font=dict(color="#B0B8CC")
            ),
            tickfont=dict(color="#B0B8CC")
        ),
        hovertemplate=(
            "Время: %{x:.3f} с<br>"
            "Частота: %{y:.2f} Гц<br>"
            "Мощность: %{z:.4f}<extra></extra>"
        ),
    ))

    fig.update_layout(**_base_layout("Скалограмма CWT (мощность)", "Время (с)", "Частота (Гц)"))
    
    fig.update_layout(
        yaxis=dict(
            title="Частота (Гц)",
            type="log",
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
            tickformat=".1f",
        ),
    )
    
    return fig


def plot_dwt_tree(
    t: np.ndarray,
    result: DWTResult,
    fs: float,
) -> go.Figure:
    """
    Строит многопанельный график разложения DWT.

    Каждая строка — один уровень: сначала аппроксимация,
    затем коэффициенты деталей от грубых к детальным.

    Параметры
    ----------
    t : np.ndarray
        Временная ось исходного сигнала.
    result : DWTResult
        Результат DWT из wavelet_engine.compute_dwt().
    fs : float
        Частота дискретизации.
    """
    rows = 1 + len(result.details)  # аппроксимация + N уровней деталей
    row_titles = [f"Аппроксимация (cA{result.level})"] + [
        f"Детали уровень {result.level - i} (cD{result.level - i})"
        for i in range(len(result.details))
    ]

    fig = make_subplots(
        rows=rows, cols=1,
        shared_xaxes=False,
        subplot_titles=row_titles,
        vertical_spacing=0.06,
    )

    def _time_axis_for_coeffs(n_coeffs: int) -> np.ndarray:
        """Линейная временная ось для коэффициентов DWT нужной длины."""
        return np.linspace(t[0], t[-1], n_coeffs)

    # Аппроксимация
    t_approx = _time_axis_for_coeffs(len(result.approximation))
    fig.add_trace(go.Scatter(
        x=t_approx, y=result.approximation,
        mode="lines",
        name="Аппроксимация",
        line=dict(color=_APPROX_COLOR, width=1.5),
        showlegend=True,
    ), row=1, col=1)

    # Уровни деталей
    for i, detail in enumerate(result.details):
        color = _DETAIL_COLORS[i % len(_DETAIL_COLORS)]
        t_detail = _time_axis_for_coeffs(len(detail))
        level_num = result.level - i
        fig.add_trace(go.Scatter(
            x=t_detail, y=detail,
            mode="lines",
            name=f"cD{level_num}",
            line=dict(color=color, width=1.2),
            showlegend=True,
        ), row=i + 2, col=1)

    fig.update_layout(
        height=max(250 * rows, 400),
        paper_bgcolor=_BG_COLOR,
        plot_bgcolor=_BG_COLOR,
        font=dict(color="#B0B8CC", family="monospace"),
        title=dict(
            text=f"Дерево DWT — вейвлет «{result.wavelet_name}», {result.level} уровней",
            font=dict(size=15, color="#E8EAF0"),
        ),
        margin=dict(l=60, r=20, t=80, b=40),
        showlegend=False,
    )

    # Применяем стиль сетки ко всем подграфикам
    for i in range(1, rows + 1):
        fig.update_xaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR, row=i, col=1)
        fig.update_yaxes(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR, row=i, col=1)

    return fig


def plot_energy_spectrum(result: CWTResult) -> go.Figure:
    """
    Строит усреднённый энергетический спектр сигнала (по оси времени).

    Отражает, на каких частотах сосредоточена основная мощность сигнала
    (аналог обычного спектра Фурье, но через вейвлет).

    Параметры
    ----------
    result : CWTResult
        Результат CWT.
    """
    mean_power = result.power.mean(axis=1)  # усредняем по времени

    fig = go.Figure(go.Scatter(
        x=result.frequencies,
        y=mean_power,
        mode="lines",
        fill="tozeroy",
        fillcolor="rgba(76, 155, 232, 0.2)",
        line=dict(color=_SIGNAL_COLOR, width=2),
        name="Ср. мощность",
    ))

    fig.update_layout(
        **_base_layout(
            "Усреднённый энергетический спектр (через CWT)",
            "Частота (Гц)",
            "Средняя мощность",
        ),
    )
    
    fig.update_layout(
        xaxis=dict(
            type="log",
            title="Частота (Гц)",
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
            tickformat=".1f",
        ),
    )
    
    return fig