"""Helpers cacheados, curva empírica de Molchan y gráficos Plotly para Vista 4."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from geo_monitor.app.catalog import SignalMetadata
from geo_monitor.app.data_layer import (
    compute_signal_live_stats,
    load_composite_molchan,
    load_earthquake_catalog,
    load_stations_and_latest_gnss,
)
from geo_monitor.app.ui_helpers import cached_catalog, cached_signals_panel, fmt_num
from geo_monitor.config import load_settings

ROLE_BADGES: dict[str, str] = {
    "strict": "🛡️ Estricto",
    "exploratory": "🧪 Exploratorio",
    "context": "🧭 Contexto",
    "discarded": "🚫 Descartada",
}

ROLE_ORDER: dict[str, int] = {
    "strict": 1,
    "exploratory": 2,
    "context": 3,
    "discarded": 4,
}


def _resolve_repo_root() -> Path:
    cfg = load_settings()
    return Path(cfg.storage.duckdb_path).resolve().parents[2]


@st.cache_data(ttl=300, show_spinner="Cargando validación Molchan oficial...")
def cached_composite_molchan() -> pl.DataFrame:
    """Lee la tabla composite_molchan desde DuckDB."""
    return load_composite_molchan()


@st.cache_data(ttl=300, show_spinner="Cargando comparativa Molchan v2 vs v1...")
def cached_molchan_v2_vs_v1() -> pl.DataFrame:
    """Lee data/reports/composite/molchan_composite.csv o cae a composite_molchan."""
    csv_path = _resolve_repo_root() / "data" / "reports" / "composite" / "molchan_composite.csv"
    if csv_path.exists():
        try:
            df = pl.read_csv(csv_path, ignore_errors=True)
            if not df.is_empty():
                return df
        except (OSError, pl.exceptions.PolarsError):
            pass
    return cached_composite_molchan()


@st.cache_data(ttl=300, show_spinner="Cargando estado de la red GNSS (15 estaciones)...")
def cached_stations_gnss() -> pl.DataFrame:
    """Lee stations_meta y residuos GNSS recientes."""
    return load_stations_and_latest_gnss()


@st.cache_data(ttl=300, show_spinner="Construyendo directorio maestro de 30 señales...")
def cached_signals_summary_table() -> pl.DataFrame:
    """Combina signals_catalog.yaml con estadísticas vivas del panel unificado."""
    catalog = cached_catalog()
    df_panel = cached_signals_panel()
    panel_cols = set(df_panel.columns)

    rows: list[dict[str, Any]] = []
    for sig in catalog.signals:
        if sig.signal_id in panel_cols:
            stats = compute_signal_live_stats(df_panel, sig.signal_id, catalog=catalog)
        else:
            stats = {
                "n_valid": 0,
                "null_pct": 100.0,
                "latest_date": None,
                "latest_value": None,
                "latest_zscore": None,
                "trend_7d": None,
            }

        rows.append(
            {
                "signal_id": sig.signal_id,
                "display_name": sig.display_name,
                "block": sig.block,
                "domain": sig.domain,
                "role": sig.role,
                "role_badge": ROLE_BADGES.get(sig.role, sig.role),
                "n_valid": int(stats.get("n_valid") or 0),
                "null_pct": float(stats.get("null_pct") if stats.get("null_pct") is not None else 100.0),
                "latest_date": stats.get("latest_date"),
                "latest_value": stats.get("latest_value"),
                "latest_zscore": stats.get("latest_zscore"),
                "molchan_m60_ass": sig.molchan_m60_ass,
                "molchan_m60_p": sig.molchan_m60_p,
                "molchan_m65_ass": sig.molchan_m65_ass,
                "molchan_m65_p": sig.molchan_m65_p,
                "_role_ord": ROLE_ORDER.get(sig.role, 99),
            }
        )

    if not rows:
        return pl.DataFrame()

    return (
        pl.DataFrame(rows)
        .sort(["_role_ord", "block", "signal_id"])
        .drop("_role_ord")
    )


@st.cache_data(ttl=300, show_spinner=False)
def compute_empirical_molchan_curve(
    obs_dates: tuple[date, ...],
    scores: tuple[float | None, ...],
    min_mag: float = 6.5,
    horizon_days: int = 30,
) -> dict[str, Any]:
    """Calcula la curva empírica rápida de Molchan (tau vs nu y ASS) sin surrogates.

    Usa los eventos objetivo someros (<= 60 km) declustered del catálogo sísmico.
    """
    if not obs_dates or len(obs_dates) != len(scores):
        return {"tau": [0.0, 1.0], "nu": [1.0, 0.0], "ass": float("nan"), "n_events": 0, "n_days": 0}

    arr_scores = np.array(
        [np.nan if v is None else float(v) for v in scores],
        dtype=np.float64,
    )
    fin_mask = np.isfinite(arr_scores)
    n_days = int(np.sum(fin_mask))
    if n_days < 30:
        return {"tau": [0.0, 1.0], "nu": [1.0, 0.0], "ass": float("nan"), "n_events": 0, "n_days": n_days}

    df_eq = load_earthquake_catalog(min_magnitude=min(5.5, float(min_mag)))
    if df_eq.is_empty():
        return {"tau": [0.0, 1.0], "nu": [1.0, 0.0], "ass": float("nan"), "n_events": 0, "n_days": n_days}

    # Filtrar eventos objetivo: someros <= 60 km y declustered para la magnitud elegida
    declustered_col = "is_declustered_m65" if float(min_mag) >= 6.5 else "is_declustered_m60"
    sub_eq = df_eq.filter(
        (pl.col("magnitude") >= float(min_mag))
        & (pl.col("depth_km").is_not_null())
        & (pl.col("depth_km") <= 60.0)
    )
    if declustered_col in sub_eq.columns:
        sub_eq = sub_eq.filter(pl.col(declustered_col).fill_null(False))

    date_col = "event_date" if "event_date" in sub_eq.columns else "obs_date"
    if date_col not in sub_eq.columns and "time_utc" in sub_eq.columns:
        sub_eq = sub_eq.with_columns(pl.col("time_utc").dt.date().alias("event_date"))
        date_col = "event_date"

    event_dates_set = set(sub_eq[date_col].to_list()) if not sub_eq.is_empty() else set()
    date_to_idx = {d: i for i, d in enumerate(obs_dates)}
    event_indices = sorted(date_to_idx[d] for d in event_dates_set if d in date_to_idx)

    # Conservar solo eventos que tengan al menos 1 día finito en su ventana causal [idx - H, idx - 1]
    h = max(1, int(horizon_days))
    valid_event_indices: list[int] = []
    for e_idx in event_indices:
        lo = max(0, e_idx - h)
        if lo < e_idx and np.any(fin_mask[lo:e_idx]):
            valid_event_indices.append(e_idx)

    n_events = len(valid_event_indices)
    if n_events == 0:
        return {"tau": [0.0, 1.0], "nu": [1.0, 0.0], "ass": float("nan"), "n_events": 0, "n_days": n_days}

    fin_scores = arr_scores[fin_mask]
    quantiles = np.linspace(1.0, 0.0, 101)
    thresholds = np.unique(np.quantile(fin_scores, quantiles))[::-1]

    # Pre-extraer máximo score causal en [e_idx - H, e_idx - 1] para cada evento
    event_max_scores = np.array(
        [
            float(np.nanmax(arr_scores[max(0, e_idx - h) : e_idx]))
            for e_idx in valid_event_indices
        ],
        dtype=np.float64,
    )

    tau_list: list[float] = [0.0]
    nu_list: list[float] = [1.0]

    for thr in thresholds:
        tau_val = float(np.mean(fin_scores >= thr))
        captured = int(np.sum(event_max_scores >= thr))
        nu_val = 1.0 - (captured / n_events)
        tau_list.append(tau_val)
        nu_list.append(nu_val)

    tau_list.append(1.0)
    nu_list.append(0.0)

    tau_arr = np.array(tau_list, dtype=np.float64)
    nu_arr = np.array(nu_list, dtype=np.float64)
    order = np.argsort(tau_arr, kind="mergesort")
    tau_sorted = tau_arr[order]
    nu_sorted = nu_arr[order]

    area_under = float(np.trapezoid(nu_sorted, tau_sorted))
    ass = 0.5 - area_under

    return {
        "tau": tau_sorted.tolist(),
        "nu": nu_sorted.tolist(),
        "ass": round(ass, 4),
        "n_events": n_events,
        "n_days": n_days,
    }


def _resolve_preset_window(df: pl.DataFrame, preset: str) -> pl.DataFrame:
    if df.is_empty():
        return df
    max_d: date = df["obs_date"].max()
    min_d: date = df["obs_date"].min()
    if preset == "Último año":
        start_d = max(min_d, max_d - timedelta(days=365))
        return df.filter(pl.col("obs_date") >= start_d)
    if preset == "Últimos 3 años":
        start_d = max(min_d, max_d - timedelta(days=365 * 3))
        return df.filter(pl.col("obs_date") >= start_d)
    if preset == "Iquique 2014":
        return df.filter(
            (pl.col("obs_date") >= date(2013, 10, 1))
            & (pl.col("obs_date") <= date(2014, 6, 30))
        )
    return df


def build_signal_live_series_figure(
    df_panel: pl.DataFrame,
    meta: SignalMetadata,
    stats: dict[str, Any],
    preset: str = "Últimos 3 años",
    clip_tails: bool = False,
) -> go.Figure:
    """Serie temporal de la señal con mediana, p90, p95 y marcador del último dato."""
    fig = go.Figure()
    if df_panel.is_empty() or meta.signal_id not in df_panel.columns:
        fig.update_layout(height=360, title="Sin datos disponibles para esta señal.")
        return fig

    df_sub = _resolve_preset_window(
        df_panel.select(["obs_date", meta.signal_id]).sort("obs_date"),
        preset=preset,
    )
    arr = df_sub[meta.signal_id].cast(pl.Float64).to_numpy().copy()
    arr[~np.isfinite(arr)] = np.nan
    if clip_tails:
        fin_mask = np.isfinite(arr)
        arr[fin_mask] = np.clip(arr[fin_mask], -4.0, 6.0)

    dates = df_sub["obs_date"].to_list()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=arr.tolist(),
            mode="lines",
            name=meta.display_name,
            line={"color": "#1f77b4", "width": 2.0},
        )
    )

    for key, lbl, dash, color in (
        ("median", "Mediana", "dot", "#7f7f7f"),
        ("p90", "p90", "dash", "#ff7f0e"),
        ("p95", "p95", "dashdot", "#d62728"),
    ):
        val = stats.get(key)
        if val is not None and math.isfinite(float(val)):
            y_ref = float(np.clip(float(val), -4.0, 6.0)) if clip_tails else float(val)
            fig.add_hline(
                y=y_ref,
                line_dash=dash,
                line_color=color,
                annotation_text=f"{lbl} ({float(val):.2f})",
                annotation_position="top left",
            )

    # Marcador del último dato disponible si cae en la ventana visible
    latest_d = stats.get("latest_date")
    latest_v = stats.get("latest_value")
    if (
        latest_d is not None
        and latest_v is not None
        and math.isfinite(float(latest_v))
        and dates
        and dates[0] <= latest_d <= dates[-1]
    ):
        y_last = float(np.clip(float(latest_v), -4.0, 6.0)) if clip_tails else float(latest_v)
        fig.add_trace(
            go.Scatter(
                x=[latest_d],
                y=[y_last],
                mode="markers",
                marker={"size": 11, "color": "#d62728", "line": {"color": "#ffffff", "width": 1.5}},
                name=f"Último ({latest_d})",
            )
        )

    fig.update_layout(
        title=f"Serie viva — {meta.display_name} ({preset})",
        xaxis_title="Fecha (UTC)",
        yaxis_title=f"{meta.units}" if meta.units else "Valor",
        height=370,
        margin={"l": 45, "r": 20, "t": 45, "b": 35},
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return fig


def build_signal_distribution_figure(
    df_panel: pl.DataFrame,
    meta: SignalMetadata,
    stats: dict[str, Any],
) -> go.Figure:
    """Histograma histórico de valores finitos con líneas en p90, p95 y valor actual."""
    fig = go.Figure()
    if df_panel.is_empty() or meta.signal_id not in df_panel.columns:
        fig.update_layout(height=370, title="Sin distribución histórica disponible.")
        return fig

    arr = df_panel[meta.signal_id].cast(pl.Float64).to_numpy()
    fin = arr[np.isfinite(arr)]
    if fin.size < 5:
        fig.update_layout(height=370, title="Insuficientes observaciones finitas.")
        return fig

    # Recorte suave al rango [p0.5, p99.5] solo para legibilidad del histograma
    lo_q, hi_q = float(np.percentile(fin, 0.5)), float(np.percentile(fin, 99.5))
    clipped = fin[(fin >= lo_q) & (fin <= hi_q)] if hi_q > lo_q else fin

    fig.add_trace(
        go.Histogram(
            x=clipped.tolist(),
            nbinsx=45,
            marker={"color": "rgba(31, 119, 180, 0.65)", "line": {"color": "#1f77b4", "width": 0.6}},
            name="Distribución histórica",
        )
    )

    for key, lbl, dash, color in (
        ("p90", "p90", "dash", "#ff7f0e"),
        ("p95", "p95", "dot", "#9467bd"),
        ("latest_value", "Hoy", "solid", "#d62728"),
    ):
        val = stats.get(key)
        if val is not None and math.isfinite(float(val)):
            fig.add_vline(
                x=float(val),
                line_dash=dash,
                line_color=color,
                line_width=2.5 if key == "latest_value" else 1.6,
                annotation_text=f"{lbl}: {fmt_num(val, '.2f')}",
                annotation_position="top right" if key == "latest_value" else "top left",
            )

    fig.update_layout(
        title="Distribución histórica vs. Estado actual",
        xaxis_title=f"{meta.units}" if meta.units else "Valor",
        yaxis_title="Frecuencia (días)",
        height=370,
        margin={"l": 45, "r": 20, "t": 45, "b": 35},
        template="plotly_white",
        showlegend=False,
    )
    return fig


def build_molchan_comparison_figure(
    curves_dict: dict[str, dict[str, Any]],
    title: str = "Diagrama de Molchan (Empírico)",
) -> go.Figure:
    """Diagrama de Molchan interactivo (tau vs nu, diagonal del azar y área de habilidad)."""
    fig = go.Figure()

    # Diagonal del azar (sin habilidad: ASS = 0)
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[1.0, 0.0],
            mode="lines",
            name="Azar (ASS = 0.00)",
            line={"color": "#666666", "dash": "dash", "width": 1.6},
        )
    )

    palette = ("#d62728", "#ff7f0e", "#2ca02c", "#1f77b4", "#9467bd")
    single_curve = len(curves_dict) == 1

    for idx, (label, cdata) in enumerate(curves_dict.items()):
        tau = cdata.get("tau", [0.0, 1.0])
        nu = cdata.get("nu", [1.0, 0.0])
        color = palette[idx % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=tau,
                y=nu,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.6 if idx == 0 else 2.0},
                fill="tonexty" if single_curve else None,
                fillcolor="rgba(214, 39, 40, 0.12)" if single_curve else None,
            )
        )

    fig.update_layout(
        title=title,
        xaxis_title="Fracción de tiempo en alarma (τ)",
        yaxis_title="Tasa de eventos perdidos / Miss Rate (ν)",
        xaxis={"range": [0.0, 1.0], "constrain": "domain"},
        yaxis={"range": [0.0, 1.0]},
        height=390,
        margin={"l": 50, "r": 25, "t": 50, "b": 45},
        template="plotly_white",
        legend={"orientation": "h", "y": -0.22, "x": 0},
    )
    return fig