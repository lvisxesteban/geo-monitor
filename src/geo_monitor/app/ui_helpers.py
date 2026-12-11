"""Helpers compartidos de formato y visualización Plotly para las vistas Streamlit."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from geo_monitor.app.catalog import SignalsCatalog, load_signals_catalog
from geo_monitor.app.data_layer import (
    compute_signal_live_stats,
    load_composite_molchan,
    load_composite_scores,
    load_earthquake_catalog,
    load_horizon_calibration,
    load_stations_and_latest_gnss,
    load_unified_signals_panel,
)


@st.cache_data(ttl=300, show_spinner="Cargando catálogo de señales...")
def cached_catalog() -> SignalsCatalog:
    return load_signals_catalog()


@st.cache_data(ttl=300, show_spinner="Cargando scores compuestos...")
def cached_composite_scores() -> pl.DataFrame:
    return load_composite_scores()


@st.cache_data(ttl=300, show_spinner="Cargando calibración multi-horizonte...")
def cached_horizon_calibration() -> pl.DataFrame:
    return load_horizon_calibration()


@st.cache_data(ttl=300, show_spinner="Cargando validación Molchan...")
def cached_composite_molchan() -> pl.DataFrame:
    return load_composite_molchan()


@st.cache_data(ttl=300, show_spinner="Construyendo panel unificado de señales...")
def cached_signals_panel() -> pl.DataFrame:
    return load_unified_signals_panel()


@st.cache_data(ttl=300, show_spinner="Cargando red GNSS y residuos recientes...")
def cached_stations_gnss() -> pl.DataFrame:
    return load_stations_and_latest_gnss()


@st.cache_data(ttl=300, show_spinner="Cargando catálogo sísmico...")
def cached_earthquakes(min_magnitude: float = 5.5) -> pl.DataFrame:
    return load_earthquake_catalog(min_magnitude=min_magnitude)


def fmt_num(val: object, spec: str = ".2f", suffix: str = "", default: str = "N/D") -> str:
    """Formatea valores numéricos tolerando None y NaN/Inf."""
    if val is None:
        return default
    try:
        fval = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if not np.isfinite(fval):
        return default
    return f"{format(fval, spec)}{suffix}"


def build_active_signals_table(
    df_panel: pl.DataFrame,
    catalog: SignalsCatalog,
    roles: tuple[str, ...] = ("strict", "exploratory"),
) -> pl.DataFrame:
    """Construye el ranking ordenado por valor reciente y tendencia 7d para las señales del rol."""
    rows: list[dict[str, object]] = []
    for sig in catalog.signals:
        if sig.role not in roles or sig.signal_id not in df_panel.columns:
            continue
        stats = compute_signal_live_stats(df_panel, sig.signal_id, catalog=catalog)
        latest_val = stats.get("latest_value")
        rows.append(
            {
                "signal_id": sig.signal_id,
                "Señal": sig.display_name,
                "Rol": sig.role,
                "Dominio": sig.domain,
                "Bloque": sig.block,
                "Último valor": latest_val,
                "z-score hist.": stats.get("latest_zscore"),
                "Tendencia 7d": stats.get("trend_7d"),
                "Fecha dato": stats.get("latest_date"),
                "_sort_key": float(latest_val)
                if isinstance(latest_val, (int, float)) and np.isfinite(float(latest_val))
                else -999.0,
            }
        )

    if not rows:
        return pl.DataFrame()

    return (
        pl.DataFrame(rows)
        .sort("_sort_key", descending=True)
        .drop("_sort_key")
    )


def build_north_chile_map(
    df_stations: pl.DataFrame,
    df_eq: pl.DataFrame,
    show_eq_min_mag: float = 6.0,
) -> go.Figure:
    """Mapa interactivo del Norte Grande con estaciones GNSS y sismos."""
    fig = go.Figure()
    use_maplibre = hasattr(go, "Scattermap")
    scatter_cls = go.Scattermap if use_maplibre else go.Scattermapbox

    if not df_stations.is_empty():
        lat_s = df_stations["latitude"].to_list()
        lon_s = df_stations["longitude"].to_list()
        ids_s = df_stations["station_id"].to_list()
        re_list = (
            df_stations["mean_res_e_30d"].to_list()
            if "mean_res_e_30d" in df_stations.columns
            else [0.0] * len(ids_s)
        )
        rn_list = (
            df_stations["mean_res_n_30d"].to_list()
            if "mean_res_n_30d" in df_stations.columns
            else [0.0] * len(ids_s)
        )
        hover_s = [
            f"<b>Estación {sid}</b><br>Lat: {la:.2f}, Lon: {lo:.2f}<br>"
            f"Media residuo 30d E/N: {fmt_num(re, '+.2f')} / {fmt_num(rn, '+.2f')} mm"
            for sid, la, lo, re, rn in zip(ids_s, lat_s, lon_s, re_list, rn_list, strict=False)
        ]

        fig.add_trace(
            scatter_cls(
                lat=lat_s,
                lon=lon_s,
                mode="markers+text",
                text=ids_s,
                textposition="top right",
                marker={"size": 10, "color": "#1f77b4"},
                hovertext=hover_s,
                hoverinfo="text",
                name="Estaciones GNSS (15)",
            )
        )

    if not df_eq.is_empty():
        df_sub = df_eq.filter(pl.col("magnitude") >= float(show_eq_min_mag))
        if not df_sub.is_empty():
            mags = df_sub["magnitude"].to_numpy().astype(np.float64)
            sizes = np.clip((mags - 5.0) * 8.0, 7.0, 28.0).tolist()
            hover_e = [
                f"<b>Mw {row['magnitude']:.1f}</b> ({row['depth_class']}, {row['depth_km']:.1f} km)<br>"
                f"Fecha: {str(row['time_utc'])[:10]}<br>{row.get('place') or ''}"
                for row in df_sub.iter_rows(named=True)
            ]
            fig.add_trace(
                scatter_cls(
                    lat=df_sub["latitude"].to_list(),
                    lon=df_sub["longitude"].to_list(),
                    mode="markers",
                    marker={"size": sizes, "color": "#d62728", "opacity": 0.75},
                    hovertext=hover_e,
                    hoverinfo="text",
                    name=f"Sismos Mw >= {show_eq_min_mag:.1f}",
                )
            )

    map_layout = {
        "style": "open-street-map",
        "center": {"lat": -21.5, "lon": -70.5},
        "zoom": 4.5,
    }
    layout_kwargs: dict[str, object] = {
        "map" if use_maplibre else "mapbox": map_layout,
        "margin": {"l": 0, "r": 0, "t": 28, "b": 0},
        "height": 390,
        "legend": {"orientation": "h", "y": 1.02, "x": 0},
    }
    fig.update_layout(**layout_kwargs)  # type: ignore[arg-type]
    return fig

def build_timeline_figure(
    df_scores: pl.DataFrame,
    df_eq: pl.DataFrame,
    lookback_days: int = 365,
    show_eq_min_mag: float = 6.0,
) -> go.Figure:
    """Línea de tiempo sincronizada de percentiles causales (Estricto, Mixto, Exploratorio)."""
    if df_scores.is_empty():
        return go.Figure()

    max_d = df_scores["obs_date"].max()
    df_win = df_scores.filter(
        pl.col("obs_date") >= (max_d - pl.duration(days=int(lookback_days)))
    ).sort("obs_date")

    dates = df_win["obs_date"].to_list()
    fig = go.Figure()

    for col, label, color, width in (
        ("pct_strict", "Percentil Estricto v2 (%)", "#d62728", 2.5),
        ("pct_mixed", "Percentil Mixto (%)", "#ff7f0e", 1.8),
        ("pct_exploratory", "Percentil Exploratorio (%)", "#2ca02c", 1.5),
    ):
        if col in df_win.columns:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df_win[col].to_list(),
                    mode="lines",
                    name=label,
                    line={"color": color, "width": width},
                )
            )

    # Umbrales p90 y p95
    for thr, dash, lbl in ((90.0, "dash", "p90"), (95.0, "dot", "p95")):
        fig.add_hline(
            y=thr,
            line_dash=dash,
            line_color="#666666",
            annotation_text=lbl,
            annotation_position="top left",
        )

    # Superponer sismos en el rango visible
    if not df_eq.is_empty() and len(dates) > 0:
        d_start, d_end = dates[0], dates[-1]
        df_eq_win = df_eq.filter(
            (pl.col("event_date") >= d_start)
            & (pl.col("event_date") <= d_end)
            & (pl.col("magnitude") >= float(show_eq_min_mag))
        )
        if not df_eq_win.is_empty():
            fig.add_trace(
                go.Scatter(
                    x=df_eq_win["event_date"].to_list(),
                    y=[98.0] * df_eq_win.height,
                    mode="markers",
                    marker={"symbol": "triangle-down", "size": 11, "color": "#111111"},
                    text=[
                        f"Mw {r['magnitude']:.1f} ({r['depth_class']}, {r['depth_km']:.1f} km)"
                        for r in df_eq_win.iter_rows(named=True)
                    ],
                    hoverinfo="text+x",
                    name=f"Sismos Mw >= {show_eq_min_mag:.1f}",
                )
            )

    fig.update_layout(
        xaxis_title="Fecha",
        yaxis_title="Percentil Histórico Causal (%)",
        yaxis={"range": [0, 105]},
        margin={"l": 40, "r": 20, "t": 35, "b": 35},
        height=340,
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return fig