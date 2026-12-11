"""Helpers de consulta cacheada, filtrado y visualización para Vista 3 (Auditoría de Sismos)."""

from __future__ import annotations

import math
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

from geo_monitor.app.data_layer import load_earthquake_catalog
from geo_monitor.app.event_auditor import (
    EventAuditResult,
    audit_earthquake_window,
    precompute_catalog_audits,
)
from geo_monitor.config import load_settings

# Puntos de referencia de la línea de costa del Norte Grande (latitud, longitud)
# ordenados de sur a norte para interpolación lineal simple.
_COAST_LATS = (-24.0, -23.65, -22.09, -20.22, -18.47, -18.0)
_COAST_LONS = (-70.45, -70.40, -70.20, -70.15, -70.32, -70.38)
_COAST_MARGIN_DEG = 0.12  # ~12 km tierra adentro para incluir la franja costera


def _coast_lon_at_lat(lat: float) -> float:
    """Estima la longitud aproximada de la línea de costa para una latitud del Norte Grande."""
    if lat <= _COAST_LATS[0]:
        return _COAST_LONS[0]
    if lat >= _COAST_LATS[-1]:
        return _COAST_LONS[-1]
    for i in range(len(_COAST_LATS) - 1):
        lat0, lat1 = _COAST_LATS[i], _COAST_LATS[i + 1]
        if lat0 <= lat <= lat1:
            frac = (lat - lat0) / (lat1 - lat0)
            return _COAST_LONS[i] + frac * (_COAST_LONS[i + 1] - _COAST_LONS[i])
    return -70.25


def _is_coastal_or_west(lat: float | None, lon: float | None) -> bool:
    """Devuelve True si el epicentro está en la franja costera o hacia el oeste (offshore)."""
    if lat is None or lon is None:
        return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return False
    return lon <= (_coast_lon_at_lat(lat) + _COAST_MARGIN_DEG)


def _as_dict(obj: Any) -> dict[str, Any]:
    """Convierte un dataclass, modelo Pydantic u objeto a diccionario sin fallar."""
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "to_json_dict"):
        return obj.to_json_dict()
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return dict(vars(obj))
    return {}


def _resolve_catalog_summary_path(window_days: int = 30) -> Path:
    """Resuelve la ruta del resumen pre-calculado catalog_summary_{X}d.parquet."""
    cfg = load_settings()
    root = Path(cfg.storage.duckdb_path).resolve().parents[2]
    return root / "data" / "cache" / "event_audit" / f"catalog_summary_{int(window_days)}d.parquet"


@st.cache_data(ttl=300, show_spinner="Cargando catálogo de sismos auditados...")
def cached_catalog_audit_summary(window_days: int = 30) -> pl.DataFrame:
    """Lee catalog_summary_{X}d.parquet (lo pre-calcula si no existe) y agrega flag costero/oeste."""
    w_days = int(window_days)
    summary_path = _resolve_catalog_summary_path(w_days)
    if not summary_path.exists():
        precompute_catalog_audits(min_magnitude=5.5, window_days=w_days, alert_pct=90.0)
    if not summary_path.exists():
        return pl.DataFrame()

    df = pl.read_parquet(summary_path)
    if df.is_empty():
        return df

    # Enriquecer con latitud/longitud desde DuckDB si el parquet no las incluye
    if "latitude" not in df.columns or "longitude" not in df.columns:
        eq_coords = load_earthquake_catalog(min_magnitude=5.5).select(
            ["event_id", "latitude", "longitude"]
        )
        df = df.join(eq_coords, on="event_id", how="left")

    if "latitude" in df.columns and "longitude" in df.columns:
        lats = df["latitude"].to_list()
        lons = df["longitude"].to_list()
        coastal_flags = [_is_coastal_or_west(la, lo) for la, lo in zip(lats, lons, strict=False)]
        df = df.with_columns(pl.Series("is_coastal_west", coastal_flags))

    return df


def run_cached_event_audit(
    event_id: str,
    window_days: int = 30,
    post_days: int = 15,
    alert_pct: float = 90.0,
    force_recompute: bool = False,
) -> tuple[EventAuditResult, float]:
    """Ejecuta audit_earthquake_window y mide su tiempo de respuesta en milisegundos."""
    t0 = time.perf_counter()
    result = audit_earthquake_window(
        event_id=event_id,
        window_days=int(window_days),
        post_days=int(post_days),
        alert_pct=float(alert_pct),
        use_cache=not force_recompute,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result, round(elapsed_ms, 2)


def extract_audit_overview(result: EventAuditResult) -> dict[str, Any]:
    """Extrae metadatos del evento, ventana causal y métricas por índice desde EventAuditResult."""
    root = _as_dict(result)

    parsed_indices: dict[str, dict[str, Any]] = {}
    for idx_name in ("strict", "mixed", "exploratory"):
        sub = _as_dict(root.get(idx_name))
        # Nota: en event_auditor.py, captured_p90 evalúa dinámicamente max_pct >= alert_pct
        captured_flag = sub.get("captured_p90")
        parsed_indices[idx_name] = {
            "captured": bool(captured_flag) if captured_flag is not None else False,
            "captured_p95": bool(sub.get("captured_p95", False)),
            "max_pre_pct": sub.get("max_pre_pct"),
            "max_pre_score": sub.get("max_pre_score"),
            "lead_time_days": sub.get("lead_time_days"),
            "first_alert_date": sub.get("first_alert_date"),
            "max_pre_gain_m60": sub.get("max_pre_gain_m60"),
            "max_pre_gain_m65": sub.get("max_pre_gain_m65"),
        }

    return {
        "event_id": str(root.get("event_id") or ""),
        "event_date": root.get("event_date"),
        "magnitude": root.get("magnitude"),
        "depth_km": root.get("depth_km"),
        "depth_class": str(root.get("depth_class") or ""),
        "latitude": root.get("latitude"),
        "longitude": root.get("longitude"),
        "is_coastal_west": _is_coastal_or_west(root.get("latitude"), root.get("longitude")),
        "place": str(root.get("place") or "Sin descripción"),
        "window_days": int(root.get("window_days") or 30),
        "post_days": int(root.get("post_days") or 15),
        "alert_pct": float(root.get("alert_pct") or 90.0),
        "causal_start_date": root.get("causal_start_date"),
        "causal_end_date": root.get("causal_end_date"),
        "indices": parsed_indices,
    }


def filter_audit_catalog(
    df_summary: pl.DataFrame,
    min_mag: float = 5.5,
    regime: str = "Todos",
    only_declustered: bool = False,
    only_coastal_west: bool = False,
    capture_filter: str = "Todos",
    search_text: str = "",
) -> pl.DataFrame:
    """Filtra la tabla maestra pre-calculada de sismos del Norte Grande."""
    if df_summary.is_empty():
        return df_summary

    df = df_summary
    if "magnitude" in df.columns:
        df = df.filter(pl.col("magnitude") >= float(min_mag))

    if regime == "Someros <= 60 km":
        if "depth_class" in df.columns:
            df = df.filter(pl.col("depth_class") == "shallow")
        elif "depth_km" in df.columns:
            df = df.filter(pl.col("depth_km") <= 60.0)
    elif regime == "Slab > 60 km":
        if "depth_class" in df.columns:
            df = df.filter(pl.col("depth_class") != "shallow")
        elif "depth_km" in df.columns:
            df = df.filter(pl.col("depth_km") > 60.0)

    if only_declustered and "is_declustered_m60" in df.columns:
        df = df.filter(pl.col("is_declustered_m60").fill_null(False))

    if only_coastal_west and "is_coastal_west" in df.columns:
        df = df.filter(pl.col("is_coastal_west").fill_null(False))

    cap_col = (
        "captured_strict_p90"
        if "captured_strict_p90" in df.columns
        else ("captured_strict" if "captured_strict" in df.columns else None)
    )
    if cap_col is not None:
        if capture_filter == "Capturados":
            df = df.filter(pl.col(cap_col).fill_null(False))
        elif capture_filter == "No capturados":
            df = df.filter(~pl.col(cap_col).fill_null(False))

    query = search_text.strip().lower()
    if query:
        conds: list[pl.Expr] = []
        if "place" in df.columns:
            conds.append(
                pl.col("place").fill_null("").str.to_lowercase().str.contains(query, literal=True)
            )
        if "event_id" in df.columns:
            conds.append(
                pl.col("event_id").fill_null("").str.to_lowercase().str.contains(query, literal=True)
            )
        if conds:
            combined = conds[0]
            for expr in conds[1:]:
                combined = combined | expr
            df = df.filter(combined)

    sort_col = (
        "event_date"
        if "event_date" in df.columns
        else ("time_utc" if "time_utc" in df.columns else None)
    )
    if sort_col is not None:
        df = df.sort(sort_col, descending=True)

    return df


def _to_iso_str(val: Any) -> str | None:
    """Normaliza date/datetime/str a formato ISO YYYY-MM-DD para ejes X de Plotly."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    text = str(val).strip()
    return text[:10] if len(text) >= 10 else None


def build_event_audit_figure(result: EventAuditResult, alert_pct: float = 90.0) -> go.Figure:
    """Construye gráfico Plotly de 2 filas sincronizadas (Percentiles Causales + Dominios Físicos)."""
    overview = extract_audit_overview(result)
    records = result.series_records if hasattr(result, "series_records") else []
    df_series = pl.DataFrame(records, infer_schema_length=None) if records else pl.DataFrame()

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        row_heights=[0.6, 0.4],
        subplot_titles=(
            "1. Percentiles Históricos Causales (Evaluación estricta en [T - X, T - 1])",
            "2. Diagnóstico por Dominio Físico (Z-scores causales y Coherencia)",
        ),
    )

    if df_series.is_empty() or "obs_date" not in df_series.columns:
        fig.update_layout(
            height=520,
            title="Sin serie temporal disponible para este evento en el rango solicitado.",
        )
        return fig

    df_series = df_series.sort("obs_date")
    dates = [_to_iso_str(d) for d in df_series["obs_date"].to_list()]

    # Fila 1: Percentiles compuestos
    for col, label, color, width in (
        ("pct_strict", "Percentil Estricto v2 (%)", "#d62728", 2.6),
        ("pct_mixed", "Percentil Mixto (%)", "#ff7f0e", 1.8),
        ("pct_exploratory", "Percentil Exploratorio (%)", "#2ca02c", 1.5),
    ):
        if col in df_series.columns:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df_series[col].to_list(),
                    mode="lines+markers",
                    marker={"size": 4},
                    name=label,
                    line={"color": color, "width": width},
                ),
                row=1,
                col=1,
            )

    # Líneas de referencia p90, p95 y umbral activo si difiere
    thresholds: list[tuple[float, str, str, str]] = [
        (90.0, "dash", "#555555", "p90"),
        (95.0, "dot", "#333333", "p95"),
    ]
    if all(abs(alert_pct - t[0]) > 1e-6 for t in thresholds):
        thresholds.append((float(alert_pct), "dashdot", "#b22222", f"Umbral p{int(alert_pct)}"))

    for thr_val, dash_style, line_col, lbl in thresholds:
        fig.add_hline(
            y=thr_val,
            line_dash=dash_style,
            line_color=line_col,
            annotation_text=lbl,
            annotation_position="top left",
            row=1,
            col=1,
        )

    # Fila 2: Dominios físicos
    domain_specs = (
        ("dom_geodesy_z", "Geodesia & Tensor 2D (Z)", "#1f77b4", "solid"),
        ("dom_local_seis_z", "Sismicidad Local Somera (Z)", "#d62728", "solid"),
        ("dom_nonlinear_z", "Dinámica No Lineal (Z)", "#9467bd", "solid"),
        ("domain_coherence", "Coherencia Inter-Dominio", "#2ca02c", "dot"),
    )
    for col, label, color, dash in domain_specs:
        if col in df_series.columns:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=df_series[col].to_list(),
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.9, "dash": dash},
                ),
                row=2,
                col=1,
            )

    fig.add_hline(y=1.0, line_dash="dot", line_color="#888888", row=2, col=1)
    fig.add_hline(y=0.0, line_dash="solid", line_color="#cccccc", line_width=1, row=2, col=1)

    # Sombreado de ventana causal [T - X, T - 1], día T y contexto post-evento atenuado
    c_start = _to_iso_str(overview.get("causal_start_date"))
    c_end = _to_iso_str(overview.get("causal_end_date"))
    ev_day = _to_iso_str(overview.get("event_date"))

    if c_start and c_end:
        for r in (1, 2):
            vrect_kwargs: dict[str, Any] = {
                "x0": c_start,
                "x1": c_end,
                "fillcolor": "rgba(31, 119, 180, 0.08)",
                "line_width": 0,
                "layer": "below",
                "row": r,
                "col": 1,
            }
            if r == 1:
                vrect_kwargs["annotation_text"] = "Ventana causal [T-X, T-1]"
                vrect_kwargs["annotation_position"] = "top left"
            fig.add_vrect(**vrect_kwargs)

    
    
    if ev_day and dates:
        last_day = dates[-1]
        if last_day and last_day > ev_day:
            for r in (1, 2):
                fig.add_vrect(
                    x0=ev_day,
                    x1=last_day,
                    fillcolor="rgba(160, 160, 160, 0.16)",
                    line_width=0,
                    layer="below",
                    annotation_text="Post-evento (contexto)" if r == 1 else None,
                    annotation_position="top right",
                    row=r,
                    col=1,
                )
        for r in (1, 2):
            fig.add_vline(
                x=ev_day,
                line_color="#d62728",
                line_width=2.2,
                line_dash="solid",
                row=r,
                col=1,
            )

    # Marcador de primera alerta causal si existió captura en Índice Estricto
    strict_info = overview["indices"]["strict"]
    first_alert_iso = _to_iso_str(strict_info.get("first_alert_date"))
    if strict_info.get("captured") and first_alert_iso and "pct_strict" in df_series.columns:
        alert_row = df_series.filter(pl.Series([d == first_alert_iso for d in dates]))
        if not alert_row.is_empty():
            y_val = alert_row["pct_strict"][0]
            if y_val is not None and math.isfinite(float(y_val)):
                fig.add_trace(
                    go.Scatter(
                        x=[first_alert_iso],
                        y=[float(y_val)],
                        mode="markers+text",
                        marker={
                            "symbol": "star",
                            "size": 15,
                            "color": "#ffbf00",
                            "line": {"color": "#111111", "width": 1.2},
                        },
                        text=[f"1ª Alerta ({first_alert_iso})"],
                        textposition="bottom right",
                        name="Primera Alerta (Estricto)",
                    ),
                    row=1,
                    col=1,
                )

    mag_str = f"Mw {overview['magnitude']:.1f}" if overview.get("magnitude") is not None else ""
    fig.update_layout(
        height=620,
        title=f"Auditoría Pre-Sismo: {mag_str} — {overview['place']} ({overview['event_id']})",
        yaxis_title="Percentil (%)",
        yaxis={"range": [0, 105]},
        yaxis2_title="Z-score / Coherencia",
        xaxis2_title="Fecha (UTC)",
        hovermode="x unified",
        template="plotly_white",
        margin={"l": 45, "r": 25, "t": 65, "b": 40},
        legend={"orientation": "h", "y": 1.07, "x": 0},
    )
    return fig


def build_signal_semaphore_df(
    result: EventAuditResult,
    role_filter: str = "Todos",
    status_filter: str = "Todos",
) -> pl.DataFrame:
    """Formatea y ordena el semáforo de señales individuales en [T - X, T - 1]."""
    sem_raw = result.signal_semaphore if hasattr(result, "signal_semaphore") else []
    df_sem = pl.DataFrame(sem_raw, infer_schema_length=None) if sem_raw else pl.DataFrame()
    if df_sem.is_empty() or "status" not in df_sem.columns:
        return pl.DataFrame()

    df = df_sem.with_columns(pl.col("status").cast(pl.Utf8).str.to_uppercase().alias("_status_norm"))

    if role_filter != "Todos" and "role" in df.columns:
        df = df.filter(pl.col("role") == role_filter)

    if status_filter != "Todos":
        df = df.filter(pl.col("_status_norm") == status_filter)

    priority_expr = (
        pl.when(pl.col("_status_norm") == "ACTIVA")
        .then(1)
        .when(pl.col("_status_norm") == "MODERADA")
        .then(2)
        .when(pl.col("_status_norm") == "NORMAL")
        .then(3)
        .otherwise(4)
    )

    badge_expr = (
        pl.when(pl.col("_status_norm") == "ACTIVA")
        .then(pl.lit("🔴 ACTIVA"))
        .when(pl.col("_status_norm") == "MODERADA")
        .then(pl.lit("🟠 MODERADA"))
        .when(pl.col("_status_norm") == "NORMAL")
        .then(pl.lit("🟢 NORMAL"))
        .otherwise(pl.lit("⚪ SIN DATOS"))
    )

    return (
        df.with_columns([priority_expr.alias("_prio"), badge_expr.alias("Estado")])
        .sort(["_prio", "signal_id"] if "signal_id" in df.columns else ["_prio"])
        .drop(["_prio", "_status_norm"])
    )