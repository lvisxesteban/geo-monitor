"""Helpers de calendario interactivo, semáforo diario causal y contexto espacial por franja."""

from __future__ import annotations

import calendar
import math
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from geo_monitor.app.catalog import SignalMetadata, SignalsCatalog
from geo_monitor.app.data_layer import open_readonly_duckdb
from geo_monitor.app.ui_helpers import fmt_num

METRIC_OPTIONS: dict[str, dict[str, Any]] = {
    "🛡️ Percentil Estricto v2": {
        "col": "pct_strict",
        "kind": "pct",
        "short": "Estricto %",
        "unit": "%",
    },
    "⚖️ Percentil Mixto": {
        "col": "pct_mixed",
        "kind": "pct",
        "short": "Mixto %",
        "unit": "%",
    },
    "🧪 Percentil Exploratorio": {
        "col": "pct_exploratory",
        "kind": "pct",
        "short": "Exploratorio %",
        "unit": "%",
    },
    "🔵 Dominio Geodesia (Z)": {
        "col": "dom_geodesy_z",
        "kind": "zscore",
        "short": "Geodesia Z",
        "unit": "σ",
    },
    "🔴 Dominio Sismicidad Local (Z)": {
        "col": "dom_local_seis_z",
        "kind": "zscore",
        "short": "Sism. Local Z",
        "unit": "σ",
    },
    "🟣 Dominio Dinámica No Lineal (Z)": {
        "col": "dom_nonlinear_z",
        "kind": "zscore",
        "short": "No Lineal Z",
        "unit": "σ",
    },
}

WEEKDAY_LABELS: tuple[str, ...] = ("Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom")
MONTH_ABBR: tuple[str, ...] = (
    "Ene",
    "Feb",
    "Mar",
    "Abr",
    "May",
    "Jun",
    "Jul",
    "Ago",
    "Sep",
    "Oct",
    "Nov",
    "Dic",
)

NEGATIVE_POLARITY_SIGNALS: frozenset[str] = frozenset(
    {
        "fractal_dc_zscore_90d",
        "fractal_dc_90d",
        "bval_n100",
        "bval_n200",
        "bval_60d",
        "bval_30d",
    }
)

SEMAPHORE_ORDER: dict[str, int] = {
    "🔴 ACTIVA": 0,
    "🟠 MODERADA": 1,
    "🟢 NORMAL": 2,
    "⚪ SIN DATOS": 3,
}

SPATIAL_BANDS: tuple[dict[str, Any], ...] = (
    {
        "key": "norte",
        "label": "Norte (Arica–Pisagua)",
        "lat_desc": "lat >= -19.8°",
        "lat_min": -19.8,
        "lat_max": 90.0,
    },
    {
        "key": "centro",
        "label": "Centro (Iquique–Tocopilla)",
        "lat_desc": "-22.3° <= lat < -19.8°",
        "lat_min": -22.3,
        "lat_max": -19.8,
    },
    {
        "key": "sur",
        "label": "Sur (Mejillones–Antofagasta)",
        "lat_desc": "lat < -22.3°",
        "lat_min": -90.0,
        "lat_max": -22.3,
    },
)

# Polilínea aproximada de la costa del Norte Grande (Sur -> Norte para np.interp)
_COAST_LATS = np.array([-24.5, -23.65, -23.1, -22.09, -20.22, -19.60, -18.47], dtype=np.float64)
_COAST_LONS = np.array([-70.56, -70.40, -70.45, -70.20, -70.14, -70.21, -70.31], dtype=np.float64)
_COASTAL_MARGIN_DEG = 0.12  # ~12 km tierra adentro para incluir la franja costera


def _is_coastal_or_west(lat: float | None, lon: float | None) -> bool | None:
    """True si el epicentro está en la franja costera o hacia el Oeste (offshore)."""
    if lat is None or lon is None:
        return None
    flat, flon = float(lat), float(lon)
    if not (math.isfinite(flat) and math.isfinite(flon)):
        return None
    coast_lon = float(np.interp(flat, _COAST_LATS, _COAST_LONS))
    return flon <= (coast_lon + _COASTAL_MARGIN_DEG)


def _extract_eq_date_col(df_eq: pl.DataFrame) -> pl.DataFrame:
    """Asegura columna `event_date` de tipo Date en el catálogo sísmico."""
    if df_eq.is_empty():
        return df_eq
    if "event_date" in df_eq.columns:
        return df_eq
    if "obs_date" in df_eq.columns:
        return df_eq.with_columns(pl.col("obs_date").alias("event_date"))
    if "time_utc" in df_eq.columns:
        return df_eq.with_columns(pl.col("time_utc").dt.date().alias("event_date"))
    return df_eq


def filter_calendar_earthquakes(
    df_eq: pl.DataFrame,
    min_mag: float | None = 6.0,
    regime: str = "Todos",
    coastal_filter: str = "Todos",
) -> pl.DataFrame:
    """Filtra el catálogo sísmico por magnitud, profundidad (somero/slab) y costa/interior."""
    if min_mag is None or df_eq.is_empty():
        return df_eq.head(0) if not df_eq.is_empty() else df_eq

    df = _extract_eq_date_col(df_eq)
    if "magnitude" in df.columns:
        df = df.filter(pl.col("magnitude") >= float(min_mag))

    if regime == "Someros <= 60 km" and "depth_km" in df.columns:
        df = df.filter(pl.col("depth_km").is_not_null() & (pl.col("depth_km") <= 60.0))
    elif regime == "Slab > 60 km" and "depth_km" in df.columns:
        df = df.filter(pl.col("depth_km").is_not_null() & (pl.col("depth_km") > 60.0))

    if coastal_filter != "Todos" and "latitude" in df.columns and "longitude" in df.columns:
        flags = [
            _is_coastal_or_west(la, lo)
            for la, lo in zip(df["latitude"].to_list(), df["longitude"].to_list(), strict=False)
        ]
        df = df.with_columns(pl.Series("_is_coastal_west", flags))
        if coastal_filter == "Costa / Oeste":
            df = df.filter(pl.col("_is_coastal_west").fill_null(False))
        elif coastal_filter == "Interior / Este":
            df = df.filter(pl.col("_is_coastal_west").is_not_null() & (~pl.col("_is_coastal_west")))
        df = df.drop("_is_coastal_west")

    return df


def _metric_scale_spec(metric_col: str) -> tuple[float, float, list[list[object]], str]:
    """Devuelve (zmin, zmax, colorscale, colorbar_title) según tipo de métrica."""
    if metric_col.startswith("pct_"):
        colorscale: list[list[object]] = [
            [0.00, "#e8f5e9"],
            [0.50, "#a5d6a7"],
            [0.799, "#66bb6a"],
            [0.80, "#ffca28"],
            [0.899, "#fb8c00"],
            [0.90, "#ef5350"],
            [1.00, "#b71c1c"],
        ]
        return 0.0, 100.0, colorscale, "Percentil (%)"

    zmin, zmax = -1.0, 3.5
    span = zmax - zmin
    p1 = (1.0 - zmin) / span
    p2 = (2.0 - zmin) / span
    colorscale_z: list[list[object]] = [
        [0.00, "#e8f5e9"],
        [0.22, "#c8e6c9"],
        [max(0.0, p1 - 0.001), "#66bb6a"],
        [p1, "#ffca28"],
        [max(0.0, p2 - 0.001), "#fb8c00"],
        [p2, "#ef5350"],
        [1.00, "#b71c1c"],
    ]
    return zmin, zmax, colorscale_z, "Z-score (σ)"


def _build_scores_lookup(df_scores: pl.DataFrame, start_d: date, end_d: date) -> dict[date, dict[str, Any]]:
    """Indexa filas de composite_daily_scores por obs_date dentro de [start_d, end_d]."""
    if df_scores.is_empty():
        return {}
    sub = df_scores.filter((pl.col("obs_date") >= start_d) & (pl.col("obs_date") <= end_d))
    return {row["obs_date"]: row for row in sub.iter_rows(named=True)}


def _build_eq_by_day(
    df_eq: pl.DataFrame,
    start_d: date,
    end_d: date,
    min_mag: float | None,
) -> dict[date, list[dict[str, Any]]]:
    """Agrupa sismos (ya filtrados o filtrables) por día dentro de [start_d, end_d]."""
    if min_mag is None or df_eq.is_empty():
        return {}
    df_norm = _extract_eq_date_col(df_eq)
    if "event_date" not in df_norm.columns:
        return {}

    sub = df_norm.filter(
        (pl.col("event_date") >= start_d)
        & (pl.col("event_date") <= end_d)
        & (pl.col("magnitude") >= float(min_mag))
    ).sort("magnitude", descending=True)

    by_day: dict[date, list[dict[str, Any]]] = {}
    for row in sub.iter_rows(named=True):
        by_day.setdefault(row["event_date"], []).append(row)
    return by_day


def _format_cell_hover(
    day: date,
    metric_col: str,
    row: dict[str, Any] | None,
    day_eqs: list[dict[str, Any]],
) -> str:
    """Construye texto de hover enriquecido para una celda del calendario."""
    is_pct = metric_col.startswith("pct_")
    unit = "%" if is_pct else " σ"
    spec = ".1f" if is_pct else "+.2f"

    if row is None:
        lines = [f"<b>{day.isoformat()}</b> ({WEEKDAY_LABELS[day.weekday()]})", "Sin datos"]
    else:
        val = row.get(metric_col)
        lines = [
            f"<b>{day.isoformat()}</b> ({WEEKDAY_LABELS[day.weekday()]})",
            f"Métrica activa: <b>{fmt_num(val, spec, unit)}</b>",
            (
                f"Estricto: {fmt_num(row.get('pct_strict'), '.1f', '%')} | "
                f"Mixto: {fmt_num(row.get('pct_mixed'), '.1f', '%')} | "
                f"Expl.: {fmt_num(row.get('pct_exploratory'), '.1f', '%')}"
            ),
        ]

    if day_eqs:
        top_eq = day_eqs[0]
        depth_str = fmt_num(top_eq.get("depth_km"), ".0f", " km")
        place = str(top_eq.get("place") or "").strip()
        extra = f" (+{len(day_eqs) - 1} más)" if len(day_eqs) > 1 else ""
        lines.append(
            f"<b>★ Sismo Mw {float(top_eq['magnitude']):.1f}</b> ({depth_str}) {place}{extra}"
        )

    return "<br>".join(lines)


def build_annual_calendar_figure(
    df_scores: pl.DataFrame,
    df_eq: pl.DataFrame,
    year: int,
    metric_col: str,
    show_eq_min_mag: float | None = 6.0,
    selected_date: date | None = None,
    eq_legend_label: str | None = None,
) -> go.Figure:
    """Heatmap anual estilo GitHub (semanas en X, Lun–Dom en Y) con soporte de clic."""
    jan1 = date(year, 1, 1)
    dec31 = date(year, 12, 31)
    n_days = (dec31 - jan1).days + 1
    jan1_wd = jan1.weekday()
    n_weeks = (jan1_wd + n_days - 1) // 7 + 1

    scores_map = _build_scores_lookup(df_scores, jan1, dec31)
    eq_map = _build_eq_by_day(df_eq, jan1, dec31, show_eq_min_mag)

    z_mat: list[list[float | None]] = [[None] * n_weeks for _ in range(7)]
    custom_mat: list[list[str]] = [[""] * n_weeks for _ in range(7)]
    hover_mat: list[list[str]] = [[""] * n_weeks for _ in range(7)]

    eq_x: list[int] = []
    eq_y: list[int] = []
    eq_custom: list[str] = []
    eq_hover: list[str] = []

    month_tick_pos: list[int] = []
    month_tick_lbl: list[str] = []
    seen_months: set[int] = set()

    selected_xy: tuple[int, int] | None = None

    for offset in range(n_days):
        cur_d = jan1 + timedelta(days=offset)
        week_idx = (jan1_wd + offset) // 7
        dow = cur_d.weekday()

        if cur_d.month not in seen_months:
            seen_months.add(cur_d.month)
            month_tick_pos.append(week_idx)
            month_tick_lbl.append(MONTH_ABBR[cur_d.month - 1])

        row = scores_map.get(cur_d)
        raw_val = row.get(metric_col) if row is not None else None
        if raw_val is not None and math.isfinite(float(raw_val)):
            z_mat[dow][week_idx] = float(raw_val)

        iso_str = cur_d.isoformat()
        custom_mat[dow][week_idx] = iso_str
        day_eqs = eq_map.get(cur_d, [])
        hover_mat[dow][week_idx] = _format_cell_hover(cur_d, metric_col, row, day_eqs)

        if day_eqs:
            eq_x.append(week_idx)
            eq_y.append(dow)
            eq_custom.append(iso_str)
            eq_hover.append(hover_mat[dow][week_idx])

        if selected_date is not None and cur_d == selected_date:
            selected_xy = (week_idx, dow)

    zmin, zmax, colorscale, cb_title = _metric_scale_spec(metric_col)
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=list(range(n_weeks)),
            y=list(range(7)),
            z=z_mat,
            customdata=custom_mat,
            text=hover_mat,
            hovertemplate="%{text}<extra></extra>",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            xgap=3,
            ygap=3,
            showscale=True,
            colorbar={"title": cb_title, "thickness": 14, "len": 0.85},
            hoverongaps=False,
        )
    )

    if eq_x:
        legend_name = (
            eq_legend_label
            if eq_legend_label
            else f"Sismos Mw >= {show_eq_min_mag:.1f}"
        )
        fig.add_trace(
            go.Scatter(
                x=eq_x,
                y=eq_y,
                mode="markers",
                customdata=eq_custom,
                text=eq_hover,
                hovertemplate="%{text}<extra></extra>",
                marker={
                    "symbol": "star",
                    "size": 11,
                    "color": "#111827",
                    "line": {"color": "#ffffff", "width": 1.2},
                },
                name=legend_name,
                showlegend=True,
            )
        )

    if selected_xy is not None:
        sx, sy = selected_xy
        fig.add_shape(
            type="rect",
            x0=sx - 0.5,
            x1=sx + 0.5,
            y0=sy - 0.5,
            y1=sy + 0.5,
            line={"color": "#111827", "width": 3.0},
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )

    fig.update_layout(
        title=f"Calendario Anual {year} — {metric_col} (haz clic en cualquier día para inspeccionar)",
        xaxis={
            "tickmode": "array",
            "tickvals": month_tick_pos,
            "ticktext": month_tick_lbl,
            "showgrid": False,
            "zeroline": False,
            "side": "top",
        },
        yaxis={
            "tickmode": "array",
            "tickvals": list(range(7)),
            "ticktext": list(WEEKDAY_LABELS),
            "autorange": "reversed",
            "showgrid": False,
            "zeroline": False,
        },
        plot_bgcolor="#f3f4f6",
        paper_bgcolor="#ffffff",
        height=275,
        margin={"l": 45, "r": 20, "t": 62, "b": 20},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 1.0, "xanchor": "right"},
    )
    return fig


def build_monthly_calendar_figure(
    df_scores: pl.DataFrame,
    df_eq: pl.DataFrame,
    year: int,
    month: int,
    metric_col: str,
    show_eq_min_mag: float | None = 6.0,
    selected_date: date | None = None,
) -> go.Figure:
    """Cuadrícula mensual clásica (Lun–Dom × semanas) con valor anotado y soporte de clic."""
    weeks = calendar.monthcalendar(year, month)
    n_rows = len(weeks)
    last_dom = calendar.monthrange(year, month)[1]
    start_d = date(year, month, 1)
    end_d = date(year, month, last_dom)

    scores_map = _build_scores_lookup(df_scores, start_d, end_d)
    eq_map = _build_eq_by_day(df_eq, start_d, end_d, show_eq_min_mag)

    z_mat: list[list[float | None]] = [[None] * 7 for _ in range(n_rows)]
    custom_mat: list[list[str]] = [[""] * 7 for _ in range(n_rows)]
    cell_text: list[list[str]] = [[""] * 7 for _ in range(n_rows)]
    hover_mat: list[list[str]] = [[""] * 7 for _ in range(n_rows)]

    is_pct = metric_col.startswith("pct_")
    selected_xy: tuple[int, int] | None = None

    for r_idx, week in enumerate(weeks):
        for c_idx, day_num in enumerate(week):
            if day_num == 0:
                continue

            cur_d = date(year, month, day_num)
            iso_str = cur_d.isoformat()
            custom_mat[r_idx][c_idx] = iso_str

            row = scores_map.get(cur_d)
            raw_val = row.get(metric_col) if row is not None else None
            val_txt = "—"
            if raw_val is not None and math.isfinite(float(raw_val)):
                fval = float(raw_val)
                z_mat[r_idx][c_idx] = fval
                val_txt = f"{fval:.0f}%" if is_pct else f"{fval:+.1f}σ"

            day_eqs = eq_map.get(cur_d, [])
            eq_badge = f" ★M{float(day_eqs[0]['magnitude']):.1f}" if day_eqs else ""
            cell_text[r_idx][c_idx] = f"<b>{day_num}</b>{eq_badge}<br>{val_txt}"
            hover_mat[r_idx][c_idx] = _format_cell_hover(cur_d, metric_col, row, day_eqs)

            if selected_date is not None and cur_d == selected_date:
                selected_xy = (c_idx, r_idx)

    zmin, zmax, colorscale, cb_title = _metric_scale_spec(metric_col)
    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            x=list(range(7)),
            y=list(range(n_rows)),
            z=z_mat,
            customdata=custom_mat,
            text=cell_text,
            texttemplate="%{text}",
            textfont={"size": 12, "color": "#111827"},
            hovertext=hover_mat,
            hovertemplate="%{hovertext}<extra></extra>",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            xgap=4,
            ygap=4,
            showscale=True,
            colorbar={"title": cb_title, "thickness": 14, "len": 0.9},
            hoverongaps=False,
        )
    )

    if selected_xy is not None:
        sx, sy = selected_xy
        fig.add_shape(
            type="rect",
            x0=sx - 0.5,
            x1=sx + 0.5,
            y0=sy - 0.5,
            y1=sy + 0.5,
            line={"color": "#111827", "width": 3.5},
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )

    fig.update_layout(
        title=f"Calendario Mensual — {MONTH_ABBR[month - 1]} {year} ({metric_col})",
        xaxis={
            "tickmode": "array",
            "tickvals": list(range(7)),
            "ticktext": list(WEEKDAY_LABELS),
            "side": "top",
            "showgrid": False,
            "zeroline": False,
        },
        yaxis={
            "tickmode": "array",
            "tickvals": list(range(n_rows)),
            "ticktext": [f"Sem {i + 1}" for i in range(n_rows)],
            "autorange": "reversed",
            "showgrid": False,
            "zeroline": False,
        },
        plot_bgcolor="#f3f4f6",
        paper_bgcolor="#ffffff",
        height=390,
        margin={"l": 55, "r": 20, "t": 65, "b": 20},
    )
    return fig


def _grid_xy_to_date(xi: int, yi: int, mode: str, year: int, month: int) -> date | None:
    """Convierte índices (col=xi, row=yi) del heatmap a fecha calendario."""
    if mode == "Anual (Heatmap)":
        jan1 = date(year, 1, 1)
        n_days = (date(year, 12, 31) - jan1).days + 1
        offset = xi * 7 + yi - jan1.weekday()
        if 0 <= offset < n_days:
            return jan1 + timedelta(days=offset)
        return None

    weeks = calendar.monthcalendar(year, month)
    if 0 <= yi < len(weeks) and 0 <= xi < 7:
        day_num = weeks[yi][xi]
        if day_num > 0:
            return date(year, month, day_num)
    return None


def resolve_clicked_date(
    selection_event: Any,
    mode: str,
    year: int,
    month: int,
) -> date | None:
    """Extrae la fecha ISO desde el evento de selección de Plotly/Streamlit."""
    if selection_event is None:
        return None

    selection = (
        selection_event.get("selection")
        if isinstance(selection_event, dict)
        else getattr(selection_event, "selection", None)
    )
    if not selection:
        return None

    points = (
        selection.get("points")
        if isinstance(selection, dict)
        else getattr(selection, "points", None)
    )
    if not points:
        return None

    pt = points[0]
    get_field = pt.get if isinstance(pt, dict) else lambda k, d=None: getattr(pt, k, d)

    # 1. Intentar customdata (ISO YYYY-MM-DD)
    cdata = get_field("customdata")
    if isinstance(cdata, list) and cdata:
        cdata = cdata[0]
    if isinstance(cdata, str) and len(cdata) >= 10:
        try:
            return date.fromisoformat(cdata[:10])
        except ValueError:
            pass

    # 2. Intentar point_index / pointIndex ([row, col] en Plotly Heatmap)
    pidx = get_field("point_index")
    if pidx is None:
        pidx = get_field("pointIndex")
    if isinstance(pidx, (list, tuple)) and len(pidx) == 2:
        try:
            yi, xi = int(pidx[0]), int(pidx[1])
            resolved = _grid_xy_to_date(xi, yi, mode=mode, year=year, month=month)
            if resolved is not None:
                return resolved
        except (TypeError, ValueError):
            pass

    # 3. Fallback desde coordenadas (x, y)
    x_val = get_field("x")
    y_val = get_field("y")
    if isinstance(x_val, (int, float)) and isinstance(y_val, (int, float)):
        return _grid_xy_to_date(
            round(x_val),
            round(y_val),
            mode=mode,
            year=year,
            month=month,
        )
    return None


def _is_negative_polarity(sig: SignalMetadata) -> bool:
    """Determina si valores más bajos implican mayor anomalía para la señal."""
    if getattr(sig, "invert_polarity", False):
        return True
    return sig.signal_id in NEGATIVE_POLARITY_SIGNALS


def _is_zscore_like(sig: SignalMetadata) -> bool:
    """Heurística limpia para identificar señales ya expresadas en escala z-score."""
    sid = sig.signal_id.lower()
    units = (sig.units or "").lower()
    return (
        "zscore" in sid
        or "_z_" in sid
        or sid.endswith("_z")
        or "score" in sid
        or "z-score" in units
        or "σ" in units
        or "sigma" in units
    )


def build_day_semaphore_table(
    df_panel: pl.DataFrame,
    catalog: SignalsCatalog,
    target_date: date,
) -> pl.DataFrame:
    """Evalúa el semáforo estrictamente causal (<= target_date - 1) para las 30 señales."""
    if df_panel.is_empty():
        return pl.DataFrame()

    df_sorted = df_panel.sort("obs_date")
    panel_cols = set(df_sorted.columns)

    df_day = df_sorted.filter(pl.col("obs_date") == target_date)
    day_row = df_day.row(0, named=True) if df_day.height > 0 else {}

    prev_7d_date = target_date - timedelta(days=7)
    df_prev7 = df_sorted.filter(pl.col("obs_date") == prev_7d_date)
    prev7_row = df_prev7.row(0, named=True) if df_prev7.height > 0 else {}

    df_hist = df_sorted.filter(pl.col("obs_date") < target_date)

    rows: list[dict[str, Any]] = []
    for sig in catalog.signals:
        sid = sig.signal_id
        ficha_url = f"/fichas_senales?signal_id={sid}"

        if sid not in panel_cols:
            rows.append(
                {
                    "Estado": "⚪ SIN DATOS",
                    "Señal": sig.display_name,
                    "Ficha": ficha_url,
                    "Rol": sig.role,
                    "Dominio": sig.domain,
                    "Bloque": sig.block,
                    "Valor día": None,
                    "Percentil causal (%)": None,
                    "Δ 7 días": None,
                    "signal_id": sid,
                    "_prio": SEMAPHORE_ORDER["⚪ SIN DATOS"],
                    "_pct_sort": -1.0,
                }
            )
            continue

        raw_today = day_row.get(sid)
        if raw_today is None or not math.isfinite(float(raw_today)):
            rows.append(
                {
                    "Estado": "⚪ SIN DATOS",
                    "Señal": sig.display_name,
                    "Ficha": ficha_url,
                    "Rol": sig.role,
                    "Dominio": sig.domain,
                    "Bloque": sig.block,
                    "Valor día": None,
                    "Percentil causal (%)": None,
                    "Δ 7 días": None,
                    "signal_id": sid,
                    "_prio": SEMAPHORE_ORDER["⚪ SIN DATOS"],
                    "_pct_sort": -1.0,
                }
            )
            continue

        val_today = float(raw_today)
        raw_prev7 = prev7_row.get(sid)
        delta_7d = (
            round(val_today - float(raw_prev7), 4)
            if raw_prev7 is not None and math.isfinite(float(raw_prev7))
            else None
        )

        neg_pol = _is_negative_polarity(sig)
        z_like = _is_zscore_like(sig)
        eff_val = -val_today if neg_pol else val_today

        causal_pct: float | None = None
        if not df_hist.is_empty():
            hist_arr = df_hist[sid].cast(pl.Float64).to_numpy()
            hist_fin = hist_arr[np.isfinite(hist_arr)]
            if hist_fin.size >= 30:
                if neg_pol:
                    causal_pct = round(float(100.0 * np.mean(hist_fin >= val_today)), 1)
                else:
                    causal_pct = round(float(100.0 * np.mean(hist_fin <= val_today)), 1)

        if (causal_pct is not None and causal_pct >= 90.0) or (z_like and eff_val >= 2.0):
            status = "🔴 ACTIVA"
        elif (causal_pct is not None and causal_pct >= 80.0) or (z_like and eff_val >= 1.0):
            status = "🟠 MODERADA"
        else:
            status = "🟢 NORMAL"

        rows.append(
            {
                "Estado": status,
                "Señal": sig.display_name,
                "Ficha": ficha_url,
                "Rol": sig.role,
                "Dominio": sig.domain,
                "Bloque": sig.block,
                "Valor día": round(val_today, 4),
                "Percentil causal (%)": causal_pct,
                "Δ 7 días": delta_7d,
                "signal_id": sid,
                "_prio": SEMAPHORE_ORDER[status],
                "_pct_sort": causal_pct if causal_pct is not None else -1.0,
            }
        )

    return (
        pl.DataFrame(rows)
        .sort(["_prio", "_pct_sort", "Rol", "Señal"], descending=[False, True, False, False])
        .drop(["_prio", "_pct_sort"])
    )


def _classify_band(lat: float) -> str:
    if lat >= -19.8:
        return "norte"
    if lat >= -22.3:
        return "centro"
    return "sur"


@st.cache_data(ttl=300, show_spinner=False)
def load_spatial_band_snapshot(
    target_date: date,
    window_days: int = 7,
) -> list[dict[str, Any]]:
    """Resumen estrictamente causal [d - window_days + 1, d] de sismicidad y GNSS por franja."""
    start_d = target_date - timedelta(days=max(1, int(window_days)) - 1)
    start_iso = start_d.isoformat()
    end_iso = target_date.isoformat()

    eq_by_band: dict[str, dict[str, Any]] = {
        b["key"]: {"n_eq": 0, "max_mag": None, "n_shallow": 0} for b in SPATIAL_BANDS
    }
    gnss_by_band: dict[str, dict[str, Any]] = {
        b["key"]: {
            "n_stations": 0,
            "mean_res_e": None,
            "top_station": None,
            "top_station_res_e": None,
        }
        for b in SPATIAL_BANDS
    }

    try:
        with open_readonly_duckdb() as con:
            tables_df = con.sql("SHOW TABLES").pl()
            existing = set(tables_df["name"].to_list()) if not tables_df.is_empty() else set()

            if "earthquakes" in existing:
                df_eq_win = con.sql(
                    f"""
                    SELECT latitude, magnitude, depth_km
                    FROM earthquakes
                    WHERE CAST(time_utc AS DATE) >= DATE '{start_iso}'
                      AND CAST(time_utc AS DATE) <= DATE '{end_iso}'
                      AND latitude IS NOT NULL
                    """
                ).pl()

                for row in df_eq_win.iter_rows(named=True):
                    lat = float(row["latitude"])
                    bkey = _classify_band(lat)
                    acc = eq_by_band[bkey]
                    acc["n_eq"] += 1
                    mag = row.get("magnitude")
                    if mag is not None and math.isfinite(float(mag)):
                        fmag = float(mag)
                        if acc["max_mag"] is None or fmag > acc["max_mag"]:
                            acc["max_mag"] = fmag
                    depth = row.get("depth_km")
                    if depth is not None and math.isfinite(float(depth)) and float(depth) <= 60.0:
                        acc["n_shallow"] += 1

            if "gnss_residuals" in existing and "stations_meta" in existing:
                res_cols = set(con.sql("DESCRIBE gnss_residuals").pl()["column_name"].to_list())
                sta_cols = set(con.sql("DESCRIBE stations_meta").pl()["column_name"].to_list())

                res_e_col = (
                    "res_e"
                    if "res_e" in res_cols
                    else ("res_e_mm" if "res_e_mm" in res_cols else None)
                )
                date_col = (
                    "obs_date"
                    if "obs_date" in res_cols
                    else ("date" if "date" in res_cols else None)
                )
                lat_col = (
                    "latitude"
                    if "latitude" in sta_cols
                    else ("lat" if "lat" in sta_cols else None)
                )

                if res_e_col and date_col and lat_col:
                    df_gnss_win = con.sql(
                        f"""
                        SELECT
                            r.station_id,
                            s.{lat_col} AS latitude,
                            AVG(CAST(r.{res_e_col} AS DOUBLE)) AS mean_res_e
                        FROM gnss_residuals r
                        INNER JOIN stations_meta s
                            ON r.station_id = s.station_id
                        WHERE r.{date_col} >= DATE '{start_iso}'
                          AND r.{date_col} <= DATE '{end_iso}'
                          AND r.{res_e_col} IS NOT NULL
                          AND s.{lat_col} IS NOT NULL
                        GROUP BY r.station_id, s.{lat_col}
                        """
                    ).pl()

                    per_band_stations: dict[str, list[tuple[str, float]]] = {
                        b["key"]: [] for b in SPATIAL_BANDS
                    }
                    for row in df_gnss_win.iter_rows(named=True):
                        val_e = row.get("mean_res_e")
                        if val_e is None or not math.isfinite(float(val_e)):
                            continue
                        bkey = _classify_band(float(row["latitude"]))
                        per_band_stations[bkey].append((str(row["station_id"]), float(val_e)))

                    for bkey, items in per_band_stations.items():
                        if not items:
                            continue
                        vals = [v for _, v in items]
                        top_sid, top_val = max(items, key=lambda pair: abs(pair[1]))
                        gnss_by_band[bkey] = {
                            "n_stations": len(items),
                            "mean_res_e": round(float(np.mean(vals)), 2),
                            "top_station": top_sid,
                            "top_station_res_e": round(top_val, 2),
                        }
    except (duckdb.Error, OSError, KeyError, ValueError):
        pass

    results: list[dict[str, Any]] = []
    for band in SPATIAL_BANDS:
        bkey = band["key"]
        results.append(
            {
                "key": bkey,
                "label": band["label"],
                "lat_desc": band["lat_desc"],
                **eq_by_band[bkey],
                **gnss_by_band[bkey],
            }
        )
    return results