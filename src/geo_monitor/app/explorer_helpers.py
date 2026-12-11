"""Helpers puros de transformación causal, correlación y gráficos Plotly para Vista 2."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats

from geo_monitor.app.catalog import SignalsCatalog

COMPOSITE_META: dict[str, dict[str, str]] = {
    "score_strict": {
        "display_name": "Índice Estricto v2 (Score)",
        "block": "Compuesto",
        "role": "composite",
        "units": "z-score",
        "what_it_measures": (
            "Índice multiparamétrico estricto que combina Geodesia/Tensor 2D (40%), "
            "Micro-sismicidad local somera (35%) y Dinámica no lineal (25%) bajo "
            "winsorizing causal <= t-1."
        ),
    },
    "pct_strict": {
        "display_name": "Índice Estricto v2 (Percentil causal %)",
        "block": "Compuesto",
        "role": "composite",
        "units": "%",
        "what_it_measures": (
            "Percentil histórico estrictamente causal (<= t-1) del Índice Estricto v2."
        ),
    },
    "score_mixed": {
        "display_name": "Índice Mixto (Score)",
        "block": "Compuesto",
        "role": "composite",
        "units": "z-score",
        "what_it_measures": (
            "Combinación del Índice Estricto v2 y el Índice Exploratorio modulada por "
            "coherencia inter-dominio."
        ),
    },
    "pct_mixed": {
        "display_name": "Índice Mixto (Percentil causal %)",
        "block": "Compuesto",
        "role": "composite",
        "units": "%",
        "what_it_measures": (
            "Percentil histórico estrictamente causal (<= t-1) del Índice Mixto."
        ),
    },
    "score_exploratory": {
        "display_name": "Índice Exploratorio (Score)",
        "block": "Compuesto",
        "role": "composite",
        "units": "z-score",
        "what_it_measures": (
            "Índice de señales experimentales y forzamientos externos (b-value, mareas "
            "terrestres, LOD, presión atmosférica, nivel del mar y ruido ambiental)."
        ),
    },
    "pct_exploratory": {
        "display_name": "Índice Exploratorio (Percentil causal %)",
        "block": "Compuesto",
        "role": "composite",
        "units": "%",
        "what_it_measures": (
            "Percentil histórico estrictamente causal (<= t-1) del Índice Exploratorio."
        ),
    },
}


def merge_explorer_frame(
    df_panel: pl.DataFrame,
    df_scores: pl.DataFrame,
) -> pl.DataFrame:
    """Une por obs_date el panel de señales con los índices compuestos."""
    if df_panel.is_empty():
        return df_scores.sort("obs_date") if not df_scores.is_empty() else pl.DataFrame()

    if df_scores.is_empty():
        return df_panel.sort("obs_date")

    score_cols = [
        "obs_date",
        "score_strict",
        "pct_strict",
        "score_mixed",
        "pct_mixed",
        "score_exploratory",
        "pct_exploratory",
    ]
    avail_score_cols = [c for c in score_cols if c in df_scores.columns]
    df_sc_sub = df_scores.select(avail_score_cols)

    overlap = [c for c in avail_score_cols if c != "obs_date" and c in df_panel.columns]
    base = df_panel.drop(overlap) if overlap else df_panel

    return base.join(df_sc_sub, on="obs_date", how="left").sort("obs_date")


def build_signal_registry(
    df_merged: pl.DataFrame,
    catalog: SignalsCatalog,
) -> list[dict[str, str]]:
    """Construye el registro unificado de señales + índices compuestos presentes en el frame."""
    entries: list[dict[str, str]] = []
    cols_set = set(df_merged.columns)

    for sig in catalog.signals:
        if sig.signal_id not in cols_set:
            continue
        entries.append(
            {
                "signal_id": sig.signal_id,
                "display_name": sig.display_name,
                "block": sig.block,
                "role": sig.role,
                "units": sig.units,
                "what_it_measures": sig.what_it_measures,
                "label": f"[{sig.block}] {sig.display_name} ({sig.signal_id})",
            }
        )

    for cid, meta in COMPOSITE_META.items():
        if cid not in cols_set:
            continue
        entries.append(
            {
                "signal_id": cid,
                "display_name": meta["display_name"],
                "block": meta["block"],
                "role": meta["role"],
                "units": meta["units"],
                "what_it_measures": meta["what_it_measures"],
                "label": f"[{meta['block']}] {meta['display_name']} ({cid})",
            }
        )

    return entries


def _causal_rolling_mean_np(values: np.ndarray, window: int) -> np.ndarray:
    """Media móvil estrictamente causal [t - window + 1, t] tolerando NaN."""
    n = values.size
    if window <= 1 or n == 0:
        return values.copy()

    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        start = max(0, t - window + 1)
        seg = values[start : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size > 0:
            out[t] = float(np.mean(fin))
    return out


def apply_visual_transforms(
    df: pl.DataFrame,
    cols: list[str],
    smooth_window: int = 1,
    clip_tails: bool = False,
    clip_bounds: tuple[float, float] = (-4.0, 6.0),
    normalize_z: bool = False,
) -> pl.DataFrame:
    """Aplica suavizado causal, recorte de colas y normalización z-score en ventana visible."""
    if df.is_empty() or not cols:
        return df

    unique_cols = list(dict.fromkeys(c for c in cols if c in df.columns))
    new_series: list[pl.Series] = []
    lo_bound, hi_bound = float(clip_bounds[0]), float(clip_bounds[1])

    for col in unique_cols:
        arr = df[col].cast(pl.Float64).to_numpy().copy()
        arr[~np.isfinite(arr)] = np.nan

        if clip_tails:
            fin_mask = np.isfinite(arr)
            arr[fin_mask] = np.clip(arr[fin_mask], lo_bound, hi_bound)

        if smooth_window > 1:
            arr = _causal_rolling_mean_np(arr, window=int(smooth_window))

        if normalize_z:
            fin = arr[np.isfinite(arr)]
            if fin.size >= 2:
                mean_v = float(np.mean(fin))
                std_v = float(np.std(fin))
                if std_v > 1e-9:
                    arr = (arr - mean_v) / std_v
                else:
                    arr = np.where(np.isfinite(arr), 0.0, np.nan)

        new_series.append(pl.Series(name=col, values=arr))

    return df.with_columns(new_series)


def compute_historical_quantiles(
    df_full: pl.DataFrame,
    col: str,
) -> tuple[float | None, float | None]:
    """Calcula p90 y p95 históricos sobre valores finitos de la columna."""
    if df_full.is_empty() or col not in df_full.columns:
        return None, None
    arr = df_full[col].cast(pl.Float64).to_numpy()
    fin = arr[np.isfinite(arr)]
    if fin.size < 10:
        return None, None
    return float(np.percentile(fin, 90)), float(np.percentile(fin, 95))


def filter_earthquakes_for_overlay(
    df_eq: pl.DataFrame,
    start_date: date,
    end_date: date,
    min_mag: float = 5.8,
    regime: str = "Todos",
) -> pl.DataFrame:
    """Filtra sismos dentro de [start_date, end_date] por magnitud y régimen tectónico."""
    if df_eq.is_empty():
        return df_eq

    date_col = "event_date" if "event_date" in df_eq.columns else "obs_date"
    if date_col not in df_eq.columns and "time_utc" in df_eq.columns:
        df_eq = df_eq.with_columns(pl.col("time_utc").dt.date().alias("event_date"))
        date_col = "event_date"

    sub = df_eq.filter(
        (pl.col(date_col) >= start_date)
        & (pl.col(date_col) <= end_date)
        & (pl.col("magnitude") >= float(min_mag))
    )

    if regime == "Someros <= 60 km":
        sub = sub.filter(pl.col("depth_km").is_not_null() & (pl.col("depth_km") <= 60.0))
    elif regime == "Slab > 60 km":
        sub = sub.filter(pl.col("depth_km").is_not_null() & (pl.col("depth_km") > 60.0))
    elif regime == "Solo declustered Mw >= 6.0" and "is_declustered_m60" in sub.columns:
        sub = sub.filter(pl.col("is_declustered_m60") & (pl.col("magnitude") >= 6.0))

    return sub.sort(date_col)


def build_explorer_figure(
    df_win: pl.DataFrame,
    primary_col: str,
    secondary_cols: list[str],
    labels_map: dict[str, str],
    units_map: dict[str, str],
    normalize_z: bool = False,
    show_quantiles: bool = True,
    hist_quantiles: tuple[float | None, float | None] = (None, None),
    df_eq_overlay: pl.DataFrame | None = None,
    eq_display_mode: str = "Líneas + marcadores",
) -> go.Figure:
    """Construye el gráfico Plotly interactivo principal del Explorador Libre."""
    use_dual_y = (not normalize_z) and len(secondary_cols) > 0
    fig = make_subplots(specs=[[{"secondary_y": use_dual_y}]])

    if df_win.is_empty() or primary_col not in df_win.columns:
        return fig

    dates = df_win["obs_date"].to_list()
    p_label = labels_map.get(primary_col, primary_col)
    p_unit = "z-score ventana" if normalize_z else units_map.get(primary_col, "")

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=df_win[primary_col].to_list(),
            mode="lines",
            name=f"Principal: {p_label}",
            line={"color": "#d62728", "width": 2.3},
        ),
        secondary_y=False,
    )

    sec_palette = ("#1f77b4", "#2ca02c")
    for idx, scol in enumerate(secondary_cols[:2]):
        if scol not in df_win.columns:
            continue
        s_label = labels_map.get(scol, scol)
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=df_win[scol].to_list(),
                mode="lines",
                name=f"Secundaria {idx + 1}: {s_label}",
                line={
                    "color": sec_palette[idx % len(sec_palette)],
                    "width": 1.8,
                    "dash": "solid" if idx == 0 else "dot",
                },
            ),
            secondary_y=use_dual_y,
        )

    if show_quantiles and not normalize_z:
        p90_val, p95_val = hist_quantiles
        if p90_val is not None and math.isfinite(p90_val):
            fig.add_hline(
                y=p90_val,
                line_dash="dash",
                line_color="#7f7f7f",
                annotation_text=f"p90 hist ({p90_val:.2f})",
                annotation_position="top left",
            )
        if p95_val is not None and math.isfinite(p95_val):
            fig.add_hline(
                y=p95_val,
                line_dash="dot",
                line_color="#444444",
                annotation_text=f"p95 hist ({p95_val:.2f})",
                annotation_position="bottom left",
            )

    if df_eq_overlay is not None and not df_eq_overlay.is_empty():
        date_col = "event_date" if "event_date" in df_eq_overlay.columns else "obs_date"
        eq_dates = df_eq_overlay[date_col].to_list()

        if "Líneas" in eq_display_mode:
            for row in df_eq_overlay.iter_rows(named=True):
                mag = float(row["magnitude"])
                ev_d = row[date_col]
                fig.add_vline(
                    x=ev_d.isoformat() if isinstance(ev_d, date) else str(ev_d),
                    line_width=1.4 if mag >= 6.5 else 1.0,
                    line_dash="dot",
                    line_color="#111111" if mag >= 6.5 else "#8c564b",
                    opacity=0.65,
                )

        if "marcadores" in eq_display_mode or "Marcadores" in eq_display_mode:
            p_arr = df_win[primary_col].cast(pl.Float64).to_numpy()
            fin_p = p_arr[np.isfinite(p_arr)]
            y_anchor = float(np.max(fin_p)) if fin_p.size > 0 else 1.0
            mags = df_eq_overlay["magnitude"].to_numpy().astype(np.float64)
            sizes = np.clip((mags - 5.2) * 7.5, 8.0, 22.0).tolist()
            hover_txt = [
                f"<b>Mw {float(r['magnitude']):.1f}</b> | Prof: {float(r.get('depth_km') or 0.0):.1f} km<br>"
                f"Fecha: {r[date_col]}<br>{r.get('place') or ''}"
                for r in df_eq_overlay.iter_rows(named=True)
            ]
            fig.add_trace(
                go.Scatter(
                    x=eq_dates,
                    y=[y_anchor] * len(eq_dates),
                    mode="markers",
                    name=f"Sismos ({len(eq_dates)})",
                    marker={
                        "symbol": "triangle-down",
                        "size": sizes,
                        "color": "#111111",
                        "line": {"width": 1, "color": "#ffffff"},
                    },
                    text=hover_txt,
                    hoverinfo="text",
                ),
                secondary_y=False,
            )

    y_primary_title = (
        "Z-score en ventana visible (σ)"
        if normalize_z
        else f"{p_label} ({p_unit})" if p_unit else p_label
    )
    fig.update_yaxes(title_text=y_primary_title, secondary_y=False)

    if use_dual_y:
        sec_names = [labels_map.get(c, c) for c in secondary_cols[:2]]
        fig.update_yaxes(title_text=" / ".join(sec_names), secondary_y=True)

    fig.update_layout(
        xaxis_title="Fecha (UTC)",
        height=470,
        margin={"l": 45, "r": 45, "t": 35, "b": 40},
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def compute_window_summary(
    df_win: pl.DataFrame,
    cols: list[str],
    labels_map: dict[str, str],
) -> pl.DataFrame:
    """Calcula tabla resumen en el rango visible para las señales seleccionadas."""
    if df_win.is_empty() or not cols:
        return pl.DataFrame()

    n_total = max(df_win.height, 1)
    rows: list[dict[str, object]] = []

    for col in dict.fromkeys(cols):
        if col not in df_win.columns:
            continue
        arr = df_win[col].cast(pl.Float64).to_numpy()
        fin_mask = np.isfinite(arr)
        fin = arr[fin_mask]
        n_val = int(fin.size)
        null_pct = round(100.0 * (1.0 - n_val / n_total), 2)

        if n_val == 0:
            rows.append(
                {
                    "Señal": labels_map.get(col, col),
                    "signal_id": col,
                    "N válidos": 0,
                    "% nulos": null_pct,
                    "Mediana": None,
                    "p90": None,
                    "p95": None,
                    "Mín": None,
                    "Máx": None,
                    "Último valor": None,
                }
            )
            continue

        rows.append(
            {
                "Señal": labels_map.get(col, col),
                "signal_id": col,
                "N válidos": n_val,
                "% nulos": null_pct,
                "Mediana": round(float(np.median(fin)), 4),
                "p90": round(float(np.percentile(fin, 90)), 4),
                "p95": round(float(np.percentile(fin, 95)), 4),
                "Mín": round(float(np.min(fin)), 4),
                "Máx": round(float(np.max(fin)), 4),
                "Último valor": round(float(fin[-1]), 4),
            }
        )

    return pl.DataFrame(rows)


def _pairwise_corr(x: np.ndarray, y: np.ndarray, method: str) -> tuple[float, int]:
    """Correlación de Spearman o Pearson sobre pares finitos."""
    mask = np.isfinite(x) & np.isfinite(y)
    n_pair = int(np.sum(mask))
    if n_pair < 5:
        return float("nan"), n_pair
    xv = x[mask]
    yv = y[mask]
    if np.std(xv) <= 1e-12 or np.std(yv) <= 1e-12:
        return float("nan"), n_pair

    if method == "pearson":
        r_val, _ = stats.pearsonr(xv, yv)
    else:
        r_val, _ = stats.spearmanr(xv, yv)
    return float(r_val), n_pair


def compute_correlation_and_lags(
    df_win: pl.DataFrame,
    primary_col: str,
    secondary_cols: list[str],
    labels_map: dict[str, str],
    method: str = "spearman",
    max_lag: int = 15,
) -> tuple[pl.DataFrame, pl.DataFrame, go.Figure]:
    """Calcula matriz de correlación y correlación cruzada en [-max_lag, +max_lag] días.

    Convención de desfase (lag k): corr(primary[t], secondary[t + k]).
    - k < 0: secondary(t - |k|) se correlaciona con primary(t) -> Secundaria adelanta a Principal.
    - k > 0: primary(t) se correlaciona con secondary(t + k) -> Principal adelanta a Secundaria.
    """
    active_cols = list(
        dict.fromkeys([c for c in [primary_col, *secondary_cols] if c in df_win.columns])
    )
    if df_win.is_empty() or len(active_cols) < 2:
        return pl.DataFrame(), pl.DataFrame(), go.Figure()

    arrays = {c: df_win[c].cast(pl.Float64).to_numpy() for c in active_cols}
    corr_rows: list[dict[str, object]] = []
    for c_row in active_cols:
        row_dict: dict[str, object] = {"Señal": labels_map.get(c_row, c_row)}
        for c_col in active_cols:
            if c_row == c_col:
                row_dict[labels_map.get(c_col, c_col)] = 1.0
            else:
                r_val, _ = _pairwise_corr(arrays[c_row], arrays[c_col], method=method)
                row_dict[labels_map.get(c_col, c_col)] = (
                    round(r_val, 3) if math.isfinite(r_val) else None
                )
        corr_rows.append(row_dict)

    df_corr_matrix = pl.DataFrame(corr_rows)

    lags = list(range(-int(max_lag), int(max_lag) + 1))
    p_arr = arrays[primary_col]
    lag_fig = go.Figure()
    best_rows: list[dict[str, object]] = []

    for scol in secondary_cols:
        if scol not in arrays or scol == primary_col:
            continue
        s_arr = arrays[scol]
        corrs: list[float | None] = []
        best_lag = 0
        best_corr = float("nan")
        best_abs = -1.0

        for k in lags:
            if k < 0:
                px = p_arr[-k:]
                sx = s_arr[:k]
            elif k > 0:
                px = p_arr[:-k]
                sx = s_arr[k:]
            else:
                px = p_arr
                sx = s_arr

            r_k, _ = _pairwise_corr(px, sx, method=method)
            if math.isfinite(r_k):
                corrs.append(round(r_k, 4))
                if abs(r_k) > best_abs:
                    best_abs = abs(r_k)
                    best_corr = r_k
                    best_lag = k
            else:
                corrs.append(None)

        s_label = labels_map.get(scol, scol)
        lag_fig.add_trace(
            go.Scatter(
                x=lags,
                y=corrs,
                mode="lines+markers",
                name=s_label,
            )
        )

        if math.isfinite(best_corr):
            if best_lag < 0:
                interp = f"Secundaria adelanta {abs(best_lag)}d a Principal"
            elif best_lag > 0:
                interp = f"Principal adelanta {best_lag}d a Secundaria"
            else:
                interp = "Sincrónica (lag = 0d)"
            best_rows.append(
                {
                    "Señal secundaria": s_label,
                    "Mejor lag (días)": best_lag,
                    f"Corr. máx ({method})": round(best_corr, 3),
                    "Interpretación": interp,
                }
            )

    lag_fig.add_vline(x=0, line_dash="dash", line_color="#666666")
    lag_fig.add_hline(y=0, line_dash="dot", line_color="#999999")
    lag_fig.update_layout(
        title="Correlación cruzada: lag < 0 (Secundaria adelanta) | lag > 0 (Principal adelanta)",
        xaxis_title="Desfase lag (días)",
        yaxis_title=f"Correlación ({method.capitalize()})",
        yaxis={"range": [-1.05, 1.05]},
        height=320,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )

    return df_corr_matrix, pl.DataFrame(best_rows), lag_fig