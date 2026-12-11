"""Vista 1: Estado Actual / Nivel de Anomalía 'Hoy a X días'."""

from __future__ import annotations

import polars as pl
import streamlit as st

from geo_monitor.app.ui_helpers import (
    build_active_signals_table,
    build_north_chile_map,
    build_timeline_figure,
    cached_catalog,
    cached_composite_scores,
    cached_earthquakes,
    cached_horizon_calibration,
    cached_signals_panel,
    cached_stations_gnss,
    fmt_num,
)

HORIZONS = [7, 15, 30, 45, 60]
MAGNITUDES = [6.0, 6.5]
THRESHOLDS = [80.0, 85.0, 90.0, 95.0]


def render() -> None:
    st.title("Estado Actual & Nivel de Anomalía — Hoy a X días")
    st.caption(
        "Evaluación causal (<= t-1) para sismos someros (<= 60 km) declustered en el Norte Grande."
    )

    df_scores = cached_composite_scores()
    df_cal = cached_horizon_calibration()
    df_panel = cached_signals_panel()
    df_stations = cached_stations_gnss()
    df_eq = cached_earthquakes(min_magnitude=5.5)
    catalog = cached_catalog()

    if df_scores.is_empty():
        st.warning("La tabla `composite_daily_scores` está vacía. Ejecuta el Paso 1 primero.")
        return

    # Controles superiores ("Hoy a X días")
    c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.4, 2.0])
    with c1:
        horizon_x = st.selectbox(
            "Horizonte futuro X (días)",
            options=HORIZONS,
            index=HORIZONS.index(30),
            format_func=lambda d: f"{d} días",
        )
    with c2:
        target_mag = st.selectbox(
            "Magnitud objetivo (someros <= 60 km)",
            options=MAGNITUDES,
            index=0,
            format_func=lambda m: f"Mw >= {m:.1f}",
        )
    with c3:
        alert_pct = st.selectbox(
            "Umbral de alerta (percentil)",
            options=THRESHOLDS,
            index=THRESHOLDS.index(90.0),
            format_func=lambda p: f"p >= {p:g}%",
        )
    with c4:
        lookback_days = st.slider(
            "Ventana temporal de línea de tiempo (días)",
            min_value=90,
            max_value=1825,
            value=365,
            step=15,
        )

    last_row = df_scores.tail(1).to_dicts()[0]
    latest_date = last_row.get("obs_date")

    # Buscar calibración pre-calculada para (strict, target_mag, horizon_x, alert_pct)
    cal_sub = df_cal.filter(
        (pl.col("index_name") == "strict")
        & (pl.col("target_min_mag") == float(target_mag))
        & (pl.col("horizon_days") == int(horizon_x))
        & (pl.col("alert_pct_threshold") == float(alert_pct))
    )
    cal_row = cal_sub.row(0, named=True) if not cal_sub.is_empty() else {}

    st.divider()

    # Fila de KPIs principales
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric(
            label=f"Percentil Estricto ({latest_date})",
            value=fmt_num(last_row.get("pct_strict"), ".1f", "%"),
            delta=f"Score: {fmt_num(last_row.get('score_strict'), '+.2f')}",
        )
    with k2:
        st.metric(
            label=f"Tasa base histórica ({horizon_x}d)",
            value=fmt_num(
                cal_row.get("base_rate") * 100.0
                if cal_row.get("base_rate") is not None
                else None,
                ".2f",
                "%",
            ),
            delta=f"Mw >= {target_mag:.1f} somero",
        )
    with k3:
        st.metric(
            label=f"Ganancia probabilística ({horizon_x}d)",
            value=fmt_num(cal_row.get("prob_gain"), ".2f", "x"),
            delta=f"Hit rate: {fmt_num(cal_row.get('hit_rate') * 100.0 if cal_row.get('hit_rate') is not None else None, '.1f', '%')}",
        )
    with k4:
        st.metric(
            label="Falsas alarmas / año",
            value=fmt_num(cal_row.get("false_alarms_per_year"), ".2f", "/año"),
            delta=f"Tiempo alerta tau: {fmt_num(cal_row.get('tau') * 100.0 if cal_row.get('tau') is not None else None, '.1f', '%')}",
        )
    with k5:
        st.metric(
            label="Índice Mixto / Exploratorio",
            value=f"{fmt_num(last_row.get('pct_mixed'), '.0f')}% / {fmt_num(last_row.get('pct_exploratory'), '.0f')}%",
            delta=f"Coherencia: {fmt_num(last_row.get('domain_coherence'), '.2f')}",
        )

    # Desglose de dominios del Índice Estricto v2
    st.subheader("Aporte por Dominio Físico (Índice Estricto v2)")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Geodesia & Tensor 2D", fmt_num(last_row.get("dom_geodesy_z"), "+.2f"))
    d2.metric("Micro-sismicidad Local", fmt_num(last_row.get("dom_local_seis_z"), "+.2f"))
    d3.metric("Dinámica No Lineal", fmt_num(last_row.get("dom_nonlinear_z"), "+.2f"))
    d4.metric(
        "Señales / Dominios Activos",
        f"{last_row.get('strict_n_signals', 0)} sig | {last_row.get('strict_n_domains', 0)}/3 dom",
    )

    st.divider()

    # Columna izquierda: Ranking de señales | Columna derecha: Mapa Norte Grande
    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.subheader("¿Qué está moviendo la aguja hoy?")
        role_filter = st.multiselect(
            "Filtrar roles mostrados",
            options=["strict", "exploratory", "context"],
            default=["strict", "exploratory"],
        )
        df_rank = build_active_signals_table(
            df_panel,
            catalog,
            roles=tuple(role_filter) if role_filter else ("strict",),
        )
        if not df_rank.is_empty():
            st.dataframe(
                df_rank.drop("signal_id").to_pandas(),
                use_container_width=True,
                hide_index=True,
                height=340,
            )
        else:
            st.info("Sin señales disponibles para los roles seleccionados.")

    with col_right:
        st.subheader("Mapa de Estaciones GNSS y Sismicidad")
        map_min_mag = st.select_slider(
            "Magnitud mínima en mapa",
            options=[5.5, 6.0, 6.5, 7.0],
            value=float(target_mag),
        )
        st.plotly_chart(
            build_north_chile_map(df_stations, df_eq, show_eq_min_mag=float(map_min_mag)),
            use_container_width=True,
        )

    st.divider()

    # Línea de tiempo sincronizada
    st.subheader("Evolución Histórica Causal de Percentiles y Sismos")
    fig_tl = build_timeline_figure(
        df_scores,
        df_eq,
        lookback_days=int(lookback_days),
        show_eq_min_mag=float(target_mag),
    )
    st.plotly_chart(fig_tl, use_container_width=True)


render()