"""Vista 2: Explorador Libre de Señales ('Jugar con la Data')."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import streamlit as st

from geo_monitor.app.explorer_helpers import (
    apply_visual_transforms,
    build_explorer_figure,
    build_signal_registry,
    compute_correlation_and_lags,
    compute_historical_quantiles,
    compute_window_summary,
    filter_earthquakes_for_overlay,
    merge_explorer_frame,
)
from geo_monitor.app.ui_helpers import (
    cached_catalog,
    cached_composite_scores,
    cached_earthquakes,
    cached_signals_panel,
)


def _resolve_preset_dates(
    preset: str,
    min_d: date,
    max_d: date,
) -> tuple[date, date]:
    """Calcula el rango [start_date, end_date] acotado a [min_d, max_d]."""
    if preset == "Últimos 90 días":
        s_d = max(min_d, max_d - timedelta(days=90))
        return s_d, max_d
    if preset == "Último año":
        s_d = max(min_d, max_d - timedelta(days=365))
        return s_d, max_d
    if preset == "Secuencia Iquique 2014 (2013-10 a 2014-06)":
        return max(min_d, date(2013, 10, 1)), min(max_d, date(2014, 6, 30))
    if preset == "Tocopilla 2007 (2007-06 a 2008-01)":
        return max(min_d, date(2007, 6, 1)), min(max_d, date(2008, 1, 31))
    return min_d, max_d


def render_explorer_page() -> None:
    st.title("🔬 2. Explorador Libre de Señales")
    st.caption(
        "Mesa interactiva para contrastar las 30 señales físicas y los 3 índices compuestos "
        "con transformaciones estrictamente causales (<= t)."
    )

    catalog = cached_catalog()
    df_panel = cached_signals_panel()
    df_scores = cached_composite_scores()
    df_eq = cached_earthquakes(min_magnitude=5.5)

    df_merged = merge_explorer_frame(df_panel, df_scores)
    if df_merged.is_empty():
        st.error("No hay datos disponibles en el panel unificado.")
        return

    registry = build_signal_registry(df_merged, catalog)
    if not registry:
        st.error("No se encontraron señales catalogadas en el panel.")
        return

    labels_map = {item["signal_id"]: item["label"] for item in registry}
    units_map = {item["signal_id"]: item["units"] for item in registry}
    meta_map = {item["signal_id"]: item for item in registry}

    # --- Panel de selección de señales ---
    with st.container(border=True):
        st.subheader("Selección de señales")
        all_roles = ["strict", "exploratory", "context", "discarded", "composite"]
        all_blocks = sorted({item["block"] for item in registry})

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            sel_roles = st.multiselect(
                "Filtrar por Rol",
                options=all_roles,
                default=all_roles,
                help="Filtra el catálogo disponible según su rol en el sistema.",
            )
        with col_f2:
            sel_blocks = st.multiselect(
                "Filtrar por Bloque",
                options=all_blocks,
                default=all_blocks,
            )

        filtered_ids = [
            item["signal_id"]
            for item in registry
            if (not sel_roles or item["role"] in sel_roles)
            and (not sel_blocks or item["block"] in sel_blocks)
        ]
        if not filtered_ids:
            filtered_ids = [item["signal_id"] for item in registry]

        default_primary = (
            "strain_shear_zscore"
            if "strain_shear_zscore" in filtered_ids
            else (
                "loc_shallow_rate_zscore_30d"
                if "loc_shallow_rate_zscore_30d" in filtered_ids
                else filtered_ids[0]
            )
        )

        col_s1, col_s2 = st.columns([1, 1.3])
        with col_s1:
            primary_col = st.selectbox(
                "Señal principal (eje Y izquierdo)",
                options=filtered_ids,
                index=filtered_ids.index(default_primary),
                format_func=lambda sid: labels_map.get(sid, sid),
            )
        with col_s2:
            sec_candidates = [sid for sid in filtered_ids if sid != primary_col]
            default_sec = [
                c for c in ("loc_shallow_rate_zscore_30d", "score_strict") if c in sec_candidates
            ][:1]
            secondary_cols = st.multiselect(
                "Señales secundarias (máx. 2)",
                options=sec_candidates,
                default=default_sec,
                max_selections=2,
                format_func=lambda sid: labels_map.get(sid, sid),
            )

    # --- Controles temporales y visuales ---
    min_d: date = df_merged["obs_date"].min()
    max_d: date = df_merged["obs_date"].max()

    presets = [
        "Último año",
        "Últimos 90 días",
        "Secuencia Iquique 2014 (2013-10 a 2014-06)",
        "Tocopilla 2007 (2007-06 a 2008-01)",
        "Todo el historial",
        "Rango personalizado",
    ]

    col_t1, col_t2, col_t3 = st.columns([1.2, 1, 1])
    with col_t1:
        preset_choice = st.selectbox("Ventana temporal rápida", options=presets, index=0)

    p_start, p_end = _resolve_preset_dates(preset_choice, min_d, max_d)
    if preset_choice == "Rango personalizado":
        with col_t2:
            start_date = st.date_input(
                "Desde",
                value=max(min_d, max_d - timedelta(days=365)),
                min_value=min_d,
                max_value=max_d,
            )
        with col_t3:
            end_date = st.date_input(
                "Hasta",
                value=max_d,
                min_value=min_d,
                max_value=max_d,
            )
    else:
        start_date, end_date = p_start, p_end
        with col_t2:
            st.metric("Inicio ventana", start_date.isoformat())
        with col_t3:
            st.metric("Fin ventana", end_date.isoformat())

    if start_date > end_date:
        st.warning("La fecha de inicio es posterior a la fecha de fin; ajustando rango.")
        start_date, end_date = end_date, start_date

    with st.expander("⚙️ Controles visuales, suavizado causal y superposición de sismos", expanded=True):
        c_v1, c_v2, c_v3, c_v4 = st.columns(4)
        with c_v1:
            scale_mode = st.radio(
                "Modo de escala",
                options=["Eje original (doble Y)", "Z-score en ventana"],
                index=0,
            )
            normalize_z = scale_mode == "Z-score en ventana"
        with c_v2:
            smooth_window = st.slider(
                "Suavizado causal (días <= t)",
                min_value=1,
                max_value=30,
                value=1,
                help="Media móvil estrictamente hacia atrás [t - W + 1, t]. 1 = sin suavizar.",
            )
        with c_v3:
            clip_tails = st.checkbox(
                "Recortar colas extremas [-4, +6]",
                value=True,
                help="Evita que picos post-sísmicos (ej. Z > 50 en Bloque A) aplasten la escala.",
            )
            show_quantiles = st.checkbox(
                "Mostrar umbrales p90 / p95",
                value=True,
                disabled=normalize_z,
            )
        with c_v4:
            show_eq = st.checkbox("Superponer sismos", value=True)
            eq_min_mag = st.slider(
                "Magnitud mínima Mw",
                min_value=5.5,
                max_value=8.0,
                value=6.0,
                step=0.1,
                disabled=not show_eq,
            )

        c_eq1, c_eq2 = st.columns(2)
        with c_eq1:
            eq_regime = st.selectbox(
                "Filtro de régimen sísmico",
                options=[
                    "Todos",
                    "Someros <= 60 km",
                    "Slab > 60 km",
                    "Solo declustered Mw >= 6.0",
                ],
                index=0,
                disabled=not show_eq,
            )
        with c_eq2:
            eq_display_mode = st.selectbox(
                "Estilo de marcadores sísmicos",
                options=["Líneas + marcadores", "Solo líneas verticales", "Solo marcadores"],
                index=0,
                disabled=not show_eq,
            )

    # --- Preparación de serie filtrada y transformada ---
    selected_cols = [primary_col, *secondary_cols]
    df_sub = df_merged.select(["obs_date", *selected_cols]).filter(
        (pl.col("obs_date") >= start_date) & (pl.col("obs_date") <= end_date)
    )

    # Cuantiles históricos de la señal principal (aplicando clip_tails si está activo para coherencia visual)
    df_hist_ref = apply_visual_transforms(
        df_merged.select(["obs_date", primary_col]),
        cols=[primary_col],
        smooth_window=1,
        clip_tails=clip_tails,
        normalize_z=False,
    )
    hist_q = compute_historical_quantiles(df_hist_ref, primary_col)

    df_plot = apply_visual_transforms(
        df_sub,
        cols=selected_cols,
        smooth_window=smooth_window,
        clip_tails=clip_tails,
        normalize_z=normalize_z,
    )

    df_eq_overlay = (
        filter_earthquakes_for_overlay(
            df_eq=df_eq,
            start_date=start_date,
            end_date=end_date,
            min_mag=eq_min_mag,
            regime=eq_regime,
        )
        if show_eq
        else None
    )

    # --- Gráfico principal ---
    fig = build_explorer_figure(
        df_win=df_plot,
        primary_col=primary_col,
        secondary_cols=secondary_cols,
        labels_map=labels_map,
        units_map=units_map,
        normalize_z=normalize_z,
        show_quantiles=show_quantiles,
        hist_quantiles=hist_q,
        df_eq_overlay=df_eq_overlay,
        eq_display_mode=eq_display_mode,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Ficha rápida de la señal principal
    p_meta = meta_map.get(primary_col, {})
    with st.expander(
        f"ℹ️ Ficha rápida señal principal: {p_meta.get('display_name', primary_col)} "
        f"(Rol: `{p_meta.get('role', 'N/D')}` | Bloque: `{p_meta.get('block', 'N/D')}`)",
        expanded=False,
    ):
        st.markdown(f"**Qué mide:** {p_meta.get('what_it_measures', 'Sin descripción.')}")
        st.caption(f"ID técnico: `{primary_col}` | Unidades: `{p_meta.get('units', 'N/D')}`")

    # --- Sección inferior: Estadísticas + Correlación/Lags ---
    tab_stats, tab_corr = st.tabs(
        ["📊 Estadísticas en ventana & Descarga CSV", "🔗 Cruce rápido: Correlación & Desfase (±15d)"]
    )

    with tab_stats:
        df_summary = compute_window_summary(df_plot, selected_cols, labels_map)
        if df_summary.is_empty():
            st.info("Sin observaciones disponibles en la ventana seleccionada.")
        else:
            st.dataframe(df_summary, use_container_width=True, hide_index=True)
            csv_bytes = df_plot.write_csv().encode("utf-8")
            st.download_button(
                label="⬇️ Descargar series filtradas en CSV",
                data=csv_bytes,
                file_name=f"explorador_{primary_col}_{start_date}_{end_date}.csv",
                mime="text/csv",
            )

    with tab_corr:
        if not secondary_cols:
            st.info(
                "Selecciona al menos 1 señal secundaria arriba para calcular correlaciones "
                "y desfases (lags ±15 días)."
            )
        else:
            corr_method = st.radio(
                "Método de correlación",
                options=["spearman", "pearson"],
                horizontal=True,
                format_func=lambda m: "Spearman (rangos, robusto a colas)"
                if m == "spearman"
                else "Pearson (lineal)",
            )
            df_corr_mat, df_best_lags, lag_fig = compute_correlation_and_lags(
                df_win=df_plot,
                primary_col=primary_col,
                secondary_cols=secondary_cols,
                labels_map=labels_map,
                method=corr_method,
                max_lag=15,
            )
            c_left, c_right = st.columns([1, 1.3])
            with c_left:
                st.markdown("**Matriz de correlación (lag = 0d)**")
                st.dataframe(df_corr_mat, use_container_width=True, hide_index=True)
                if not df_best_lags.is_empty():
                    st.markdown("**Desfase máximo en ±15 días**")
                    st.dataframe(df_best_lags, use_container_width=True, hide_index=True)
            with c_right:
                st.plotly_chart(lag_fig, use_container_width=True)

            st.caption(
                "⚠️ Nota metodológica: La correlación en ventana visible es puramente exploratoria; "
                "las series geofísicas presentan fuerte autocorrelación temporal, por lo que todo "
                "criterio de validación formal del sistema se rige por Molchan + surrogates IAAFT."
            )


render_explorer_page()