"""Vista 5 — Calendario Diario & Semáforo por Día (Norte Grande)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import streamlit as st

from geo_monitor.app.calendar_helpers import (
    METRIC_OPTIONS,
    MONTH_ABBR,
    build_annual_calendar_figure,
    build_day_semaphore_table,
    build_monthly_calendar_figure,
    filter_calendar_earthquakes,
    load_spatial_band_snapshot,
    resolve_clicked_date,
)
from geo_monitor.app.ui_helpers import (
    cached_catalog,
    cached_composite_scores,
    cached_earthquakes,
    cached_signals_panel,
    fmt_num,
)

PRE_IQUIQUE_DATE = date(2014, 3, 31)


def _find_most_anomalous_day(
    df_scores: pl.DataFrame,
    year: int,
    metric_col: str,
) -> date | None:
    """Encuentra el día con valor finito máximo de metric_col en el año dado."""
    if df_scores.is_empty() or metric_col not in df_scores.columns:
        return None
    sub = df_scores.filter(
        (pl.col("obs_date") >= date(year, 1, 1))
        & (pl.col("obs_date") <= date(year, 12, 31))
        & pl.col(metric_col).is_not_null()
        & pl.col(metric_col).is_finite()
    )
    if sub.is_empty():
        return None
    top_row = sub.sort(metric_col, descending=True).row(0, named=True)
    return top_row["obs_date"]


def _apply_selected_date(target_d: date) -> None:
    """Sincroniza atómicamente todos los controles vinculados a la fecha."""
    st.session_state["cal_selected_date"] = target_d
    st.session_state["cal_date_input"] = target_d
    st.session_state["cal_year"] = target_d.year
    st.session_state["cal_month"] = target_d.month


def _on_date_input_change() -> None:
    picked = st.session_state.get("cal_date_input")
    if isinstance(picked, date):
        st.session_state["cal_selected_date"] = picked
        st.session_state["cal_year"] = picked.year
        st.session_state["cal_month"] = picked.month


def _render_page() -> None:
    st.title("🗓️ Calendario Diario & Semáforo por Día")
    st.caption(
        "Inspección diaria estrictamente causal (<= d - 1) de los índices compuestos, "
        "los 3 dominios físicos y el semáforo completo de las 30 señales del Norte Grande."
    )

    catalog = cached_catalog()
    df_scores = cached_composite_scores()
    df_panel = cached_signals_panel()
    df_eq_raw = cached_earthquakes(min_magnitude=5.5)

    if df_scores.is_empty():
        st.warning("No hay registros disponibles en `composite_daily_scores`.")
        return

    min_date: date = df_scores["obs_date"].min()
    max_date: date = df_scores["obs_date"].max()
    available_years = sorted(
        {d.year for d in df_scores["obs_date"].to_list()},
        reverse=True,
    )

    # 1. Aplicar cualquier fecha pendiente (por clic en heatmap) ANTES de instanciar widgets
    pending = st.session_state.pop("_cal_pending_date", None)
    if isinstance(pending, date):
        clamped = max(min_date, min(max_date, pending))
        _apply_selected_date(clamped)

    # 2. Inicializar claves de sesión una sola vez
    if "cal_selected_date" not in st.session_state:
        _apply_selected_date(max_date)
    if "cal_date_input" not in st.session_state:
        st.session_state["cal_date_input"] = st.session_state["cal_selected_date"]
    if "cal_year" not in st.session_state or st.session_state["cal_year"] not in available_years:
        st.session_state["cal_year"] = available_years[0]
    if "cal_month" not in st.session_state:
        st.session_state["cal_month"] = st.session_state["cal_selected_date"].month
    if "cal_last_click_token" not in st.session_state:
        st.session_state["cal_last_click_token"] = None

    # --- Fila 1 de controles: Modo, Año, Mes, Capa ---
    c_mode, c_year, c_month, c_layer = st.columns([1.4, 0.9, 1.0, 2.2])

    with c_mode:
        cal_mode = st.radio(
            "Modo de calendario",
            options=["Anual (Heatmap)", "Mensual (Cuadrícula)"],
            horizontal=True,
            key="cal_mode",
        )

    with c_year:
        sel_year = int(
            st.selectbox(
                "Año",
                options=available_years,
                key="cal_year",
            )
        )

    with c_month:
        if cal_mode == "Mensual (Cuadrícula)":
            sel_month = int(
                st.selectbox(
                    "Mes",
                    options=list(range(1, 13)),
                    format_func=lambda m: f"{m:02d} — {MONTH_ABBR[m - 1]}",
                    key="cal_month",
                )
            )
        else:
            sel_month = int(st.session_state["cal_month"])
            st.caption("Vista de 12 meses")

    with c_layer:
        layer_labels = [
            lbl
            for lbl, spec in METRIC_OPTIONS.items()
            if spec["col"] in df_scores.columns
        ]
        sel_layer_label = st.selectbox("Capa a colorear", options=layer_labels, index=0)
        metric_col = str(METRIC_OPTIONS[sel_layer_label]["col"])

    # --- Fila 2 de controles: Filtros de Sismos (Magnitud, Profundidad, Costa/Interior) ---
    f_mag, f_reg, f_coast = st.columns([1.2, 1.4, 1.4])
    with f_mag:
        eq_choice = st.selectbox(
            "Marcar sismos",
            options=["Mw >= 6.0", "Mw >= 6.5", "Mw >= 5.5", "Ocultar"],
            index=0,
            key="cal_eq_mag",
        )
        eq_min_mag = (
            6.0
            if eq_choice == "Mw >= 6.0"
            else (6.5 if eq_choice == "Mw >= 6.5" else (5.5 if eq_choice == "Mw >= 5.5" else None))
        )
    with f_reg:
        eq_regime = st.selectbox(
            "Régimen de profundidad",
            options=["Todos", "Someros <= 60 km", "Slab > 60 km"],
            index=0,
            key="cal_eq_regime",
        )
    with f_coast:
        eq_coastal = st.selectbox(
            "Zona costa / interior",
            options=["Todos", "Costa / Oeste", "Interior / Este"],
            index=0,
            key="cal_eq_coastal",
        )

    df_eq_filtered = filter_calendar_earthquakes(
        df_eq=df_eq_raw,
        min_mag=eq_min_mag,
        regime=eq_regime,
        coastal_filter=eq_coastal,
    )

    legend_parts: list[str] = []
    if eq_min_mag is not None:
        legend_parts.append(f"Mw >= {eq_min_mag:.1f}")
        if eq_regime != "Todos":
            legend_parts.append("Someros" if "Someros" in eq_regime else "Slab")
        if eq_coastal != "Todos":
            legend_parts.append(eq_coastal)
    eq_legend_label = f"Sismos ({' · '.join(legend_parts)})" if legend_parts else None

    selected_date: date = st.session_state["cal_selected_date"]

    # --- Calendario interactivo ---
    if cal_mode == "Anual (Heatmap)":
        fig = build_annual_calendar_figure(
            df_scores=df_scores,
            df_eq=df_eq_filtered,
            year=sel_year,
            metric_col=metric_col,
            show_eq_min_mag=eq_min_mag,
            selected_date=selected_date,
            eq_legend_label=eq_legend_label,
        )
    else:
        fig = build_monthly_calendar_figure(
            df_scores=df_scores,
            df_eq=df_eq_filtered,
            year=sel_year,
            month=sel_month,
            metric_col=metric_col,
            show_eq_min_mag=eq_min_mag,
            selected_date=selected_date,
        )

    chart_key = (
        f"cal_chart_{cal_mode}_{sel_year}_{sel_month}_{metric_col}_"
        f"{eq_choice}_{eq_regime}_{eq_coastal}"
    )
    sel_event = st.plotly_chart(
        fig,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key=chart_key,
    )

    clicked_date = resolve_clicked_date(sel_event, mode=cal_mode, year=sel_year, month=sel_month)
    if clicked_date is not None:
        click_token = f"{chart_key}|{clicked_date.isoformat()}"
        if click_token != st.session_state["cal_last_click_token"]:
            st.session_state["cal_last_click_token"] = click_token
            if min_date <= clicked_date <= max_date:
                st.session_state["_cal_pending_date"] = clicked_date
                st.rerun()

    # --- Barra de sincronización de fecha + accesos rápidos ---
    peak_day_year = _find_most_anomalous_day(df_scores, year=sel_year, metric_col=metric_col)
    target_iq = max(min_date, min(max_date, PRE_IQUIQUE_DATE))

    b_date, b_last, b_peak, b_iq = st.columns([1.4, 1.2, 1.4, 1.4])

    with b_date:
        st.date_input(
            "Fecha inspeccionada",
            min_value=min_date,
            max_value=max_date,
            key="cal_date_input",
            on_change=_on_date_input_change,
        )

    with b_last:
        st.write("")
        st.button(
            "📍 Último día disponible",
            use_container_width=True,
            on_click=_apply_selected_date,
            args=(max_date,),
        )

    with b_peak:
        st.write("")
        st.button(
            f"🔥 Día más anómalo ({sel_year})",
            use_container_width=True,
            disabled=peak_day_year is None,
            on_click=_apply_selected_date,
            args=(peak_day_year,) if peak_day_year is not None else (selected_date,),
        )

    with b_iq:
        st.write("")
        st.button(
            "🌊 Pre-Iquique (2014-03-31)",
            use_container_width=True,
            on_click=_apply_selected_date,
            args=(target_iq,),
        )

    st.divider()

    # --- Inspector del Día Seleccionado ---
    st.subheader(f"🔎 Inspector del Día: {selected_date.isoformat()}")

    df_day_score = df_scores.filter(pl.col("obs_date") == selected_date)
    day_rec = df_day_score.row(0, named=True) if df_day_score.height > 0 else {}

    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("🛡️ Estricto (%)", fmt_num(day_rec.get("pct_strict"), ".1f", "%"))
    k2.metric("⚖️ Mixto (%)", fmt_num(day_rec.get("pct_mixed"), ".1f", "%"))
    k3.metric("🧪 Exploratorio (%)", fmt_num(day_rec.get("pct_exploratory"), ".1f", "%"))

    coh_raw = day_rec.get("domain_coherence")
    coh_str = (
        f"{100.0 * float(coh_raw):.0f}%"
        if coh_raw is not None and math.isfinite(float(coh_raw))
        else "N/D"
    )
    k4.metric("🔗 Coherencia", coh_str)
    k5.metric("🔵 Geodesia (Z)", fmt_num(day_rec.get("dom_geodesy_z"), "+.2f", " σ"))
    k6.metric("🔴 Sism. Local (Z)", fmt_num(day_rec.get("dom_local_seis_z"), "+.2f", " σ"))
    k7.metric("🟣 No Lineal (Z)", fmt_num(day_rec.get("dom_nonlinear_z"), "+.2f", " σ"))

    # Alerta informativa de sismos recientes [d - 7, d] respetando filtros de régimen/costa
    df_eq_banner = filter_calendar_earthquakes(
        df_eq=df_eq_raw,
        min_mag=5.5,
        regime=eq_regime,
        coastal_filter=eq_coastal,
    )
    if not df_eq_banner.is_empty():
        date_col = "event_date" if "event_date" in df_eq_banner.columns else "obs_date"
        if date_col in df_eq_banner.columns:
            win_eq = df_eq_banner.filter(
                (pl.col(date_col) >= selected_date - timedelta(days=7))
                & (pl.col(date_col) <= selected_date)
            ).sort(["magnitude", date_col], descending=True)

            if not win_eq.is_empty():
                same_day = win_eq.filter(pl.col(date_col) == selected_date)
                top = win_eq.row(0, named=True)
                prefix = (
                    f"Sismo registrado el mismo día ({same_day.height} evento/s en {selected_date})"
                    if same_day.height > 0
                    else f"Actividad sísmica en los 7 días previos ({win_eq.height} evento/s Mw >= 5.5)"
                )
                st.info(
                    f"🌋 **{prefix}** — Mayor evento: **Mw {float(top['magnitude']):.1f}** "
                    f"el {top[date_col]} ({fmt_num(top.get('depth_km'), '.1f', ' km')}) · "
                    f"{top.get('place') or 'Norte Grande'}."
                )

    # --- Resumen de Semáforos + Listado Completo (30 señales) ---
    st.markdown("### 🚦 Semáforo Completo de Señales (30 catalogadas)")
    df_sem = build_day_semaphore_table(df_panel=df_panel, catalog=catalog, target_date=selected_date)

    if df_sem.is_empty():
        st.info("No hay datos de señales disponibles para construir el semáforo de este día.")
    else:
        statuses = df_sem["Estado"].to_list()
        n_act = sum(1 for s in statuses if "ACTIVA" in s)
        n_mod = sum(1 for s in statuses if "MODERADA" in s)
        n_nor = sum(1 for s in statuses if "NORMAL" in s)
        n_nod = sum(1 for s in statuses if "SIN DATOS" in s)

        st.markdown(
            f"**Resumen del día:** 🔴 **{n_act} Activas** · 🟠 **{n_mod} Moderadas** · "
            f"🟢 **{n_nor} Normales** · ⚪ **{n_nod} Sin datos**"
        )

        f1, f2, f3 = st.columns([1.4, 1.4, 1.2])
        with f1:
            role_filter = st.selectbox(
                "Filtrar por Rol",
                options=["Todos", "strict", "exploratory", "context", "discarded"],
                index=0,
            )
        with f2:
            status_filter = st.selectbox(
                "Filtrar por Estado",
                options=["Todos", "ACTIVA", "MODERADA", "NORMAL", "SIN DATOS"],
                index=0,
            )

        df_view = df_sem
        if role_filter != "Todos":
            df_view = df_view.filter(pl.col("Rol") == role_filter)
        if status_filter != "Todos":
            df_view = df_view.filter(pl.col("Estado").str.contains(status_filter))

        with f3:
            st.write("")
            csv_export = df_view.drop("Ficha") if "Ficha" in df_view.columns else df_view
            csv_bytes = csv_export.write_csv().encode("utf-8")
            st.download_button(
                label="⬇️ Descargar Semáforo del Día CSV",
                data=csv_bytes,
                file_name=f"semaforo_{selected_date.isoformat()}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.dataframe(
            df_view.to_pandas(),
            use_container_width=True,
            hide_index=True,
            height=460,
            column_config={
                "Ficha": st.column_config.LinkColumn(
                    "Ficha técnica",
                    display_text="📚 Abrir",
                    help="Abre la Enciclopedia de Señales con esta señal preseleccionada",
                ),
                "Valor día": st.column_config.NumberColumn("Valor día", format="%.3f"),
                "Percentil causal (%)": st.column_config.ProgressColumn(
                    "Percentil causal (%)",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.1f%%",
                ),
                "Δ 7 días": st.column_config.NumberColumn("Δ 7 días", format="%+.3f"),
            },
        )

    st.divider()

    # --- Contexto Espacial por Franja (últimos 7 días hasta d) ---
    win_start = selected_date - timedelta(days=6)
    st.markdown(
        f"### 🗺️ Contexto Espacial por Franja (ventana causal {win_start.isoformat()} → {selected_date.isoformat()})"
    )

    bands = load_spatial_band_snapshot(target_date=selected_date, window_days=7)
    cols = st.columns(3)

    for col_ui, b in zip(cols, bands, strict=False):
        with col_ui, st.container(border=True):
            st.markdown(f"**{b['label']}**")
            st.caption(b["lat_desc"])

            max_m_str = fmt_num(b["max_mag"], ".1f") if b["max_mag"] is not None else "—"
            st.markdown(
                f"**Sismicidad (7d):** {b['n_eq']} eventos "
                f"(someros ≤60 km: {b['n_shallow']}) · Máx Mw: **{max_m_str}**"
            )

            mean_e = b["mean_res_e"]
            if b["n_stations"] > 0 and mean_e is not None and np.isfinite(float(mean_e)):
                direction_hint = "retroceso Oeste" if float(mean_e) < 0 else "avance Este"
                st.markdown(
                    f"**GNSS (7d):** {b['n_stations']} est. activas · "
                    f"Media `res_e`: **{fmt_num(mean_e, '+.2f', ' mm')}** ({direction_hint})"
                )
                st.caption(
                    f"Mayor desviación: `{b['top_station']}` "
                    f"({fmt_num(b['top_station_res_e'], '+.2f', ' mm')})"
                )
            else:
                st.markdown("**GNSS (7d):** Sin observaciones en la ventana.")

    st.caption(
        "Nota metodológica: Los índices compuestos (`strict`, `mixed`, `exploratory`) y las 30 señales "
        "se calculan sobre el **Norte Grande como un todo** para preservar la masa crítica de red "
        "(tensor 2D, b-value, dimensión fractal Dc). Las tarjetas por franja latitudinal son "
        "contexto espacial de soporte sobre sismicidad y residuos GNSS puntuales."
    )


_render_page()