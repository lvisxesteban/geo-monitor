"""Vista 3: Auditoría de Sismos ("X días antes" con Caché y Cero Data Leakage)."""

from __future__ import annotations

import numpy as np
import polars as pl
import streamlit as st

from geo_monitor.app.audit_helpers import (
    build_event_audit_figure,
    build_signal_semaphore_df,
    cached_catalog_audit_summary,
    extract_audit_overview,
    filter_audit_catalog,
    run_cached_event_audit,
)
from geo_monitor.app.ui_helpers import fmt_num


def _find_benchmark_event(df_cat: pl.DataFrame, target_key: str) -> str | None:
    """Localiza el event_id de eventos emblemáticos del Norte Grande en el catálogo."""
    if df_cat.is_empty() or "event_id" not in df_cat.columns:
        return None

    date_col = "event_date" if "event_date" in df_cat.columns else None
    if target_key == "iquique_2014":
        if "usc000nzvd" in df_cat["event_id"].to_list():
            return "usc000nzvd"
        sub = df_cat.filter(pl.col("magnitude") >= 8.0)
        return str(sub["event_id"][0]) if not sub.is_empty() else None

    if target_key == "foreshock_2014" and date_col is not None:
        sub = df_cat.filter(
            (pl.col(date_col).cast(pl.Utf8).str.starts_with("2014-03-16"))
            & (pl.col("magnitude") >= 6.5)
        )
        return str(sub["event_id"][0]) if not sub.is_empty() else None

    if target_key == "tocopilla_2007" and date_col is not None:
        sub = df_cat.filter(
            (pl.col(date_col).cast(pl.Utf8).str.starts_with("2007-11-14"))
            & (pl.col("magnitude") >= 7.5)
        )
        return str(sub["event_id"][0]) if not sub.is_empty() else None

    if target_key == "slab_deep" and "depth_km" in df_cat.columns:
        sub = df_cat.filter((pl.col("depth_km") >= 90.0) & (pl.col("magnitude") >= 6.0)).sort(
            "magnitude", descending=True
        )
        return str(sub["event_id"][0]) if not sub.is_empty() else None

    return None


def _format_event_label(row: dict[str, object]) -> str:
    ev_id = str(row.get("event_id", ""))
    ev_date = str(row.get("event_date") or row.get("time_utc") or "")[:10]
    mag = fmt_num(row.get("magnitude"), ".1f")
    depth = fmt_num(row.get("depth_km"), ".0f", " km")
    d_cls = str(row.get("depth_class") or "")
    zona = "🌊" if bool(row.get("is_coastal_west")) else "🏔️"
    place = str(row.get("place") or "Norte Grande")
    cap = "✅" if bool(row.get("captured_strict_p90")) else "❌"
    return f"{cap} {zona} {ev_date} | Mw {mag} ({d_cls}, {depth}) — {place} [{ev_id}]"


def render() -> None:
    st.title("🎯 Vista 3: Auditoría Pre-Sismo (\"X días antes\")")
    st.info(
        "**Garantía estricta de cero data leakage:** El veredicto de captura evalúa únicamente "
        "la ventana causal **$[T - X,\\ T - 1]$** (excluyendo el día del terremoto $T$). "
        "El día $T$ y los días posteriores se muestran solo como contexto visual atenuado."
    )

    

    # -------------------------------------------------------------------------
    # SECCIÓN 1: CATÁLOGO DE SISMOS DEL NORTE GRANDE (MULTI-HORIZONTE p90)
    # -------------------------------------------------------------------------
    st.subheader("1. Catálogo de Sismos del Norte Grande (Evaluación Pre-Evento · Umbral p90)")

    c_f0, c_f1, c_f2, c_f3, c_f4 = st.columns([1.0, 1.0, 1.2, 1.2, 1.6])
    with c_f0:
        cat_window_days = st.selectbox(
            "Ventana tabla (días)",
            [15, 30, 45, 60, 90],
            index=1,
            help="Evalúa [T - X, T - 1] para todos los sismos. La primera vez genera y cachea el archivo parquet.",
        )
    with c_f1:
        min_mag = st.selectbox("Magnitud mín. (Mw)", [5.5, 6.0, 6.5, 7.0], index=0)
    with c_f2:
        regime = st.selectbox(
            "Régimen tectónico", ["Todos", "Someros <= 60 km", "Slab > 60 km"], index=0
        )
    with c_f3:
        capture_filter = st.selectbox(
            f"Estado {cat_window_days}d p90", ["Todos", "Capturados", "No capturados"], index=0
        )
    with c_f4:
        search_text = st.text_input(
            "Buscar lugar o ID", placeholder="Ej. Iquique, Calama, usc000nzvd..."
        )

    df_summary = cached_catalog_audit_summary(window_days=int(cat_window_days))
    if df_summary.is_empty():
        st.error(
            f"No se pudo cargar ni generar el resumen pre-calculado para {cat_window_days} días."
        )
        return

    chk1, chk2, _ = st.columns([1.4, 1.6, 2.0])
    with chk1:
        only_coastal_west = st.checkbox(
            "🌊 Solo Costeros / Oeste (Offshore)",
            value=False,
            help="Filtra sismos ubicados desde la franja costera hacia el oeste (zona interplaca/fosa).",
        )
    with chk2:
        only_declustered = st.checkbox("Solo declustered (Mw ≥ 6.0)", value=False)

    df_filtered = filter_audit_catalog(
        df_summary,
        min_mag=float(min_mag),
        regime=regime,
        only_declustered=only_declustered,
        only_coastal_west=only_coastal_west,
        capture_filter=capture_filter,
        search_text=search_text,
    )

    # KPIs del subconjunto filtrado
    total_ev = df_filtered.height
    cap_col = "captured_strict_p90" if "captured_strict_p90" in df_filtered.columns else None
    n_captured = (
        int(df_filtered[cap_col].fill_null(False).sum()) if (cap_col and total_ev > 0) else 0
    )
    capture_rate = (100.0 * n_captured / total_ev) if total_ev > 0 else 0.0

    med_lead: float | None = None
    if cap_col and "lead_time_days" in df_filtered.columns and n_captured > 0:
        leads_raw = (
            df_filtered.filter(pl.col(cap_col).fill_null(False))["lead_time_days"]
            .drop_nulls()
            .to_numpy()
            .astype(np.float64)
        )
        leads_fin = leads_raw[np.isfinite(leads_raw)]
        if leads_fin.size > 0:
            med_lead = float(np.median(leads_fin))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Eventos filtrados", f"{total_ev}")
    k2.metric(f"Capturados (Estricto {cat_window_days}d p90)", f"{n_captured}")
    k3.metric("Tasa de captura", f"{capture_rate:.1f}%")
    k4.metric("Mediana anticipación (lead time)", fmt_num(med_lead, ".1f", " días"))

    if total_ev == 0:
        st.warning("Ningún evento coincide con los filtros actuales. Ajusta los criterios arriba.")
        return

    # Tabla resumen formateada con selección interactiva por fila
    display_cols: list[pl.Expr] = []
    if "event_date" in df_filtered.columns:
        display_cols.append(pl.col("event_date").alias("Fecha"))
    if "event_id" in df_filtered.columns:
        display_cols.append(pl.col("event_id").alias("ID"))
    if "magnitude" in df_filtered.columns:
        display_cols.append(pl.col("magnitude").round(1).alias("Mw"))
    if "depth_km" in df_filtered.columns:
        display_cols.append(pl.col("depth_km").round(1).alias("Prof. (km)"))
    if "depth_class" in df_filtered.columns:
        display_cols.append(pl.col("depth_class").alias("Régimen"))
    if "is_coastal_west" in df_filtered.columns:
        display_cols.append(
            pl.when(pl.col("is_coastal_west").fill_null(False))
            .then(pl.lit("🌊 Costero/Oeste"))
            .otherwise(pl.lit("🏔️ Interior"))
            .alias("Zona")
        )
    if "is_declustered_m60" in df_filtered.columns:
        display_cols.append(
            pl.when(pl.col("is_declustered_m60").fill_null(False))
            .then(pl.lit("Sí"))
            .otherwise(pl.lit("Réplica / <6.0"))
            .alias("Declustered")
        )
    if cap_col:
        display_cols.append(
            pl.when(pl.col(cap_col).fill_null(False))
            .then(pl.lit("✅ Capturado"))
            .otherwise(pl.lit("❌ No capturado"))
            .alias(f"Veredicto {cat_window_days}d p90")
        )
    if "max_pre_pct_strict" in df_filtered.columns:
        display_cols.append(pl.col("max_pre_pct_strict").round(1).alias("Máx. Pct Pre (%)"))
    if "lead_time_days" in df_filtered.columns:
        display_cols.append(pl.col("lead_time_days").alias("Anticipación (d)"))
    if "place" in df_filtered.columns:
        display_cols.append(pl.col("place").alias("Lugar"))

    st.caption("💡 Haz clic en cualquier fila de la tabla para cargarla directamente en la auditoría:")
    table_selection = st.dataframe(
        df_filtered.select(display_cols),
        use_container_width=True,
        height=260,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="audit_catalog_table",
    )

    # Si el usuario pinchó una fila nueva en la tabla, cargar ese event_id
    sel_rows = table_selection.selection.rows if table_selection and table_selection.selection else []
    if sel_rows:
        row_idx = int(sel_rows[0])
        if 0 <= row_idx < df_filtered.height:
            clicked_id = str(df_filtered["event_id"][row_idx])
            if st.session_state.get("audit_last_clicked_id") != clicked_id:
                st.session_state["audit_last_clicked_id"] = clicked_id
                st.session_state["audit_selected_event_id"] = clicked_id

    # Botones rápidos de eventos emblemáticos
    st.caption("**Accesos rápidos a casos de estudio:**")
    qb1, qb2, qb3, qb4 = st.columns(4)
    if qb1.button("🌊 Iquique 2014 (Mw 8.2)", use_container_width=True):
        ev_match = _find_benchmark_event(df_summary, "iquique_2014")
        if ev_match:
            st.session_state["audit_selected_event_id"] = ev_match
    if qb2.button("⚡ Precursor Iquique (Mw 6.7)", use_container_width=True):
        ev_match = _find_benchmark_event(df_summary, "foreshock_2014")
        if ev_match:
            st.session_state["audit_selected_event_id"] = ev_match
    if qb3.button("🏔️ Tocopilla 2007 (Mw 7.7)", use_container_width=True):
        ev_match = _find_benchmark_event(df_summary, "tocopilla_2007")
        if ev_match:
            st.session_state["audit_selected_event_id"] = ev_match
    if qb4.button("🌋 Sismo Profundo Slab (>90 km)", use_container_width=True):
        ev_match = _find_benchmark_event(df_summary, "slab_deep")
        if ev_match:
            st.session_state["audit_selected_event_id"] = ev_match

    # Selector principal de evento sincronizado con tabla y botones rápidos
    rows_for_select = df_summary.to_dicts()
    id_to_label = {str(r["event_id"]): _format_event_label(r) for r in rows_for_select}
    filtered_ids = [str(x) for x in df_filtered["event_id"].to_list()]

    default_id = st.session_state.get("audit_selected_event_id")
    if default_id not in id_to_label:
        default_id = _find_benchmark_event(df_summary, "iquique_2014") or filtered_ids[0]

    candidate_ids = filtered_ids if default_id in filtered_ids else [default_id, *filtered_ids]
    default_idx = candidate_ids.index(default_id)

    selected_event_id = st.selectbox(
        "Evento activo para auditar:",
        options=candidate_ids,
        index=default_idx,
        format_func=lambda eid: id_to_label.get(eid, eid),
    )
    st.session_state["audit_selected_event_id"] = selected_event_id

    st.divider()

    # -------------------------------------------------------------------------
    # SECCIÓN 2: AUDITORÍA PRE-EVENTO ("X DÍAS ANTES")
    # -------------------------------------------------------------------------
    st.subheader("2. Auditoría Detallada de Ventana Pre-Evento (\"X días antes\")")

    p1, p2, p3, p4, p5 = st.columns([1.1, 1.1, 1.1, 1.2, 1.4])
    with p1:
        window_days = st.selectbox("Ventana previa X (días)", [7, 15, 30, 45, 60, 90], index=2)
    with p2:
        post_days = st.selectbox("Contexto post-evento (días)", [0, 7, 15, 30], index=2)
    with p3:
        alert_pct = st.selectbox("Umbral de alerta (%)", [80.0, 85.0, 90.0, 95.0], index=2)
    with p4:
        st.write("")
        force_recompute = st.checkbox("Forzar recálculo (ignorar caché)", value=False)
    with p5:
        st.write("")
        run_btn = st.button(
            "🎯 Auditar ventana pre-evento", type="primary", use_container_width=True
        )

    current_params = (selected_event_id, int(window_days), int(post_days), float(alert_pct))
    last_params = st.session_state.get("audit_last_params")

    if run_btn or last_params != current_params or "audit_last_result" not in st.session_state:
        result, elapsed_ms = run_cached_event_audit(
            event_id=selected_event_id,
            window_days=int(window_days),
            post_days=int(post_days),
            alert_pct=float(alert_pct),
            force_recompute=bool(force_recompute),
        )
        st.session_state["audit_last_params"] = current_params
        st.session_state["audit_last_result"] = result
        st.session_state["audit_last_elapsed_ms"] = elapsed_ms
    else:
        result = st.session_state["audit_last_result"]
        elapsed_ms = float(st.session_state.get("audit_last_elapsed_ms", 0.0))

    overview = extract_audit_overview(result)
    strict_res = overview["indices"]["strict"]
    mixed_res = overview["indices"]["mixed"]
    expl_res = overview["indices"]["exploratory"]

    zona_txt = "🌊 Costero / Oeste" if overview["is_coastal_west"] else "🏔️ Interior / Este"
    cache_label = "Recalculado (sin caché)" if force_recompute else "Caché / Motor causal"
    banner_msg = (
        f"**Ventana causal evaluada:** `[{overview['causal_start_date']}, {overview['causal_end_date']}]` "
        f"({window_days} días estrictamente anteriores a `{overview['event_date']}`) · "
        f"**Ubicación:** {zona_txt} (`{overview['depth_class']}`, `{fmt_num(overview['depth_km'], '.1f', ' km')}`) · "
        f"**Umbral:** `p{int(alert_pct)}` · **Tiempo:** `{elapsed_ms:.1f} ms` ({cache_label})"
    )

    if strict_res["captured"]:
        st.success(
            f"✅ **CAPTURADO por Índice Estricto v2** — Primera alerta el "
            f"`{strict_res['first_alert_date']}` (**{strict_res['lead_time_days']} días** de anticipación), "
            f"percentil máximo **{fmt_num(strict_res['max_pre_pct'], '.1f', '%')}**.\n\n{banner_msg}"
        )
    else:
        st.warning(
            f"⚠️ **NO CAPTURADO por Índice Estricto v2** bajo umbral `p{int(alert_pct)}` "
            f"(percentil máximo pre-evento: **{fmt_num(strict_res['max_pre_pct'], '.1f', '%')}**).\n\n{banner_msg}"
        )

    # Tarjetas comparativas para los 3 índices
    ic1, ic2, ic3 = st.columns(3)
    for col_box, title_idx, idx_data in (
        (ic1, "🛡️ Índice Estricto v2 (Validado)", strict_res),
        (ic2, "⚖️ Índice Mixto (Coherencia)", mixed_res),
        (ic3, "🧪 Índice Exploratorio (Contexto)", expl_res),
    ):
        with col_box, st.container(border=True):
            badge_txt = "✅ CAPTURADO" if idx_data["captured"] else "❌ SIN ALERTA"
            st.markdown(f"**{title_idx}** — {badge_txt}")
            m_a, m_b = st.columns(2)
            m_a.metric("Máx. Percentil Pre", fmt_num(idx_data["max_pre_pct"], ".1f", "%"))
            lead_val = idx_data["lead_time_days"] if idx_data["captured"] else None
            m_b.metric(
                "Anticipación", fmt_num(lead_val, ".0f", " d") if lead_val is not None else "—"
            )
            st.caption(
                f"1ª alerta: `{idx_data['first_alert_date'] or 'N/A'}` | "
                f"Ganancia máx. M6.0: `{fmt_num(idx_data['max_pre_gain_m60'], '.2f', 'x')}`"
            )
    with st.expander("💡 ¿Qué significa cada dato de estas tarjetas (Percentil, Anticipación, Ganancia)?", expanded=False):
        st.markdown(
            r"""
            * **Máx. Percentil Pre (%):** Es el punto más alto que alcanzó el índice dentro de la ventana previa `$[T - X, T - 1]$` (sin contar el día del terremoto). Si llega a `95%` o `100%`, significa que en los días previos hubo una anomalía extrema respecto a toda la historia anterior.
            * **Anticipación (días) y 1ª alerta:** Cuántos días antes del terremoto el índice cruzó por primera vez el umbral elegido (por ejemplo, `p90`). Si dice `30 d`, la alerta ya estaba encendida desde el primer día de la ventana evaluada.
            * **Ganancia máx. M6.0 (`x`):** Mide cuántas veces se multiplicó la probabilidad histórica de un sismo somero $M_w \ge 6.0$ en los próximos 30 días respecto a un día normal:
              * **`1.00x`:** Riesgo igual al promedio histórico (día normal).
              * **`1.36x`:** Probabilidad **36% mayor** que un día cualquiera (calculada estrictamente con la historia disponible hasta esa fecha).
              * **`> 2.00x`:** Riesgo más del doble que un día normal.
              * **`< 1.00x`:** Nivel históricamente más tranquilo que el promedio.
            """
        )

    # Gráfico sincronizado Pre / Post-Evento
    fig_audit = build_event_audit_figure(result, alert_pct=float(alert_pct))
    st.plotly_chart(fig_audit, use_container_width=True)

    with st.expander("📖 Guía de lectura (en lenguaje simple): ¿Qué significa cada índice y gráfico?", expanded=False):
        st.markdown(
            """
            **1. ¿Qué son los "Percentiles Causales" (Gráfico superior)?**
            * Un percentil responde a una pregunta simple: *"Comparado con todos los días anteriores de la historia, ¿qué tan raro es el día de hoy?"*
            * **Causal** significa que para evaluar un día cualquiera solo se usa información del pasado (hasta el día anterior), sin hacer trampa mirando el futuro.
            * **Ojo:** Un **90% (`p90`) NO significa "90% de probabilidad de terremoto"**. Significa que hoy está dentro del **10% de días más anómalos de la historia**. En los sismos someros de la costa, cruzar `p90` multiplica varias veces la probabilidad normal de un evento en los próximos 30 días, pero también ocurren falsas alarmas (por ejemplo, deslizamientos lentos que liberan energía sin romper).

            **2. ¿Qué mide cada uno de los 3 índices?**
            * 🛡️ **Índice Estricto v2 (el principal):** Solo combina señales físicas que demostraron superar al azar en 20 años de datos (*deformación del suelo GNSS + micro-sismicidad somera + agrupamiento/geometría de sismos*). Es la referencia más confiable y conservadora.
            * ⚖️ **Índice Mixto:** Parte del Índice Estricto y le suma las señales exploratorias **solo si varios dominios físicos coinciden al mismo tiempo**. Evita que una señal ruidosa dispare una alerta sola.
            * 🧪 **Índice Exploratorio:** Agrupa señales experimentales o de contexto (*mareas terrestres, rotación de la Tierra, presión atmosférica, nivel del mar, b-value*). Por sí solo es muy ruidoso; sirve como panel de laboratorio.

            **3. ¿Qué es el "Diagnóstico por Dominio Físico" (Gráfico inferior)?**
            Muestra **qué fenómeno real está empujando el índice** en desviaciones estándar (*Z-score*: `0` = día normal, `> +1` = activo, `> +2` = muy anómalo):
            * 🔵 **Geodesia & Tensor 2D:** Detecta si la corteza medida por estaciones GPS se está deformando o deslizando lento de forma inusual.
            * 🔴 **Sismicidad Local Somera:** Detecta aumentos anómalos en la cantidad o energía de sismos pequeños y superficiales ($\\le 60\\text{ km}$).
            * 🟣 **Dinámica No Lineal:** Detecta si los sismos pequeños se están agrupando en enjambres y concentrándose sobre una zona específica de la falla.
            * 🟢 **Coherencia Inter-Dominio (0 a 1):** Mide cuántos dominios están activos a la vez. **Regla práctica:** una alerta con **Índice Estricto alto ($\\ge p90$) + Coherencia alta ($\\ge 0.50$)** es mucho más seria que un pico donde solo se movió un dominio.
            """
        )

    # -------------------------------------------------------------------------
    # SECCIÓN 3: SEMÁFORO POR SEÑAL INDIVIDUAL + EXPORTACIÓN CSV
    # -------------------------------------------------------------------------
    st.subheader("3. Semáforo por Señal Individual en la Ventana Causal")

    df_sem_all = build_signal_semaphore_df(result, role_filter="Todos", status_filter="Todos")
    sf1, sf2, sf3 = st.columns([1.2, 1.2, 1.6])
    with sf1:
        roles_avail = ["Todos"]
        if not df_sem_all.is_empty() and "role" in df_sem_all.columns:
            roles_avail.extend(sorted(df_sem_all["role"].drop_nulls().unique().to_list()))
        role_filter = st.selectbox("Filtrar por Rol", roles_avail, index=0)
    with sf2:
        status_filter = st.selectbox(
            "Filtrar por Estado",
            ["Todos", "ACTIVA", "MODERADA", "NORMAL", "SIN DATOS"],
            index=0,
        )

    df_sem = build_signal_semaphore_df(
        result,
        role_filter=role_filter,
        status_filter=status_filter,
    )

    with sf3:
        st.write("")
        if not df_sem.is_empty():
            csv_bytes = df_sem.write_csv().encode("utf-8")
            st.download_button(
                label="⬇️ Descargar Semáforo CSV",
                data=csv_bytes,
                file_name=f"auditoria_{selected_event_id}_{window_days}d_p{int(alert_pct)}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if df_sem.is_empty():
        st.info("No hay señales que coincidan con el filtro seleccionado para este evento.")
    else:
        st.dataframe(df_sem, use_container_width=True, height=340, hide_index=True)


if __name__ == "__main__":
    render()